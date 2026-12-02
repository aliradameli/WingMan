// Tests for the WingMan::decide() interface: normalization, transition
// recording / episode links, .bin model switching, and a closed loop on a small
// Flappy-Bird-like simulation that talks to WingMan ONLY through decide().

#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "Serialization.hpp"
#include "WingMan.hpp"

namespace {

using namespace wingman;

int g_failures = 0;

void check(bool cond, const std::string& what) {
  std::printf("  [%s] %s\n", cond ? " ok " : "FAIL", what.c_str());
  if (!cond) ++g_failures;
}

template <class E, class F>
bool throwsType(F&& f) {
  try {
    f();
  } catch (const E&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

// Game constants of the toy (stand-ins for GameConstants::*).
constexpr float kWorldVelocityX = -120.0F;
constexpr float kGravity = 1000.0F;
constexpr float kJumpVelocity = -300.0F;
constexpr float kWindowH = 512.0F;

WingManConfig makeConfig() {
  WingManConfig c;
  c.windowHeight = kWindowH;
  return c;
}

// Raw (un-normalized) game state handed to decide().
struct RawState {
  float vy, y, dx1, dy1, dx2, dy2;
};

bool callDecide(WingMan& wm, const RawState& s, bool lastState) {
  return wm.decide(s.vy, s.y, s.dx1, s.dy1, s.dx2, s.dy2, kWorldVelocityX, kGravity, lastState);
}

// ---------------------------------------------------------------------------
// Small Flappy-like simulation (fixed dt, y grows DOWN).
// ---------------------------------------------------------------------------
class MiniFlappy {
 public:
  static constexpr float kDt = 1.0F / 30.0F;
  static constexpr float kFloorY = 400.0F;
  static constexpr float kBirdX = 60.0F;
  static constexpr float kBirdHalf = 12.0F;
  static constexpr float kPipeW = 50.0F;
  static constexpr float kGap = 140.0F;
  static constexpr float kSpacing = 200.0F;
  static constexpr float kWidth = 288.0F;

  void reset(std::uint64_t seed) {
    rng_.seed(static_cast<std::mt19937::result_type>(seed));
    y_ = 200.0F;
    vy_ = 0.0F;
    pipes_.clear();
    for (int i = 0; i < 3; ++i) spawn(kWidth + 150.0F + static_cast<float>(i) * kSpacing);
  }

  // Returns true if the bird survived this frame.
  bool step(bool jump) {
    if (jump) vy_ = kJumpVelocity;
    vy_ += kGravity * kDt;
    y_ += vy_ * kDt;
    for (Pipe& p : pipes_) p.x += kWorldVelocityX * kDt;
    if (pipes_.front().x + kPipeW <= 0.0F) pipes_.pop_front();
    if (pipes_.back().x < kWidth + 150.0F) spawn(pipes_.back().x + kSpacing);

    if (y_ - kBirdHalf < 0.0F || y_ + kBirdHalf > kFloorY) return false;
    for (const Pipe& p : pipes_) {
      const bool overlapX = (kBirdX + kBirdHalf > p.x) && (kBirdX - kBirdHalf < p.x + kPipeW);
      if (overlapX && (y_ - kBirdHalf < p.gapCenter - kGap / 2.0F || y_ + kBirdHalf > p.gapCenter + kGap / 2.0F))
        return false;
    }
    return true;
  }

  RawState state() const {
    const Pipe* first = nullptr;
    const Pipe* second = nullptr;
    for (const Pipe& p : pipes_) {
      if (p.x + kPipeW > kBirdX) {
        if (first == nullptr) first = &p;
        else if (second == nullptr) second = &p;
      }
    }
    RawState s{};
    s.vy = vy_;
    s.y = y_;
    s.dx1 = first->x - kBirdX;
    s.dy1 = first->gapCenter - y_;
    s.dx2 = second->x - kBirdX;
    s.dy2 = second->gapCenter - y_;
    return s;
  }

 private:
  struct Pipe {
    float x;
    float gapCenter;
  };
  void spawn(float x) {
    std::uniform_real_distribution<float> d(150.0F, 280.0F);
    pipes_.push_back({x, d(rng_)});
  }

  std::mt19937 rng_;
  float y_{200.0F};
  float vy_{0.0F};
  std::deque<Pipe> pipes_;
};

// Average frames survived over `episodes` episodes with a fixed policy.
template <class Policy>
double averageSurvival(Policy&& policy, int episodes, int maxFrames, std::uint64_t seedBase) {
  MiniFlappy g;
  double total = 0.0;
  for (int ep = 0; ep < episodes; ++ep) {
    g.reset(seedBase + static_cast<std::uint64_t>(ep));
    int frames = 0;
    while (frames < maxFrames) {
      ++frames;
      if (!g.step(policy(g.state()))) break;
    }
    total += frames;
  }
  return total / episodes;
}

// ---------------------------------------------------------------------------

void testNormalization() {
  std::printf("\n== Normalization (constants are used for scaling only) ==\n");
  WingMan wm = WingMan::createTrainer(makeConfig());

  // velScale = 1000 * 0.5 = 500; distScale = 120 * 2 = 240; height = 512.
  const Observation o = wm.normalize(250.0F, 256.0F, 240.0F, -128.0F, 480.0F, 51.2F, kWorldVelocityX, kGravity);
  check(std::fabs(o[0] - 0.5F) < 1e-6F, "velocity / (gravity * velocityTimeScale)");
  check(std::fabs(o[1] - 0.5F) < 1e-6F, "position / windowHeight");
  check(std::fabs(o[2] - 1.0F) < 1e-6F, "dx / (|worldVelocityX| * distanceTimeScale)");
  check(std::fabs(o[3] + 0.25F) < 1e-6F, "dy / windowHeight");
  check(std::fabs(o[4] - 2.0F) < 1e-6F, "second pipe dx scaled the same way");
  check(std::fabs(o[5] - 0.1F) < 1e-6F, "second pipe dy scaled the same way");

  // Scaling is invariant to the constants: doubling the world speed doubles the
  // distance scale, so the same "time to pipe" gives the same input.
  const Observation a = wm.normalize(0, 100, 120, 0, 240, 0, -120.0F, 1000.0F);
  const Observation b = wm.normalize(0, 100, 240, 0, 480, 0, -240.0F, 1000.0F);
  check(a[2] == b[2] && a[4] == b[4], "same time-to-pipe -> same input for different world speeds");

  const Observation c = wm.normalize(1e9F, 0, -1e9F, 0, 0, 0, kWorldVelocityX, kGravity);
  check(c[0] == WingMan::kObsClamp && c[2] == -WingMan::kObsClamp, "extreme values are clamped");

  check(throwsType<std::invalid_argument>([&] { wm.normalize(NAN, 0, 0, 0, 0, 0, kWorldVelocityX, kGravity); }),
        "NaN input rejected");
  check(throwsType<std::invalid_argument>([&] { wm.normalize(0, 0, 0, 0, 0, 0, 0.0F, kGravity); }),
        "worldVelocityX == 0 rejected");
  check(throwsType<std::invalid_argument>([&] { wm.normalize(0, 0, 0, 0, 0, 0, kWorldVelocityX, 0.0F); }),
        "gravity <= 0 rejected");
  check(throwsType<std::invalid_argument>([] { WingMan::createTrainer(WingManConfig{}); }),
        "config without windowHeight rejected");
}

void testEpisodeLinks() {
  std::printf("\n== Transition recording and episode links ==\n");
  DQNConfig dqn;
  dqn.warmupSteps = 1000000;  // never learn: we only count recorded transitions
  dqn.replayCapacity = 1000000;
  WingMan wm = WingMan::createTrainer(makeConfig(), dqn);
  const RawState s{0, 200, 100, 0, 300, 0};

  callDecide(wm, s, true);
  check(wm.agentSteps() == 0, "first call has no previous step -> nothing recorded");
  callDecide(wm, s, true);
  check(wm.agentSteps() == 1, "second call records the first transition");
  callDecide(wm, s, true);
  check(wm.agentSteps() == 2, "each further call records one transition");

  callDecide(wm, s, false);  // previous step lost: terminal transition recorded
  check(wm.agentSteps() == 3, "lost state records the terminal transition");
  callDecide(wm, s, true);
  check(wm.agentSteps() == 3, "call after a loss starts a new episode: no link to the death frame");
  callDecide(wm, s, true);
  check(wm.agentSteps() == 4, "linking resumes inside the new episode");

  wm.newEpisode();
  callDecide(wm, s, true);
  check(wm.agentSteps() == 4, "newEpisode() drops the previous-step link");

  callDecide(wm, s, false);
  callDecide(wm, s, false);
  check(wm.agentSteps() == 5, "a loss with no previous step records nothing");
}

void testPlayerAndModels() {
  std::printf("\n== Player mode and .bin switching ==\n");
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wingman_iface_test";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir);
  const std::string pathA = (dir / "a.bin").string();
  const std::string pathB = (dir / "b.bin").string();

  DQNConfig d1;
  d1.seed = 1;
  DQNConfig d2;
  d2.seed = 2;
  WingMan trainerA = WingMan::createTrainer(makeConfig(), d1);
  WingMan trainerB = WingMan::createTrainer(makeConfig(), d2);
  trainerA.saveModel(pathA);
  trainerB.saveModel(pathB);

  WingMan player = WingMan::createPlayer(makeConfig(), pathA);
  check(player.mode() == WingMan::Mode::Inference, "player mode");

  // The player must agree with a trainer that holds the same weights, greedily.
  WingMan reference = WingMan::createTrainer(makeConfig(), d1);
  reference.setExploration(false);
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(-100.0F, 100.0F);
  auto agreement = [&](WingMan& p, WingMan& r) {
    int same = 0;
    for (int i = 0; i < 200; ++i) {
      const RawState s{u(rng) * 3, 200 + u(rng), 100 + u(rng), u(rng), 300 + u(rng), u(rng)};
      r.newEpisode();
      if (callDecide(p, s, true) == callDecide(r, s, true)) ++same;
    }
    return same;
  };
  check(agreement(player, reference) == 200, "player == greedy trainer with identical weights (200/200)");

  player.loadModel(pathB);
  WingMan referenceB = WingMan::createTrainer(makeConfig(), d2);
  referenceB.setExploration(false);
  check(agreement(player, referenceB) == 200, "loadModel switches to the second checkpoint");

  check(throwsType<SerializationError>([&] { player.loadModel((dir / "missing.bin").string()); }),
        "loadModel on a missing file throws");
  check(agreement(player, referenceB) == 200, "a failed load leaves the current model untouched");

  // A model with a wrong input size is rejected.
  Network wrong({5, 8, 2});
  wrong.initialize(1);
  saveNetwork(wrong, (dir / "wrong.bin").string());
  check(throwsType<SerializationError>([&] { WingMan::createPlayer(makeConfig(), (dir / "wrong.bin").string()); }),
        "player rejects a model whose input size is not 6");

  // Player mode accepts a different hidden size (inference needs no DQNConfig).
  Network wide({kObsSize, 64, 16, kNumActions});
  wide.initialize(3);
  saveNetwork(wide, (dir / "wide.bin").string());
  WingMan widePlayer = WingMan::createPlayer(makeConfig(), (dir / "wide.bin").string());
  (void)callDecide(widePlayer, RawState{0, 200, 100, 0, 300, 0}, true);
  check(true, "player accepts a 6-64-16-2 model");

  // Trainer mode requires the matching topology.
  DQNConfig d3;
  d3.hidden1 = 16;
  WingMan narrow = WingMan::createTrainer(makeConfig(), d3);
  check(throwsType<SerializationError>([&] { narrow.loadModel(pathA); }),
        "trainer.loadModel rejects a topology mismatch");

  std::filesystem::remove_all(dir, ec);
}

void testClosedLoop() {
  std::printf("\n== Closed loop: learning to fly through decide() ==\n");
  constexpr int kMaxFrames = 3000;

  // Baselines on the same episodes.
  std::mt19937 rng(5);
  const double randomSurvival = averageSurvival(
      [&](const RawState&) { return (rng() & 1U) != 0U; }, 30, kMaxFrames, 5000);
  const double idleSurvival = averageSurvival([](const RawState&) { return false; }, 30, kMaxFrames, 5000);

  DQNConfig dqn;
  dqn.gamma = 0.99F;
  dqn.learningRate = 1e-3F;
  dqn.replayCapacity = 50000;
  dqn.batchSize = 64;
  dqn.warmupSteps = 2000;
  dqn.trainEvery = 4;
  dqn.targetSyncInterval = 250;
  dqn.epsilonStart = 1.0F;
  dqn.epsilonEnd = 0.02F;
  dqn.epsilonDecaySteps = 60000;
  dqn.seed = 42;

  WingMan wm = WingMan::createTrainer(makeConfig(), dqn);
  MiniFlappy game;
  game.reset(1);

  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wingman_closed_loop";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir);
  const std::string modelPath = (dir / "flappy.bin").string();

  constexpr int kTrainFrames = 400000;
  constexpr int kCheckpointEvery = 25000;
  const std::string bestPath = (dir / "flappy_best.bin").string();
  double bestScore = -1.0;

  // Greedy evaluation of the current weights through a player loaded from .bin
  // (exactly how the game will use a saved model). Seeds differ from the final test.
  auto evaluateCheckpoint = [&](int frame) {
    wm.saveModel(modelPath);
    WingMan p = WingMan::createPlayer(makeConfig(), modelPath);
    const double score = averageSurvival([&](const RawState& s) { return callDecide(p, s, true); }, 12, kMaxFrames, 7000);
    std::printf("    checkpoint @%6d frames: greedy survival %7.1f%s\n", frame, score, score > bestScore ? "  (new best)" : "");
    if (score > bestScore) {
      bestScore = score;
      std::filesystem::copy_file(modelPath, bestPath, std::filesystem::copy_options::overwrite_existing);
    }
  };

  bool lastState = true;
  std::uint64_t seed = 1;
  int episodeFrames = 0;
  const auto t0 = std::chrono::steady_clock::now();

  for (int frame = 0; frame < kTrainFrames; ++frame) {
    const bool jump = callDecide(wm, game.state(), lastState);
    lastState = game.step(jump);
    ++episodeFrames;
    if (!lastState || episodeFrames >= kMaxFrames) {
      // Game over (or time limit): reset the world. A time-limit reset is
      // reported as "survived" so it is not punished as a loss.
      if (lastState) wm.newEpisode();
      game.reset(++seed);
      episodeFrames = 0;
    }
    if ((frame + 1) % kCheckpointEvery == 0) evaluateCheckpoint(frame + 1);
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("    trained %d frames (%zu updates) in %.1fs\n", kTrainFrames, wm.updates(), secs);

  // Final: load the best checkpoint into a player and test on unseen seeds.
  WingMan player = WingMan::createPlayer(makeConfig(), bestPath);
  const double trained = averageSurvival(
      [&](const RawState& s) { return callDecide(player, s, true); }, 30, kMaxFrames, 5000);

  std::printf("    never jump : %7.1f frames\n    random     : %7.1f frames\n    trained    : %7.1f frames (max %d)\n",
              idleSurvival, randomSurvival, trained, kMaxFrames);
  check(trained > 10.0 * std::max(randomSurvival, 1.0), "best checkpoint survives > 10x longer than random");
  check(trained >= 600.0, "best checkpoint survives >= 600 frames (20 s of game time) on average");

  std::filesystem::remove_all(dir, ec);
}

}  // namespace

int main() {
  testNormalization();
  testEpisodeLinks();
  testPlayerAndModels();
  testClosedLoop();

  std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL WINGMAN INTERFACE CHECKS PASSED" : "SOME CHECKS FAILED",
              g_failures, g_failures == 1 ? "" : "s");
  return g_failures == 0 ? 0 : 1;
}
