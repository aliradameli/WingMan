// Step 3 tests: ReplayBuffer, DQNAgent mechanics, and the full DQN training loop
// on a non-SFML 1D "hover" toy environment.

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "DQNAgent.hpp"
#include "IEnvironment.hpp"
#include "ReplayBuffer.hpp"
#include "Serialization.hpp"
#include "Trainer.hpp"
#include "Types.hpp"

namespace {

using namespace wingman;

int g_failures = 0;

void check(bool cond, const std::string& what) {
  std::printf("  [%s] %s\n", cond ? " ok " : "FAIL", what.c_str());
  if (!cond) ++g_failures;
}

// ---------------------------------------------------------------------------
// Toy environment: a Flappy-Bird-like bird that must hover near a target
// altitude. y grows DOWN (0 = ceiling, 1 = ground), gravity pulls it down and
// "jump" overwrites the velocity, exactly like the real game. Touching the
// ceiling or the ground is terminal.
//
// The observation uses the same 6 slots as WingMan; the toy only has one
// "pipe", so the unused slots are held at constants:
//   0 velocity/maxV   1 y   2 (const 0.5)   3 target-y   4 (const 0.5)   5 (const 0)
// ---------------------------------------------------------------------------
class HoverEnv : public IEnvironment {
 public:
  Observation reset(std::uint64_t seed) override {
    std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
    std::uniform_real_distribution<float> d(0.0F, 1.0F);
    target_ = 0.35F + 0.30F * d(rng);
    y_ = 0.45F + 0.10F * d(rng);
    v_ = 0.0F;
    return observe();
  }

  StepResult step(Action action) override {
    if (toBool(action)) v_ = kJumpVelocity;
    v_ += kGravity * kDt;
    y_ += v_ * kDt;

    StepResult r;
    const bool dead = (y_ < 0.0F) || (y_ > 1.0F);
    r.done = dead;
    if (dead) {
      r.reward = -10.0F;
    } else {
      r.reward = 0.1F + (std::fabs(y_ - target_) < 0.10F ? 1.0F : 0.0F);
    }
    r.observation = observe();
    return r;
  }

 private:
  static constexpr float kDt = 0.05F;
  static constexpr float kGravity = 3.0F;
  static constexpr float kJumpVelocity = -1.0F;
  static constexpr float kMaxV = 2.5F;

  Observation observe() const {
    Observation o{};
    o[0] = std::max(-1.0F, std::min(1.0F, v_ / kMaxV));
    o[1] = y_;
    o[2] = 0.5F;
    o[3] = target_ - y_;
    o[4] = 0.5F;
    o[5] = 0.0F;
    return o;
  }

  float y_{0.5F};
  float v_{0.0F};
  float target_{0.5F};
};

Observation makeObs(float base) {
  Observation o{};
  for (std::size_t i = 0; i < kObsSize; ++i) o[i] = base + 0.01F * static_cast<float>(i);
  return o;
}

Transition makeTransition(float tag, Action a = Action::Idle, float reward = 0.0F, bool done = false) {
  Transition t;
  t.state = makeObs(tag);
  t.nextState = makeObs(tag + 0.5F);
  t.action = a;
  t.reward = reward;
  t.done = done;
  return t;
}

// ---------------------------------------------------------------------------

void testReplayBuffer() {
  std::printf("\n== ReplayBuffer ==\n");
  ReplayBuffer buf(4);
  check(buf.empty() && buf.capacity() == 4, "starts empty with the requested capacity");

  for (int i = 0; i < 3; ++i) buf.add(makeTransition(static_cast<float>(i)));
  check(buf.size() == 3 && !buf.full(), "size grows while filling");
  check(buf.at(0).state[0] == 0.0F && buf.at(2).state[0] == 2.0F, "age order before wrap");

  for (int i = 3; i < 7; ++i) buf.add(makeTransition(static_cast<float>(i)));
  check(buf.size() == 4 && buf.full(), "size caps at capacity");
  check(buf.at(0).state[0] == 3.0F && buf.at(3).state[0] == 6.0F,
        "circular overwrite keeps the 4 newest (3..6)");

  std::mt19937 rng(1);
  std::vector<const Transition*> batch;
  buf.sample(100, rng, batch);
  bool inRange = batch.size() == 100;
  std::array<int, 7> hits{};
  for (const Transition* t : batch) {
    const int tag = static_cast<int>(t->state[0]);
    if (tag < 3 || tag > 6) inRange = false; else ++hits[static_cast<std::size_t>(tag)];
  }
  check(inRange, "samples only come from stored transitions");
  check(hits[3] > 5 && hits[4] > 5 && hits[5] > 5 && hits[6] > 5, "sampling is spread over all entries");

  buf.clear();
  bool threw = false;
  try { buf.sample(1, rng, batch); } catch (const std::logic_error&) { threw = true; }
  check(threw, "sampling an empty buffer throws");

  threw = false;
  try { ReplayBuffer bad(0); } catch (const std::invalid_argument&) { threw = true; }
  check(threw, "zero capacity rejected");
}

void testAgentMechanics() {
  std::printf("\n== DQNAgent mechanics ==\n");

  DQNConfig cfg;
  cfg.epsilonStart = 1.0F;
  cfg.epsilonEnd = 0.1F;
  cfg.epsilonDecaySteps = 100;
  cfg.warmupSteps = 20;
  cfg.batchSize = 8;
  cfg.replayCapacity = 200;
  cfg.targetSyncInterval = 10;
  cfg.seed = 3;
  DQNAgent agent(cfg);

  check(std::fabs(agent.epsilonAt(0) - 1.0F) < 1e-6F, "epsilon starts at epsilonStart");
  check(std::fabs(agent.epsilonAt(50) - 0.55F) < 1e-5F, "epsilon decays linearly");
  check(std::fabs(agent.epsilonAt(100) - 0.1F) < 1e-6F && std::fabs(agent.epsilonAt(9999) - 0.1F) < 1e-6F,
        "epsilon clamps at epsilonEnd");

  // Greedy action is deterministic and equals argmax Q.
  const Observation o = makeObs(0.3F);
  const auto q = agent.qValues(o);
  const Action expected = (q[1] > q[0]) ? Action::Jump : Action::Idle;
  check(agent.act(o, false) == expected && agent.act(o, false) == expected, "greedy act == argmax Q");

  // With epsilon = 1 both actions appear.
  int jumps = 0;
  for (int i = 0; i < 400; ++i) jumps += toBool(agent.act(o, true)) ? 1 : 0;
  check(jumps > 120 && jumps < 280, "epsilon=1 explores both actions");

  // No learning before warmup; learning afterwards; target sync every 10 updates.
  for (int i = 0; i < 19; ++i) agent.observe(makeTransition(static_cast<float>(i) * 0.01F));
  check(agent.updates() == 0, "no gradient updates before warmup");
  while (agent.updates() < 9) agent.observe(makeTransition(0.2F, Action::Jump, 1.0F));
  check(agent.updates() == 9, "updates run once warmed up (one per observed step)");

  auto sameOutputs = [&] {
    Vector a;
    Vector b;
    Vector in(o.begin(), o.end());
    agent.onlineNetwork().predict(in, a);
    agent.targetNetwork().predict(in, b);
    return a == b;
  };
  check(!sameOutputs(), "target network lags the online network between syncs");
  agent.observe(makeTransition(0.2F, Action::Jump, 1.0F));
  check(agent.updates() == 10 && sameOutputs(), "target network syncs exactly every targetSyncInterval updates");
  check(agent.epsilon() < 1.0F && agent.steps() == agent.bufferSize(), "epsilon schedule advances per observed step");

  // Terminal transitions: Q(s,a) must converge to the raw reward (no bootstrap).
  DQNConfig c2;
  c2.warmupSteps = 16;
  c2.batchSize = 16;
  c2.replayCapacity = 64;
  c2.targetSyncInterval = 20;
  c2.learningRate = 5e-3F;
  c2.seed = 8;
  DQNAgent term(c2);
  Transition t = makeTransition(0.4F, Action::Jump, 5.0F, /*done=*/true);
  for (int i = 0; i < 1500; ++i) term.observe(t);
  const float qJump = term.qValues(t.state)[1];
  std::printf("    Q(s, jump) after training on one terminal transition (r=5): %.3f\n", static_cast<double>(qJump));
  check(std::fabs(qJump - 5.0F) < 0.3F, "terminal transition: Q converges to the reward");

  // Non-terminal self-loop: fixed point is r / (1 - gamma).
  DQNConfig c3 = c2;
  c3.gamma = 0.5F;
  c3.targetSyncInterval = 10;
  DQNAgent loop(c3);
  Transition lt = makeTransition(0.4F, Action::Idle, 1.0F, false);
  lt.nextState = lt.state;
  for (int i = 0; i < 4000; ++i) loop.observe(lt);
  const float qIdle = loop.qValues(lt.state)[0];
  std::printf("    Q(s, idle) on a non-terminal self-loop (r=1, gamma=0.5): %.3f (fixed point 2.0)\n", static_cast<double>(qIdle));
  check(std::fabs(qIdle - 2.0F) < 0.3F, "non-terminal transition: Q bootstraps from the target network");

  // Config validation.
  bool threw = false;
  try { DQNConfig bad; bad.batchSize = 0; DQNAgent a(bad); } catch (const std::invalid_argument&) { threw = true; }
  check(threw, "invalid DQNConfig rejected");

  // Save / load.
  const std::string path = (std::filesystem::temp_directory_path() / "wingman_test_agent.bin").string();
  agent.save(path);
  DQNAgent other(cfg);
  other.load(path);
  check(other.qValues(o) == agent.qValues(o), "agent save/load reproduces Q-values exactly");

  DQNConfig different = cfg;
  different.hidden1 = 16;
  DQNAgent mismatch(different);
  threw = false;
  try { mismatch.load(path); } catch (const SerializationError&) { threw = true; }
  check(threw, "agent.load rejects a model with a different topology");
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

DQNConfig toyConfig() {
  DQNConfig cfg;
  cfg.hidden1 = 32;
  cfg.hidden2 = 32;
  cfg.gamma = 0.97F;
  cfg.learningRate = 1e-3F;
  cfg.replayCapacity = 20000;
  cfg.batchSize = 32;
  cfg.warmupSteps = 500;
  cfg.trainEvery = 2;
  cfg.targetSyncInterval = 200;
  cfg.epsilonStart = 1.0F;
  cfg.epsilonEnd = 0.05F;
  cfg.epsilonDecaySteps = 20000;
  cfg.seed = 42;
  return cfg;
}

void testTrainingLoop() {
  std::printf("\n== Full DQN loop on the 1D hover toy ==\n");
  HoverEnv env;
  constexpr std::size_t kMaxSteps = 200;

  // Baselines: a uniformly random policy and "never jump".
  DQNAgent randomPolicy(toyConfig());  // nothing observed -> epsilon stays 1
  double randomReward = 0.0;
  double randomSteps = 0.0;
  double idleReward = 0.0;
  double idleSteps = 0.0;
  for (std::size_t ep = 0; ep < 20; ++ep) {
    Observation o = env.reset(90000 + ep);
    for (std::size_t s = 0; s < kMaxSteps; ++s) {
      const StepResult r = env.step(randomPolicy.act(o, true));
      randomReward += static_cast<double>(r.reward);
      randomSteps += 1.0;
      o = r.observation;
      if (r.done) break;
    }
    env.reset(90000 + ep);
    for (std::size_t s = 0; s < kMaxSteps; ++s) {
      const StepResult r = env.step(Action::Idle);
      idleReward += static_cast<double>(r.reward);
      idleSteps += 1.0;
      if (r.done) break;
    }
  }
  randomReward /= 20.0;
  randomSteps /= 20.0;
  idleReward /= 20.0;
  idleSteps /= 20.0;

  DQNAgent agent(toyConfig());
  TrainConfig tc;
  tc.episodes = 1500;
  tc.maxStepsPerEpisode = kMaxSteps;
  tc.logEvery = 250;
  tc.checkpointEvery = 0;
  tc.checkpointPrefix = "";
  tc.bestModelPath = "";
  tc.envSeedBase = 1;

  Trainer trainer(env, agent, tc, &std::cout);
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<EpisodeStats> stats = trainer.run();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("    trained %zu agent steps, %zu updates in %.1fs\n", agent.steps(), agent.updates(), secs);

  const EvalResult after = evaluateGreedy(env, agent, 20, 90000, kMaxSteps);
  std::printf("    never jump       : reward %7.2f, survived %6.1f steps\n", idleReward, idleSteps);
  std::printf("    random policy    : reward %7.2f, survived %6.1f steps\n", randomReward, randomSteps);
  std::printf("    trained greedy   : reward %7.2f, survived %6.1f steps (max %zu)\n", static_cast<double>(after.meanReward), static_cast<double>(after.meanSteps), kMaxSteps);

  check(stats.size() == 1500, "trainer ran all episodes");
  check(after.meanSteps >= 0.9F * static_cast<float>(kMaxSteps), "trained agent survives >= 90% of the episode");
  check(static_cast<double>(after.meanReward) > 3.0 * std::max(randomReward, 1.0), "trained reward is > 3x the random policy");
  check(static_cast<double>(after.meanReward) > 3.0 * std::max(idleReward, 1.0), "trained reward is > 3x \"never jump\"");
}

void testTrainerPlumbing() {
  std::printf("\n== Trainer plumbing (checkpoints, best model, early stop) ==\n");
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wingman_trainer_test";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir);

  HoverEnv env;
  DQNConfig cfg = toyConfig();
  cfg.warmupSteps = 100;
  DQNAgent agent(cfg);

  TrainConfig tc;
  tc.episodes = 30;
  tc.maxStepsPerEpisode = 50;
  tc.logEvery = 10;
  tc.checkpointEvery = 10;
  tc.checkpointPrefix = (dir / "ckpt").string();
  tc.bestModelPath = (dir / "best.bin").string();

  Trainer trainer(env, agent, tc, nullptr);
  const auto stats = trainer.run();
  check(stats.size() == 30, "ran 30 episodes");
  check(std::filesystem::exists(dir / "ckpt_ep10.bin") && std::filesystem::exists(dir / "ckpt_ep20.bin") &&
            std::filesystem::exists(dir / "ckpt_ep30.bin"),
        "periodic checkpoints written");
  check(std::filesystem::exists(dir / "best.bin"), "best model written");

  // A checkpoint loads into a fresh agent and gives the same Q-values.
  DQNAgent fresh(cfg);
  fresh.load((dir / "ckpt_ep30.bin").string());
  const Observation o = makeObs(0.25F);
  check(fresh.qValues(o) == agent.qValues(o), "last checkpoint == final agent weights");

  // Early stop via callback.
  DQNAgent agent2(cfg);
  TrainConfig tc2 = tc;
  tc2.checkpointEvery = 0;
  tc2.bestModelPath = "";
  Trainer t2(env, agent2, tc2, nullptr);
  t2.setEpisodeCallback([](const EpisodeStats& s) { return s.episode < 4; });
  check(t2.run().size() == 5, "callback returning false stops training early");

  std::filesystem::remove_all(dir, ec);
}

}  // namespace

int main() {
  testReplayBuffer();
  testAgentMechanics();
  testTrainerPlumbing();
  testTrainingLoop();

  std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL STEP 3 CHECKS PASSED" : "SOME CHECKS FAILED",
              g_failures, g_failures == 1 ? "" : "s");
  return g_failures == 0 ? 0 : 1;
}
