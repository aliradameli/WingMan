#include "WingMan.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "Serialization.hpp"

namespace wingman {

namespace {

void validateConfig(const WingManConfig& c) {
  auto bad = [](float v) { return !std::isfinite(v) || v <= 0.0F; };
  if (bad(c.windowHeight)) throw std::invalid_argument("WingManConfig: windowHeight must be > 0");
  if (bad(c.velocityTimeScale)) throw std::invalid_argument("WingManConfig: velocityTimeScale must be > 0");
  if (bad(c.distanceTimeScale)) throw std::invalid_argument("WingManConfig: distanceTimeScale must be > 0");
  if (!std::isfinite(c.survivalReward) || !std::isfinite(c.lossReward))
    throw std::invalid_argument("WingManConfig: rewards must be finite");
}

}  // namespace

WingMan::WingMan(const WingManConfig& config, Mode mode) : cfg_(config), mode_(mode), input_(kObsSize, 0.0F) {
  validateConfig(cfg_);
}

WingMan WingMan::createTrainer(const WingManConfig& config, const DQNConfig& dqn) {
  WingMan w(config, Mode::Training);
  w.agent_ = std::make_unique<DQNAgent>(dqn);
  return w;
}

WingMan WingMan::createPlayer(const WingManConfig& config, const std::string& modelPath) {
  WingMan w(config, Mode::Inference);
  w.net_ = std::make_unique<Network>(loadNetwork(modelPath, kObsSize, kNumActions));
  return w;
}

Observation WingMan::normalize(float velocityY, float positionY, float dxNext, float dyNext,
                               float dxSecond, float dySecond, float worldVelocityX,
                               float birdGravity) const {
  const float raw[] = {velocityY, positionY, dxNext, dyNext, dxSecond, dySecond, worldVelocityX, birdGravity};
  for (float v : raw) {
    if (!std::isfinite(v)) throw std::invalid_argument("WingMan: non-finite input value");
  }
  if (worldVelocityX == 0.0F) throw std::invalid_argument("WingMan: worldVelocityX must be non-zero");
  if (birdGravity <= 0.0F) throw std::invalid_argument("WingMan: birdGravity must be > 0");

  const float velScale = birdGravity * cfg_.velocityTimeScale;                 // px/s
  const float distScale = std::fabs(worldVelocityX) * cfg_.distanceTimeScale;  // px
  const float h = cfg_.windowHeight;

  auto clampObs = [](float v) { return std::max(-kObsClamp, std::min(kObsClamp, v)); };

  Observation o{};
  o[0] = clampObs(velocityY / velScale);
  o[1] = clampObs(positionY / h);
  o[2] = clampObs(dxNext / distScale);
  o[3] = clampObs(dyNext / h);
  o[4] = clampObs(dxSecond / distScale);
  o[5] = clampObs(dySecond / h);
  return o;
}

bool WingMan::decide(float velocityY, float positionY, float dxNext, float dyNext, float dxSecond,
                     float dySecond, float worldVelocityX, float birdGravity, bool lastState) {
  const Observation obs =
      normalize(velocityY, positionY, dxNext, dyNext, dxSecond, dySecond, worldVelocityX, birdGravity);

  if (mode_ == Mode::Inference) {
    input_.assign(obs.begin(), obs.end());
    const Vector& q = net_->forward(input_);
    return q[1] > q[0];  // ties -> idle
  }

  // --- Trainer mode ---
  if (hasPrev_) {
    Transition t;
    t.state = prevObs_;
    t.action = prevAction_;
    t.reward = lastState ? cfg_.survivalReward : cfg_.lossReward;
    t.nextState = obs;
    t.done = !lastState;
    agent_->observe(t);
  }

  const Action action = agent_->act(obs, explore_);

  if (lastState) {
    prevObs_ = obs;
    prevAction_ = action;
    hasPrev_ = true;
  } else {
    // The previous episode just ended: this observation belongs to a fresh
    // episode, so do not link it to anything; the next call starts the link.
    hasPrev_ = false;
  }
  return toBool(action);
}

void WingMan::saveModel(const std::string& path) const {
  if (mode_ == Mode::Training) {
    agent_->save(path);
  } else {
    saveNetwork(*net_, path);
  }
}

void WingMan::loadModel(const std::string& path) {
  if (mode_ == Mode::Training) {
    agent_->load(path);
    hasPrev_ = false;
  } else {
    // Load fully first, so a bad file leaves the current model untouched.
    auto fresh = std::make_unique<Network>(loadNetwork(path, kObsSize, kNumActions));
    net_ = std::move(fresh);
  }
}

std::size_t WingMan::agentSteps() const { return agent_ ? agent_->steps() : 0; }
std::size_t WingMan::updates() const { return agent_ ? agent_->updates() : 0; }
float WingMan::epsilon() const { return agent_ ? agent_->epsilon() : 0.0F; }
float WingMan::lastLoss() const { return agent_ ? agent_->lastLoss() : 0.0F; }

}  // namespace wingman
