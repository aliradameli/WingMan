#include "DQNAgent.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "Serialization.hpp"

namespace wingman {

namespace {

void validate(const DQNConfig& c) {
  if (c.hidden1 == 0 || c.hidden2 == 0) throw std::invalid_argument("DQNConfig: hidden sizes must be > 0");
  if (c.batchSize == 0) throw std::invalid_argument("DQNConfig: batchSize must be > 0");
  if (c.replayCapacity < c.batchSize)
    throw std::invalid_argument("DQNConfig: replayCapacity must be >= batchSize");
  if (c.trainEvery == 0) throw std::invalid_argument("DQNConfig: trainEvery must be > 0");
  if (c.targetSyncInterval == 0)
    throw std::invalid_argument("DQNConfig: targetSyncInterval must be > 0");
  if (c.gamma < 0.0F || c.gamma > 1.0F) throw std::invalid_argument("DQNConfig: gamma must be in [0,1]");
  if (c.learningRate <= 0.0F) throw std::invalid_argument("DQNConfig: learningRate must be > 0");
  if (c.epsilonStart < 0.0F || c.epsilonStart > 1.0F || c.epsilonEnd < 0.0F || c.epsilonEnd > 1.0F)
    throw std::invalid_argument("DQNConfig: epsilon values must be in [0,1]");
}

std::size_t argmax(const Vector& q) {
  return (q[1] > q[0]) ? 1U : 0U;  // ties -> Idle
}

}  // namespace

DQNAgent::DQNAgent(const DQNConfig& config)
    : cfg_(config),
      online_((validate(config), Network::makeDQN(config.hidden1, config.hidden2))),
      target_(Network::makeDQN(config.hidden1, config.hidden2)),
      optimizer_(online_, config.learningRate, config.adamBeta1, config.adamBeta2,
                 config.adamEpsilon),
      buffer_(config.replayCapacity),
      rng_(static_cast<std::mt19937::result_type>(config.seed ^ (config.seed >> 32))),
      input_(kObsSize, 0.0F),
      gradOut_(kNumActions, 0.0F) {
  online_.initialize(cfg_.seed);
  target_.copyParametersFrom(online_);
}

void DQNAgent::toVector(const Observation& obs, Vector& out) {
  out.assign(obs.begin(), obs.end());
}

float DQNAgent::epsilonAt(std::size_t step) const {
  if (cfg_.epsilonDecaySteps == 0) return cfg_.epsilonEnd;
  const float frac = std::min(1.0F, static_cast<float>(step) / static_cast<float>(cfg_.epsilonDecaySteps));
  return cfg_.epsilonStart + (cfg_.epsilonEnd - cfg_.epsilonStart) * frac;
}

Action DQNAgent::act(const Observation& observation, bool explore) {
  if (explore) {
    std::uniform_real_distribution<float> u(0.0F, 1.0F);
    if (u(rng_) < epsilon()) {
      std::uniform_int_distribution<int> a(0, static_cast<int>(kNumActions) - 1);
      return static_cast<Action>(a(rng_));
    }
  }
  toVector(observation, input_);
  const Vector& q = online_.forward(input_);
  return static_cast<Action>(argmax(q));
}

std::array<float, kNumActions> DQNAgent::qValues(const Observation& observation) {
  toVector(observation, input_);
  const Vector& q = online_.forward(input_);
  return {q[0], q[1]};
}

void DQNAgent::observe(const Transition& transition) {
  buffer_.add(transition);
  ++steps_;
  const std::size_t minToLearn = std::max(cfg_.warmupSteps, cfg_.batchSize);
  if (buffer_.size() >= minToLearn && steps_ % cfg_.trainEvery == 0) {
    learn();
  }
}

void DQNAgent::learn() {
  buffer_.sample(cfg_.batchSize, rng_, batch_);

  double lossSum = 0.0;
  for (const Transition* t : batch_) {
    // TD target: y = r (+ gamma * max_a' Q_target(s', a') unless terminal).
    float y = t->reward;
    if (!t->done) {
      toVector(t->nextState, input_);
      const Vector& qNext = target_.forward(input_);
      y += cfg_.gamma * std::max(qNext[0], qNext[1]);
    }

    toVector(t->state, input_);
    const Vector& q = online_.forward(input_);
    const auto a = static_cast<std::size_t>(t->action);
    const float delta = q[a] - y;
    const float absDelta = std::fabs(delta);

    // Huber loss (delta = 1): gradient is the TD error clipped to [-1, 1].
    lossSum += (absDelta <= 1.0F) ? 0.5 * static_cast<double>(delta) * static_cast<double>(delta)
                                  : static_cast<double>(absDelta) - 0.5;
    zero(gradOut_);
    gradOut_[a] = std::clamp(delta, -1.0F, 1.0F);
    online_.backward(gradOut_);
  }

  optimizer_.step(online_, 1.0F / static_cast<float>(cfg_.batchSize), cfg_.gradClipNorm);
  lastLoss_ = static_cast<float>(lossSum / static_cast<double>(cfg_.batchSize));

  ++updates_;
  if (updates_ % cfg_.targetSyncInterval == 0) {
    target_.copyParametersFrom(online_);
  }
}

void DQNAgent::save(const std::string& path) const { saveNetwork(online_, path); }

void DQNAgent::load(const std::string& path) {
  loadNetworkInto(online_, path);  // throws SerializationError on any mismatch
  target_.copyParametersFrom(online_);
  optimizer_.reset();
}

}  // namespace wingman
