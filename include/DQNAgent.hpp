#pragma once
// DQNAgent.hpp - Deep Q-Network agent: online + target networks, epsilon-greedy
// policy, replay buffer, Huber TD loss, Adam (pure C++17).

#include <array>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "Agent.hpp"
#include "Network.hpp"
#include "Optimizer.hpp"
#include "ReplayBuffer.hpp"
#include "Types.hpp"

namespace wingman {

class DQNAgent : public IAgent {
 public:
  // Throws std::invalid_argument on an invalid configuration.
  explicit DQNAgent(const DQNConfig& config = DQNConfig{});

  // Epsilon-greedy when `explore` is true, pure argmax-Q otherwise.
  // Ties go to Action::Idle.
  Action act(const Observation& observation, bool explore) override;

  // Stores the transition; once the buffer holds max(warmupSteps, batchSize)
  // transitions it runs one learning update every `trainEvery` observed steps.
  // Each observed transition advances the epsilon schedule by one step.
  void observe(const Transition& transition) override;

  // Saves / loads the ONLINE network as a .bin file. load() requires the file's
  // topology to match this agent's (hidden sizes from DQNConfig), syncs the
  // target network and resets the optimizer moments.
  void save(const std::string& path) const override;
  void load(const std::string& path) override;

  // Q(s, .) from the online network.
  std::array<float, kNumActions> qValues(const Observation& observation);

  // Linear decay from epsilonStart to epsilonEnd over epsilonDecaySteps.
  float epsilonAt(std::size_t step) const;
  float epsilon() const { return epsilonAt(steps_); }

  std::size_t steps() const { return steps_; }          // observed transitions
  std::size_t updates() const { return updates_; }      // gradient updates done
  float lastLoss() const { return lastLoss_; }          // mean Huber loss of last update
  std::size_t bufferSize() const { return buffer_.size(); }
  const DQNConfig& config() const { return cfg_; }
  const Network& onlineNetwork() const { return online_; }
  const Network& targetNetwork() const { return target_; }

 private:
  void learn();
  static void toVector(const Observation& obs, Vector& out);

  DQNConfig cfg_;
  Network online_;
  Network target_;
  AdamOptimizer optimizer_;
  ReplayBuffer buffer_;
  std::mt19937 rng_;

  std::size_t steps_{0};
  std::size_t updates_{0};
  float lastLoss_{0.0F};

  // Scratch buffers (avoid per-step allocations).
  Vector input_;
  Vector gradOut_;
  std::vector<const Transition*> batch_;
};

}  // namespace wingman
