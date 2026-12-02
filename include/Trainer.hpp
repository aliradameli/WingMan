#pragma once
// Trainer.hpp - episode loop, stats logging and checkpointing (pure C++17).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <utility>
#include <vector>

#include "Agent.hpp"
#include "DQNAgent.hpp"
#include "IEnvironment.hpp"
#include "Types.hpp"

namespace wingman {

struct EpisodeStats {
  std::size_t episode{0};   // 0-based
  std::size_t steps{0};
  float totalReward{0.0F};
  bool terminated{false};   // true: ended in a terminal state; false: hit maxStepsPerEpisode
  float epsilon{0.0F};      // exploration rate at the end of the episode
  float lastLoss{0.0F};     // most recent TD loss
};

class Trainer {
 public:
  // Return false from the callback to stop training early.
  using EpisodeCallback = std::function<bool(const EpisodeStats&)>;

  // `log` receives one progress line every TrainConfig::logEvery episodes
  // (nullptr = silent). The environment and agent must outlive the trainer.
  Trainer(IEnvironment& env, DQNAgent& agent, TrainConfig config, std::ostream* log = nullptr);

  void setEpisodeCallback(EpisodeCallback cb) { callback_ = std::move(cb); }

  // Runs up to config.episodes episodes. Episode i resets the environment with
  // seed config.envSeedBase + i. Writes checkpoints
  //   <checkpointPrefix>_ep<N>.bin   every checkpointEvery episodes, and
  //   <bestModelPath>                whenever the mean reward over the last
  //                                  logEvery episodes sets a new best.
  std::vector<EpisodeStats> run();

  float bestAverageReward() const { return bestAvg_; }

 private:
  IEnvironment& env_;
  DQNAgent& agent_;
  TrainConfig cfg_;
  std::ostream* log_;
  EpisodeCallback callback_;
  float bestAvg_;
};

struct EvalResult {
  float meanReward{0.0F};
  float meanSteps{0.0F};
};

// Runs `episodes` greedy (explore = false) episodes without learning.
EvalResult evaluateGreedy(IEnvironment& env, IAgent& agent, std::size_t episodes,
                          std::uint64_t seedBase, std::size_t maxSteps);

}  // namespace wingman
