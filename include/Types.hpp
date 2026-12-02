#pragma once
// Types.hpp - shared plain-data types for WingMan (pure C++17, no SFML).

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace wingman {

// Number of DYNAMIC, normalized inputs fed to the network.
//   0: bird vertical velocity
//   1: bird vertical position
//   2: dx to next pipe
//   3: dy to next pipe gap center
//   4: dx to second pipe
//   5: dy to second pipe gap center
// WORLD_VELOCITY_X and BIRD_GRAVITY are constants: they are NOT network inputs;
// the game-side normalizer uses them once to scale the six values above.
constexpr std::size_t kObsSize = 6;

// Discrete action space: idle or jump.
constexpr std::size_t kNumActions = 2;

using Observation = std::array<float, kObsSize>;

enum class Action : int {
  Idle = 0,
  Jump = 1,
};

inline bool toBool(Action a) { return a == Action::Jump; }
inline Action fromBool(bool jump) { return jump ? Action::Jump : Action::Idle; }

// One RL experience tuple (s, a, r, s', done).
struct Transition {
  Observation state{};
  Action action{Action::Idle};
  float reward{0.0F};
  Observation nextState{};
  bool done{false};
};

// What an environment returns from step().
struct StepResult {
  Observation observation{};
  float reward{0.0F};
  bool done{false};
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

// Network topology is fixed to kObsSize -> hidden1 -> hidden2 -> kNumActions.
struct DQNConfig {
  std::size_t hidden1{32};
  std::size_t hidden2{32};

  float gamma{0.99F};            // discount factor
  float learningRate{1e-3F};     // Adam step size
  float adamBeta1{0.9F};
  float adamBeta2{0.999F};
  float adamEpsilon{1e-8F};
  float gradClipNorm{10.0F};     // <= 0 disables global gradient-norm clipping

  std::size_t replayCapacity{50000};
  std::size_t batchSize{64};
  std::size_t warmupSteps{1000};         // transitions to collect before learning
  std::size_t trainEvery{1};             // learn once every N observed steps
  std::size_t targetSyncInterval{500};   // learning updates between target syncs

  float epsilonStart{1.0F};
  float epsilonEnd{0.02F};
  std::size_t epsilonDecaySteps{20000};  // linear decay length (in agent steps)

  std::uint64_t seed{42};
};

struct TrainConfig {
  std::size_t episodes{2000};
  std::size_t maxStepsPerEpisode{5000};
  std::size_t logEvery{50};              // episodes between stats lines
  std::size_t checkpointEvery{200};      // episodes between .bin saves (0 = never)
  std::string checkpointPrefix{"wingman_ckpt"};
  std::string bestModelPath{"wingman_best.bin"};
  std::uint64_t envSeedBase{1};          // episode i uses seed envSeedBase + i
};

}  // namespace wingman
