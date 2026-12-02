#pragma once
// IEnvironment.hpp - abstract RL environment (pure C++17).
//
// Observations are already normalized (kObsSize floats). The Flappy Bird
// adapter built in Step 4 implements this interface; the toy hover task in
// tests/test_rl_loop.cpp implements it too.

#include <cstdint>

#include "Types.hpp"

namespace wingman {

class IEnvironment {
 public:
  virtual ~IEnvironment() = default;

  // Starts a new episode (deterministically for a given seed) and returns the
  // first observation.
  virtual Observation reset(std::uint64_t seed) = 0;

  // Applies the action. StepResult::done is true only for a TERMINAL state
  // (e.g. death). Time-limit cut-offs are handled by the Trainer and are not
  // reported as terminal.
  virtual StepResult step(Action action) = 0;
};

}  // namespace wingman
