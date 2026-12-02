#pragma once
// Agent.hpp - abstract agent interface (pure C++17).

#include <string>

#include "Types.hpp"

namespace wingman {

class IAgent {
 public:
  virtual ~IAgent() = default;

  // Chooses an action for the (already normalized) observation.
  //   explore = true  : training behaviour (e.g. epsilon-greedy)
  //   explore = false : pure greedy / inference
  virtual Action act(const Observation& observation, bool explore) = 0;

  // Feeds one completed transition (s, a, r, s', done) to the agent. A
  // learning agent stores it and may run a gradient update.
  virtual void observe(const Transition& transition) = 0;

  // Persist / restore the learned model (binary .bin).
  virtual void save(const std::string& path) const = 0;
  virtual void load(const std::string& path) = 0;
};

}  // namespace wingman
