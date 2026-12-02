#pragma once
// ReplayBuffer.hpp - fixed-capacity circular buffer of Transitions with
// uniform random sampling (pure C++17).

#include <cstddef>
#include <random>
#include <vector>

#include "Types.hpp"

namespace wingman {

class ReplayBuffer {
 public:
  explicit ReplayBuffer(std::size_t capacity);

  // Appends a transition; once full, overwrites the oldest one.
  void add(const Transition& t);

  std::size_t size() const { return size_; }
  std::size_t capacity() const { return data_.size(); }
  bool empty() const { return size_ == 0; }
  bool full() const { return size_ == data_.size(); }

  // Uniform sampling WITH replacement. `out` is resized to `batchSize` and
  // filled with pointers into the buffer; they stay valid until the next add().
  // Throws std::logic_error if the buffer is empty.
  void sample(std::size_t batchSize, std::mt19937& rng, std::vector<const Transition*>& out) const;

  // Access by age: 0 = oldest stored transition, size()-1 = newest.
  const Transition& at(std::size_t ageIndex) const;

  void clear();

 private:
  std::vector<Transition> data_;
  std::size_t next_{0};  // slot that the next add() writes
  std::size_t size_{0};
};

}  // namespace wingman
