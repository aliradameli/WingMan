#include "ReplayBuffer.hpp"

#include <stdexcept>

namespace wingman {

ReplayBuffer::ReplayBuffer(std::size_t capacity) : data_(capacity) {
  if (capacity == 0) {
    throw std::invalid_argument("ReplayBuffer: capacity must be > 0");
  }
}

void ReplayBuffer::add(const Transition& t) {
  data_[next_] = t;
  next_ = (next_ + 1) % data_.size();
  if (size_ < data_.size()) ++size_;
}

void ReplayBuffer::sample(std::size_t batchSize, std::mt19937& rng,
                          std::vector<const Transition*>& out) const {
  if (size_ == 0) {
    throw std::logic_error("ReplayBuffer::sample: buffer is empty");
  }
  out.resize(batchSize);
  std::uniform_int_distribution<std::size_t> dist(0, size_ - 1);
  for (std::size_t i = 0; i < batchSize; ++i) {
    out[i] = &data_[dist(rng)];
  }
}

const Transition& ReplayBuffer::at(std::size_t ageIndex) const {
  if (ageIndex >= size_) {
    throw std::out_of_range("ReplayBuffer::at: index out of range");
  }
  // While not full, slots [0, size_) are in insertion order. Once full, the
  // oldest element sits at next_.
  const std::size_t start = (size_ < data_.size()) ? 0 : next_;
  return data_[(start + ageIndex) % data_.size()];
}

void ReplayBuffer::clear() {
  next_ = 0;
  size_ = 0;
}

}  // namespace wingman
