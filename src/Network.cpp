#include "Network.hpp"

#include <random>
#include <stdexcept>
#include <utility>

#include "Types.hpp"

namespace wingman {

Network::Network(std::vector<std::size_t> sizes, std::vector<ActivationType> activations)
    : sizes_(std::move(sizes)) {
  if (sizes_.size() < 2) {
    throw std::invalid_argument("Network: need at least input and output sizes");
  }
  if (activations.size() != sizes_.size() - 1) {
    throw std::invalid_argument("Network: need one activation per layer");
  }
  layers_.reserve(sizes_.size() - 1);
  for (std::size_t i = 0; i + 1 < sizes_.size(); ++i) {
    layers_.emplace_back(sizes_[i], sizes_[i + 1], activations[i]);
  }
}

Network::Network(std::vector<std::size_t> sizes, ActivationType hidden, ActivationType output)
    : Network(sizes, [&] {
        if (sizes.size() < 2) {
          throw std::invalid_argument("Network: need at least input and output sizes");
        }
        std::vector<ActivationType> acts(sizes.size() - 1, hidden);
        acts.back() = output;
        return acts;
      }()) {}

Network Network::makeDQN(std::size_t hidden1, std::size_t hidden2) {
  return Network({kObsSize, hidden1, hidden2, kNumActions}, ActivationType::ReLU,
                 ActivationType::Linear);
}

void Network::initialize(std::uint64_t seed) {
  std::mt19937 rng(static_cast<std::mt19937::result_type>(seed ^ (seed >> 32)));
  for (DenseLayer& layer : layers_) layer.initialize(rng);
}

const Vector& Network::forward(const Vector& input) {
  const Vector* cur = &input;
  for (DenseLayer& layer : layers_) {
    cur = &layer.forward(*cur);
  }
  return *cur;
}

void Network::predict(const Vector& input, Vector& output) const {
  Vector a;
  Vector b;
  const Vector* cur = &input;
  Vector* dst = &a;
  for (const DenseLayer& layer : layers_) {
    layer.forward(*cur, *dst);
    cur = dst;
    dst = (dst == &a) ? &b : &a;
  }
  output = *cur;
}

void Network::backward(const Vector& dLoss_dOutput) {
  gradCur_ = dLoss_dOutput;
  for (std::size_t i = layers_.size(); i-- > 0;) {
    if (i > 0) {
      layers_[i].backward(gradCur_, &gradNext_);
      gradCur_.swap(gradNext_);
    } else {
      layers_[i].backward(gradCur_, nullptr);  // input gradient not needed
    }
  }
}

void Network::zeroGrad() {
  for (DenseLayer& layer : layers_) layer.zeroGrad();
}

bool Network::sameTopology(const Network& other) const {
  if (sizes_ != other.sizes_) return false;
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    if (layers_[i].activation() != other.layers_[i].activation()) return false;
  }
  return true;
}

void Network::copyParametersFrom(const Network& other) {
  if (!sameTopology(other)) {
    throw std::invalid_argument("Network::copyParametersFrom: topology mismatch (" +
                                describe() + " vs " + other.describe() + ")");
  }
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    layers_[i].copyParametersFrom(other.layers_[i]);
  }
}

std::size_t Network::parameterCount() const {
  std::size_t n = 0;
  for (const DenseLayer& layer : layers_) n += layer.parameterCount();
  return n;
}

std::string Network::describe() const {
  std::string s;
  for (std::size_t i = 0; i < sizes_.size(); ++i) {
    if (i > 0) s += "-";
    s += std::to_string(sizes_[i]);
  }
  s += " [";
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    if (i > 0) s += ",";
    s += activationName(layers_[i].activation());
  }
  s += "]";
  return s;
}

}  // namespace wingman
