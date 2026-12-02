#pragma once
// Network.hpp - a stack of DenseLayers (multi-layer perceptron), pure C++17.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "Activation.hpp"
#include "Layer.hpp"
#include "Tensor.hpp"

namespace wingman {

class Network {
 public:
  // sizes = {input, hidden..., output}; one activation per layer
  // (activations.size() == sizes.size() - 1).
  Network(std::vector<std::size_t> sizes, std::vector<ActivationType> activations);

  // Convenience: all hidden layers use `hidden`, the last layer uses `output`.
  Network(std::vector<std::size_t> sizes, ActivationType hidden = ActivationType::ReLU,
          ActivationType output = ActivationType::Linear);

  // The WingMan DQN topology: kObsSize -> h1 -> h2 -> kNumActions,
  // ReLU hidden layers, linear output.
  static Network makeDQN(std::size_t hidden1 = 32, std::size_t hidden2 = 32);

  // (Re)initializes all weights deterministically from `seed`.
  void initialize(std::uint64_t seed);

  // Cached forward pass (needed before backward()). The returned reference is
  // valid until the next forward() call.
  const Vector& forward(const Vector& input);

  // Stateless inference; does not disturb the training caches.
  void predict(const Vector& input, Vector& output) const;

  // dLoss_dOutput = dL/d(network output). Accumulates gradients in all layers.
  void backward(const Vector& dLoss_dOutput);

  void zeroGrad();

  // Hard copy of all weights/biases (target-network sync). Throws
  // std::invalid_argument if the topologies differ.
  void copyParametersFrom(const Network& other);

  bool sameTopology(const Network& other) const;

  std::size_t inputSize() const { return sizes_.front(); }
  std::size_t outputSize() const { return sizes_.back(); }
  std::size_t layerCount() const { return layers_.size(); }
  std::size_t parameterCount() const;
  const std::vector<std::size_t>& sizes() const { return sizes_; }

  // e.g. "6-32-32-2 [ReLU,ReLU,Linear]"
  std::string describe() const;

  std::vector<DenseLayer>& layers() { return layers_; }
  const std::vector<DenseLayer>& layers() const { return layers_; }

 private:
  std::vector<std::size_t> sizes_;
  std::vector<DenseLayer> layers_;
  Vector gradCur_;
  Vector gradNext_;
};

}  // namespace wingman
