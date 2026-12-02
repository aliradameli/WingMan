#pragma once
// Layer.hpp - fully connected layer with cached forward state and gradient
// accumulation (pure C++17).

#include <cstddef>
#include <random>

#include "Activation.hpp"
#include "Tensor.hpp"

namespace wingman {

// y = f(W x + b).  W is (outSize x inSize).
//
// Training use: forward() caches input / pre-activation / activation, then
// backward() ACCUMULATES into the gradient buffers (so you can sum the
// gradients of a whole mini-batch before one optimizer step). Call zeroGrad()
// (or let AdamOptimizer::step do it) between batches.
class DenseLayer {
 public:
  DenseLayer(std::size_t inSize, std::size_t outSize, ActivationType activation);

  std::size_t inSize() const { return W_.cols(); }
  std::size_t outSize() const { return W_.rows(); }
  ActivationType activation() const { return activation_; }
  std::size_t parameterCount() const { return W_.size() + b_.size(); }

  // ReLU layers: He normal init. Every other activation: Xavier uniform.
  // Biases start at zero.
  void initialize(std::mt19937& rng);

  // Cached forward pass; returns the activation (valid until the next call).
  const Vector& forward(const Vector& input);

  // Stateless forward pass (does not touch the caches or gradients).
  void forward(const Vector& input, Vector& output) const;

  // dLoss_dOutput = dL/da (gradient w.r.t. this layer's activation output).
  // Accumulates dL/dW and dL/db. If dLoss_dInput is non-null it receives dL/dx.
  // Requires a preceding cached forward().
  void backward(const Vector& dLoss_dOutput, Vector* dLoss_dInput);

  void zeroGrad();
  void copyParametersFrom(const DenseLayer& other);

  Matrix& weights() { return W_; }
  const Matrix& weights() const { return W_; }
  Vector& biases() { return b_; }
  const Vector& biases() const { return b_; }
  Matrix& gradWeights() { return gW_; }
  const Matrix& gradWeights() const { return gW_; }
  Vector& gradBiases() { return gb_; }
  const Vector& gradBiases() const { return gb_; }

 private:
  Matrix W_;
  Vector b_;
  Matrix gW_;
  Vector gb_;
  ActivationType activation_;

  // Forward cache.
  Vector input_;
  Vector z_;
  Vector a_;
  Vector dz_;  // scratch for backward
};

}  // namespace wingman
