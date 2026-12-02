#include "Layer.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace wingman {

DenseLayer::DenseLayer(std::size_t inSize, std::size_t outSize, ActivationType activation)
    : W_(outSize, inSize, 0.0F),
      b_(outSize, 0.0F),
      gW_(outSize, inSize, 0.0F),
      gb_(outSize, 0.0F),
      activation_(activation) {
  if (inSize == 0 || outSize == 0) {
    throw std::invalid_argument("DenseLayer: sizes must be > 0");
  }
}

void DenseLayer::initialize(std::mt19937& rng) {
  const auto fanIn = static_cast<float>(inSize());
  const auto fanOut = static_cast<float>(outSize());
  float* w = W_.data();
  if (activation_ == ActivationType::ReLU) {
    std::normal_distribution<float> dist(0.0F, std::sqrt(2.0F / fanIn));
    for (std::size_t i = 0; i < W_.size(); ++i) w[i] = dist(rng);
  } else {
    const float limit = std::sqrt(6.0F / (fanIn + fanOut));
    std::uniform_real_distribution<float> dist(-limit, limit);
    for (std::size_t i = 0; i < W_.size(); ++i) w[i] = dist(rng);
  }
  zero(b_);
  gW_.fill(0.0F);
  zero(gb_);
}

const Vector& DenseLayer::forward(const Vector& input) {
  if (input.size() != inSize()) {
    throw std::invalid_argument("DenseLayer::forward: expected input of size " +
                                std::to_string(inSize()) + ", got " +
                                std::to_string(input.size()));
  }
  input_ = input;
  matVecMulAdd(W_, input_, b_, z_);
  activate(activation_, z_, a_);
  return a_;
}

void DenseLayer::forward(const Vector& input, Vector& output) const {
  matVecMulAdd(W_, input, b_, output);  // validates dimensions
  for (float& v : output) v = activateScalar(activation_, v);
}

void DenseLayer::backward(const Vector& dLoss_dOutput, Vector* dLoss_dInput) {
  if (input_.size() != inSize() || a_.size() != outSize()) {
    throw std::logic_error("DenseLayer::backward called without a cached forward()");
  }
  if (dLoss_dOutput.size() != outSize()) {
    throw std::invalid_argument("DenseLayer::backward: gradient size mismatch");
  }
  activationBackward(activation_, z_, a_, dLoss_dOutput, dz_);
  addOuterProduct(gW_, dz_, input_);
  axpy(1.0F, dz_, gb_);
  if (dLoss_dInput != nullptr) {
    matTransposeVecMul(W_, dz_, *dLoss_dInput);
  }
}

void DenseLayer::zeroGrad() {
  gW_.fill(0.0F);
  zero(gb_);
}

void DenseLayer::copyParametersFrom(const DenseLayer& other) {
  if (inSize() != other.inSize() || outSize() != other.outSize() ||
      activation_ != other.activation_) {
    throw std::invalid_argument("DenseLayer::copyParametersFrom: layer mismatch");
  }
  W_ = other.W_;
  b_ = other.b_;
}

}  // namespace wingman
