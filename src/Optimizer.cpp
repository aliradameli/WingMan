#include "Optimizer.hpp"

#include <cmath>
#include <stdexcept>

namespace wingman {

AdamOptimizer::AdamOptimizer(const Network& net, float learningRate, float beta1, float beta2,
                             float epsilon)
    : lr_(learningRate), beta1_(beta1), beta2_(beta2), epsilon_(epsilon) {
  state_.reserve(net.layerCount());
  for (const DenseLayer& layer : net.layers()) {
    LayerState s;
    s.mW.resize(layer.outSize(), layer.inSize(), 0.0F);
    s.vW.resize(layer.outSize(), layer.inSize(), 0.0F);
    s.mb.assign(layer.outSize(), 0.0F);
    s.vb.assign(layer.outSize(), 0.0F);
    state_.push_back(std::move(s));
  }
}

void AdamOptimizer::reset() {
  t_ = 0;
  for (LayerState& s : state_) {
    s.mW.fill(0.0F);
    s.vW.fill(0.0F);
    zero(s.mb);
    zero(s.vb);
  }
}

float AdamOptimizer::step(Network& net, float gradScale, float clipNorm) {
  if (net.layerCount() != state_.size()) {
    throw std::invalid_argument("AdamOptimizer::step: network does not match optimizer");
  }
  for (std::size_t i = 0; i < state_.size(); ++i) {
    const DenseLayer& l = net.layers()[i];
    if (l.outSize() != state_[i].mW.rows() || l.inSize() != state_[i].mW.cols()) {
      throw std::invalid_argument("AdamOptimizer::step: layer size mismatch");
    }
  }

  // Global gradient norm (after gradScale).
  double total = 0.0;
  for (const DenseLayer& l : net.layers()) {
    total += static_cast<double>(sumSquares(l.gradWeights()));
    total += static_cast<double>(sumSquares(l.gradBiases()));
  }
  const float norm = static_cast<float>(std::sqrt(total)) * std::fabs(gradScale);

  float scale = gradScale;
  if (clipNorm > 0.0F && norm > clipNorm) {
    scale *= clipNorm / norm;
  }

  ++t_;
  const double b1t = std::pow(static_cast<double>(beta1_), static_cast<double>(t_));
  const double b2t = std::pow(static_cast<double>(beta2_), static_cast<double>(t_));
  const float stepSize = static_cast<float>(static_cast<double>(lr_) * std::sqrt(1.0 - b2t) /
                                            (1.0 - b1t));

  for (std::size_t li = 0; li < state_.size(); ++li) {
    DenseLayer& layer = net.layers()[li];
    LayerState& s = state_[li];

    float* w = layer.weights().data();
    const float* gw = layer.gradWeights().data();
    float* mw = s.mW.data();
    float* vw = s.vW.data();
    for (std::size_t i = 0; i < layer.weights().size(); ++i) {
      const float g = gw[i] * scale;
      mw[i] = beta1_ * mw[i] + (1.0F - beta1_) * g;
      vw[i] = beta2_ * vw[i] + (1.0F - beta2_) * g * g;
      w[i] -= stepSize * mw[i] / (std::sqrt(vw[i]) + epsilon_);
    }

    Vector& b = layer.biases();
    const Vector& gb = layer.gradBiases();
    for (std::size_t i = 0; i < b.size(); ++i) {
      const float g = gb[i] * scale;
      s.mb[i] = beta1_ * s.mb[i] + (1.0F - beta1_) * g;
      s.vb[i] = beta2_ * s.vb[i] + (1.0F - beta2_) * g * g;
      b[i] -= stepSize * s.mb[i] / (std::sqrt(s.vb[i]) + epsilon_);
    }
  }

  net.zeroGrad();
  return norm;
}

}  // namespace wingman
