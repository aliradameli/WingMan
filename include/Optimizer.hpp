#pragma once
// Optimizer.hpp - Adam optimizer with per-layer first/second moments.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "Network.hpp"
#include "Tensor.hpp"

namespace wingman {

class AdamOptimizer {
 public:
  // Moment buffers are sized from `net`'s topology.
  explicit AdamOptimizer(const Network& net, float learningRate = 1e-3F, float beta1 = 0.9F,
                         float beta2 = 0.999F, float epsilon = 1e-8F);

  // Applies one Adam update using the gradients currently accumulated in `net`,
  // then ZEROES those gradients.
  //   gradScale: multiplied into every gradient first (use 1/batchSize to turn
  //              a summed batch gradient into a mean).
  //   clipNorm : if > 0, the (scaled) global gradient L2 norm is clipped to it.
  // Returns the global gradient norm before clipping (after gradScale).
  float step(Network& net, float gradScale = 1.0F, float clipNorm = 0.0F);

  void setLearningRate(float lr) { lr_ = lr; }
  float learningRate() const { return lr_; }
  std::uint64_t timestep() const { return t_; }

  // Clears moments and the timestep.
  void reset();

 private:
  struct LayerState {
    Matrix mW, vW;
    Vector mb, vb;
  };

  float lr_;
  float beta1_;
  float beta2_;
  float epsilon_;
  std::uint64_t t_{0};
  std::vector<LayerState> state_;
};

}  // namespace wingman
