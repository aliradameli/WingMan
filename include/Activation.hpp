#pragma once
// Activation.hpp - activation functions and their derivatives (pure C++17).

#include <cstdint>
#include <string>

#include "Tensor.hpp"

namespace wingman {

// The numeric values are written into .bin files, so never reorder them.
enum class ActivationType : std::uint32_t {
  Linear = 0,
  ReLU = 1,
  Tanh = 2,
  Sigmoid = 3,
};

// True if `value` is a valid serialized ActivationType.
bool isValidActivation(std::uint32_t value);

const char* activationName(ActivationType type);

// a = f(z), element-wise. `a` is resized to z.size().
void activate(ActivationType type, const Vector& z, Vector& a);

// dz = dL/da * f'(z), element-wise. Takes both the pre-activation z and the
// activation a = f(z) so Tanh/Sigmoid can reuse the already computed output.
// `dz` is resized to z.size(). All three input vectors must have equal size.
void activationBackward(ActivationType type, const Vector& z, const Vector& a,
                        const Vector& dLoss_da, Vector& dz);

// Scalar helpers (handy for tests).
float activateScalar(ActivationType type, float z);
float derivativeScalar(ActivationType type, float z, float a);

}  // namespace wingman
