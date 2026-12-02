#include "Activation.hpp"

#include <cmath>
#include <stdexcept>

namespace wingman {

bool isValidActivation(std::uint32_t value) {
  return value <= static_cast<std::uint32_t>(ActivationType::Sigmoid);
}

const char* activationName(ActivationType type) {
  switch (type) {
    case ActivationType::Linear: return "Linear";
    case ActivationType::ReLU: return "ReLU";
    case ActivationType::Tanh: return "Tanh";
    case ActivationType::Sigmoid: return "Sigmoid";
  }
  return "Unknown";
}

float activateScalar(ActivationType type, float z) {
  switch (type) {
    case ActivationType::Linear: return z;
    case ActivationType::ReLU: return z > 0.0F ? z : 0.0F;
    case ActivationType::Tanh: return std::tanh(z);
    case ActivationType::Sigmoid:
      // Numerically stable for large |z|.
      if (z >= 0.0F) {
        const float e = std::exp(-z);
        return 1.0F / (1.0F + e);
      } else {
        const float e = std::exp(z);
        return e / (1.0F + e);
      }
  }
  return z;
}

float derivativeScalar(ActivationType type, float z, float a) {
  switch (type) {
    case ActivationType::Linear: return 1.0F;
    case ActivationType::ReLU: return z > 0.0F ? 1.0F : 0.0F;
    case ActivationType::Tanh: return 1.0F - a * a;
    case ActivationType::Sigmoid: return a * (1.0F - a);
  }
  return 1.0F;
}

void activate(ActivationType type, const Vector& z, Vector& a) {
  a.resize(z.size());
  for (std::size_t i = 0; i < z.size(); ++i) {
    a[i] = activateScalar(type, z[i]);
  }
}

void activationBackward(ActivationType type, const Vector& z, const Vector& a,
                        const Vector& dLoss_da, Vector& dz) {
  if (z.size() != a.size() || z.size() != dLoss_da.size()) {
    throw std::invalid_argument("activationBackward: size mismatch");
  }
  dz.resize(z.size());
  for (std::size_t i = 0; i < z.size(); ++i) {
    dz[i] = dLoss_da[i] * derivativeScalar(type, z[i], a[i]);
  }
}

}  // namespace wingman
