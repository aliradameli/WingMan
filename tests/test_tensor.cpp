// Step 1 smoke test: Tensor + Activation primitives.

#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "Activation.hpp"
#include "Tensor.hpp"
#include "Types.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
  if (!cond) {
    std::printf("  [FAIL] %s\n", what);
    ++g_failures;
  } else {
    std::printf("  [ ok ] %s\n", what);
  }
}

bool near(float a, float b, float tol = 1e-5F) { return std::fabs(a - b) <= tol; }

}  // namespace

int main() {
  using namespace wingman;

  std::printf("Types\n");
  check(kObsSize == 6, "kObsSize == 6");
  check(kNumActions == 2, "kNumActions == 2");
  check(toBool(fromBool(true)) && !toBool(fromBool(false)), "Action <-> bool round trip");

  std::printf("Tensor\n");
  Matrix W(2, 3);
  // W = [1 2 3; 4 5 6]
  float v = 1.0F;
  for (std::size_t r = 0; r < 2; ++r)
    for (std::size_t c = 0; c < 3; ++c) W(r, c) = v++;
  const Vector x{1.0F, 0.0F, -1.0F};
  const Vector b{0.5F, -0.5F};
  Vector out;
  matVecMulAdd(W, x, b, out);
  check(out.size() == 2 && near(out[0], 1 - 3 + 0.5F) && near(out[1], 4 - 6 - 0.5F),
        "matVecMulAdd value");

  Vector back;
  matTransposeVecMul(W, Vector{1.0F, 2.0F}, back);
  check(back.size() == 3 && near(back[0], 9) && near(back[1], 12) && near(back[2], 15),
        "matTransposeVecMul value");

  Matrix G(2, 3, 0.0F);
  addOuterProduct(G, Vector{1.0F, 2.0F}, Vector{3.0F, 4.0F, 5.0F});
  check(near(G(0, 0), 3) && near(G(1, 2), 10), "addOuterProduct value");

  bool threw = false;
  try {
    matVecMulAdd(W, Vector{1.0F}, b, out);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "matVecMulAdd throws on dimension mismatch");

  std::printf("Activation\n");
  Vector z{-2.0F, 0.0F, 3.0F};
  Vector a;
  activate(ActivationType::ReLU, z, a);
  check(near(a[0], 0) && near(a[1], 0) && near(a[2], 3), "ReLU forward");
  activate(ActivationType::Sigmoid, z, a);
  check(near(a[1], 0.5F) && near(a[2], 1.0F / (1.0F + std::exp(-3.0F))), "Sigmoid forward");
  activate(ActivationType::Tanh, z, a);
  check(near(a[2], std::tanh(3.0F)), "Tanh forward");

  // Derivatives vs. central finite differences.
  const ActivationType types[] = {ActivationType::Linear, ActivationType::ReLU,
                                  ActivationType::Tanh, ActivationType::Sigmoid};
  for (ActivationType t : types) {
    bool ok = true;
    for (float zi : {-1.5F, -0.3F, 0.4F, 2.0F}) {
      const float h = 1e-3F;
      const float num = (activateScalar(t, zi + h) - activateScalar(t, zi - h)) / (2 * h);
      const float ana = derivativeScalar(t, zi, activateScalar(t, zi));
      if (std::fabs(num - ana) > 1e-2F) ok = false;
    }
    std::printf("  %s derivative matches finite difference: %s\n", activationName(t),
                ok ? "yes" : "NO");
    if (!ok) ++g_failures;
  }

  std::printf("\n%s\n", g_failures == 0 ? "ALL STEP 1 CHECKS PASSED" : "SOME CHECKS FAILED");
  return g_failures == 0 ? 0 : 1;
}
