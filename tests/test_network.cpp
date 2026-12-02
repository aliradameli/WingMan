// Step 2 tests: finite-difference gradient check, XOR convergence, a DQN-shaped
// regression, Adam sanity, and binary .bin save/load (+ validation failures).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "Network.hpp"
#include "Optimizer.hpp"
#include "Serialization.hpp"
#include "Types.hpp"

namespace {

using namespace wingman;

int g_failures = 0;

void check(bool cond, const std::string& what) {
  std::printf("  [%s] %s\n", cond ? " ok " : "FAIL", what.c_str());
  if (!cond) ++g_failures;
}

template <class E, class F>
bool throwsType(F&& f) {
  try {
    f();
  } catch (const E&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

Vector randomVector(std::mt19937& rng, std::size_t n, float lo = -1.0F, float hi = 1.0F) {
  std::uniform_real_distribution<float> d(lo, hi);
  Vector v(n);
  for (float& x : v) x = d(rng);
  return v;
}

// L = 0.5 * sum (y - t)^2, accumulated in double.
double lossOf(Network& net, const Vector& x, const Vector& t) {
  const Vector& y = net.forward(x);
  double L = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double d = static_cast<double>(y[i]) - static_cast<double>(t[i]);
    L += 0.5 * d * d;
  }
  return L;
}

// Compares analytic gradients with central finite differences for EVERY
// parameter. Returns the fraction of parameters that disagree.
double gradientCheck(Network& net, std::mt19937& rng, double* maxRelErr) {
  const Vector x = randomVector(rng, net.inputSize());
  const Vector t = randomVector(rng, net.outputSize());

  net.zeroGrad();
  const Vector y = net.forward(x);
  Vector dL(y.size());
  for (std::size_t i = 0; i < y.size(); ++i) dL[i] = y[i] - t[i];
  net.backward(dL);

  const float h = 1e-2F;
  std::size_t total = 0;
  std::size_t bad = 0;
  double worst = 0.0;

  auto compare = [&](float& param, float analytic) {
    const float saved = param;
    param = saved + h;
    const double lp = lossOf(net, x, t);
    param = saved - h;
    const double lm = lossOf(net, x, t);
    param = saved;
    const double numeric = (lp - lm) / (2.0 * static_cast<double>(h));
    const double absErr = std::fabs(numeric - static_cast<double>(analytic));
    const double denom = std::max(std::fabs(numeric) + std::fabs(static_cast<double>(analytic)), 1e-3);
    const double rel = absErr / denom;
    worst = std::max(worst, std::min(rel, absErr * 1e3));
    ++total;
    if (absErr > 2e-3 && rel > 2e-2) ++bad;
  };

  for (DenseLayer& layer : net.layers()) {
    for (std::size_t i = 0; i < layer.weights().size(); ++i) {
      compare(layer.weights().data()[i], layer.gradWeights().data()[i]);
    }
    for (std::size_t i = 0; i < layer.biases().size(); ++i) {
      compare(layer.biases()[i], layer.gradBiases()[i]);
    }
  }
  if (maxRelErr != nullptr) *maxRelErr = worst;
  return static_cast<double>(bad) / static_cast<double>(total);
}

void testGradients() {
  std::printf("\n== Gradient check (central finite differences) ==\n");
  std::mt19937 rng(123);

  struct Cfg {
    const char* name;
    ActivationType hidden;
    ActivationType out;
    double allowedBadFraction;  // ReLU has kinks, so allow a tiny fraction
  };
  const Cfg cfgs[] = {
      {"Tanh hidden, Linear output", ActivationType::Tanh, ActivationType::Linear, 0.0},
      {"Sigmoid hidden, Tanh output", ActivationType::Sigmoid, ActivationType::Tanh, 0.0},
      {"ReLU hidden, Linear output", ActivationType::ReLU, ActivationType::Linear, 0.02},
  };
  for (const Cfg& c : cfgs) {
    Network net({4, 6, 5, 3}, c.hidden, c.out);
    net.initialize(99);
    // Non-zero biases so bias gradients are exercised properly.
    for (DenseLayer& l : net.layers())
      for (float& b : l.biases()) b = 0.1F * (randomVector(rng, 1)[0]);
    double worst = 0.0;
    const double badFrac = gradientCheck(net, rng, &worst);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s: %.1f%% of %zu params mismatch", c.name, badFrac * 100.0,
                  net.parameterCount());
    check(badFrac <= c.allowedBadFraction, buf);
  }

  // Accumulation: two backward() calls without zeroGrad sum the gradients.
  Network net({3, 4, 2}, ActivationType::Tanh, ActivationType::Linear);
  net.initialize(5);
  const Vector x = randomVector(rng, 3);
  const Vector dL{1.0F, -0.5F};
  net.zeroGrad();
  net.forward(x);
  net.backward(dL);
  const float once = net.layers()[0].gradWeights()(0, 0);
  net.forward(x);
  net.backward(dL);
  const float twice = net.layers()[0].gradWeights()(0, 0);
  check(std::fabs(twice - 2.0F * once) < 1e-6F, "gradients accumulate across backward() calls");
  net.zeroGrad();
  check(net.layers()[0].gradWeights()(0, 0) == 0.0F, "zeroGrad clears gradients");
}

void testXor() {
  std::printf("\n== XOR convergence ==\n");
  Network net({2, 8, 1}, ActivationType::Tanh, ActivationType::Sigmoid);
  net.initialize(7);
  AdamOptimizer opt(net, 0.05F);

  const Vector in[4] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  const float target[4] = {0, 1, 1, 0};

  double lastLoss = 0.0;
  for (int epoch = 0; epoch < 1500; ++epoch) {
    lastLoss = 0.0;
    for (int i = 0; i < 4; ++i) {
      const Vector& y = net.forward(in[i]);
      const float d = y[0] - target[i];
      lastLoss += 0.5 * static_cast<double>(d) * static_cast<double>(d);
      net.backward(Vector{d});
    }
    opt.step(net, 0.25F);
  }

  bool ok = true;
  for (int i = 0; i < 4; ++i) {
    Vector y;
    net.predict(in[i], y);
    std::printf("    xor(%g,%g) -> %.4f (target %g)\n", static_cast<double>(in[i][0]),
                static_cast<double>(in[i][1]), static_cast<double>(y[0]),
                static_cast<double>(target[i]));
    if (std::fabs(y[0] - target[i]) > 0.1F) ok = false;
  }
  check(ok, "XOR: all 4 outputs within 0.1 of target");
  check(lastLoss < 0.01, "XOR: final loss < 0.01");
}

void testDqnShapeRegression() {
  std::printf("\n== DQN-shaped network (6-32-32-2, ReLU) learns a regression ==\n");
  Network net = Network::makeDQN(32, 32);
  check(net.parameterCount() == 1346, "makeDQN has 1346 parameters");
  net.initialize(11);
  AdamOptimizer opt(net, 3e-3F);

  std::mt19937 rng(2024);
  const std::size_t N = 256;
  std::vector<Vector> xs;
  std::vector<Vector> ys;
  for (std::size_t i = 0; i < N; ++i) {
    Vector x = randomVector(rng, kObsSize);
    ys.push_back(Vector{x[0] - 0.5F * x[1] + 0.3F * x[2] * x[3],
                        std::tanh(x[4] + x[5]) - 0.5F * x[0]});
    xs.push_back(std::move(x));
  }

  auto mse = [&]() {
    double s = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      Vector y;
      net.predict(xs[i], y);
      for (std::size_t k = 0; k < 2; ++k) {
        const double d = static_cast<double>(y[k]) - static_cast<double>(ys[i][k]);
        s += d * d;
      }
    }
    return s / static_cast<double>(N * 2);
  };

  const double before = mse();
  for (int epoch = 0; epoch < 600; ++epoch) {
    for (std::size_t i = 0; i < N; ++i) {
      const Vector& y = net.forward(xs[i]);
      net.backward(Vector{y[0] - ys[i][0], y[1] - ys[i][1]});
    }
    opt.step(net, 1.0F / static_cast<float>(N), 5.0F);
  }
  const double after = mse();
  std::printf("    MSE before %.5f -> after %.5f\n", before, after);
  check(after < before * 0.05, "MSE dropped by more than 20x");
  check(after < 0.01, "final MSE < 0.01");
}

void testAdamBasics() {
  std::printf("\n== Adam basics ==\n");
  Network net({2, 3, 1}, ActivationType::Tanh, ActivationType::Linear);
  net.initialize(3);
  AdamOptimizer opt(net, 0.01F);

  // Gradient clipping: reported norm is pre-clip; the applied step is bounded.
  net.zeroGrad();
  net.forward(Vector{0.5F, -0.5F});
  net.backward(Vector{1000.0F});
  const float norm = opt.step(net, 1.0F, 1.0F);
  check(norm > 1.0F, "step() reports the pre-clip gradient norm");
  check(opt.timestep() == 1, "timestep advances");
  check(net.layers()[0].gradWeights()(0, 0) == 0.0F, "step() zeroes gradients");

  // Mismatched network is rejected.
  Network other({2, 4, 1}, ActivationType::Tanh, ActivationType::Linear);
  check(throwsType<std::invalid_argument>([&] { opt.step(other); }),
        "step() rejects a network with a different topology");
}

void testNetworkCopy() {
  std::printf("\n== Target-network style copy ==\n");
  Network a = Network::makeDQN();
  Network b = Network::makeDQN();
  a.initialize(1);
  b.initialize(2);
  const Vector x{0.1F, -0.2F, 0.3F, 0.4F, -0.5F, 0.6F};
  Vector ya;
  Vector yb;
  a.predict(x, ya);
  b.predict(x, yb);
  check(ya != yb, "differently seeded networks differ");
  b.copyParametersFrom(a);
  b.predict(x, yb);
  check(ya == yb, "copyParametersFrom makes outputs identical");

  Network c({6, 16, 2}, ActivationType::ReLU, ActivationType::Linear);
  check(throwsType<std::invalid_argument>([&] { c.copyParametersFrom(a); }),
        "copyParametersFrom rejects mismatched topology");

  Network d = Network::makeDQN();
  d.initialize(1);
  Vector yd;
  d.predict(x, yd);
  check(yd == ya, "same seed -> same weights (deterministic init)");
}

void testSerialization() {
  std::printf("\n== Binary .bin save / load ==\n");
  Network net = Network::makeDQN();
  net.initialize(77);
  // Non-zero biases so they are covered by the round trip.
  std::mt19937 rng(5);
  for (DenseLayer& l : net.layers())
    for (float& b : l.biases()) b = randomVector(rng, 1)[0];

  const std::filesystem::path dir = std::filesystem::temp_directory_path();
  const std::string path = (dir / "wingman_test_model.bin").string();
  const std::string other = (dir / "wingman_test_model_b.bin").string();

  saveNetwork(net, path);
  check(std::filesystem::exists(path), "file written");
  check(!std::filesystem::exists(path + ".tmp"), "no leftover .tmp file");

  Network loaded = loadNetwork(path, kObsSize, kNumActions);
  check(loaded.sameTopology(net), "loaded topology == saved topology (" + loaded.describe() + ")");

  bool identical = true;
  for (int i = 0; i < 50; ++i) {
    const Vector x = randomVector(rng, kObsSize);
    Vector y1;
    Vector y2;
    net.predict(x, y1);
    loaded.predict(x, y2);
    if (y1 != y2) identical = false;
  }
  check(identical, "round trip is bit-identical on 50 random inputs");

  // Load into an existing network (e.g. switching between checkpoints).
  Network target = Network::makeDQN();
  target.initialize(1234);
  loadNetworkInto(target, path);
  const Vector x = randomVector(rng, kObsSize);
  Vector y1;
  Vector y2;
  net.predict(x, y1);
  target.predict(x, y2);
  check(y1 == y2, "loadNetworkInto reproduces the saved model");

  // Switching between two different models.
  Network net2 = Network::makeDQN();
  net2.initialize(999);
  saveNetwork(net2, other);
  loadNetworkInto(target, other);
  net2.predict(x, y1);
  target.predict(x, y2);
  check(y1 == y2, "switching to a second .bin checkpoint works");

  // Overwriting an existing file works.
  saveNetwork(net, other);
  check(loadNetwork(other).sameTopology(net), "saving over an existing file works");

  // --- Validation failures ---
  Network wrongShape({kObsSize, 16, kNumActions}, ActivationType::ReLU, ActivationType::Linear);
  check(throwsType<SerializationError>([&] { loadNetworkInto(wrongShape, path); }),
        "loadNetworkInto rejects a different layer topology");
  check(throwsType<SerializationError>([&] { loadNetwork(path, kObsSize + 1, 0); }),
        "loadNetwork rejects wrong expected input size");
  check(throwsType<SerializationError>([&] { loadNetwork(path, 0, kNumActions + 1); }),
        "loadNetwork rejects wrong expected output size");
  check(throwsType<SerializationError>([&] { loadNetwork((dir / "does_not_exist.bin").string()); }),
        "missing file throws");

  const std::vector<std::uint8_t> good = serializeNetwork(net);

  auto badMagic = good;
  badMagic[0] = 'X';
  check(throwsType<SerializationError>([&] { deserializeNetwork(badMagic); }), "bad magic rejected");

  auto badVersion = good;
  badVersion[4] = 99;
  check(throwsType<SerializationError>([&] { deserializeNetwork(badVersion); }),
        "unsupported version rejected");

  auto flipped = good;
  flipped[good.size() / 2] ^= 0x40U;
  check(throwsType<SerializationError>([&] { deserializeNetwork(flipped); }),
        "flipped bit caught by checksum");

  auto truncated = good;
  truncated.resize(good.size() - 100);
  check(throwsType<SerializationError>([&] { deserializeNetwork(truncated); }),
        "truncated file rejected");

  check(throwsType<SerializationError>(
            [&] { deserializeNetwork(std::vector<std::uint8_t>{'W', 'M'}); }),
        "tiny file rejected");

  std::error_code ec;
  std::filesystem::remove(path, ec);
  std::filesystem::remove(other, ec);
}

}  // namespace

int main() {
  testGradients();
  testXor();
  testDqnShapeRegression();
  testAdamBasics();
  testNetworkCopy();
  testSerialization();

  std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL STEP 2 CHECKS PASSED" : "SOME CHECKS FAILED",
              g_failures, g_failures == 1 ? "" : "s");
  return g_failures == 0 ? 0 : 1;
}
