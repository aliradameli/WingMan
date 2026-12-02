#include "Tensor.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace wingman {

Matrix::Matrix(std::size_t rows, std::size_t cols, float fill)
    : rows_(rows), cols_(cols), data_(rows * cols, fill) {}

void Matrix::fill(float value) { std::fill(data_.begin(), data_.end(), value); }

void Matrix::resize(std::size_t rows, std::size_t cols, float fillValue) {
  rows_ = rows;
  cols_ = cols;
  data_.assign(rows * cols, fillValue);
}

void matVecMulAdd(const Matrix& W, const Vector& x, const Vector& b, Vector& out) {
  if (W.cols() != x.size() || W.rows() != b.size()) {
    throw std::invalid_argument(
        "matVecMulAdd: dimension mismatch (W " + std::to_string(W.rows()) + "x" +
        std::to_string(W.cols()) + ", x " + std::to_string(x.size()) + ", b " +
        std::to_string(b.size()) + ")");
  }
  const std::size_t m = W.rows();
  const std::size_t n = W.cols();
  out.resize(m);
  const float* w = W.data();
  for (std::size_t r = 0; r < m; ++r) {
    float acc = b[r];
    const float* row = w + r * n;
    for (std::size_t c = 0; c < n; ++c) {
      acc += row[c] * x[c];
    }
    out[r] = acc;
  }
}

void matTransposeVecMul(const Matrix& W, const Vector& v, Vector& out) {
  if (W.rows() != v.size()) {
    throw std::invalid_argument("matTransposeVecMul: dimension mismatch");
  }
  const std::size_t m = W.rows();
  const std::size_t n = W.cols();
  out.assign(n, 0.0F);
  const float* w = W.data();
  for (std::size_t r = 0; r < m; ++r) {
    const float vr = v[r];
    const float* row = w + r * n;
    for (std::size_t c = 0; c < n; ++c) {
      out[c] += row[c] * vr;
    }
  }
}

void addOuterProduct(Matrix& G, const Vector& a, const Vector& b) {
  if (G.rows() != a.size() || G.cols() != b.size()) {
    throw std::invalid_argument("addOuterProduct: dimension mismatch");
  }
  const std::size_t m = G.rows();
  const std::size_t n = G.cols();
  float* g = G.data();
  for (std::size_t r = 0; r < m; ++r) {
    const float ar = a[r];
    float* row = g + r * n;
    for (std::size_t c = 0; c < n; ++c) {
      row[c] += ar * b[c];
    }
  }
}

void axpy(float alpha, const Vector& x, Vector& y) {
  if (x.size() != y.size()) {
    throw std::invalid_argument("axpy: size mismatch");
  }
  for (std::size_t i = 0; i < x.size(); ++i) {
    y[i] += alpha * x[i];
  }
}

float sumSquares(const Vector& v) {
  float s = 0.0F;
  for (float x : v) s += x * x;
  return s;
}

float sumSquares(const Matrix& m) {
  float s = 0.0F;
  const float* d = m.data();
  for (std::size_t i = 0; i < m.size(); ++i) s += d[i] * d[i];
  return s;
}

void zero(Vector& v) { std::fill(v.begin(), v.end(), 0.0F); }

}  // namespace wingman
