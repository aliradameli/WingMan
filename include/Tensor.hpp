#pragma once
// Tensor.hpp - minimal Matrix / Vector primitives for the MLP (pure C++17).

#include <cstddef>
#include <vector>

namespace wingman {

using Vector = std::vector<float>;

// Dense row-major matrix of floats. Element (r, c) lives at data[r * cols + c].
class Matrix {
 public:
  Matrix() = default;
  Matrix(std::size_t rows, std::size_t cols, float fill = 0.0F);

  std::size_t rows() const { return rows_; }
  std::size_t cols() const { return cols_; }
  std::size_t size() const { return data_.size(); }
  bool empty() const { return data_.empty(); }

  float& operator()(std::size_t r, std::size_t c) { return data_[r * cols_ + c]; }
  float operator()(std::size_t r, std::size_t c) const { return data_[r * cols_ + c]; }

  float* data() { return data_.data(); }
  const float* data() const { return data_.data(); }

  void fill(float value);
  void resize(std::size_t rows, std::size_t cols, float fill = 0.0F);

 private:
  std::size_t rows_{0};
  std::size_t cols_{0};
  std::vector<float> data_;
};

// out = W * x + b.   W: (m x n), x: n, b: m  ->  out: m (resized if needed).
// Throws std::invalid_argument on dimension mismatch.
void matVecMulAdd(const Matrix& W, const Vector& x, const Vector& b, Vector& out);

// out = W^T * v.     W: (m x n), v: m      ->  out: n (resized if needed).
// Used to back-propagate the gradient to the previous layer.
void matTransposeVecMul(const Matrix& W, const Vector& v, Vector& out);

// G += a * b^T.      G: (a.size() x b.size()).
// Used to accumulate weight gradients (a = dL/dz, b = layer input).
void addOuterProduct(Matrix& G, const Vector& a, const Vector& b);

// y += alpha * x.    Sizes must match.
void axpy(float alpha, const Vector& x, Vector& y);

// Sum of squares of all elements (for gradient-norm clipping).
float sumSquares(const Vector& v);
float sumSquares(const Matrix& m);

// Fill a vector with zeros (keeps its size).
void zero(Vector& v);

}  // namespace wingman
