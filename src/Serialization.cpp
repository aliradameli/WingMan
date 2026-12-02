#include "Serialization.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <system_error>

namespace wingman {

namespace {

constexpr char kMagic[4] = {'W', 'M', 'A', 'N'};
constexpr std::uint32_t kMaxLayers = 32;
constexpr std::uint32_t kMaxDim = 65536;
constexpr std::size_t kChecksumBytes = 8;

void putU32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  for (unsigned i = 0; i < 4; ++i) {
    out.push_back(static_cast<std::uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void putU64(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (unsigned i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::uint8_t>((v >> (8U * i)) & 0xFFU));
  }
}

void putF32(std::vector<std::uint8_t>& out, float f) {
  std::uint32_t u = 0;
  static_assert(sizeof(u) == sizeof(f), "float must be 32-bit");
  std::memcpy(&u, &f, sizeof(u));
  putU32(out, u);
}

std::uint64_t fnv1a(const std::uint8_t* data, std::size_t n) {
  std::uint64_t h = 1469598103934665603ULL;
  for (std::size_t i = 0; i < n; ++i) {
    h ^= data[i];
    h *= 1099511628211ULL;
  }
  return h;
}

// Bounds-checked little-endian reader.
class Reader {
 public:
  Reader(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {}

  std::size_t remaining() const { return size_ - pos_; }

  std::uint32_t u32() {
    need(4);
    std::uint32_t v = 0;
    for (unsigned i = 0; i < 4; ++i) {
      v |= static_cast<std::uint32_t>(data_[pos_ + i]) << (8U * i);
    }
    pos_ += 4;
    return v;
  }

  float f32() {
    const std::uint32_t u = u32();
    float f = 0.0F;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  }

  void skip(std::size_t n) {
    need(n);
    pos_ += n;
  }

 private:
  void need(std::size_t n) const {
    if (size_ - pos_ < n) throw SerializationError("model file is truncated");
  }

  const std::uint8_t* data_;
  std::size_t size_;
  std::size_t pos_{0};
};

}  // namespace

std::vector<std::uint8_t> serializeNetwork(const Network& net) {
  std::vector<std::uint8_t> out;
  out.reserve(64 + net.parameterCount() * sizeof(float));

  for (char c : kMagic) out.push_back(static_cast<std::uint8_t>(c));
  putU32(out, kModelFormatVersion);
  putU32(out, static_cast<std::uint32_t>(net.layerCount()));
  putU32(out, static_cast<std::uint32_t>(net.inputSize()));
  for (const DenseLayer& layer : net.layers()) {
    putU32(out, static_cast<std::uint32_t>(layer.outSize()));
    putU32(out, static_cast<std::uint32_t>(layer.activation()));
  }
  for (const DenseLayer& layer : net.layers()) {
    const float* w = layer.weights().data();
    for (std::size_t i = 0; i < layer.weights().size(); ++i) putF32(out, w[i]);
    for (float b : layer.biases()) putF32(out, b);
  }
  putU64(out, fnv1a(out.data(), out.size()));
  return out;
}

Network deserializeNetwork(const std::vector<std::uint8_t>& bytes, std::size_t expectedInputs,
                           std::size_t expectedOutputs) {
  constexpr std::size_t kMinSize = 4 + 4 + 4 + 4 + 8 + kChecksumBytes;
  if (bytes.size() < kMinSize) {
    throw SerializationError("not a WingMan model: file too small");
  }
  if (std::memcmp(bytes.data(), kMagic, sizeof(kMagic)) != 0) {
    throw SerializationError("not a WingMan model: bad magic header");
  }

  const std::size_t bodySize = bytes.size() - kChecksumBytes;
  std::uint64_t stored = 0;
  for (unsigned i = 0; i < 8; ++i) {
    stored |= static_cast<std::uint64_t>(bytes[bodySize + i]) << (8U * i);
  }

  Reader r(bytes.data(), bodySize);
  r.skip(sizeof(kMagic));
  const std::uint32_t version = r.u32();
  if (version != kModelFormatVersion) {
    throw SerializationError("unsupported model format version " + std::to_string(version) +
                             " (this build reads version " +
                             std::to_string(kModelFormatVersion) + ")");
  }
  if (fnv1a(bytes.data(), bodySize) != stored) {
    throw SerializationError("model file is corrupted (checksum mismatch)");
  }

  const std::uint32_t numLayers = r.u32();
  if (numLayers == 0 || numLayers > kMaxLayers) {
    throw SerializationError("invalid layer count " + std::to_string(numLayers));
  }
  const std::uint32_t inputSize = r.u32();
  if (inputSize == 0 || inputSize > kMaxDim) {
    throw SerializationError("invalid input size " + std::to_string(inputSize));
  }

  std::vector<std::size_t> sizes{inputSize};
  std::vector<ActivationType> acts;
  std::uint64_t expectedFloats = 0;
  for (std::uint32_t i = 0; i < numLayers; ++i) {
    const std::uint32_t outSize = r.u32();
    const std::uint32_t act = r.u32();
    if (outSize == 0 || outSize > kMaxDim) {
      throw SerializationError("invalid layer size " + std::to_string(outSize));
    }
    if (!isValidActivation(act)) {
      throw SerializationError("invalid activation id " + std::to_string(act));
    }
    expectedFloats += static_cast<std::uint64_t>(sizes.back()) * outSize + outSize;
    sizes.push_back(outSize);
    acts.push_back(static_cast<ActivationType>(act));
  }

  if (static_cast<std::uint64_t>(r.remaining()) != expectedFloats * sizeof(float)) {
    throw SerializationError("payload length does not match the declared topology");
  }

  Network net(sizes, acts);
  for (DenseLayer& layer : net.layers()) {
    float* w = layer.weights().data();
    for (std::size_t i = 0; i < layer.weights().size(); ++i) {
      w[i] = r.f32();
      if (!std::isfinite(w[i])) throw SerializationError("model contains non-finite weights");
    }
    for (float& b : layer.biases()) {
      b = r.f32();
      if (!std::isfinite(b)) throw SerializationError("model contains non-finite biases");
    }
  }

  if (expectedInputs != 0 && net.inputSize() != expectedInputs) {
    throw SerializationError("model has " + std::to_string(net.inputSize()) +
                             " inputs, expected " + std::to_string(expectedInputs));
  }
  if (expectedOutputs != 0 && net.outputSize() != expectedOutputs) {
    throw SerializationError("model has " + std::to_string(net.outputSize()) +
                             " outputs, expected " + std::to_string(expectedOutputs));
  }
  return net;
}

void saveNetwork(const Network& net, const std::string& path) {
  const std::vector<std::uint8_t> bytes = serializeNetwork(net);
  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) throw SerializationError("cannot open '" + tmp + "' for writing");
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    f.flush();
    if (!f) throw SerializationError("failed while writing '" + tmp + "'");
  }
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    throw SerializationError("cannot move model into place at '" + path + "'");
  }
}

Network loadNetwork(const std::string& path, std::size_t expectedInputs,
                    std::size_t expectedOutputs) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw SerializationError("cannot open model file '" + path + "'");
  std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                  std::istreambuf_iterator<char>());
  return deserializeNetwork(bytes, expectedInputs, expectedOutputs);
}

void loadNetworkInto(Network& target, const std::string& path) {
  Network loaded = loadNetwork(path);
  if (!target.sameTopology(loaded)) {
    throw SerializationError("topology mismatch: model file is " + loaded.describe() +
                             " but target network is " + target.describe());
  }
  target.copyParametersFrom(loaded);
}

}  // namespace wingman
