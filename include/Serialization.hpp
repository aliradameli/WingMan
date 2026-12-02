#pragma once
// Serialization.hpp - binary .bin save/load for Networks (pure C++17).
//
// File layout (all integers little-endian, floats IEEE-754 float32 LE):
//   char[4]  magic        "WMAN"
//   u32      version      (kModelFormatVersion)
//   u32      numLayers
//   u32      inputSize
//   numLayers x { u32 outSize, u32 activation }
//   numLayers x { float W[out*in] (row-major), float b[out] }
//   u64      FNV-1a checksum of every preceding byte
//
// Loading validates: magic, version, checksum, size limits, exact payload
// length, layer chaining, activation ids, finite weights, and (optionally) the
// expected input/output dimensions.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "Network.hpp"

namespace wingman {

constexpr std::uint32_t kModelFormatVersion = 1;

class SerializationError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// In-memory (de)serialization.
std::vector<std::uint8_t> serializeNetwork(const Network& net);

// expectedInputs / expectedOutputs: 0 = don't check. Throws SerializationError.
Network deserializeNetwork(const std::vector<std::uint8_t>& bytes,
                           std::size_t expectedInputs = 0, std::size_t expectedOutputs = 0);

// File I/O. saveNetwork writes "<path>.tmp" then renames, so an interrupted
// save never leaves a half-written model at `path`.
void saveNetwork(const Network& net, const std::string& path);
Network loadNetwork(const std::string& path, std::size_t expectedInputs = 0,
                    std::size_t expectedOutputs = 0);

// Loads `path` into an existing network. The file's topology (sizes AND
// activations) must match `target` exactly, otherwise SerializationError is
// thrown and `target` is left unchanged.
void loadNetworkInto(Network& target, const std::string& path);

}  // namespace wingman
