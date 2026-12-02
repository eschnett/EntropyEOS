// entropy_eos/device/mirror_cuda.hpp
//
// M4 CUDA RAII mirror (eos-device-interface.md S4b): owns device copies of a
// built EntropyEOS's coefficient arrays (2.0.0: the two fitted fields plus
// the temperature seed's two blobs) and hands out an EntropyEOSView bound to
// them. Opt-in: never included by entropy_eos.hpp and never compiled
// into the library -- include it only from translation units that link the
// CUDA runtime. Only the runtime API is used, so a PLAIN host compiler with
// -I$CUDA/include and -lcudart builds this header; nvcc is needed for the
// consumer's kernels, not for the mirror. Host-side code by the layout rules
// (CODE.md "Layout"): may allocate and throw.
//
// Uploads are synchronous by design: a table mirror is a build-once ~30-70 MB
// cost, and an async variant would let the source EntropyEOS die before the
// copy lands.
//
// mirror_hip.hpp is the mechanical s/cuda/hip/ rename of this file, enforced
// by tests/check_mirror_parallel.sh in CI (eos-device-interface.md S5): when
// editing here, mirror the edit there.

#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "entropy_eos/core/adapter_eval.hpp"
#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/composition_build.hpp"
#include "entropy_eos/host/free_energy_build.hpp"

namespace eeos {

namespace detail {

// One move-only device copy of a host coefficient blob. An empty host vector
// gives a null pointer and no allocation (a table built without a seed).
// Throws std::runtime_error (with the runtime's error string, `what` naming
// the blob) on failure.
class CudaBuffer {
public:
  CudaBuffer() = default;
  CudaBuffer(const std::vector<double> &host, const char *what) {
    // The straight memcpy below assumes the device view's element type is
    // the host fit's double (eos-device-interface.md S8).
    static_assert(sizeof(real) == sizeof(double), "mirror memcpy assumes real == double");
    if (host.empty()) return;
    const std::size_t bytes = host.size() * sizeof(real);
    cudaError_t err = cudaMalloc(&dev_, bytes);
    if (err != cudaSuccess) {
      dev_ = nullptr;
      throw std::runtime_error(std::string("cuda mirror: cudaMalloc(") + what +
                               ") failed: " + cudaGetErrorString(err));
    }
    err = cudaMemcpy(dev_, host.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
      cudaFree(dev_);
      dev_ = nullptr;
      throw std::runtime_error(std::string("cuda mirror: cudaMemcpy(") + what +
                               ") failed: " + cudaGetErrorString(err));
    }
  }
  // Errors deliberately ignored (destructors must not throw); freeing a
  // nullptr is a documented no-op in the runtime.
  ~CudaBuffer() { cudaFree(dev_); }
  CudaBuffer(const CudaBuffer &) = delete;
  CudaBuffer &operator=(const CudaBuffer &) = delete;
  CudaBuffer(CudaBuffer &&other) noexcept : dev_(other.dev_) { other.dev_ = nullptr; }
  CudaBuffer &operator=(CudaBuffer &&other) noexcept {
    if (this != &other) {
      cudaFree(dev_);
      dev_ = other.dev_;
      other.dev_ = nullptr;
    }
    return *this;
  }
  const real *get() const { return dev_; }

private:
  real *dev_ = nullptr;
};

} // namespace detail

// Move-only owner of the device-side coefficient copies. The view it hands
// out is valid for the mirror's lifetime; pass it BY VALUE into kernels (it
// is a few-hundred-byte POD -- see eos-device-interface.md S4a). The source
// EntropyEOS is not needed after construction.
class CudaEntropyEOS {
public:
  explicit CudaEntropyEOS(const EntropyEOS &eos)
      : sigma_(eos.sigma_coeffs(), "sigma"), L_(eos.L_coeffs(), "L"),
        seed_u_(eos.seed_u_coeffs(), "seed_u"), seed_ab_(eos.seed_ab_coeffs(), "seed_ab"),
        view_(eos.view_with(sigma_.get(), L_.get(), seed_u_.get(), seed_ab_.get())) {}

  const EntropyEOSView &view() const { return view_; }

private:
  detail::CudaBuffer sigma_, L_, seed_u_, seed_ab_;
  EntropyEOSView view_{};
};

// 2.0.0: the one-field free-energy representation (host/free_energy_build.hpp).
class CudaFreeEnergyEOS {
public:
  explicit CudaFreeEnergyEOS(const FreeEnergyEOS &eos)
      : phi_(eos.phi_coeffs(), "phi"), seed_u_(eos.seed_u_coeffs(), "seed_u"),
        seed_ab_(eos.seed_ab_coeffs(), "seed_ab"), view_(eos.view_with(phi_.get(), seed_u_.get(), seed_ab_.get())) {}

  const FreeEnergyEOSView &view() const { return view_; }

private:
  detail::CudaBuffer phi_, seed_u_, seed_ab_;
  FreeEnergyEOSView view_{};
};

// 2.0.0: the composition (host/composition_build.hpp).
class CudaComposition {
public:
  explicit CudaComposition(const CompositionTable &ct) : c_(ct.coeffs(), "composition"), view_(ct.view_with(c_.get())) {}

  const CompositionView &view() const { return view_; }

private:
  detail::CudaBuffer c_;
  CompositionView view_{};
};

} // namespace eeos
