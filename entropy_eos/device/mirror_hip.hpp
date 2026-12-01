// entropy_eos/device/mirror_hip.hpp
//
// M4 HIP (AMD ROCm) RAII mirror (eos-device-interface.md S4b): owns device
// copies of a built EntropyEOS's coefficient arrays and hands out an
// EntropyEOSView bound to them. Opt-in: never included by entropy_eos.hpp and
// never compiled into the library -- include it only from translation units
// that link the HIP runtime (-I$ROCM/include, -lamdhip64; or build the TU
// with hipcc). Host-side code by the layout rules (CODE.md "Layout"): may
// allocate and throw.
//
// Uploads are synchronous by design: a table mirror is a build-once ~30-70 MB
// cost, and an async variant would let the source EntropyEOS die before the
// copy lands.
//
// THIS FILE IS THE MECHANICAL s/cuda/hip/ RENAME of the tested
// mirror_cuda.hpp (eos-device-interface.md S5: HIP hardware is not available
// to this project; the rename of a tested file is the trustworthiness
// argument). Enforced by tests/check_mirror_parallel.sh in CI: never edit
// this file directly -- edit mirror_cuda.hpp and re-derive.

#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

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
class HipBuffer {
public:
  HipBuffer() = default;
  HipBuffer(const std::vector<double> &host, const char *what) {
    // The straight memcpy below assumes the device view's element type is
    // the host fit's double (eos-device-interface.md S8).
    static_assert(sizeof(real) == sizeof(double), "mirror memcpy assumes real == double");
    if (host.empty()) return;
    const std::size_t bytes = host.size() * sizeof(real);
    hipError_t err = hipMalloc(&dev_, bytes);
    if (err != hipSuccess) {
      dev_ = nullptr;
      throw std::runtime_error(std::string("hip mirror: hipMalloc(") + what +
                               ") failed: " + hipGetErrorString(err));
    }
    err = hipMemcpy(dev_, host.data(), bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
      hipFree(dev_);
      dev_ = nullptr;
      throw std::runtime_error(std::string("hip mirror: hipMemcpy(") + what +
                               ") failed: " + hipGetErrorString(err));
    }
  }
  // Errors deliberately ignored (destructors must not throw); freeing a
  // nullptr is a documented no-op in the runtime.
  ~HipBuffer() { hipFree(dev_); }
  HipBuffer(const HipBuffer &) = delete;
  HipBuffer &operator=(const HipBuffer &) = delete;
  HipBuffer(HipBuffer &&other) noexcept : dev_(other.dev_) { other.dev_ = nullptr; }
  HipBuffer &operator=(HipBuffer &&other) noexcept {
    if (this != &other) {
      hipFree(dev_);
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
class HipEntropyEOS {
public:
  explicit HipEntropyEOS(const EntropyEOS &eos)
      : sigma_(eos.sigma_coeffs(), "sigma"), L_(eos.L_coeffs(), "L"),
        seed_u_(eos.seed_u_coeffs(), "seed_u"), seed_ab_(eos.seed_ab_coeffs(), "seed_ab"),
        view_(eos.view_with(sigma_.get(), L_.get(), seed_u_.get(), seed_ab_.get())) {}

  const EntropyEOSView &view() const { return view_; }

private:
  detail::HipBuffer sigma_, L_, seed_u_, seed_ab_;
  EntropyEOSView view_{};
};

// 2.0.0: the one-field free-energy representation (host/free_energy_build.hpp).
class HipFreeEnergyEOS {
public:
  explicit HipFreeEnergyEOS(const FreeEnergyEOS &eos)
      : phi_(eos.phi_coeffs(), "phi"), seed_u_(eos.seed_u_coeffs(), "seed_u"),
        seed_ab_(eos.seed_ab_coeffs(), "seed_ab"), view_(eos.view_with(phi_.get(), seed_u_.get(), seed_ab_.get())) {}

  const FreeEnergyEOSView &view() const { return view_; }

private:
  detail::HipBuffer phi_, seed_u_, seed_ab_;
  FreeEnergyEOSView view_{};
};

// 2.0.0: the composition (host/composition_build.hpp).
class HipComposition {
public:
  explicit HipComposition(const CompositionTable &ct) : c_(ct.coeffs(), "composition"), view_(ct.view_with(c_.get())) {}

  const CompositionView &view() const { return view_; }

private:
  detail::HipBuffer c_;
  CompositionView view_{};
};

} // namespace eeos
