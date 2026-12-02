// entropy_eos/device/mirror_sycl.hpp
//
// M4 SYCL (Intel oneAPI) RAII mirrors (eos-device-interface.md S4b, S4c): own
// device copies of a built object's arrays and hand out a view bound to them,
// one class per device-side object -- EntropyEOS (its two coefficient arrays
// and the seed's two), FreeEnergyEOS and CompositionTable. Opt-in: never included by entropy_eos.hpp
// and never compiled into the library -- include it only from translation
// units compiled as SYCL (icpx -fsycl). Host-side code by the layout rules
// (CODE.md "Layout"): may allocate and throw.
//
// This is the whole SYCL backend: core/ needs no SYCL-specific line at all
// (eos-device-interface.md S3 -- header-inline functions reached from a
// kernel lambda in the same TU are compiled for device automatically, and
// SYCL_EXTERNAL is cross-TU only, which core/ never is).
//
// Same shape as the tested mirror_cuda.hpp with the two deltas SYCL forces:
// the constructor takes a sycl::queue (copied and kept -- malloc_device needs
// it and the destructor's sycl::free needs the same context; the constructor
// wait()s, so the view is then usable from any queue of that context), and an
// allocation failure is a null return rather than an error code. Uploads are
// synchronous by design, as in the CUDA mirror.

#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "entropy_eos/core/adapter_eval.hpp"
#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/composition_build.hpp"
#include "entropy_eos/host/free_energy_build.hpp"

namespace eeos {

namespace detail {

// One move-only device copy of a host coefficient blob on a queue's context.
// An empty host vector gives a null pointer and no allocation. Throws
// std::runtime_error (`what` names the blob) on failure.
class SyclBuffer {
public:
  SyclBuffer() = default;
  SyclBuffer(const std::vector<double> &host, const char *what, ::sycl::queue &q) : q_(&q) {
    // The straight memcpy below assumes the device view's element type is
    // the host fit's double (eos-device-interface.md S8).
    static_assert(sizeof(real) == sizeof(double), "mirror memcpy assumes real == double");
    if (host.empty()) return;
    dev_ = ::sycl::malloc_device<real>(host.size(), q);
    if (dev_ == nullptr)
      throw std::runtime_error(std::string("sycl mirror: malloc_device(") + what + ") failed");
    try {
      q.memcpy(dev_, host.data(), host.size() * sizeof(real)).wait();
    } catch (...) {
      ::sycl::free(dev_, q);
      dev_ = nullptr;
      throw;
    }
  }
  ~SyclBuffer() {
    if (dev_) ::sycl::free(dev_, *q_);
  }
  SyclBuffer(const SyclBuffer &) = delete;
  SyclBuffer &operator=(const SyclBuffer &) = delete;
  SyclBuffer(SyclBuffer &&other) noexcept : q_(other.q_), dev_(other.dev_) { other.dev_ = nullptr; }
  SyclBuffer &operator=(SyclBuffer &&other) noexcept {
    if (this != &other) {
      if (dev_) ::sycl::free(dev_, *q_);
      q_ = other.q_;
      dev_ = other.dev_;
      other.dev_ = nullptr;
    }
    return *this;
  }
  const real *get() const { return dev_; }

private:
  ::sycl::queue *q_ = nullptr;
  real *dev_ = nullptr;
};

} // namespace detail

// Owner of the device-side coefficient copies. The view it hands out is
// valid for the mirror's lifetime; pass it BY VALUE into kernels (it is a
// few-hundred-byte POD -- see eos-device-interface.md S4a). The source
// EntropyEOS is not needed after construction. The queue is held by
// pointer-stable storage (unique_ptr) so the buffers can free on it after a
// move.
class SyclEntropyEOS {
public:
  SyclEntropyEOS(const EntropyEOS &eos, ::sycl::queue q)
      : q_(new ::sycl::queue(std::move(q))), sigma_(eos.sigma_coeffs(), "sigma", *q_),
        L_(eos.L_coeffs(), "L", *q_), seed_u_(eos.seed_u_coeffs(), "seed_u", *q_),
        seed_ab_(eos.seed_ab_coeffs(), "seed_ab", *q_),
        view_(eos.view_with(sigma_.get(), L_.get(), seed_u_.get(), seed_ab_.get())) {}

  const EntropyEOSView &view() const { return view_; }

  // The queue the coefficient copies live on (i.e. their context).
  const ::sycl::queue &queue() const { return *q_; }

private:
  std::unique_ptr<::sycl::queue> q_; // declared first: destroyed after the buffers
  detail::SyclBuffer sigma_, L_, seed_u_, seed_ab_;
  EntropyEOSView view_{};
};

// 2.0.0: the one-field free-energy representation.
class SyclFreeEnergyEOS {
public:
  SyclFreeEnergyEOS(const FreeEnergyEOS &eos, ::sycl::queue q)
      : q_(new ::sycl::queue(std::move(q))), phi_(eos.phi_coeffs(), "phi", *q_),
        seed_u_(eos.seed_u_coeffs(), "seed_u", *q_), seed_ab_(eos.seed_ab_coeffs(), "seed_ab", *q_),
        view_(eos.view_with(phi_.get(), seed_u_.get(), seed_ab_.get())) {}

  const FreeEnergyEOSView &view() const { return view_; }
  const ::sycl::queue &queue() const { return *q_; }

private:
  std::unique_ptr<::sycl::queue> q_;
  detail::SyclBuffer phi_, seed_u_, seed_ab_;
  FreeEnergyEOSView view_{};
};

// 2.0.0: the composition.
class SyclComposition {
public:
  SyclComposition(const CompositionTable &ct, ::sycl::queue q)
      : q_(new ::sycl::queue(std::move(q))), c_(ct.coeffs(), "composition", *q_), view_(ct.view_with(c_.get())) {}

  const CompositionView &view() const { return view_; }
  const ::sycl::queue &queue() const { return *q_; }

private:
  std::unique_ptr<::sycl::queue> q_;
  detail::SyclBuffer c_;
  CompositionView view_{};
};

} // namespace eeos
