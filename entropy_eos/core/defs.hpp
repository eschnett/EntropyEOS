// entropy_eos/core/defs.hpp
//
// Core definitions shared by every header in entropy_eos/core/. This header is
// part of the device-ready boundary (see CODE.md "Layout" and
// eos-device-interface.md): header-only, no STL containers, no exceptions, no
// allocation, so it compiles unchanged under nvcc, hipcc, and icpx -fsycl (M4).

#pragma once

#include <limits>

namespace eeos {

// Working precision throughout the library (double only; 2.0.0 decided
// against a single-precision port, see CODE.md "Open decisions").
using real = double;

} // namespace eeos

// EEOS_HOST_DEVICE marks every function in core/ so the same source compiles
// for host and device (M4, eos-device-interface.md S3). CUDA compilers (nvcc,
// clang -x cuda) define __CUDACC__ and HIP compilers (hipcc/amdclang) define
// __HIPCC__; both take the same dual-callable qualifiers. SYCL (icpx -fsycl)
// deliberately gets the EMPTY expansion: a header-inline function defined in
// the kernel's own translation unit is compiled for device automatically, and
// SYCL_EXTERNAL exists only for cross-TU calls, which core/ (header-only by
// rule) never makes. Plain host compilers are unchanged.
//
// Fast-math is forbidden when compiling core/ for any target: the NaN and
// finiteness probes (aeval_is_nan()'s `v != v`, c2p_is_finite()'s
// `(v - v) == 0`) are constant-folded to the wrong answer under
// -ffast-math / --use_fast_math / -ffinite-math-only.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define EEOS_HOST_DEVICE __host__ __device__
#else
#define EEOS_HOST_DEVICE
#endif

namespace eeos {

// Bit flags reported by core:: evaluation and host:: repair/check code to
// describe what happened at a point without throwing or logging (core/ must
// stay allocation- and exception-free). Bits may be OR-ed together.
constexpr unsigned flag_clamp_ye = 1u << 0;      // Ye was clamped into range
constexpr unsigned flag_ext_s_low = 1u << 1;     // point used the low-entropy extension
constexpr unsigned flag_ext_s_high = 1u << 2;    // point used the high-entropy extension
constexpr unsigned flag_ext_rho_low = 1u << 3;   // point used the low-density extension
constexpr unsigned flag_oob_rho_high = 1u << 4;  // rho above the table's high edge (no extension)
constexpr unsigned flag_maxiter = 1u << 5;       // inner (T-)solve hit the iteration cap
// Bits 6-7 are reserved for future core/con2prim.hpp solver flags, so that the
// M3e policy bits below can be masked off as one contiguous group.

// The state-policy flags (core/state_policy.hpp; CODE.md "State policy").
// 2.0.0 (EntropyEOS.jl 2.0.0) replaced the 1.x one-layer policy by two
// levels -- a projection onto the valid range (con2prim_safe()) and the
// application's physics on top of it (apply_policy()) -- and renumbered these
// bits. Bits 8-17 are contiguous (flag_pol_any); bits 6-7 stay reserved for
// solver flags. All are set on Con2PrimSafeOut::policy_flags, whose value 0
// means "the input was already valid, and the output conservatives are the
// input, bit for bit". Each face flag names the bound it hit, FLOORED for a
// lower and CEILED for an upper one, and the returned state lies on it.
constexpr unsigned flag_pol_atmosphere = 1u << 8;     // level 2 replaced the state by the atmosphere
constexpr unsigned flag_pol_nonfinite = 1u << 9;      // non-finite input, D <= 0 or B^2 < 0: no closest valid state
constexpr unsigned flag_pol_not_converged = 1u << 10; // the solve failed, but a valid state lies inside the range
constexpr unsigned flag_pol_rho_floored = 1u << 11;   // rho on rho_min: S lowered, D raised if below rho_min
constexpr unsigned flag_pol_rho_ceiled = 1u << 12;    // rho on rho_max: D lowered, rest mass removed
constexpr unsigned flag_pol_ye_floored = 1u << 13;    // Ye on the table's lower bound
constexpr unsigned flag_pol_ye_ceiled = 1u << 14;     // Ye on the table's upper bound
constexpr unsigned flag_pol_s_floored = 1u << 15;     // s on the physical window's minimum: tau raised
constexpr unsigned flag_pol_s_ceiled = 1u << 16;      // s on the physical window's maximum: tau lowered
constexpr unsigned flag_pol_w_ceiled = 1u << 17;      // w on w_cap: S lowered

// Either density face, either Ye face. Test with `flags & mask`, never `==`.
constexpr unsigned flag_pol_rho_clamped = flag_pol_rho_floored | flag_pol_rho_ceiled;
constexpr unsigned flag_pol_ye_clamped = flag_pol_ye_floored | flag_pol_ye_ceiled;

// Mask of every policy bit: `flags & flag_pol_any` answers "did the policy
// layer touch this point?".
constexpr unsigned flag_pol_any = flag_pol_atmosphere | flag_pol_nonfinite | flag_pol_not_converged |
                                  flag_pol_rho_floored | flag_pol_rho_ceiled | flag_pol_ye_floored |
                                  flag_pol_ye_ceiled | flag_pol_s_floored | flag_pol_s_ceiled | flag_pol_w_ceiled;

// Point flags describing the returned sound speed (1.2.0; bits 17/18 until
// 2.0.0). Like bits 0-5 they say what the EOS evaluation found: the returned
// EOSPoint::cs2 is the potential's own value and is never clamped (the
// con2prim Newton consumes it). signal_cs2() is the clamped value for
// characteristic speeds.
constexpr unsigned flag_cs2_acausal = 1u << 18;     // !(cs2 < 1): superluminal sound speed (or NaN)
constexpr unsigned flag_cs2_nonpositive = 1u << 19; // !(cs2 > 0): imaginary sound speed (or NaN)

// Either sound-speed flag: `flags & flag_cs2_out_of_range` answers "is the
// returned cs2 outside (0, 1)?".
constexpr unsigned flag_cs2_out_of_range = flag_cs2_acausal | flag_cs2_nonpositive;

// Coarse-grained outcome of an operation (evaluation, repair, ...). `ok` means
// nothing notable happened; `repaired` means the result is usable but some
// flag above was set or a value was adjusted; `fatal` means the result must
// not be trusted (e.g. a structural problem in the input).
enum class Status { ok, repaired, fatal };

// A quiet NaN, the "no value" of every optional real argument (a cold start's
// u_guess, s_guess, w_guess).
EEOS_HOST_DEVICE inline real nan_real() { return std::numeric_limits<real>::quiet_NaN(); }

// 2.0.0 (EntropyEOS.jl 2.0.0): the slack with which a face of the valid
// range is tested (core/state_policy.hpp), relative to the value for rho
// and w and to the window's width for s. Also widens the density box's top
// for con2prim's search, so that a state written onto that face solves again.
constexpr real kFaceSlack = real(1e-7);

} // namespace eeos
