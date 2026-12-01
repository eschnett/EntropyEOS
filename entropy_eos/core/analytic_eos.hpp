// entropy_eos/core/analytic_eos.hpp
//
// 2.0.0 (ported from EntropyEOS.jl 2.x; CODE.md "M5b"): closed-form
// equations of state -- a Gamma-law ideal gas, and a hybrid of a generalized
// piecewise polytrope with a thermal ideal-gas part -- behind the same
// interface as EntropyEOSView, so that prim2con(), con2prim() and the state
// policy (all templates over the EOS type) run the standard relativistic test
// problems (shock tubes at Gamma = 2, TOV stars on a polytrope) that no
// tabulated nuclear EOS can host.
//
// Both are closed-form potentials U(rho, s), so evaluate() needs no inner
// solve, no clamping and no extension: the formulas hold everywhere, and the
// box only decides which flags are set, and where con2prim's search ends.
// kappa = 1, so rho* = rho, and Ye enters only the bounds. The validating
// constructors live in host/analytic_eos.hpp (they may throw; these structs
// are POD and never do).
//
// THE EOS INTERFACE (what prim2con/con2prim/state_policy call; every EOS type
// provides these EEOS_HOST_DEVICE const members):
//   EOSPoint evaluate(rho*, s, Ye, u_guess)
//   SRange   srange(rho*, Ye), srange_extended(rho*, Ye)
//   EOSPoint entropy_from_energy(rho*, Ye, U, u_guess, n_iter, s_out&)
//   real     s_width_bound()          lower bound on the extended window's width (0: unknown)
//   real     logrho_lo(), logrho_hi() log10 of the physical density box, in rho*
//   real     ye_lo(), ye_hi()
//   real     kappa_value()

#pragma once

#include <cmath>

#include "entropy_eos/core/adapter_eval.hpp"
#include "entropy_eos/core/con2prim.hpp"
#include "entropy_eos/core/defs.hpp"

namespace eeos {

// The physical box shared by the analytic EOSs, with the entropy window's
// bracketing extension precomputed.
struct AnalyticBox {
  real rho_lo, rho_hi;
  real x_lo, x_hi; // log10(rho_lo), log10(rho_hi)
  real y_lo, y_hi;
  real s_min, s_max;
  real s_ext_lo, s_ext_hi; // srange_extended's window
};

namespace detail {

// log with C semantics: -Inf at zero, NaN below zero.
EEOS_HOST_DEVICE inline real an_log(real x) { return x < real(0) ? nan_real() : std::log(x); }

// Where the point lies relative to the box, with the table's flag meanings.
// Nothing here clamps.
EEOS_HOST_DEVICE inline unsigned an_box_flags(const AnalyticBox &b, real rho, real s) {
  unsigned flags = 0u;
  if (rho < b.rho_lo) flags |= flag_ext_rho_low;
  if (rho > b.rho_hi) flags |= flag_oob_rho_high;
  if (s < b.s_min) flags |= flag_ext_s_low;
  if (s > b.s_max) flags |= flag_ext_s_high;
  return flags;
}

// The derived quantities, by exactly the formulas the table uses.
EEOS_HOST_DEVICE inline EOSPoint an_point(real rho, real U, real U_rho, real U_s, real U_rhorho, real U_rhos,
                                          unsigned flags) {
  EOSPoint pt;
  pt.U = U;
  pt.U_rho = U_rho;
  pt.U_s = U_s;
  pt.U_rhorho = U_rhorho;
  pt.U_rhos = U_rhos;
  pt.That = U_s;
  pt.p = rho * rho * U_rho;
  pt.h = real(1) + U + pt.p / rho;
  pt.cs2 = (real(2) * rho * U_rho + rho * rho * U_rhorho) / pt.h;
  if (!(pt.cs2 < real(1))) flags |= flag_cs2_acausal;
  if (!(pt.cs2 > real(0))) flags |= flag_cs2_nonpositive;
  pt.T_F_MeV = nan_real(); // no table temperature
  pt.mu_tilde = real(0);   // dU/dYe vanishes identically
  pt.u_solved = nan_real();
  pt.iters = 0;
  pt.flags = flags;
  return pt;
}

} // namespace detail

// Members shared by the analytic EOSs (the box, the bounds, the windows).
struct AnalyticEOSBase {
  AnalyticBox box;

  // The entropy window the EOS was built with: the same at every density.
  EEOS_HOST_DEVICE SRange srange(real /*rho_star*/, real /*ye*/) const { return SRange{box.s_min, box.s_max}; }
  // Widened by a tenth of its width on each side, the low end kept positive
  // (the bracket scan's local ladder is multiplicative in s).
  EEOS_HOST_DEVICE SRange srange_extended(real /*rho_star*/, real /*ye*/) const {
    return SRange{box.s_ext_lo, box.s_ext_hi};
  }
  EEOS_HOST_DEVICE real s_width_bound() const { return real(0); }
  EEOS_HOST_DEVICE real logrho_lo() const { return box.x_lo; }
  EEOS_HOST_DEVICE real logrho_hi() const { return box.x_hi; }
  EEOS_HOST_DEVICE real ye_lo() const { return box.y_lo; }
  EEOS_HOST_DEVICE real ye_hi() const { return box.y_hi; }
  EEOS_HOST_DEVICE real kappa_value() const { return real(1); }
};

// The Gamma-law ideal gas as a potential in density and entropy:
//   K(s) = K_ref * exp((Gamma-1)(s - s_ref)),  U = K(s) rho^(Gamma-1)/(Gamma-1),
// so p = (Gamma-1) rho U, That = U_s = (Gamma-1) U = p/rho, h = 1 + Gamma U.
// Build with make_ideal_gas_eos() (host/analytic_eos.hpp).
struct IdealGasEOS : AnalyticEOSBase {
  real Gamma;
  real log_K_ref;
  real s_ref;

  EEOS_HOST_DEVICE EOSPoint evaluate(real rho, real s, real /*ye*/, real /*u_guess*/) const {
    const real g = Gamma - real(1);
    // One exp of a sum of logs, so that cgs parameters cannot overflow an
    // intermediate when U itself is representable.
    const real U = std::exp(log_K_ref + g * (s - s_ref + detail::an_log(rho))) / g;
    return detail::an_point(rho, U, g * U / rho, g * U, g * (g - real(1)) * U / (rho * rho),
                            g * g * U / rho, detail::an_box_flags(box, rho, s));
  }

  EEOS_HOST_DEVICE EOSPoint entropy_from_energy(real rho, real ye, real U, real u_guess, int n_iter,
                                                real &s_out) const {
    return detail::entropy_from_energy_generic(*this, rho, ye, U, u_guess, n_iter, s_out);
  }
};

// One piece of a generalized piecewise polytrope, p = K rho^Gamma + Lambda,
// stored scaled to a reference density rho_bar: K rho^(Gamma-1) =
// c (rho/rho_bar)^(Gamma-1).
struct GPPPiece {
  real rho_lo; // where the piece starts; 0 for the first
  real rho_bar;
  real c; // K rho_bar^(Gamma-1)
  real Gamma;
  real a;
  real Lambda;
};

constexpr int kHybridMaxPieces = 12;

// A cold generalized piecewise polytrope (O'Boyle, Markakis, Stergioulas &
// Read 2020, PRD 102, 083027) plus a thermal ideal gas:
//   U = U_cold(rho) + U_th(rho, s),  U_th = K_th(s) rho^(Gamma_th-1)/(Gamma_th-1)
// Piece i: p_cold = K_i rho^Gamma_i + Lambda_i, U_cold = K_i rho^(Gamma_i-1)/(Gamma_i-1)
// + a_i - Lambda_i/rho, with K, Lambda, a from continuity of p, eps AND
// dp/drho at each break, so cs2 is continuous (unlike the classic piecewise
// polytrope of Read et al. 2009, whose cs2 jumps would make con2prim's
// Jacobian discontinuous). Build with make_hybrid_eos().
struct HybridEOS : AnalyticEOSBase {
  GPPPiece pieces[kHybridMaxPieces];
  int n_pieces;
  real Gamma_th;
  real log_K_th_ref;
  real s_ref;

  EEOS_HOST_DEVICE EOSPoint evaluate(real rho, real s, real /*ye*/, real /*u_guess*/) const {
    // A NaN density matches no break, lands in the first piece and propagates.
    GPPPiece q = pieces[0];
    for (int i = 1; i < n_pieces; ++i) {
      if (rho >= pieces[i].rho_lo) q = pieces[i];
    }
    // Cold part; exp(-Inf) = 0 covers rho = 0.
    const real k = q.c * std::exp((q.Gamma - real(1)) * detail::an_log(rho / q.rho_bar));
    const real U_cold = k / (q.Gamma - real(1)) + q.a - q.Lambda / rho;
    const real U_cold_rho = k / rho + q.Lambda / (rho * rho);
    const real U_cold_rhorho = (q.Gamma - real(2)) * k / (rho * rho) - real(2) * q.Lambda / (rho * rho * rho);
    // Thermal part, as for the ideal gas.
    const real g = Gamma_th - real(1);
    const real U_th = std::exp(log_K_th_ref + g * (s - s_ref + detail::an_log(rho))) / g;
    return detail::an_point(rho, U_cold + U_th, U_cold_rho + g * U_th / rho, g * U_th,
                            U_cold_rhorho + g * (g - real(1)) * U_th / (rho * rho), g * g * U_th / rho,
                            detail::an_box_flags(box, rho, s));
  }

  EEOS_HOST_DEVICE EOSPoint entropy_from_energy(real rho, real ye, real U, real u_guess, int n_iter,
                                                real &s_out) const {
    return detail::entropy_from_energy_generic(*this, rho, ye, U, u_guess, n_iter, s_out);
  }
};

} // namespace eeos
