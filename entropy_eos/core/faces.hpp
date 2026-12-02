// entropy_eos/core/faces.hpp
//
// 2.0.0 (ported from EntropyEOS.jl 2.0's src/core/faces.jl; CODE.md "State
// policy"): the solves behind the projection in con2prim_safe()
// (core/state_policy.hpp). Header-only device code, templated on the EOS.
//
// Each face of the valid range fixes one primitive and frees one
// conservative. What a set of active faces leaves to solve is one of three
// one-dimensional problems:
//
//   - along an entropy edge, s = s_edge(D/cosh w), find the w that keeps S;
//   - at fixed rho and w, find the s that keeps tau;
//   - at fixed rho, with w following S, find the s that keeps tau.
//
// Every one is a bracketed find whose bracket lies inside the valid range, so
// whatever iterate it stops at is a valid state on its face. Running out of
// iterations costs accuracy in the conservative the face keeps, never
// validity.

#pragma once

#include <cmath>

#include "entropy_eos/core/con2prim.hpp"
#include "entropy_eos/core/defs.hpp"
#include "entropy_eos/core/prim2con.hpp"

namespace eeos {

namespace detail {

// A state on one or more faces of the valid range, as a face solve leaves
// it. phi = tanh w - V is the momentum residual of the input S at this state:
// where S is freed, phi < 0 says the state carries less momentum than the
// input.
struct FaceState {
  real rho, s, w, u, phi;
  unsigned flags;
};

// The direction relative to B that the momentum (S_par, S_perp) gives a state
// of total enthalpy density z, and the speed it would need. A state built with
// this cos_vB has momentum parallel to the input, so a face that lowers S
// scales it rather than turning it.
EEOS_HOST_DEVICE inline void velocity_direction(real S_par, real S_perp, real B2, real z, real &cos_vB, real &V) {
  const real sp = c2p_is_finite(S_par) ? S_par : real(0);
  const real spp = c2p_is_finite(S_perp) ? std::fabs(S_perp) : real(0); // |S_perp|, as the residuals
  cos_vB = real(0);
  V = real(0);
  if (z > real(0) && c2p_is_finite(z)) {
    const real vp = sp / z;
    const real vq = spp / (z + B2);
    const real Vr = std::sqrt(vp * vp + vq * vq);
    if (c2p_is_finite(Vr) && Vr > real(0)) {
      cos_vB = aeval_clamp(vp / Vr, real(-1), real(1));
      V = Vr;
    }
  }
}

// The rapidity at which a state with rho*h = a carries the momentum
// (S_par, S_perp). Pure arithmetic. With y = sinh^2 w the momentum relation
// is y/(1+y) = (sig_par/(1+y))^2 + (sig_perp/(1+y+b))^2, sig = S/a, b =
// B^2/a; the difference of the two sides is increasing and concave in y, so
// the root is unique, and the bracket [0, y_hydro] guards the rounding.
EEOS_HOST_DEVICE inline real w_from_momentum(real a, real S_par, real S_perp, real B2) {
  const real sp = S_par / a;
  const real sq = c2p_is_finite(S_perp) ? std::fabs(S_perp) / a : real(0); // |S_perp|, as the residuals
  const real b = B2 / a;
  const real sig2 = sp * sp + sq * sq;
  if (!(c2p_is_finite(sig2) && sig2 > real(0))) return real(0);

  real lo = real(0);
  real hi = real(2) * sig2 / (real(1) + std::sqrt(real(1) + real(4) * sig2));
  real y = hi;
  for (int i = 0; i < kC2PSeedScalarIters; ++i) {
    const real q = real(1) + y;
    const real qb = q + b;
    const real rp = sp / q;
    const real rq = sq / qb;
    const real F = y / q - rp * rp - rq * rq;
    if (F > real(0)) {
      hi = y;
    } else {
      lo = y;
    }
    if (F == real(0)) break;
    const real dF = real(1) / (q * q) + real(2) * rp * rp / q + real(2) * rq * rq / qb;
    real y_next = y - F / dF;
    if (!(c2p_is_finite(y_next) && lo <= y_next && y_next <= hi)) y_next = real(0.5) * (lo + hi);
    if (y_next == y) break;
    y = y_next;
  }
  return std::asinh(std::sqrt(y > real(0) ? y : real(0)));
}

// --- Along an entropy edge -------------------------------------------------

// An edge of the physical window at rho, moved outward by `shift` times the
// window's width.
template <class EOS>
EEOS_HOST_DEVICE inline real edge_entropy(const EOS &eos, real rho, real ye, bool upper, real shift) {
  const SRange sr = eos.srange(rho, ye);
  const real d = shift * (sr.s_max - sr.s_min);
  return upper ? sr.s_max + d : sr.s_min - d;
}

// c2p_eval() on an entropy edge: at rapidity w, with s the edge of the
// physical window at the density D/cosh w actually written.
template <class EOS>
EEOS_HOST_DEVICE inline Residuals edge_residuals(const EOS &eos, real D, real tau, real ye, real S_par,
                                                 real S_perp, real B2, bool upper, real shift, real w,
                                                 real u_prev, real tau_floor_rel) {
  const real s = edge_entropy(eos, D / std::cosh(w), ye, upper, shift);
  return c2p_eval(eos, D, tau, ye, S_par, S_perp, B2, s, w, u_prev, tau_floor_rel);
}

// The face root find's variable: f1/cosh w = tanh w - V, which has f1's sign
// and roots but stays monotone where V > 1.
EEOS_HOST_DEVICE inline real edge_phi(const Residuals &r) { return r.f1 / r.coshw; }

EEOS_HOST_DEVICE inline Residuals nan_residuals() {
  Residuals r;
  const real n = nan_real();
  r.s = r.w = r.rho = r.coshw = n;
  r.pt = c2p_nan_out().eos;
  r.z = r.v_par = r.v_perp = r.V = r.f1 = r.f2 = n;
  r.df1_ds = r.df1_dw = r.df2_ds = r.df2_dw = n;
  return r;
}

// The two entropy edges evaluated at both ends of the valid rapidity
// interval [w_lo, w_hi]: the four evaluations the diagnosis decides from.
struct EdgeEnds {
  Residuals min_lo, min_hi, max_lo, max_hi;
};

EEOS_HOST_DEVICE inline EdgeEnds nan_edge_ends() {
  const Residuals r = nan_residuals();
  return EdgeEnds{r, r, r, r};
}

template <class EOS>
EEOS_HOST_DEVICE inline EdgeEnds edge_ends(const EOS &eos, real D, real tau, real ye, real S_par, real S_perp,
                                           real B2, real shift, real w_lo, real w_hi, real u,
                                           const Con2PrimOptions &opts) {
  // One call site in a loop rather than four: a GPU compiler inlines every
  // call, and each copy carries a whole EOS evaluation.
  EdgeEnds e = nan_edge_ends();
  for (int k = 0; k < 4; ++k) {
    const Residuals r = edge_residuals(eos, D, tau, ye, S_par, S_perp, B2, k >= 2, shift,
                                       (k % 2 == 0) ? w_lo : w_hi, u, opts.tau_floor_rel);
    if (k == 0) {
      e.min_lo = r;
    } else if (k == 1) {
      e.min_hi = r;
    } else if (k == 2) {
      e.max_lo = r;
    } else {
      e.max_hi = r;
    }
    u = r.pt.u_solved;
  }
  return e;
}

// The root of phi along an entropy edge between ra.w and rb.w, where
// phi(ra) <= 0 <= phi(rb): the state on the edge that keeps D and S. Illinois
// rather than Newton, because c2p_eval()'s Jacobian is taken at fixed s and
// the edge's s moves with w. Returns the iterate with the smallest |phi|;
// every iterate lies on the edge.
template <class EOS>
EEOS_HOST_DEVICE inline Residuals edge_root(const EOS &eos, real D, real tau, real ye, real S_par, real S_perp,
                                            real B2, bool upper, real shift, const Residuals &ra,
                                            const Residuals &rb, const Con2PrimOptions &opts) {
  real fa = edge_phi(ra);
  real fb = edge_phi(rb);
  Residuals best = std::fabs(fa) <= std::fabs(fb) ? ra : rb;
  real best_f = std::fabs(edge_phi(best));
  if (c2p_f1_converged(best, opts.tol)) return best;

  real a = ra.w, b = rb.w;
  real u = best.pt.u_solved;
  int side = 0;
  for (int it = 0; it < opts.max_iter_1d; ++it) {
    real w = fb != fa ? (a * fb - b * fa) / (fb - fa) : real(0.5) * (a + b);
    if (!(c2p_is_finite(w) && a < w && w < b)) w = real(0.5) * (a + b);
    if (!(a < w && w < b)) break;

    const Residuals r = edge_residuals(eos, D, tau, ye, S_par, S_perp, B2, upper, shift, w, u, opts.tau_floor_rel);
    const real f = edge_phi(r);
    u = r.pt.u_solved;
    if (std::fabs(f) < best_f) {
      best = r;
      best_f = std::fabs(f);
    }
    if (c2p_f1_converged(r, opts.tol)) return r;

    // Illinois: halve the stale side's value when the same side is kept twice.
    if (f < real(0)) {
      a = w;
      fa = f;
      if (side == -1) fb *= real(0.5);
      side = -1;
    } else {
      b = w;
      fb = f;
      if (side == 1) fa *= real(0.5);
      side = 1;
    }
  }
  return best;
}

// --- At a fixed density ----------------------------------------------------

// The state at (rho, s): its rapidity (w_fixed, or the one carrying the input
// momentum if free_w), the tau prim2con gives it with the input momentum's
// direction, and phi.
template <class EOS>
EEOS_HOST_DEVICE inline EOSPoint fixed_rho_point(const EOS &eos, real rho, real s, real ye, real w_fixed,
                                                 bool free_w, real S_par, real S_perp, real B2, real u, real &w_out,
                                                 real &tau_out, real &phi_out) {
  const EOSPoint pt = eos.evaluate(rho, s, ye, u);
  const real a = rho * pt.h;
  const real w = free_w ? w_from_momentum(a, S_par, S_perp, B2) : w_fixed;
  const real coshw = std::cosh(w);
  real cos_vB, V;
  velocity_direction(S_par, S_perp, B2, a * coshw * coshw, cos_vB, V);
  tau_out = prim2con_at(pt, rho, ye, w, B2, cos_vB).tau;
  w_out = w;
  phi_out = std::tanh(w) - V;
  return pt;
}

// The entropy at which a state of density rho has energy tau, searched in
// the physical window at rho. With free_w the rapidity follows the input
// momentum (S and tau kept, D freed: the rho_max face); otherwise it is
// w_fixed (tau kept, S freed: the w_cap and rho_min faces). If even the
// window's coldest state is too energetic, the result is on the s_min face as
// well, with tau raised, and flag_pol_s_floored; if even its hottest has too
// little energy, on the s_max face with flag_pol_s_ceiled. Otherwise an
// Illinois find to |dtau| <= tol*max(tau, tau_floor_rel*D) returns the
// iterate with the smallest residual.
template <class EOS>
EEOS_HOST_DEVICE inline FaceState s_solve_at_fixed_rho(const EOS &eos, real rho, real w_fixed, bool free_w,
                                                       real ye, real tau, real S_par, real S_perp, real B2, real u,
                                                       const Con2PrimOptions &opts) {
  const real D_ref = rho * std::cosh(w_fixed);
  const real denom = tau > opts.tau_floor_rel * D_ref ? tau : opts.tau_floor_rel * D_ref;
  const real tol = opts.tol;

  const SRange sr = eos.srange(rho, ye);
  real a = sr.s_min, b = sr.s_max;
  real ga = nan_real(), gb = nan_real();
  // NaN until an evaluation is finite.
  FaceState best{rho, nan_real(), w_fixed, u, nan_real(), 0u};
  real best_g = real(1) / real(0);
  int side = 0;
  // The two window ends, then the Illinois iterates, through one evaluation
  // site: a GPU compiler inlines every call.
  for (int k = 1; k <= opts.max_iter_1d + 2; ++k) {
    real s;
    if (k == 1) {
      s = a;
    } else if (k == 2) {
      s = b;
    } else {
      const real sk = gb != ga ? (a * gb - b * ga) / (gb - ga) : real(0.5) * (a + b);
      s = (c2p_is_finite(sk) && a < sk && sk < b) ? sk : real(0.5) * (a + b);
    }
    if (k > 2 && !(a < s && s < b)) break;

    real w, tm, phi;
    const EOSPoint pt = fixed_rho_point(eos, rho, s, ye, w_fixed, free_w, S_par, S_perp, B2, u, w, tm, phi);
    u = pt.u_solved;
    const real g = (tm - tau) / denom;
    const FaceState F{rho, s, w, u, phi, 0u};
    if (k == 1) {
      // Too energetic even at the window's coldest state: on the s_min face.
      if (g >= -tol) return FaceState{rho, s, w, u, phi, g > tol ? flag_pol_s_floored : 0u};
      ga = g;
    } else if (k == 2) {
      // Too little energy even at its hottest: on the s_max face.
      if (g <= tol) return FaceState{rho, s, w, u, phi, g < -tol ? flag_pol_s_ceiled : 0u};
      gb = g;
    }
    if (std::fabs(g) < best_g) {
      best = F;
      best_g = std::fabs(g);
    }
    if (k <= 2) continue;
    if (best_g <= tol) break;

    if (g < real(0)) {
      a = s;
      ga = g;
      if (side == -1) gb *= real(0.5);
      side = -1;
    } else {
      b = s;
      gb = g;
      if (side == 1) ga *= real(0.5);
      side = 1;
    }
  }
  return best;
}

// The faces that fix rho. With free_w, the rho_max face: S and tau kept, D
// lowered (the rapidity at fixed (rho, s) is pure arithmetic, since h is
// fixed). If that rapidity exceeds w_cap, the w_cap face is active too, and
// the state is re-solved at (rho, w_cap) with tau kept and S lowered, adding
// flag_pol_w_ceiled. Without free_w, the w_cap and rho_min faces.
template <class EOS>
EEOS_HOST_DEVICE inline FaceState face_solve(const EOS &eos, real rho, real w_fixed, bool free_w, real w_cap,
                                             real ye, real tau, real S_par, real S_perp, real B2, real u,
                                             const Con2PrimOptions &opts) {
  unsigned extra = 0u;
  FaceState F{rho, nan_real(), w_fixed, u, nan_real(), 0u};
  for (int pass = 0; pass < 2; ++pass) {
    F = s_solve_at_fixed_rho(eos, rho, w_fixed, free_w, ye, tau, S_par, S_perp, B2, u, opts);
    if (!(free_w && F.w > w_cap * (real(1) + kFaceSlack))) break;
    free_w = false;
    w_fixed = w_cap;
    u = F.u;
    extra = flag_pol_w_ceiled;
  }
  F.flags |= extra;
  return F;
}

} // namespace detail

} // namespace eeos
