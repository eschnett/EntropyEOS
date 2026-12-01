// entropy_eos/core/free_energy_eval.hpp
//
// 2.0.0 (HANDOFF-EntropyEOS-cpp.md WP3; design note eos-free-energy.md;
// CODE.md "M5d"): the one-field table representation. Where EntropyEOSView
// fits two fields -- the entropy sigma and L = log10(eps + shift) -- this
// view fits ONE, the free energy
//
//     Phi(x, u, y) = eps_hat - That*sigma,      That = conv_t*10^u,
//
// at the table's nodes (cubic not-a-knot B-spline on the same knots), and
// derives everything from it. Opt-in: build with build_free_energy_eos()
// (host/free_energy_build.hpp); the two-field view stays the default.
// Header-only device code with the same EOS interface as EntropyEOSView
// (core/analytic_eos.hpp lists it), so prim2con, con2prim and the state
// policy run on it unchanged.
//
// INSIDE THE BOX (eos-free-energy.md S2). With lambda = ln 10, i_rho =
// 1/(lambda rho*), i_T = 1/(lambda That):
//   sigma_Phi = -Phi_u/(lambda That),  d sigma_Phi/du = -(Phi_uu - lambda Phi_u)/(lambda That)
// The T-solve finds u with sigma_Phi(u) = s (the same safeguarded solve_u(),
// lazy ends, pencil and seed as the two-field view). Then
//   U      = (1 + Phi + That s)/kappa - 1      (= (1 + Phi - Phi_u/lambda)/kappa - 1)
//   U_s    = That/kappa                       (> 0 by construction)
//   U_rho  = Phi_rho/kappa,  Phi_rho = Phi_x i_rho
//   U_rhorho = (Phi_rhorho - Phi_rhoT^2/Phi_TT)/kappa
//   U_rhos = -Phi_rhoT/(kappa Phi_TT),  mu_tilde = Phi_y/kappa
// with Phi_rhorho = (Phi_xx - lambda Phi_x) i_rho^2, Phi_TT = (Phi_uu -
// lambda Phi_u) i_T^2, Phi_rhoT = Phi_xu i_rho i_T. Only second derivatives
// of Phi appear: the third derivatives that a free-energy fit fed through
// the two-field chain rule would need cancel identically, so U is C^2
// wherever Phi is, and a cubic spline suffices (correcting
// eos-adapter-F-to-U.md S9.4's "quintic" claim).
//
// OUTSIDE THE BOX (eos-free-energy.md S3, a design of this port). The view
// takes ONE seam sample of Phi with third derivatives (bspline_eval3_d3,
// one-sided from inside the box) and DERIVES from it the seam samples of the
// two fields the adapter's tail machinery was built for:
//   sigma = -Phi_u/(lambda That),  eps_hat = Phi - Phi_u/lambda,  L = log10((eps_hat + shift_hat)/inv_c2)
// with their first and second derivatives along x and u. It then runs the
// unchanged M2d-2/M3g/M3i/M3k tails (log-sigma u-high, causal cap and ratio
// lock on L, log-sigma x-low, slope floors) and the two-field chain rule
// (detail::two_field_point). Because that chain rule, fed sigma = -Phi_T and
// eps = Phi - T Phi_T, reproduces the in-box formulas exactly, U and its
// derivatives are continuous across every seam (to rounding), and every
// guarantee of the two-field tails -- sigma increasing in u, the causal cap
// on the u-high tail -- carries over unchanged.

#pragma once

#include <cmath>

#include "entropy_eos/core/adapter_eval.hpp"
#include "entropy_eos/core/bspline_eval.hpp"
#include "entropy_eos/core/defs.hpp"

namespace eeos {

struct FreeEnergyEOSView;

namespace detail {

// sigma_Phi and its u-derivative from Phi_u, Phi_uu at That.
EEOS_HOST_DEVICE inline SolveFU fe_sigma(real fu, real fuu, real That) {
  const real A = real(-1) / (kLn10 * That);
  return SolveFU{A * fu, A * (fuu - kLn10 * fu)};
}

// The pencil's entropy for the free-energy view: sigma_Phi from the pencil's
// (Phi, Phi_u, Phi_uu).
struct PencilPhiSigma {
  real conv_t;
  EEOS_HOST_DEVICE SolveFU operator()(const Track1D &t, real u) const {
    return fe_sigma(t.f1, t.f2, conv_t * std::pow(real(10), u));
  }
};

// The derived seam samples of sigma and L from one Phi sample with third
// derivatives at (x_seam, u_seam) (module header, "OUTSIDE THE BOX").
EEOS_HOST_DEVICE inline void fe_derive_seam(const BsplineEval3D3 &e, real That, real shift_hat, real inv_c2,
                                            BsplineEval3 &sig, BsplineEval3 &L) {
  const real lam = kLn10;
  const real A = real(-1) / (lam * That);
  sig.f = A * e.fu;
  sig.fx = A * e.fxu;
  sig.fy = A * e.fyu;
  sig.fu = A * (e.fuu - lam * e.fu);
  sig.fxx = A * e.fxxu;
  sig.fxu = A * (e.fxuu - lam * e.fxu);
  sig.fuu = A * (e.fuuu - real(2) * lam * e.fuu + lam * lam * e.fu);

  const real il = real(1) / lam;
  const real ep = e.f - e.fu * il; // eps_hat
  const real ep_x = e.fx - e.fxu * il;
  const real ep_u = e.fu - e.fuu * il;
  const real ep_y = e.fy - e.fyu * il;
  const real ep_xx = e.fxx - e.fxxu * il;
  const real ep_xu = e.fxu - e.fxuu * il;
  const real ep_uu = e.fuu - e.fuuu * il;
  const real E = ep + shift_hat;
  const real iE = real(1) / (lam * E);
  L.f = std::log10(E / inv_c2);
  L.fx = ep_x * iE;
  L.fu = ep_u * iE;
  L.fy = ep_y * iE;
  L.fxx = ep_xx * iE - lam * L.fx * L.fx;
  L.fxu = ep_xu * iE - lam * L.fx * L.fu;
  L.fuu = ep_uu * iE - lam * L.fu * L.fu;
}

} // namespace detail

// Device-portable POD view of a built FreeEnergyEOS (host/free_energy_build.hpp).
// Field meanings as in EntropyEOSView; `phi` replaces `sigma` and `L`, and
// its x0 carries the kappa density shift.
struct FreeEnergyEOSView {
  BsplineView3 phi; // Phi = eps_hat - That*sigma on (x*, u, y)

  real kappa, shift_hat, conv_t, inv_c2;
  real x_lo, x_hi, u_lo, u_hi, y_lo, y_hi;
  real x_ext_lo, x_ext_hi, u_ext_lo, u_ext_hi;
  real ext_slope_floor_sigma, ext_slope_floor_L;
  real cs2_ext_cap;
  int max_iter;

  SeedView seed;
  real s_width_min;
  int use_pencil;
  unsigned long long fingerprint;

  // --- the EOS interface ----------------------------------------------------
  EEOS_HOST_DEVICE EOSPoint evaluate(real rho_star, real s, real ye, real u_guess) const {
    SRange w;
    return evaluate_solved(rho_star, s, ye, u_guess, false, w);
  }
  EEOS_HOST_DEVICE EOSPoint evaluate_windowed(real rho_star, real s, real ye, real u_guess, SRange &window) const {
    return evaluate_solved(rho_star, s, ye, u_guess, true, window);
  }
  EEOS_HOST_DEVICE EOSPoint evaluate_solved(real rho_star, real s, real ye, real u_guess, bool need_window,
                                            SRange &window) const;
  EEOS_HOST_DEVICE EOSPoint entropy_from_energy(real rho_star, real ye, real U, real u_guess, int n_iter,
                                                real &s_out) const;
  EEOS_HOST_DEVICE SRange srange(real rho_star, real ye) const;
  EEOS_HOST_DEVICE SRange srange_extended(real rho_star, real ye) const;
  EEOS_HOST_DEVICE real s_width_bound() const { return s_width_min; }
  EEOS_HOST_DEVICE real kappa_value() const { return kappa; }
  EEOS_HOST_DEVICE real logrho_lo() const { return x_lo; }
  EEOS_HOST_DEVICE real logrho_hi() const { return x_hi; }
  EEOS_HOST_DEVICE real ye_lo() const { return y_lo; }
  EEOS_HOST_DEVICE real ye_hi() const { return y_hi; }

  // --- the pieces -----------------------------------------------------------
  EEOS_HOST_DEVICE unsigned locate(real rho_star, real ye, real &x_use, real &y) const;
  EEOS_HOST_DEVICE EOSPoint eval_at(real x_use, real u, real y, unsigned flags, int iters) const;
  // The extended sigma_Phi at (rho*, u, Ye) (as EntropyEOSView::sigma_extended).
  EEOS_HOST_DEVICE real sigma_extended(real rho_star, real u, real ye) const;

  EEOS_HOST_DEVICE const BsplineView3 &grid() const { return phi; }

  // M3g audit hook, as EntropyEOSView::u_high_tail_info(), from the derived
  // seam samples at (x clamped to the box, u_hi).
  EEOS_HOST_DEVICE UHighTailInfo u_high_tail_info(real rho_star, real ye) const {
    const real xs = detail::aeval_clamp(std::log10(rho_star), x_lo, x_hi);
    const real y = detail::aeval_clamp(ye, y_lo, y_hi);
    BsplineEval3 sb, Lb;
    detail::fe_derive_seam(bspline_eval3_d3(phi, xs, u_hi, y), That(u_hi), shift_hat, inv_c2, sb, Lb);
    UHighTailInfo info;
    info.alpha = detail::aeval_sigma_u_high_from(sb, phi.hu, ext_slope_floor_sigma).alpha;
    info.b_cap = info.alpha > real(0) ? (real(1) + cs2_ext_cap) * info.alpha : real(0);
    const detail::Track1D t =
        detail::aeval_floor_slope(detail::Track1D{Lb.f, Lb.fu, Lb.fuu}, real(1), phi.hu, ext_slope_floor_L);
    info.m_L_raw = detail::aeval_phase2_slope(t, real(1), phi.hu);
    info.m_L_cap =
        info.b_cap > real(0) ? detail::aeval_L_slope_cap(Lb.f, info.b_cap, shift_hat, inv_c2) : real(0);
    const real E = std::pow(real(10), Lb.f) * inv_c2;
    const real eps = E - shift_hat;
    info.b_raw = eps > real(0) ? detail::kLn10 * info.m_L_raw * E / eps : real(0);
    info.floor_wins = info.m_L_cap > real(0) && ext_slope_floor_L > real(0) && info.m_L_cap < ext_slope_floor_L;
    const real hi = info.floor_wins ? ext_slope_floor_L : info.m_L_cap;
    info.clamped = info.m_L_cap > real(0) && info.m_L_raw > hi;
    return info;
  }

  EEOS_HOST_DEVICE bool inside(real x, real u) const { return x >= x_lo && x <= x_hi && u >= u_lo && u <= u_hi; }
  EEOS_HOST_DEVICE real That(real u) const { return conv_t * std::pow(real(10), u); }

  EEOS_HOST_DEVICE detail::ExtSpec sigma_ext_spec() const {
    return detail::ExtSpec{x_lo, x_hi, u_lo, u_hi, x_ext_lo, ext_slope_floor_sigma, true, true, real(0), shift_hat,
                           inv_c2};
  }
  EEOS_HOST_DEVICE detail::ExtSpec L_ext_spec(real b_cap, detail::SigmaUHigh lock) const {
    return detail::ExtSpec{x_lo,      x_hi,      u_lo,       u_hi,       x_ext_lo,   ext_slope_floor_L,
                           false,     false,     b_cap,      shift_hat,  inv_c2,     lock.alpha,
                           lock.g_xu, lock.g_x,  lock.g_xx,  lock.alpha > real(0) ? cs2_ext_cap : real(0)};
  }

  // The derived extended samples of sigma and (if want_L) L at a point of
  // the extended box outside the physical box (module header).
  EEOS_HOST_DEVICE void ext_samples(real x, real u, real y, bool want_L, BsplineEval3 &sig, BsplineEval3 &L) const {
    const real xs = detail::aeval_clamp(x, x_lo, x_hi);
    const real us = detail::aeval_clamp(u, u_lo, u_hi);
    const BsplineEval3D3 e = bspline_eval3_d3(phi, xs, us, y);
    BsplineEval3 sb, Lb;
    detail::fe_derive_seam(e, That(us), shift_hat, inv_c2, sb, Lb);
    sig = detail::aeval_extend_from_seam(sb, phi.hx, phi.hu, x, u, sigma_ext_spec());
    if (!want_L) return;
    // Above u_hi, L's tail is held to the causal cap measured against
    // sigma's log-tail growth at the same seam, and its secondary track is
    // locked (M3g, M3k): `sb` is that seam sample.
    detail::SigmaUHigh sh{real(0), real(0), real(0), real(0)};
    if (u > u_hi) sh = detail::aeval_sigma_u_high_from(sb, phi.hu, ext_slope_floor_sigma);
    const real b_cap = sh.alpha > real(0) ? (real(1) + cs2_ext_cap) * sh.alpha : real(0);
    L = detail::aeval_extend_from_seam(Lb, phi.hx, phi.hu, x, u, L_ext_spec(b_cap, sh));
  }

  // sigma_Phi and its u-derivative anywhere in the extended box.
  EEOS_HOST_DEVICE detail::SolveFU sigma_fu(real x, real u, real y) const {
    if (inside(x, u)) {
      const BsplineEval3 e = bspline_eval3(phi, x, u, y);
      return detail::fe_sigma(e.fu, e.fuu, That(u));
    }
    BsplineEval3 sig, L;
    ext_samples(x, u, y, false, sig, L);
    return detail::SolveFU{sig.f, sig.fu};
  }

  // L = log10(eps_cgs + shift_cgs) and its u-derivative anywhere in the
  // extended box (entropy_from_energy's field).
  EEOS_HOST_DEVICE detail::SolveFU L_fu(real x, real u, real y) const {
    if (inside(x, u)) {
      const BsplineEval3 e = bspline_eval3(phi, x, u, y);
      const real E = e.f - e.fu / detail::kLn10 + shift_hat;
      return detail::SolveFU{std::log10(E / inv_c2), (e.fu - e.fuu / detail::kLn10) / (detail::kLn10 * E)};
    }
    BsplineEval3 sig, L;
    ext_samples(x, u, y, true, sig, L);
    return detail::SolveFU{L.f, L.fu};
  }
};

namespace detail {

struct PhiSigmaSampler {
  const FreeEnergyEOSView *v;
  real x, y;
  EEOS_HOST_DEVICE SolveFU operator()(real u) const { return v->sigma_fu(x, u, y); }
};

struct PhiLSampler {
  const FreeEnergyEOSView *v;
  real x, y;
  EEOS_HOST_DEVICE SolveFU operator()(real u) const { return v->L_fu(x, u, y); }
};

} // namespace detail

EEOS_HOST_DEVICE inline unsigned FreeEnergyEOSView::locate(real rho_star, real ye, real &x_use, real &y) const {
  unsigned flags = 0u;
  const real x = std::log10(rho_star);
  if (x < x_lo) {
    flags |= flag_ext_rho_low;
    x_use = x < x_ext_lo ? x_ext_lo : x;
  } else if (x > x_hi) {
    flags |= flag_oob_rho_high;
    x_use = x > x_ext_hi ? x_ext_hi : x;
  } else {
    x_use = x;
  }
  y = ye;
  if (y < y_lo) {
    y = y_lo;
    flags |= flag_clamp_ye;
  } else if (y > y_hi) {
    y = y_hi;
    flags |= flag_clamp_ye;
  }
  return flags;
}

EEOS_HOST_DEVICE inline EOSPoint FreeEnergyEOSView::evaluate_solved(real rho_star, real s, real ye, real u_guess,
                                                                    bool need_window, SRange &window) const {
  real x_use, y;
  unsigned flags = locate(rho_star, ye, x_use, y);
  const real u_start = detail::aeval_is_nan(u_guess) ? seed_u(seed, x_use, y, s) : u_guess;

  if (use_pencil != 0 && !need_window && !detail::aeval_is_nan(u_start) && x_use >= x_lo && x_use <= x_hi) {
    const detail::Pencil pc = detail::pencil_make(phi, x_use, y, u_start);
    real u;
    int iters;
    if (detail::pencil_solve(pc, detail::PencilPhiSigma{conv_t}, s, u_start, u, iters)) {
      window = SRange{nan_real(), nan_real()};
      return eval_at(x_use, u, y, detail::aeval_landing_flags(u, u_lo, u_hi, flags, true), iters);
    }
  }

  const detail::PhiSigmaSampler smp{this, x_use, y};
  const detail::USolve r = detail::solve_u(smp, s, u_ext_lo, u_ext_hi, u_start, max_iter, need_window);
  window = SRange{r.f_lo, r.f_hi};
  flags = detail::aeval_landing_flags(r.u, u_lo, u_hi, flags, r.converged);
  return eval_at(x_use, r.u, y, flags, r.iters);
}

EEOS_HOST_DEVICE inline EOSPoint FreeEnergyEOSView::entropy_from_energy(real rho_star, real ye, real U, real u_guess,
                                                                        int /*n_iter*/, real &s_out) const {
  real x_use, y;
  unsigned flags = locate(rho_star, ye, x_use, y);
  const real E_target = (kappa * (real(1) + U) - real(1) + shift_hat) / inv_c2;
  real u = u_ext_lo;
  int iters = 0;
  bool converged = true;
  if (E_target > real(0)) {
    const detail::PhiLSampler smp{this, x_use, y};
    const detail::USolve r = detail::solve_u(smp, std::log10(E_target), u_ext_lo, u_ext_hi, u_guess, max_iter, true);
    u = r.u;
    iters = r.iters;
    converged = r.converged;
  }
  flags = detail::aeval_landing_flags(u, u_lo, u_hi, flags, converged);
  s_out = sigma_fu(x_use, u, y).f;
  return eval_at(x_use, u, y, flags, iters);
}

EEOS_HOST_DEVICE inline SRange FreeEnergyEOSView::srange(real rho_star, real ye) const {
  const real x = detail::aeval_clamp(std::log10(rho_star), x_lo, x_hi);
  const real y = detail::aeval_clamp(ye, y_lo, y_hi);
  return SRange{sigma_fu(x, u_lo, y).f, sigma_fu(x, u_hi, y).f};
}

EEOS_HOST_DEVICE inline SRange FreeEnergyEOSView::srange_extended(real rho_star, real ye) const {
  const real x = detail::aeval_clamp(std::log10(rho_star), x_ext_lo, x_ext_hi);
  const real y = detail::aeval_clamp(ye, y_lo, y_hi);
  return SRange{sigma_fu(x, u_ext_lo, y).f, sigma_fu(x, u_ext_hi, y).f};
}

EEOS_HOST_DEVICE inline real FreeEnergyEOSView::sigma_extended(real rho_star, real u, real ye) const {
  const real x = detail::aeval_clamp(std::log10(rho_star), x_ext_lo, x_ext_hi);
  const real y = detail::aeval_clamp(ye, y_lo, y_hi);
  return sigma_fu(x, detail::aeval_clamp(u, u_ext_lo, u_ext_hi), y).f;
}

EEOS_HOST_DEVICE inline EOSPoint FreeEnergyEOSView::eval_at(real x_use, real u, real y, unsigned flags,
                                                            int iters) const {
  if (!inside(x_use, u)) {
    BsplineEval3 sig, L;
    ext_samples(x_use, u, y, true, sig, L);
    return detail::two_field_point(sig, L, x_use, u, kappa, shift_hat, conv_t, inv_c2, flags, iters);
  }
  const real lam = detail::kLn10;
  const BsplineEval3 e = bspline_eval3(phi, x_use, u, y);
  const real rho = std::pow(real(10), x_use);
  const real Th = That(u);
  const real irho = real(1) / (lam * rho);
  const real iT = real(1) / (lam * Th);
  const real Phi_rho = e.fx * irho;
  const real Phi_rhorho = (e.fxx - lam * e.fx) * irho * irho;
  const real Phi_TT = (e.fuu - lam * e.fu) * iT * iT;
  const real Phi_rhoT = e.fxu * irho * iT;

  EOSPoint pt;
  pt.U = (real(1) + e.f - e.fu / lam) / kappa - real(1);
  pt.U_s = Th / kappa;
  pt.U_rho = Phi_rho / kappa;
  pt.U_rhorho = (Phi_rhorho - Phi_rhoT * Phi_rhoT / Phi_TT) / kappa;
  pt.U_rhos = -Phi_rhoT / (kappa * Phi_TT);
  pt.That = pt.U_s;
  pt.p = rho * rho * pt.U_rho;
  pt.h = real(1) + pt.U + pt.p / rho;
  pt.cs2 = (real(2) * rho * pt.U_rho + rho * rho * pt.U_rhorho) / pt.h;
  if (!(pt.cs2 < real(1))) flags |= flag_cs2_acausal;
  if (!(pt.cs2 > real(0))) flags |= flag_cs2_nonpositive;
  pt.T_F_MeV = std::pow(real(10), u);
  pt.mu_tilde = e.fy / kappa;
  pt.u_solved = u;
  pt.iters = iters;
  pt.flags = flags;
  return pt;
}

} // namespace eeos
