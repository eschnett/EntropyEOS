// entropy_eos/core/con2prim.hpp
//
// M3a entropy/rapidity con2prim (con2prim-entropy-rapidity.md SS6-9):
// recovers the primitive state (rho, s, Ye, w) from the scalar conservative
// state (D, tau, D_Y, S_par, S_perp, B^2) produced by prim2con.hpp. Header-
// only, device-ready (see CODE.md "Layout"): no STL containers, no
// exceptions, no allocation, every function EEOS_HOST_DEVICE.
//
// Algorithm (design doc SS6-9, restated with this file's implementation
// decisions):
//   1. Ye = D_Y/D (exact, S4). Trial (s,w): caller-supplied guesses if
//      finite, else cold-start seeds (S6) -- see con2prim()'s doc comment;
//      these are documented as *just seeds*, the safeguards below do the
//      real work.
//   2. Per iterate (s,w): rho = D/cosh(w); one EOS call (warm-started by
//      threading u_solved between iterations); z, v_par, v_perp, V; the
//      two residuals f1 (S7 momentum) and f2 (S7 cancellation-free energy,
//      normalized by max(tau, tau_floor_rel*D)) -- see detail::c2p_eval().
//   3. Jacobian assembled by the chain rule from the S8 pieces (z_w, z_s,
//      p_w, p_s, dv_par/d*, dv_perp/d*) -- see detail::c2p_eval()'s second
//      half; the V*dV/d* product form sidesteps the V->0 special case (S8),
//      dividing by V only where the numerator is already O(V^2).
//   4. Damped 2x2 Newton (S7-8): solve, limit the step (|dw| <= 1,
//      |ds| <= 0.25*extended-span), clamp w >= 0 -- see con2prim(), including
//      why an initial backtracking-on-non-decrease scheme was measured to be
//      net harmful and replaced by unconditional clamped steps. The loop also
//      remembers its best-so-far iterate (M3h item 7) and hands THAT, not its
//      last, to step 5.
//   5. S9 nested fallback when Newton fails to converge within
//      max_iter_newton (including a non-finite/singular step): a bracketed
//      safeguarded 1D Newton/bisection inner solve of f1(w;s)=0 (S9's
//      strict-monotonicity proof), nested inside a bracketed safeguarded
//      1D secant/bisection outer solve of g(s) = f2(s, w*(s)) -- see
//      detail::c2p_inner_solve_w() and con2prim()'s fallback section, plus
//      the bracket-collapse/stagnation/precision-polish safeguards for the
//      double-precision floor the outer bisection runs into for large |s|.
//      failed_no_bracket when the scan below finds no sign change anywhere
//      (S11: the caller's invalid-state policy); failed_max_iter when the
//      outer solve exhausts its budget without meeting both tolerances.
//
//      TOLERANCE SEMANTICS (M3h; see item 7 and Con2PrimOptions::tol).
//      "Both tolerances", here and at every convergence test in this file,
//      means the two NORMALIZED residuals:
//        |f1|/cosh(w) = |tanh(w) - V| <= tol     and     |f2| <= tol.
//      f2 is normalized already (by max(tau, tau_floor_rel*D)); f1 is
//      O(cosh w) by construction, so it is the comparison -- never f1 itself,
//      and never the Jacobian rows -- that carries the 1/cosh(w). The Newton
//      and secant steps are invariant under row scaling, so nothing else in
//      the algorithm changes.
//
//      M3c bracket scan (measured on real tables -- LS220/SRO, --states
//      4000: warm n_failed_no_bracket ~0.5%, but the seed-independent COLD
//      pass -- which always exercises this fallback -- saw ~37% failed;
//      diagnosis below). The old bracket was the union of srange_extended
//      at rho=D (w=0) and rho=D/cosh(w_max) (w=w_max), checked ONLY at its
//      two endpoints. Measured root cause (confirmed, not assumed -- e.g. a
//      reproduced LS220 state at rho=5784 g/cc, T=232 MeV, w=5.74): that
//      union can span 10+ orders of magnitude in s (entropy per baryon
//      blows up at the low-density end), while g's sign-changing region can
//      occupy a sub-percent-wide window inside it (measured: bracket
//      [0.3, 4.9e13], root's sign flip confined to [1.10e12, 1.24e12] --
//      about a millionth of the bracket) -- exactly the task spec's
//      "non-monotone g / hidden root between same-sign endpoints"
//      hypothesis, verified. Fix (detail::c2p_bracket_scan()): scan
//      Con2PrimOptions::bracket_scan candidate s-values -- the two extended
//      and two physical srange endpoints (a global safety net), plus
//      interior points split between a GLOBAL half (uniform in s across
//      the physical range, which alone finds any single monotone root
//      regardless of how good the incoming iterate is -- needed because a
//      pure-fallback call's "incoming iterate" is just the crude cold seed,
//      not a near-converged Newton position) and a LOCAL half (a dense
//      window centered on the incoming s, sized to its own local srange --
//      the part that actually resolves the sub-percent-wide real-table
//      features above, when the incoming iterate IS a good one, e.g. a
//      warm-started Newton that stalled on a near-singular Jacobian rather
//      than a bad guess -- see the "S7-8 damped 2x2 Newton" comment below).
//      Verified on the reproduced state above: this scan finds a sign
//      change (a genuine root of f1=f2=0, though not necessarily the
//      SAME root that generated the test conservative state -- S9's
//      uniqueness is not proven, and con2prim_audit.hpp's own round-trip
//      logic already accounts for landing on an alternate root of the same
//      conservative state). See c2p_bracket_scan()'s own doc comment for
//      the earlier (reverted) single-percentile-track design and why it
//      regressed the cold/forced-fallback case.
//
//   6. M3d B^2-AWARE COLD SEED (detail::c2p_cold_seed(), used by con2prim()
//      whenever a guess is absent). The M3c crude seed (tanh w0 =
//      |S|/(tau+D+p0)) is B^2-BLIND: S_perp = (z+B^2)*v_perp (S5) inflates
//      |S| independently of the actual velocity, so for a strongly
//      magnetized state w0 comes out far too large, rho0 = D/cosh(w0) far
//      too small, and s0 = mid-srange(rho0) lands in the wrong basin --
//      after which even the M3c scan's LOCAL half is anchored in the wrong
//      place. Measured cost of that blindness (--level con2prim, --states
//      4000): ~1/3 of COLD calls failed on both real tables (LS220 143/400,
//      SRO 131/400), concentrated in the magnetized states, while WARM calls
//      (98.8% Newton) were unaffected. The M3d seed replaces it with a
//      fixed-cost block iteration in which every step is an EXACT S4/S5/S7
//      relation and the only lagged quantity is the pressure -- see
//      c2p_cold_seed()'s own doc comment for the four ingredients (the
//      solved magnetic energy relation, the exact momentum projection, the
//      tau-identity energy estimate, and the provably-cannot-fail monotone
//      s-recovery), the measurements that set its two tunables, and the two
//      alternative closures that were implemented and measured worse.
//      Measured result (--states 4000, i.e. 400 cold states): cold
//      failed_total 143 -> 0 (LS220) and 131 -> 0 (SRO), against WARM
//      failed_totals of 7 and 13 that are BIT-IDENTICAL to pre-M3d (same
//      counts, same round-trip and prim-space quantiles to every digit --
//      a fully warm call never touches the seed), and cold throughput up
//      ~9x (8.3e3 -> 8.0e4 solves/s LS220, 7.8e3 -> 6.2e4 SRO): the seed's
//      ~20 EOS evaluations are far cheaper than the 17-point bracket scan
//      (17 full inner w-solves) it now usually avoids entirely. The cold
//      iteration histogram moves with it -- LS220 median total iterations
//      7 -> 4, and the >30-iteration tail (85 states, 27 of them at the
//      63-iteration histogram cap) disappears.
//
//      At 10x statistics (--states 40000: 40000 warm, 4000 cold) the
//      residual failure RATES are cold 0.45% vs warm 0.22% (LS220) and
//      cold 0.80% vs warm 0.41% (SRO) -- within 2x on both tables, and the
//      remaining states are the hot-edge/acausal-corner tail that BOTH
//      passes share (open item (ii)), not a seed deficiency. Pre-M3d the
//      same ratio was ~200x.
//
//   7. M3h CLASS-B SOLVER HARDENING (CODE.md "M3h empirical findings"), three
//      changes that between them take the residual failure tail from
//      31 warm + 8 cold (LS220) and 82 + 15 (SRO) per 40k warm / 4k cold
//      audit states to 1 + 0 and 0 + 1:
//        (a) RELATIVE f1 CONVERGENCE TESTS -- detail::c2p_f1_converged(),
//            used by c2p_inner_solve_w()'s loop, con2prim()'s Newton test and
//            its final acceptance; detail::c2p_scaled_norm() for the
//            precision polish's improvement test and the best-iterate
//            tracking. This is the one that moves the numbers: the dominant
//            failure class was states with |f2| ~ 1e-14 and |f1| ~ 2e-12 at
//            w ~ 6, i.e. |tanh w - V| ~ 1e-14 -- converged, and rejected only
//            by a mis-scaled comparison. See c2p_f1_converged()'s own
//            comment.
//        (b) GEOMETRIC RELATIVE LOCAL SCAN WINDOW -- c2p_bracket_scan()'s
//            LOCAL half is now a ladder of relative offsets from the anchor
//            rather than a linear window sized to a physical srange span that
//            can be 5e4 times the anchor itself. MEASURED NEUTRAL on both
//            real tables once (a) and (c) are in place (the states that
//            depended on the scan are gone), and measurably better on the
//            geometry that motivated it (tests/test_con2prim.cpp test 10).
//        (c) BEST-ITERATE HANDOFF -- con2prim()'s Newton loop tracks its
//            minimum scaled-norm iterate and uses it as the fallback's scan
//            anchor and warm start, and every failure exit reports a state no
//            worse than it. Exit-state bookkeeping only: one Residuals copy,
//            no extra EOS evaluations, the unconditional-clamped-step design
//            of item 4 untouched.
//      What did NOT change: the defaults (tol 1e-12, max_iter_newton 30,
//      max_iter_1d 60, bracket_scan 17), the M3d cold seed, the residuals,
//      the Jacobian, and the steps. Warm Newton solves whose trajectory never
//      touches a changed comparison are bit-identical.

#pragma once

#include <cmath>

#include "entropy_eos/core/adapter_eval.hpp"
#include "entropy_eos/core/defs.hpp"
#include "entropy_eos/core/prim2con.hpp"

namespace eeos {

// S_par is signed (the momentum along B); S_perp is the magnitude of the
// momentum across B, and a negative value is read as |S_perp| throughout.
struct Con2PrimIn {
  real D, tau, D_Y, S_par, S_perp, B2;
};

struct Con2PrimOptions {
  // Convergence tolerance on the NORMALIZED residual pair (M3h):
  //   |tanh(w) - V| = |f1|/cosh(w) <= tol   and   |f2| <= tol
  // (f2 is already normalized, by max(tau, tau_floor_rel*D), and is
  // unchanged from M3a). The f1 normalization is what makes tol mean the
  // same thing at every rapidity: the raw momentum residual
  // f1 = sinh(w) - cosh(w)*V is O(cosh w), so an absolute bound on it would
  // demand cosh(w) times more accuracy at w = 6 than at w = 0 and more than
  // double precision can deliver at all past w ~ 9 -- see
  // detail::c2p_f1_converged() for the measurement that motivated this.
  //
  // 1e-12 is where the failure tail is empty and the bulk is comfortable, and
  // the two trade against each other here (measured, LS220 40k warm + 4k
  // cold): at 1e-13 the recovered primitives are ~30x tighter (prim_rho p99
  // 2.3e-9 -> 7.2e-11) but 46 states fail instead of 1, and at 1e-14, 1204 --
  // past ~1e-13 the request outruns what the EOS-derived residuals can
  // deliver. Tighten it only with that trade in view.
  real tol = real(1e-12);
  int max_iter_newton = 30;
  int max_iter_1d = 60;
  real w_max = real(12.0);
  real tau_floor_rel = real(1e-16);

  // M3c: number of points in the S9 outer bracket scan (see con2prim()'s
  // fallback section doc comment for the diagnosis this replaces the old
  // endpoints-only check). Clamped to [4, detail::kC2PBracketScanMax] at
  // use, so any positive value is safe to pass; 4 is the minimum that still
  // provides the two extended + two physical safety-net points the scan's
  // design relies on.
  int bracket_scan = 17;

  // M3d cold-start seed (detail::c2p_cold_seed()): number of outer
  // (p -> z -> w -> eps -> s -> p) passes, and the iteration cap of the
  // inner monotone s-recovery solve. Clamped to [1,8] / [2,40] at use, so
  // any value is safe to pass.
  //
  // Both defaults are measured on the LS220/SRO cold subsets of
  // `eos_test --level con2prim --states 4000` (400 cold states each),
  // reported as (cold failed_total, seeds within 20% of truth in BOTH s
  // and w):
  //   passes:  1 -> (1, 322/400) LS220, (4, 321/400) SRO
  //            2 -> (3, 398/400),       (6, 398/400)
  //            3 -> (0, 399/400),       (0, 399/400)   <-- default
  //            4 -> (1, 400/400),       (1, 400/400)
  //            6 -> (0, 400/400),       (0, 400/400)
  // The seed's own error falls ~10x per pass in s and ~3x in w, but
  // reliability saturates at 3: from there the residual 0-1 failures are
  // the documented hot-edge/acausal-corner tail that the WARM pass shows
  // too (7 LS220 / 13 SRO on the same sample), not a seed deficiency, so
  // passes 4-6 buy prettier seeds and no fewer failures. Pass 1 alone
  // already removes the whole magnetized failure class (143/131 -> 1/4),
  // which is the measurement that identifies the B^2-blind z as the root
  // cause rather than anything downstream of it.
  //
  // seed_s_iters is a CAP on a safeguarded Newton that exits early, not a
  // fixed trip count: 6, 8, 12, 16 and 24 all produce BIT-IDENTICAL results
  // on both real tables (the s-solve converges in <= 6 steps once
  // warm-started along the pass chain), while 4 is measurably worse
  // (LS220 3 failed, 397/400). 16 is kept as free headroom on the CPU; a
  // GPU port running a fixed trip count can safely use 8.
  //
  // 2.0.0: seed_passes 3 -> 5. Each pass now recovers s by one T-solve on the
  // energy field (EOS::entropy_from_energy(), EntropyEOS.jl 2.1.0) instead of
  // a Newton in s with a full evaluate() per step; that seed lands elsewhere,
  // and with three passes it sent more states to the fallback (CODE.md "M5a").
  // seed_s_iters now applies only to EOSs without their own
  // entropy_from_energy() (the analytic ones).
  int seed_passes = 5;
  int seed_s_iters = 16;
};

enum class C2PResult { converged_newton, converged_fallback, failed_no_bracket, failed_max_iter };

struct Con2PrimOut {
  real rho, s, ye, w, W, v_par, v_perp;
  EOSPoint eos;
  C2PResult result;
  int iters_newton, iters_fallback;
  unsigned flags; // OR of EOSPoint flags seen at the solution (the final evaluate() call's pt.flags)
};

// 2.0.0 (EntropyEOS.jl 2.1.0): what con2prim_start() hands to
// con2prim_finish(): an iterate as the (s, w) and the warm start u it was
// evaluated with, which reproduce it bit for bit, rather than the iterate
// itself (several times larger). It is the last Newton iterate if the Newton
// converged, and its best one otherwise.
struct Con2PrimStage {
  real s, w, u;
  int iters_newton;
  bool converged;
};

// Is the solve complete after its first stage, so that the output
// con2prim_start() returned with it is the answer?
EEOS_HOST_DEVICE inline bool is_done(const Con2PrimStage &st) { return st.converged; }

namespace detail {

// True iff v is neither NaN nor +-Inf -- device-portable (no std::isfinite
// dependency, mirroring aeval_is_nan()'s self-compare trick, see
// adapter_eval.hpp): for finite v, v - v == 0 exactly; NaN - NaN and
// Inf - Inf are both NaN, so the comparison fails for either.
EEOS_HOST_DEVICE inline bool c2p_is_finite(real v) { return (v - v) == real(0); }

// "Reflect w<0 to tiny positive" (con2prim-entropy-rapidity.md S9 task
// spec): a Newton step that overshoots past w=0 lands here instead of
// exactly on the w=0 boundary, so the next Jacobian still has a meaningful
// (nonzero) w to work with.
constexpr real kC2PTinyW = real(1e-10);

// One residual/Jacobian evaluation at a trial (s,w), echoing the inputs
// (r.s, r.w) for callers that thread the result through warm starts.
// `coshw` is cached (M3h) purely so the residual SCALES are available to the
// convergence tests below without a second std::cosh() call -- f1 is
// O(cosh w) by construction (see c2p_f1_converged()).
struct Residuals {
  real s, w;
  real rho;
  real coshw;
  EOSPoint pt;
  real z, v_par, v_perp, V;
  real f1, f2;
  real df1_ds, df1_dw, df2_ds, df2_dw;
};

// M3h: the momentum residual's convergence test, in the NORMALIZED residual
// f1/cosh(w) = tanh(w) - V rather than in f1 itself (an absolute test on f1
// demands cosh(w) times more accuracy at high rapidity, and past w ~ 9 is
// unattainable in double precision; CODE.md "M3h empirical findings").
// Written as |f1| <= tol*cosh(w) so the hot path does one multiply.
EEOS_HOST_DEVICE inline bool c2p_f1_converged(const Residuals &r, real tol) {
  return std::fabs(r.f1) <= tol * r.coshw;
}

// M3h: the residual pair's max-norm with f1 normalized to f2's O(1) scale,
// used wherever the two residuals are compared or minimized together.
EEOS_HOST_DEVICE inline real c2p_scaled_norm(const Residuals &r) {
  const real n1 = std::fabs(r.f1) / r.coshw;
  const real n2 = std::fabs(r.f2);
  return n1 > n2 ? n1 : n2;
}

// 2.0.0 (EntropyEOS.jl 2.2.0, CODE.md "M5a"): the top of the EOS's density
// box as the search sees it, widened by kFaceSlack so that a state
// con2prim_safe() writes onto the rho_max face solves again (acosh of its
// D/rho_max can round to a hair above its own rapidity).
template <class EOS> EEOS_HOST_DEVICE inline real c2p_rho_ceiling(const EOS &eos) {
  return std::pow(real(10), eos.logrho_hi()) * (real(1) + kFaceSlack);
}

// The least rapidity at which a state with rest-mass density D lies inside
// the density box, rho = D/cosh(w) <= rho_max: 0 for D <= rho_max, never
// above w_max. Every iterate keeps w >= w_floor, so the EOS is never
// evaluated above its box: the extension there is acausal, and a search
// sweeping up to rho = D found extra inner roots for fast states near the
// top of the box although the state inside it was unique.
template <class EOS> EEOS_HOST_DEVICE inline real c2p_w_floor(const EOS &eos, real D, real w_max) {
  const real rho_max = c2p_rho_ceiling(eos);
  if (!(D > rho_max)) return real(0);
  const real w = std::acosh(D / rho_max);
  return w < w_max ? w : w_max;
}

// Is w >= 0 at or above c2p_w_floor(eos, D, .)? A sufficient test, not a
// necessary one, that needs no acosh: cosh's Taylor series to w^8 is a lower
// bound (every term positive), within 11% of cosh up to w = 6.
template <class EOS> EEOS_HOST_DEVICE inline bool c2p_above_floor(const EOS &eos, real D, real w) {
  const real rho_max = c2p_rho_ceiling(eos);
  if (!(D > rho_max)) return true;
  const real w2 = w * w;
  const real c =
      real(1) +
      w2 * (real(1) / real(2) +
            w2 * (real(1) / real(24) + w2 * (real(1) / real(720) + w2 * (real(1) / real(40320)))));
  return D <= rho_max * c;
}

// A Newton step's rapidity held in [w_lo, w_max]. With the bracket open at
// rest (w_lo = 0) a negative step is reflected to kC2PTinyW rather than onto
// zero; on the rho_max face it stops on the face.
EEOS_HOST_DEVICE inline real c2p_clamp_w(real w, real w_lo, real w_max) {
  return w < w_lo ? (w_lo > real(0) ? w_lo : kC2PTinyW) : (w > w_max ? w_max : w);
}

// Evaluates (f1, f2) and their Jacobian at one trial (s, w) (design doc
// SS6-8). D, tau, ye, S_par, S_perp, B2 are the fixed conservative data;
// u_prev threads the EOS T-solve's warm start between calls.
template <class EOS>
EEOS_HOST_DEVICE inline Residuals c2p_eval(const EOS &eos, real D, real tau, real ye, real S_par, real S_perp,
                                           real B2, real s, real w, real u_prev, real tau_floor_rel) {
  Residuals r;
  r.s = s;
  r.w = w;

  const real coshw = std::cosh(w);
  const real sinhw = std::sinh(w);
  const real tanhw = std::tanh(w);
  const real half_sinh = std::sinh(real(0.5) * w);

  r.coshw = coshw;
  r.rho = D / coshw;
  r.pt = eos.evaluate(r.rho, s, ye, u_prev);

  const real h = r.pt.h;
  const real U = r.pt.U;
  const real p = r.pt.p;
  const real cs2 = r.pt.cs2;
  const real U_rho = r.pt.U_rho;
  const real U_s = r.pt.U_s;
  const real U_rhos = r.pt.U_rhos;

  // S6: z = D*h*cosh(w) (== rho*h*W^2 via rho = D/cosh(w)).
  r.z = D * h * coshw;
  const real zpB2 = r.z + B2;
  r.v_par = S_par / r.z;
  r.v_perp = S_perp / zpB2;
  const real Vsq = r.v_par * r.v_par + r.v_perp * r.v_perp;
  r.V = std::sqrt(Vsq);

  // S7 momentum residual.
  r.f1 = sinhw - coshw * r.V;

  // S7 cancellation-free energy residual (identical construction to
  // prim2con.hpp's tau, evaluated at the trial point).
  const real tau_model = real(2) * D * half_sinh * half_sinh + r.rho * U * coshw * coshw +
                         p * sinhw * sinhw + real(0.5) * B2 * (real(1) + Vsq) -
                         real(0.5) * B2 * r.v_par * r.v_par;
  const real denom = tau > tau_floor_rel * D ? tau : tau_floor_rel * D;
  r.f2 = (tau_model - tau) / denom;

  // S8 Jacobian pieces.
  const real rho_w = -r.rho * tanhw;
  const real z_w = r.z * (real(1) - cs2) * tanhw;
  const real z_s = D * coshw * (U_s + r.rho * U_rhos);
  const real p_w = -r.rho * h * cs2 * tanhw;
  const real p_s = r.rho * r.rho * U_rhos;

  const real dvpar_dw = -(r.v_par / r.z) * z_w;
  const real dvpar_ds = -(r.v_par / r.z) * z_s;
  const real dvperp_dw = -(r.v_perp / zpB2) * z_w;
  const real dvperp_ds = -(r.v_perp / zpB2) * z_s;

  // V*dV/d* (not dV/d* itself): finite and correct in the V -> 0 limit
  // without a special case, since the numerator is O(V^2) there.
  const real VdV_dw = r.v_par * dvpar_dw + r.v_perp * dvperp_dw;
  const real VdV_ds = r.v_par * dvpar_ds + r.v_perp * dvperp_ds;
  const real Vfloor = r.V > real(1e-300) ? r.V : real(1e-300);
  const real dV_dw = VdV_dw / Vfloor;
  const real dV_ds = VdV_ds / Vfloor;

  r.df1_dw = coshw - sinhw * r.V - coshw * dV_dw;
  r.df1_ds = -coshw * dV_ds;

  // d(tau_model)/dw|_s and d(tau_model)/ds|_w, term by term (rho depends on
  // w only).
  const real dtau_dw = D * sinhw + rho_w * (U + r.rho * U_rho) * coshw * coshw +
                       real(2) * r.rho * U * coshw * sinhw + p_w * sinhw * sinhw +
                       real(2) * p * sinhw * coshw + B2 * VdV_dw - B2 * r.v_par * dvpar_dw;
  const real dtau_ds =
      r.rho * U_s * coshw * coshw + p_s * sinhw * sinhw + B2 * VdV_ds - B2 * r.v_par * dvpar_ds;

  r.df2_dw = dtau_dw / denom;
  r.df2_ds = dtau_ds / denom;

  return r;
}

// S9 inner solve: the root of f1(w; s) = 0 on [w_lo, w_max] by bracketed
// safeguarded Newton/bisection. w_lo is c2p_w_floor(), below which the state
// would lie above the density box. At a root of f1 the crossing rises
// wherever cs2*v^2 < 1, so inside a causal box the root is unique.
//
// 2.0.0: the root may lie at or beyond the rho_max face, and then f1 >= 0 on
// the face. The face is tested once, when the iteration would otherwise
// bisect towards it, and if so the solve returns the face rather than bisect
// its budget away. Returns the converged (or best-effort) Residuals;
// iters_out receives the iteration count.
template <class EOS>
EEOS_HOST_DEVICE inline Residuals c2p_inner_solve_w(const EOS &eos, real D, real tau, real ye, real S_par,
                                                    real S_perp, real B2, real s, real w_lo, real w_max,
                                                    real tau_floor_rel, real w_start, real u_prev,
                                                    int max_iter_1d, real tol, int &iters_out) {
  real lo = w_lo, hi = w_max;
  real w = aeval_clamp(w_start, lo, hi);
  Residuals r = c2p_eval(eos, D, tau, ye, S_par, S_perp, B2, s, w, u_prev, tau_floor_rel);

  // The face has not been tested yet; at rest there is none.
  bool face_open = w_lo > real(0);
  int iters = 0;
  while (!c2p_f1_converged(r, tol) && iters < max_iter_1d) {
    ++iters;
    // f1 increasing in w: its sign says which way the root lies.
    if (r.f1 < real(0)) {
      lo = w;
    } else {
      hi = w;
    }
    // On the face with the root at or beyond it: nothing inside the box.
    if (w == w_lo && w_lo > real(0) && r.f1 >= real(0)) break;

    real w_next = real(0);
    bool newton_ok = false;
    if (r.df1_dw != real(0) && c2p_is_finite(r.df1_dw)) {
      w_next = w - r.f1 / r.df1_dw;
      newton_ok = c2p_is_finite(w_next) && w_next > lo && w_next < hi;
    }
    if (!newton_ok) {
      if (face_open && lo == w_lo && r.f1 >= real(0)) {
        // Evaluated through the loop's own call, not a second one: a GPU
        // compiler inlines every call site.
        w_next = w_lo;
        face_open = false;
      } else {
        w_next = real(0.5) * (lo + hi);
      }
    }

    w = w_next;
    r = c2p_eval(eos, D, tau, ye, S_par, S_perp, B2, s, w, r.pt.u_solved, tau_floor_rel);

    // Once the bracket collapses to adjacent doubles no further iteration
    // can improve anything.
    if (!(lo < hi)) break;
  }

  iters_out = iters;
  return r;
}

// M3c: fixed compile-time cap for the bracket scan's arrays (no allocation,
// per this file's device-ready discipline) -- Con2PrimOptions::bracket_scan
// is clamped into [4, kC2PBracketScanMax] before use.
constexpr int kC2PBracketScanMax = 33;

// M3h: the LOCAL half of the bracket scan places its points at
// s_in*(1 +- delta), delta log-spaced over [kC2PScanDeltaMin,
// kC2PScanDeltaMax]. UPPER (0.6): the pre-M3h window's own coefficient;
// LOWER (1e-5): what a Newton that stalled near a root can be trusted to
// mean (CODE.md "M3h empirical findings").
constexpr real kC2PScanDeltaMin = real(1e-5);
constexpr real kC2PScanDeltaMax = real(0.6);

// Insertion sort of the scan's (s, g) pairs by s (no allocation, no STL).
EEOS_HOST_DEVICE inline void c2p_sort_scan(real *s, real *g, int n) {
  for (int i = 1; i < n; ++i) {
    const real si = s[i], gi = g[i];
    int j = i - 1;
    while (j >= 0 && s[j] > si) {
      s[j + 1] = s[j];
      g[j + 1] = g[j];
      --j;
    }
    s[j + 1] = si;
    g[j + 1] = gi;
  }
}

struct BracketScanResult {
  bool bracketed;
  real s_lo, s_hi; // the chosen sign-changing pair (s_lo < s_hi) when bracketed
  real s_best;     // the candidate with the least |g| when not bracketed
};

// M3c/M3h bracket scan for the fallback's outer solve in s: the two extended
// and two physical srange endpoints, a GLOBAL half uniform across the
// physical range, and a LOCAL half of +- pairs at geometric relative offsets
// around s_in (con2prim-entropy-rapidity.md S9; CODE.md "M3c", "M3h"). Every
// candidate gets a full-precision inner solve (a loosened scan-only
// tolerance manufactured false brackets and was reverted).
//
// 2.0.0 (EntropyEOS.jl 2.0/2.2): the scan stays inside the density box,
// w >= w_lo, and its windows are taken at rho_a = D/cosh(w_lo). It solves
// its least entropy first: if that candidate's root lies beyond the rho_max
// face, so does every other's (on the face tanh w - V rises with s, since z
// does), and the scan stops there, unbracketed. A pair of equal entropies
// brackets nothing and is skipped (the uniform half's endpoints duplicate
// s_phys_lo/hi; with the root on such a candidate the two copies' solves
// could disagree in sign, and that empty pair's midpoint would win).
template <class EOS>
EEOS_HOST_DEVICE inline BracketScanResult c2p_bracket_scan(const EOS &eos, real D, real tau, real ye,
                                                           real S_par, real S_perp, real B2, real w_lo,
                                                           real w_max, real tau_floor_rel, int n_scan,
                                                           real s_in, real w_in, real w_seed0, real u_seed0,
                                                           int max_iter_1d, real tol) {
  const int n = n_scan < 4 ? 4 : (n_scan > kC2PBracketScanMax ? kC2PBracketScanMax : n_scan);

  const real rho_a = D / std::cosh(w_lo); // at rest, or on the rho_max face
  const real rho_b = D / std::cosh(w_max);

  const SRange ext_a = eos.srange_extended(rho_a, ye);
  const SRange ext_b = eos.srange_extended(rho_b, ye);
  const real s_ext_lo = ext_a.s_min < ext_b.s_min ? ext_a.s_min : ext_b.s_min;
  const real s_ext_hi = ext_a.s_max > ext_b.s_max ? ext_a.s_max : ext_b.s_max;

  const SRange phys_a = eos.srange(rho_a, ye);
  const SRange phys_b = eos.srange(rho_b, ye);
  const real s_phys_lo = phys_a.s_min < phys_b.s_min ? phys_a.s_min : phys_b.s_min;
  const real s_phys_hi = phys_a.s_max > phys_b.s_max ? phys_a.s_max : phys_b.s_max;

  real s_cand[kC2PBracketScanMax];
  real g_cand[kC2PBracketScanMax];
  int nc = 0;
  s_cand[nc++] = s_ext_lo;
  s_cand[nc++] = s_phys_lo;

  const int n_interior = n - 4;
  const int n_global = (n_interior + 1) / 2;
  const int n_local = n_interior - n_global;

  for (int i = 0; i < n_global; ++i) {
    const real frac = n_global > 1 ? static_cast<real>(i) / static_cast<real>(n_global - 1) : real(0.5);
    s_cand[nc++] = s_phys_lo + frac * (s_phys_hi - s_phys_lo);
  }

  if (s_in > real(0) && c2p_is_finite(s_in)) {
    // The ladder is emitted in +- pairs so both sides reach the full span.
    const int n_pair = (n_local + 1) / 2;
    const real ratio =
        n_pair > 1 ? std::pow(kC2PScanDeltaMax / kC2PScanDeltaMin, real(1) / static_cast<real>(n_pair - 1))
                   : real(1);
    real delta = kC2PScanDeltaMin;
    int emitted = 0;
    for (int k = 0; k < n_pair; ++k) {
      if (emitted >= n_local) break;
      s_cand[nc++] = aeval_clamp(s_in * (real(1) + delta), s_ext_lo, s_ext_hi);
      ++emitted;
      if (emitted < n_local) {
        s_cand[nc++] = aeval_clamp(s_in * (real(1) - delta), s_ext_lo, s_ext_hi);
        ++emitted;
      }
      delta *= ratio;
    }
  } else {
    // A multiplicative offset degenerates at or below zero entropy: fall
    // back to a window sized by the local physical span.
    const real rho_in = D / std::cosh(aeval_clamp(w_in, w_lo, w_max));
    const SRange sr_in = eos.srange(rho_in, ye);
    const real half_width = real(0.6) * (sr_in.s_max - sr_in.s_min);
    const real lo = aeval_clamp(s_in - half_width, s_ext_lo, s_ext_hi);
    const real hi = aeval_clamp(s_in + half_width, s_ext_lo, s_ext_hi);
    for (int i = 0; i < n_local; ++i) {
      const real frac = n_local > 1 ? static_cast<real>(i) / static_cast<real>(n_local - 1) : real(0.5);
      s_cand[nc++] = lo + frac * (hi - lo);
    }
  }

  s_cand[nc++] = s_phys_hi;
  s_cand[nc++] = s_ext_hi;

  real w_seed = w_seed0, u_seed = u_seed0;
  for (int i = 0; i < nc; ++i) {
    int it_unused = 0;
    const Residuals r = c2p_inner_solve_w(eos, D, tau, ye, S_par, S_perp, B2, s_cand[i], w_lo, w_max,
                                          tau_floor_rel, w_seed, u_seed, max_iter_1d, tol, it_unused);
    g_cand[i] = r.f2;
    w_seed = r.w;
    u_seed = r.pt.u_solved;
    // Candidate 0 is s_ext_lo, the least entropy of all.
    if (i == 0 && w_lo > real(0) && r.w == w_lo && r.f1 >= real(0) && !c2p_f1_converged(r, tol)) {
      return BracketScanResult{false, s_cand[0], s_cand[0], s_cand[0]};
    }
  }

  c2p_sort_scan(s_cand, g_cand, nc);

  // The first sign-changing pair whose midpoint is closest to s_in.
  int pick = -1;
  real best_dist = real(0);
  for (int i = 0; i + 1 < nc; ++i) {
    if (!(s_cand[i] < s_cand[i + 1])) continue;
    const real glo = g_cand[i], ghi = g_cand[i + 1];
    if (!((glo <= real(0) && ghi >= real(0)) || (glo >= real(0) && ghi <= real(0)))) continue;
    const real dist = std::fabs(real(0.5) * (s_cand[i] + s_cand[i + 1]) - s_in);
    if (pick < 0 || dist < best_dist) {
      pick = i;
      best_dist = dist;
    }
  }
  if (pick >= 0) return BracketScanResult{true, s_cand[pick], s_cand[pick + 1], s_cand[pick]};

  // No sign change anywhere: report the closest-to-zero point so the
  // caller's failure still carries the scan's evidence.
  int best_i = 0;
  real best_g = std::fabs(g_cand[0]);
  for (int i = 1; i < nc; ++i) {
    const real ag = std::fabs(g_cand[i]);
    if (ag < best_g) {
      best_g = ag;
      best_i = i;
    }
  }
  return BracketScanResult{false, s_cand[0], s_cand[0], s_cand[best_i]};
}

// M3d cold seed result: (s, w) plus the T-solve warm start the seed's own
// final EOS call converged to.
struct ColdSeed {
  real s, w, u;
  real rho, z;
};

// M3d EOS-free (pure arithmetic) iteration cap of the seed's energy solve.
constexpr int kC2PSeedScalarIters = 40;

// The seed's inner ENERGY solve (M3d): with q = z + B^2 the energy relation
// and the perpendicular momentum projection close on each other without
// reference to the rapidity, giving the cubic
//   H(q) = q - A + (B^2 S_perp^2)/(2 q^2) = 0,   A = E + p + B^2/2,
// increasing above its minimum at cbrt(B^2 S_perp^2), where the physical
// root lies. Bracket [max(D + B^2, q_branch), max(that, A)]; both ends exact
// physical bounds. For B^2 = 0 this is the exact hydro z = E + p.
EEOS_HOST_DEVICE inline real c2p_seed_z_solve(real D, real E, real p, real S_perp, real B2, int n_iter) {
  const real A = E + p + real(0.5) * B2;
  const real half_num = real(0.5) * B2 * S_perp * S_perp; // H's numerator over q^2

  // q_branch = cbrt(B^2 * S_perp^2), formed factor-wise so an intermediate
  // product cannot overflow for the ~1e19-scale magnitudes real tables reach.
  const real q_branch = std::cbrt(B2) * std::cbrt(S_perp) * std::cbrt(S_perp);
  real lo = D + B2;
  if (q_branch > lo) lo = q_branch;
  real hi = A > lo ? A : lo;

  // Start AT q_hi = A: for B^2 = 0 this IS the root; for B^2 > 0 it is the
  // side Newton descends from monotonically.
  real q = hi;
  if (hi > lo) {
    for (int i = 0; i < n_iter; ++i) {
      const real H = q - A + half_num / (q * q);
      if (H < real(0)) {
        lo = q;
      } else {
        hi = q;
      }
      if (std::fabs(H) <= real(1e-14) * A) break;
      const real dH = real(1) - real(2) * half_num / (q * q * q);
      real q_next = real(0);
      bool newton_ok = false;
      if (dH > real(0)) {
        q_next = q - H / dH;
        newton_ok = c2p_is_finite(q_next) && q_next > lo && q_next < hi;
      }
      if (!newton_ok) q_next = real(0.5) * (lo + hi);
      if (q_next == q || !(lo < hi)) break;
      q = q_next;
    }
  }

  const real z = q - B2;
  return z > D ? z : D; // z = D*h*cosh(w) >= D exactly
}

// M3d B^2-aware cold seed: a fixed-cost block iteration in which every step
// is an exact relation and the only lagged quantity is the pressure
// (starting at 0): energy gives z (c2p_seed_z_solve()), momentum gives w,
// the tau identity gives eps, and the EOS's monotone energy inversion
// (entropy_from_energy(), 2.0.0) gives s. Each pass keeps w in [w_lo,
// w_max], inside the density box.
template <class EOS>
EEOS_HOST_DEVICE inline ColdSeed c2p_cold_seed(const EOS &eos, real D, real tau, real ye, real S_par,
                                               real S_perp, real B2, real w_lo, real w_max, int n_pass,
                                               int n_s_iter) {
  const real E = tau + D;
  // S_perp is a magnitude; a negative input is read as |S_perp|, as the
  // residuals (which use S_perp^2) read it (2.0.0 review B3).
  const real S_perp_pos = std::fabs(S_perp);
  const real V_max = std::tanh(w_max);

  const int npass = n_pass < 1 ? 1 : (n_pass > 8 ? 8 : n_pass);
  const int nsit = n_s_iter < 2 ? 2 : (n_s_iter > 40 ? 40 : n_s_iter);

  real p = real(0);
  real u_prev = nan_real();
  ColdSeed out{real(0), real(0), u_prev, D, D};

  for (int pass = 0; pass < npass; ++pass) {
    const real z = c2p_seed_z_solve(D, E, p, S_perp_pos, B2, kC2PSeedScalarIters);
    const real q = z + B2;

    real v_par = S_par / z;
    const real v_perp = S_perp_pos / q;
    real V = std::sqrt(v_par * v_par + v_perp * v_perp);
    if (!c2p_is_finite(V)) V = real(0);
    // V at or above the cap: the lagged pressure is not yet consistent with
    // a state inside the rapidity bound; report the cap, the next pass fixes it.
    const real w = V < V_max ? aeval_clamp(std::atanh(V), w_lo, w_max) : w_max;

    const real coshw = std::cosh(w);
    const real sinhw = std::sinh(w);
    const real half_sinh = std::sinh(real(0.5) * w);
    const real rho = D / coshw;

    // Re-express the velocity at the rapidity actually adopted.
    const real Vc = std::tanh(w);
    if (V > real(0)) v_par *= Vc / V;

    const real rhoW2 = D * coshw;
    real eps = (tau - real(2) * D * half_sinh * half_sinh - p * sinhw * sinhw -
                real(0.5) * B2 * (real(1) + Vc * Vc) + real(0.5) * B2 * v_par * v_par) /
               rhoW2;
    if (!(eps > real(0))) eps = real(0); // also catches a non-finite quotient

    real s = real(0);
    const EOSPoint pt = eos.entropy_from_energy(rho, ye, eps, u_prev, nsit, s);
    u_prev = pt.u_solved;
    out = ColdSeed{s, w, pt.u_solved, rho, z};

    p = (c2p_is_finite(pt.p) && pt.p > real(0)) ? pt.p : real(0);
  }
  return out;
}

// Assemble the shared output fields from a converged or best-effort iterate.
EEOS_HOST_DEVICE inline Con2PrimOut c2p_fill(const Residuals &r, real ye, C2PResult result, int iters_newton,
                                             int iters_fallback) {
  Con2PrimOut out;
  out.rho = r.rho;
  out.s = r.s;
  out.ye = ye;
  out.w = r.w;
  out.W = std::cosh(r.w);
  out.v_par = r.v_par;
  out.v_perp = r.v_perp;
  out.eos = r.pt;
  out.result = result;
  out.iters_newton = iters_newton;
  out.iters_fallback = iters_fallback;
  out.flags = r.pt.flags;
  return out;
}

// The placeholder output of a first stage that is not done: no EOS call, all NaN.
EEOS_HOST_DEVICE inline Con2PrimOut c2p_nan_out() {
  const real n = nan_real();
  Con2PrimOut out;
  out.rho = out.s = out.ye = out.w = out.W = out.v_par = out.v_perp = n;
  out.eos.U = out.eos.U_rho = out.eos.U_s = out.eos.U_rhorho = out.eos.U_rhos = n;
  out.eos.That = out.eos.p = out.eos.h = out.eos.cs2 = out.eos.T_F_MeV = n;
  out.eos.mu_tilde = out.eos.u_solved = n;
  out.eos.iters = 0;
  out.eos.flags = 0u;
  out.result = C2PResult::failed_max_iter;
  out.iters_newton = 0;
  out.iters_fallback = 0;
  out.flags = 0u;
  return out;
}

// The generic entropy_from_energy() for EOSs whose evaluate() is cheap
// enough to iterate (the analytic ones): a safeguarded Newton in s on the
// extended window, at most n_iter steps, each a full evaluate(). U_s = That
// > 0 everywhere, so the window brackets the root and the iteration cannot
// fail. The tables override it with one T-solve on their energy field.
template <class EOS>
EEOS_HOST_DEVICE inline EOSPoint entropy_from_energy_generic(const EOS &eos, real rho, real ye, real U,
                                                             real u_guess, int n_iter, real &s_out) {
  const SRange ext = eos.srange_extended(rho, ye);
  real lo = ext.s_min, hi = ext.s_max;
  if (!(lo < hi)) { // degenerate bracket (never seen on a real table; guarded)
    s_out = lo;
    return eos.evaluate(rho, lo, ye, u_guess);
  }
  const real U_scale = U > real(1e-300) ? U : real(1e-300);
  real s = real(0.5) * (lo + hi);
  EOSPoint pt = eos.evaluate(rho, s, ye, u_guess);
  for (int i = 0; i < n_iter; ++i) {
    const real g = pt.U - U;
    if (g < real(0)) {
      lo = s;
    } else {
      hi = s;
    }
    if (std::fabs(g) <= kTSolveResidualTol * U_scale) break;
    real s_next = real(0);
    bool newton_ok = false;
    if (pt.U_s > real(0)) {
      s_next = s - g / pt.U_s;
      newton_ok = c2p_is_finite(s_next) && s_next > lo && s_next < hi;
    }
    if (!newton_ok) s_next = real(0.5) * (lo + hi);
    if (s_next == s || !(lo < hi)) break;
    s = s_next;
    pt = eos.evaluate(rho, s, ye, pt.u_solved);
  }
  s_out = s;
  return pt;
}

} // namespace detail

// The first stage of con2prim(): the cold seed, if a guess is missing, and
// the damped 2x2 Newton (EntropyEOS.jl 2.1.0). If is_done(stage_out), the
// returned Con2PrimOut is con2prim()'s result; otherwise it is a placeholder
// of NaNs, and con2prim_finish() on the stage gives the result. On a GPU a
// warp runs as long as its slowest state and the fallback costs many times a
// Newton solve, so running this over all states and con2prim_finish() over
// the compacted remainder, as two kernels, keeps them apart.
//
// "Damped" means CLAMPED, not backtracked: |dw| <= 1, |ds| <= a quarter of
// the extended window at the iterate's density, w in [w_floor, w_max].
// Backtracking was measured harmful (CODE.md "M3a"). The loop tracks its
// best iterate by scaled norm and hands THAT to the fallback (M3h).
//
// 2.0.0: a step in s no longer than a quarter of eos.s_width_bound() is
// inside the clamp whatever the window, and is taken without sampling it
// (EntropyEOS.jl 2.4.3); every iterate keeps w >= w_floor(D) (2.2.0).
template <class EOS>
EEOS_HOST_DEVICE inline Con2PrimOut con2prim_start(const EOS &eos, const Con2PrimIn &in,
                                                   const Con2PrimOptions &opts, Con2PrimStage &stage_out,
                                                   real s_guess = nan_real(),
                                                   real w_guess = nan_real(),
                                                   real u_guess = nan_real()) {
  using namespace detail;
  const real ye = in.D_Y / in.D;

  // The cold seed is computed only when a guess is missing, so a fully warm
  // call never pays for it. A non-finite guess counts as missing (2.0.0 review
  // D4: an infinite one used to go straight to the fallback).
  const bool cold_s = !c2p_is_finite(s_guess);
  const bool cold_w = !c2p_is_finite(w_guess);
  real s = s_guess;
  real w = cold_w ? real(0) : aeval_clamp(w_guess, real(0), opts.w_max);
  real u_start = c2p_is_finite(u_guess) ? u_guess : nan_real();

  if (cold_s || cold_w) {
    const real w_lo = c2p_w_floor(eos, in.D, opts.w_max);
    const ColdSeed seed = c2p_cold_seed(eos, in.D, in.tau, ye, in.S_par, in.S_perp, in.B2, w_lo, opts.w_max,
                                        opts.seed_passes, opts.seed_s_iters);
    if (cold_s) s = seed.s;
    w = aeval_clamp(cold_w ? seed.w : w, w_lo, opts.w_max);
    // The seed's converged temperature is the best available warm start.
    if (!c2p_is_finite(u_start)) u_start = seed.u;
  } else if (!c2p_above_floor(eos, in.D, w)) {
    // Nor the floor's acosh, if the guess is already inside the box.
    const real wf = c2p_w_floor(eos, in.D, opts.w_max);
    if (w < wf) w = wf;
  }

  Residuals r = c2p_eval(eos, in.D, in.tau, ye, in.S_par, in.S_perp, in.B2, s, w, u_start, opts.tau_floor_rel);
  int iters = 0;
  bool converged = c2p_f1_converged(r, opts.tol) && std::fabs(r.f2) <= opts.tol;

  // Best iterate by scaled norm, remembered with the warm start it was
  // evaluated with so that con2prim_finish() can rebuild it exactly.
  // best_norm may start as NaN; `!(n >= best_norm)` replaces it.
  real u_last = u_start;
  Residuals r_best = r;
  real u_best = u_start;
  real best_norm = c2p_scaled_norm(r);

  while (!converged && iters < opts.max_iter_newton) {
    ++iters;

    // Cramer's rule on the 2x2 system.
    const real a = r.df1_ds, b = r.df1_dw, c = r.df2_ds, d = r.df2_dw;
    const real det = a * d - b * c;
    if (det == real(0) || !c2p_is_finite(det)) break; // singular: fall through

    real ds = (b * r.f2 - d * r.f1) / det;
    real dw = (c * r.f1 - a * r.f2) / det;

    // Written so that a NaN step still goes to the clamp.
    if (!(std::fabs(ds) <= real(0.25) * eos.s_width_bound())) {
      const SRange sr_ext = eos.srange_extended(r.rho, ye);
      const real ds_max = real(0.25) * (sr_ext.s_max - sr_ext.s_min);
      ds = aeval_clamp(ds, -ds_max, ds_max);
    }
    dw = aeval_clamp(dw, real(-1), real(1));

    // Recomputed rather than carried, so a warm start that never steps
    // never computes it.
    const real w_next = c2p_clamp_w(w + dw, c2p_w_floor(eos, in.D, opts.w_max), opts.w_max);
    const real s_next = s + ds;
    const real u_next = r.pt.u_solved;
    const Residuals r_next =
        c2p_eval(eos, in.D, in.tau, ye, in.S_par, in.S_perp, in.B2, s_next, w_next, u_next, opts.tau_floor_rel);

    if (!(c2p_is_finite(r_next.f1) && c2p_is_finite(r_next.f2))) break;

    s = s_next;
    w = w_next;
    r = r_next;
    u_last = u_next;
    converged = c2p_f1_converged(r, opts.tol) && std::fabs(r.f2) <= opts.tol;

    const real n_now = c2p_scaled_norm(r);
    if (c2p_is_finite(n_now) && !(n_now >= best_norm)) {
      r_best = r;
      u_best = u_last;
      best_norm = n_now;
    }
  }

  if (converged) {
    stage_out = Con2PrimStage{r.s, r.w, u_last, iters, true};
    return c2p_fill(r, ye, C2PResult::converged_newton, iters, 0);
  }
  stage_out = Con2PrimStage{r_best.s, r_best.w, u_best, iters, false};
  return c2p_nan_out();
}

// The second stage of con2prim(), for a stage from con2prim_start(): the
// S9 nested one-dimensional fallback, started from the Newton's best
// iterate. For a stage that is_done() it only rebuilds the converged result.
template <class EOS>
EEOS_HOST_DEVICE inline Con2PrimOut con2prim_finish(const EOS &eos, const Con2PrimIn &in,
                                                    const Con2PrimOptions &opts, const Con2PrimStage &st) {
  using namespace detail;
  const real ye = in.D_Y / in.D;
  const int iters = st.iters_newton;
  // Evaluated as the first stage evaluated it, so this is its iterate, bit for bit.
  const Residuals r = c2p_eval(eos, in.D, in.tau, ye, in.S_par, in.S_perp, in.B2, st.s, st.w, st.u,
                               opts.tau_floor_rel);
  if (st.converged) return c2p_fill(r, ye, C2PResult::converged_newton, iters, 0);
  const Residuals r_best = r;
  const real w_lo = c2p_w_floor(eos, in.D, opts.w_max);

  const real s_anchor = r_best.s;
  const real w_anchor = r_best.w;
  const real u_anchor = r_best.pt.u_solved;

  const BracketScanResult scan =
      c2p_bracket_scan(eos, in.D, in.tau, ye, in.S_par, in.S_perp, in.B2, w_lo, opts.w_max, opts.tau_floor_rel,
                       opts.bracket_scan, s_anchor, w_anchor, w_anchor, u_anchor, opts.max_iter_1d, opts.tol);

  int it_unused = 0;
  if (!scan.bracketed) {
    const Residuals best =
        c2p_inner_solve_w(eos, in.D, in.tau, ye, in.S_par, in.S_perp, in.B2, scan.s_best, w_lo, opts.w_max,
                          opts.tau_floor_rel, w_anchor, u_anchor, opts.max_iter_1d, opts.tol, it_unused);
    // Report whichever of the scan's best point and the Newton's best iterate
    // sits closer to a root (M3h).
    const Residuals &rep = c2p_scaled_norm(r_best) < c2p_scaled_norm(best) ? r_best : best;
    return c2p_fill(rep, ye, C2PResult::failed_no_bracket, iters, 0);
  }

  // Re-solve at the chosen endpoints from the original warm start, since the
  // scan returns only its winning entropies and not their residuals.
  const Residuals r_lo =
      c2p_inner_solve_w(eos, in.D, in.tau, ye, in.S_par, in.S_perp, in.B2, scan.s_lo, w_lo, opts.w_max,
                        opts.tau_floor_rel, w_anchor, u_anchor, opts.max_iter_1d, opts.tol, it_unused);
  const Residuals r_hi =
      c2p_inner_solve_w(eos, in.D, in.tau, ye, in.S_par, in.S_perp, in.B2, scan.s_hi, w_lo, opts.w_max,
                        opts.tau_floor_rel, r_lo.w, r_lo.pt.u_solved, opts.max_iter_1d, opts.tol, it_unused);

  real slo = scan.s_lo, shi = scan.s_hi;
  real glo = r_lo.f2, ghi = r_hi.f2;
  // 2.0.0: an endpoint that is already a root is a bracket, whatever the
  // other's sign -- it is also the endpoint whose sign the fresh warm start
  // is most likely to flip.
  const bool bracketed = (glo <= real(0) && ghi >= real(0)) || (glo >= real(0) && ghi <= real(0)) ||
                         std::fabs(glo) <= opts.tol || std::fabs(ghi) <= opts.tol;
  if (!bracketed) {
    const Residuals &best = std::fabs(glo) <= std::fabs(ghi) ? r_lo : r_hi;
    const Residuals &rep = c2p_scaled_norm(r_best) < c2p_scaled_norm(best) ? r_best : best;
    return c2p_fill(rep, ye, C2PResult::failed_no_bracket, iters, 0);
  }

  Residuals r_cur = std::fabs(glo) <= std::fabs(ghi) ? r_lo : r_hi;
  bool outer_converged = std::fabs(glo) <= opts.tol || std::fabs(ghi) <= opts.tol;
  Residuals r_bracket_lo = r_lo, r_bracket_hi = r_hi;
  real w_seed = r_hi.w, u_seed = r_hi.pt.u_solved;
  int outer_iters = 0;

  // Illinois-modified regula falsi: halving the stale side's value whenever
  // the same side is retained twice keeps the sign and restores superlinear
  // convergence on a strongly convex outer function.
  int stale_side = 0;
  real prev_s_next = nan_real();
  while (!outer_converged && outer_iters < opts.max_iter_1d) {
    ++outer_iters;

    real s_next = real(0);
    bool secant_ok = false;
    if (ghi != glo) {
      s_next = shi - ghi * (shi - slo) / (ghi - glo);
      const real smin = slo < shi ? slo : shi, smax = slo < shi ? shi : slo;
      secant_ok = c2p_is_finite(s_next) && s_next > smin && s_next < smax;
    }
    if (!secant_ok) s_next = real(0.5) * (slo + shi);

    // Stagnation: the deflation can reproduce the same point forever.
    if (s_next == prev_s_next) {
      outer_converged = true;
      break;
    }
    prev_s_next = s_next;

    const Residuals r_next =
        c2p_inner_solve_w(eos, in.D, in.tau, ye, in.S_par, in.S_perp, in.B2, s_next, w_lo, opts.w_max,
                          opts.tau_floor_rel, w_seed, u_seed, opts.max_iter_1d, opts.tol, it_unused);
    w_seed = r_next.w;
    u_seed = r_next.pt.u_solved;
    r_cur = r_next;
    const real g_next = r_next.f2;

    if (!c2p_is_finite(g_next)) break;
    if (std::fabs(g_next) <= opts.tol) {
      outer_converged = true;
      break;
    }

    if ((g_next < real(0) && glo < real(0)) || (g_next > real(0) && glo > real(0))) {
      if (stale_side == 1) ghi *= real(0.5);
      slo = s_next;
      glo = g_next;
      r_bracket_lo = r_next;
      stale_side = 1;
    } else {
      if (stale_side == 2) glo *= real(0.5);
      shi = s_next;
      ghi = g_next;
      r_bracket_hi = r_next;
      stale_side = 2;
    }

    // Bracket collapsed to adjacent doubles.
    if (!(slo < shi)) {
      r_cur = std::fabs(glo) <= std::fabs(ghi) ? r_bracket_lo : r_bracket_hi;
      outer_converged = true;
      break;
    }
  }

  // Precision polish: up to 5 coupled Newton corrections, stopping as soon
  // as one fails to improve.
  for (int k = 0; k < 5; ++k) {
    const real a = r_cur.df1_ds, b = r_cur.df1_dw, c = r_cur.df2_ds, d = r_cur.df2_dw;
    const real det = a * d - b * c;
    if (det == real(0) || !c2p_is_finite(det)) break;
    const real ds = (b * r_cur.f2 - d * r_cur.f1) / det;
    const real dw = (c * r_cur.f1 - a * r_cur.f2) / det;
    const real s_try = r_cur.s + ds;
    const real w_try = c2p_clamp_w(r_cur.w + dw, w_lo, opts.w_max);
    const Residuals r_try = c2p_eval(eos, in.D, in.tau, ye, in.S_par, in.S_perp, in.B2, s_try, w_try,
                                     r_cur.pt.u_solved, opts.tau_floor_rel);
    const real n_try = c2p_scaled_norm(r_try);
    if (!(c2p_is_finite(n_try) && n_try < c2p_scaled_norm(r_cur))) break;
    r_cur = r_try;
  }

  // A Newton iterate closer to a root than the fallback's own best point is
  // reported -- but only when the fallback did NOT converge (substituting
  // into a converged fallback could swap in a different root).
  bool accepted = outer_converged && c2p_f1_converged(r_cur, opts.tol);
  if (!accepted && c2p_scaled_norm(r_best) < c2p_scaled_norm(r_cur)) {
    r_cur = r_best;
    accepted = c2p_f1_converged(r_cur, opts.tol) && std::fabs(r_cur.f2) <= opts.tol;
  }
  const C2PResult result = accepted ? C2PResult::converged_fallback : C2PResult::failed_max_iter;
  return c2p_fill(r_cur, ye, result, iters, outer_iters);
}

// Recovers primitive variables from conserved ones: con2prim_start()
// followed, where needed, by con2prim_finish(); the same result bit for bit.
// Guesses from a previous step (the usual case in a hydro evolution) skip
// the cold seed and typically converge in one or two Newton steps. A
// failure still returns a fully populated best-effort state.
//
// 2.0.0: the search stays inside the EOS's density box, so a state whose
// solution lies above the box is not solved but reported as
// failed_no_bracket, with its best iterate at or below the face.
template <class EOS>
EEOS_HOST_DEVICE inline Con2PrimOut con2prim(const EOS &eos, const Con2PrimIn &in, const Con2PrimOptions &opts,
                                             real s_guess = nan_real(), real w_guess = nan_real(),
                                             real u_guess = nan_real()) {
  Con2PrimStage st;
  const Con2PrimOut out = con2prim_start(eos, in, opts, st, s_guess, w_guess, u_guess);
  if (is_done(st)) return out;
  return con2prim_finish(eos, in, opts, st);
}

} // namespace eeos
