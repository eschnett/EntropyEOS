// entropy_eos/core/adapter_eval.hpp
//
// M2b adapter core (M2d-2 domain extensions): EntropyEOSView::evaluate()
// implements the F(rho,T,Ye) -> U(rho,s,Ye) construction of
// eos-adapter-F-to-U.md (S2-S5, S11): a warm-started safeguarded Newton
// T-solve on the fitted entropy spline, followed by the S3.1 chain rule
// composing the two fitted splines (Sigma-hat = entropy, L-hat =
// log10(eps_cgs + energy_shift_cgs)) into U and its rho/s derivatives.
// Header-only, device-ready (see CODE.md "Layout"): no STL containers, no
// exceptions, no allocation, every function EEOS_HOST_DEVICE, operating on
// the POD BsplineView3 views bspline_eval.hpp already defines.
//
// Internal spline coordinates (see CODE.md "M2 design notes"): x =
// log10(rho* [g/cc]) evaluated against the kappa-shifted grid origin
// already baked into the view's BsplineView3 (see host/adapter_build.hpp
// step 3: "Store the shifted grid origin x0* = logrho[0] + log10(kappa)"),
// u = log10(T [MeV]), y = Ye, lambda = ln(10). Adapter-facing quantities:
// rho* in g/cc (kappa-rescaled), U = eps/c^2 dimensionless, p returned as
// p/c^2 in g/cc, s in kB/baryon, That = U_s dimensionless, T_F in MeV.
//
// === M2d-2 TAIL MATHEMATICS (eos-adapter-F-to-U.md S7 domain extensions) ==
//
// During con2prim iteration the adapter must return finite, smooth,
// monotone values for arguments outside the table -- extension plus flag,
// never a hard clamp (a clamp zeroes derivatives and stalls Newton). Every
// extension below is a 1D operator acting on one axis (x or u) at a time,
// evaluated on top of a boundary BsplineEval3 sample; the physical box
// still defines the flags (evaluate() step 1-2), and validity is judged by
// the caller on the converged state (unchanged from M2b/M2c).
//
// Generic C2 "curvature-ramp" tail. Let d = coord - seam be the signed
// offset from the boundary (d<0 below x_lo/u_lo, d>0 above x_hi/u_hi), and
// w > 0 the blend width -- one grid cell of that axis (hx or hu). Given the
// boundary track (f_b, f'_b, f''_b) (value/1st/2nd derivative *along the
// tail axis*, sampled at the seam):
//
//   phase 1 (|d| <= w): with sgn = sign(d),
//     f(d)  = f_b + f'_b*d + f''_b*(d^2/2 - |d|^3/(6w))
//     f'(d) = f'_b + f''_b*(d - sgn*d^2/(2w))
//     f''(d)= f''_b*(1 - |d|/w)
//   phase 2 (|d| > w): linear continuation from the phase-1 endpoint,
//     m = f'_b + sgn*f''_b*w/2,  f(d) = f(sgn*w) + m*(d - sgn*w),
//     f'(d) = m,  f''(d) = 0.
//
// (f'' ramps linearly from f''_b at the seam to 0 at |d|=w, so f is C2 at
// both the seam and the |d|=w blend edge; expanding sgn=-1/+1 recovers the
// low/high-side formulas of the task spec verbatim -- see
// detail::aeval_ramp_track().) This is "the generic tail" below.
//
// Monotonicity guard (applied ONLY to the u-direction primary track of
// *both* fitted fields -- sigma_u and L_u must stay positive for the
// T-solve/U_s to make sense): the tail slope m must satisfy m >= m_floor >
// 0 (BuildOptions::ext_slope_floor_sigma / _L). If the raw (f'_b, f''_b)
// would violate that, first raise the effective f'_b to max(f'_b,
// m_floor), then clamp the effective f''_b so m stays >= m_floor (see
// detail::aeval_generic_track()). Because phase 1's f'(d) interpolates
// monotonically between f'_b and m (a fact used, not just asserted -- see
// that function's doc comment), this bounds f'(d) >= m_floor for every d in
// the blend cell, not just at its endpoints. Clamping costs C2 (drops to
// C1/C0 at the seam) only inside flagged territory.
//
// (M2d-2 also carried a "slope-to-zero" variant on L's x-low primary track,
// forcing eps to become rho-independent as rho -> 0. M3i removed it -- see
// the "M3i X-LOW CAUSAL TAILS" section below for why it was the measured
// cause of c_s^2 = 4/3 across that whole band.) Both fields' x-high tail
// uses the plain generic tail (x-high keeps the hard flag_oob_rho_high
// regardless -- a converged state there is invalid per
// eos-adapter-F-to-U.md S7, the tail only exists so the *iteration* stays
// finite and can converge to a reportable point). No x-direction tail uses
// the monotonicity guard (x is clamped, never iterated -- only u is solved
// for).
//
// Mixed-derivative composition. BsplineEval3 carries 7 fields (f, fx, fu,
// fy, fxx, fxu, fuu); a single-axis tail acts on them track-wise, each
// track being one (value, 1st-deriv, 2nd-deriv) triple fed through the
// tail construction above:
//
//   x-tail: track f  = (f_b, fx_b, fxx_b)  -> f, fx, fxx
//           track fu = (fu_b, fxu_b, 0)    -> fu, fxu = d/dd of that track
//           track fuu = (fuu_b, -, -)      -> frozen (no fxuu available)
//           track fy  = (fy_b, -, -)       -> frozen
//   u-tail: track f  = (f_b, fu_b, fuu_b)  -> f, fu, fuu
//           track fx = (fx_b, fxu_b, 0)    -> fx, fxu = d/dd of that track
//           track fxx = (fxx_b, -, -)      -> frozen
//           track fy  = (fy_b, -, -)       -> frozen
//
// Only the primary "f" track (whose 1st derivative is the tail-axis
// derivative: fu for a u-tail, fx for an x-tail) ever gets the
// monotonicity guard or the slope-to-zero override; the secondary track
// always uses the plain, unguarded generic tail. See
// detail::aeval_apply_tail().
//
// Corner composition order: a query point outside the box in *both* x and
// u first samples the raw spline at the seam clamped in x (i.e. at
// (x_lo|x_hi, u_lo|u_hi)), applies the u-tail, then applies the x-tail to
// the resulting (already u-extended) tracks. See detail::aeval_extended(),
// which is the single implementation of everything above, shared by
// evaluate(), srange_extended(), and sigma_extended() (and reused by
// host/adapter_build.cpp's extended kappa/eps-floor scan) -- and which is
// exactly transparent (falls through to a single plain bspline_eval3()
// call) for any interior point, so it never perturbs an in-box evaluation.
//
// === M3g CAUSAL TAILS (eos-causal-tail.md) ================================
//
// The S7 guiding principle above is missing one word: the values an
// iterating solver sees must also be **causal**. They were not: continuing
// sigma LINEARLY in u past the hot seam forces T (and with it eps) to climb
// far too fast along adiabats, and the resulting c_s^2 crosses 1 about one
// grid cell past u_hi and saturates ~3.8 -- which breaks the con2prim inner
// solve's monotonicity proof (z_w = z(1-c_s^2)tanh w flips sign, f1(w;s)
// stops being monotone) and produced ~95% of M3's con2prim failure tail
// (CODE.md "M3 failure-tail root cause"). Two changes, u-HIGH side only:
//
// 1. **Log-sigma u-high tail** (sigma only). Physical entropy grows
//    exponentially in u (s ~ T^3/rho), so the tail is built on g = ln sigma
//    instead of sigma: transform the whole boundary sample
//      g = ln f, g_a = f_a/f, g_ab = f_ab/f - (f_a/f)(f_b/f)
//    (detail::aeval_log_sample()), run the *unchanged* curvature-ramp
//    machinery above on it -- primary track (g, g_u, g_uu), secondary
//    (g_x, g_xu, 0), frozen g_xx/g_y, exactly the same table -- and map back
//      f = e^g, f_a = f g_a, f_ab = f (g_ab + g_a g_b)
//    (detail::aeval_exp_sample()). The corner composition order is
//    untouched: the log transform lives entirely inside the u-high tail
//    operator, so the x-tail still acts afterwards on the mapped-back
//    tracks. sigma_b > 0 at the u_hi seam by construction (it is the
//    column's largest entropy); should a pathological table violate that,
//    the tail falls back to the linear construction (the guard is explicit
//    in aeval_extended()).
//    The monotonicity guard transfers exactly: flooring the LOG slope at
//    m_floor/sigma_b keeps sigma_u = sigma*g' >= sigma_b*g' >= m_floor,
//    since sigma >= sigma_b throughout a growing tail.
//    Why it works: with ln sigma and ln eps both asymptotically linear in u
//    (rates alpha = dln(sigma)/du and b = dln(eps)/du) and 1/rho seam
//    scaling, the far-tail fixed-s slope q = dlnW/dx|_s is *constant*, so
//    c_s^2(tail) = b/alpha - 1 exactly; radiation slopes (b = 4 ln10,
//    alpha = 3 ln10) give 1/3 -- the physically correct hot-gas asymptote --
//    and p > 0 <=> b > alpha.
//
// 2. **Causal slope clamp on L's u-high tail.** Nothing guarantees
//    b/alpha - 1 <= 1 at every seam point, so L's phase-2 slope is capped:
//    with b_eff = ln10 * m_L * (eps_b + Delta)/eps_b and alpha_eff the
//    sigma tail's log slope, enforce b_eff <= (1 + cs2_ext_cap)*alpha_eff
//    (EntropyEOSView::cs2_ext_cap, BuildOptions::cs2_ext_cap, default 0.99)
//    by lowering the effective (f1, f2) -- the exact mirror image of the
//    monotonicity guard (detail::aeval_cap_slope()), C2 dropping to C1 only
//    inside flagged territory. Guard priority is lexicographic as
//    everywhere else: the monotonicity floor ext_slope_floor_L wins if the
//    two ever conflict (host/adapter_audit.cpp's extension-band map reports
//    such points; none occur on the real tables).
//
// Unchanged by M3g: both u-LOW tails (sigma must run linearly to -infinity
// so every s < s_min maps to a finite T -- the escape hatch stands), both
// x-tails, all flag semantics, srange()/physical-box logic, and every
// in-box evaluation (aeval_extended() still falls straight through; the
// tail operator is exactly transparent inside the box -- asserted
// bit-for-bit in tests/test_adapter_tail.cpp).
//
// Consequence to expect, not fear: srange_extended().s_max grows (an
// 8-cell log tail reaches ~10^0.8 ~ 6x s_max where the linear tail reached
// ~1.8x). The bracket scan is log-spaced and the T-solve is a safeguarded
// Newton on a still strictly monotone sigma, so no solver mechanics change.
//
// === M3k U-HIGH RATIO LOCK (1.2.0; eos-causal-tail.md S9) =================
//
// The M3g asymptote c_s^2(tail) = b/alpha - 1 assumes the two log slopes'
// RATIO is the same at neighbouring densities, as it is at a radiation seam
// (both scale as 1/rho). Where it is not -- a matter-dominated hot seam
// (DD2/SFHo at rho ~ 1e15, T_max = 158 MeV, still matter-dominated there),
// or the seam-blend window repair_table() rebuilds at rho ~ 1.4e7 -- the
// tail drifts: along an adiabat in phase 2 (L_u = m_L, g_u = alpha, g = ln
// sigma, d = u - u_hi),
//
//   dL/dx|_s = (L_x - r g_x) + (L_xu - r g_xu) d,     r = m_L / alpha,
//
// and the second term grows linearly with depth, carrying p and c_s^2
// through zero a few cells into the band (measured: p <= 0 at 6-7 cells and
// c_s^2 <= 0 from the seam on in the DD2 blend window, c_s^2 0.70 -> 0.18
// over 8 cells at rho = 1.7e15). The fix locks the ratio: L's u-high
// SECONDARY track (L_x, L_xu) gets the effective curvature that ramps its
// slope, over the same one-cell blend the primary track uses, from the
// spline's L_xu to the drift-free target r * g_xu (g_xu = sigma's log-tail
// secondary slope at the same seam) -- the M3g causal cap's own trick, so the
// tail stays C1 at the seam. Beyond phase 1 both dL/dx|_s and (with g_uu =
// L_uu = 0 there) d2L/dx2|_s = L_xx - r g_xx are then depth-independent.
// L's VALUE track is untouched, so eps, U, kappa's floor scan, srange()
// and the T-solve are bit-identical; only U_rho, U_rhorho and U_rhos change,
// and only in the u-high band. At a radiation seam g_xu = L_xu = 0 already,
// so the target equals the spline's own slope and the lock is a round-off
// no-op there (LS220/SRO, every low-density seam).
//
// The lock makes the phase-2 tail simple enough to bound EXACTLY, which M3g's
// cap could not: with A = L_x + (w/3) L_xu, B = g_x + (w/3) g_xu (the
// phase-1 offsets of the two secondary tracks), C = L_xx, D = g_xx at the
// seam, the fixed-s slopes in phase 2 are k0 = A - r B = dln(E)/dln(rho)|_s
// and j0 = C - r D = d2L/dx2|_s (E = eps_hat + shift_hat), and
//
//   c_s^2 = E [k0 (1 + k0) + j0/ln10] / [(1 - shift_hat) + E (1 + k0)],
//
// which approaches c_inf = k0 + j0 / (ln10 (1 + k0)) monotonically as eps
// grows into the tail (LS220 at rho ~ 10^15.5: 1.57 predicted, 1.58 found
// 64 cells deep). That makes the lock safe exactly where c_inf is causal, and
// harmful where it is not: at the matter-dominated rho ~ 1e15 seams of
// LS220 and DD2 the seam's own stiff x-structure (L_x, L_xx) gives c_inf ~
// 1.2-1.6, and since that comes from A and C rather than from the ratio r,
// no cap on L's u-slope can bring it down (c_inf(r=0) is already > 1 there).
// So the lock is GATED: it acts with weight lambda = S((cs2_ext_cap -
// c_inf) / kLockGateWidth), S the quintic smoothstep clamped to [0, 1] --
// full lock where the locked tail would be causal with room to spare, none
// (the pre-1.2.0 tail, which drifts soft rather than stiff) where it would
// not, smooth in between because c_inf is a smooth function of the seam
// sample. detail::aeval_lock_weight() computes it.
//
// === M3i X-LOW CAUSAL TAILS (eos-causal-tail.md S5/S7 follow-up) ==========
//
// The class E extension-band map M3g added then measured the *other* band
// M3g did not touch: the x-LOW band was ~50-58% acausal at c_s^2 ~ 4/3,
// nearly constant, at every depth past the first blend cell and every u with
// T >~ 0.1 MeV -- and its whole c_s^2 <= 0 population sat in the first blend
// cell. Same shape of defect as the u-high one, same cure.
//
// The diagnosis. At these densities radiation dominates for T >~ 0.05 MeV:
// eps ~ T^4/rho and s ~ T^3/rho, so ln eps and ln sigma are linear in
// x = log10(rho) with slopes -ln10 per decade -- EXPONENTIAL in x for the
// values. Write a_x = dln(sigma)/dx, a_u = dln(sigma)/du, b_x =
// dln(eps)/dx, b_u = dln(eps)/du; then at fixed s the far-tail energy slope
// is q = dlnW/dx|_s ~ b_x + b_u*(-a_x/a_u), and c_s^2 = (q + q^2 + q')/(1+q)
// (which is <= 1 exactly when q^2 + q' <= 1, the eos-causal-tail.md S2
// condition). Both defects follow from the two x-low tails' *families*:
//
//   * L's slope-to-zero override forced b_x = 0 in phase 2, so all of the
//     adiabatic heating was shoved into the u-motion: q = 0 + 4*(1/3) = 4/3
//     and c_s^2 = 4/3 -- the measured 1.35, at every depth, on both tables.
//   * That same override is C1, not C2, and it gets there by *overriding the
//     curvature* to f''_eff = 2 f'_b/w. At a radiation seam f'_b = L_x ~ -1
//     and w = hx ~ 0.056, i.e. L_xx_eff ~ -36 inside the blend cell -- which
//     is exactly the band's c_s^2 <= 0 population, all of it in that one cell.
//
// With the correct (log-linear) families on both fields, q = -1 + 4/3 = 1/3,
// c_s^2 -> 1/3: causal, physically right, and p > 0 still (q > 0). Two
// changes, x-LOW side only:
//
// 1. **Log-sigma x-low tail** (sigma only, ExtSpec::x_low_log). Exactly the
//    M3g construction on the other axis: log-sample the (possibly already
//    u-tailed) boundary sample with aeval_log_sample(), run the *unchanged*
//    curvature-ramp machinery on g = ln sigma -- primary track (g, g_x,
//    g_xx), secondary (g_u, g_xu, 0), frozen g_uu/g_y -- and map back with
//    aeval_exp_sample(). The corner composition order is untouched: the
//    u-tail still runs first, and the log transform lives entirely inside
//    the x-low tail operator.
//    **The u-LOW corner guard.** Unlike the u_hi seam, sigma at the x_lo
//    seam is NOT positive by construction: sigma's u-low tail runs linearly
//    to -infinity by design (so every s < s_min maps to a finite T -- the
//    escape hatch stands), so a deep-cold column can hand the x-tail a
//    sigma_b <= 0, where ln is undefined, or a sigma_b so small that the
//    relative slope g_x = sigma_x/sigma_b explodes and e^{g_x d} overflows
//    across the band. aeval_xlow_log_ok() therefore admits the log tail only
//    when sigma_b > 0 AND the log track's own slopes keep the band's total
//    log excursion under kXLowLogExcursionMax; otherwise the plain linear
//    generic tail is used, exactly as before M3i. The switch is continuous
//    AT the seam (both constructions reproduce the boundary sample exactly at
//    d = 0 -- the log transforms are exact inverses) and differs only at
//    O(d^2) into the band, so it is a curvature-level, not a value-level,
//    discontinuity; it lives in deep-cold escape-hatch territory that is
//    flagged and explicitly not a claim of physical validity
//    (eos-adapter-F-to-U.md S7). Measured: it never fires on either real
//    table or on the synthetic gas -- min sigma_b at the x_lo seam over the
//    whole extended u range is 1.64 (LS220), 0.80 (SRO), 37.2 (synthetic),
//    and the largest band excursion is 1.03 against the bound of 40.
//
// 2. **L's x-low tail drops the slope-to-zero override** and uses the plain
//    generic tail. L is already a log-space field, so a linear-in-x L tail
//    IS the correct exponential family for eps: the seam slope is L_x ~ -1
//    at radiation seams (giving b_x = -ln10 and the 1/3 asymptote) and
//    L_x ~ 0 at matter seams -- so the override's old "eps becomes
//    rho-independent, ideal-gas-like" behaviour now *emerges* exactly where
//    it was physical, instead of being imposed everywhere. (Measured at the
//    x_lo seam: L_x = -1.0000 for T >~ 1 MeV on both real tables, and
//    -0.0000 at the cold end -- and exactly 0.0000 at every u on the
//    synthetic ideal gas.)
//
// No causal slope clamp is added on this side (the mirror of M3g's
// u_high_b_cap): with both families corrected the measured band asymptote is
// 1/3, and an x-low clamp would be dead code on every table available. See
// CODE.md's "M3i empirical findings". (M3i also argued that the u-high clamp
// was kept covered because the synthetic ideal gas tripped it at every seam
// point; 2.0.0 found that tripping to be the bug aeval_cap_weight() fixes,
// and the clamp is now covered by direct tests of aeval_u_high_effective().)
//
// Unchanged by M3i: both u-tails (including all of M3g), both fields'
// x-HIGH tails, the monotonicity guards' semantics, srange()/flags/the
// composition order, and every in-box evaluation (aeval_extended() still
// falls straight through -- asserted bit-for-bit in
// tests/test_adapter_tail.cpp).

#pragma once

#include <cmath>

#include "entropy_eos/core/bspline_eval.hpp"
#include "entropy_eos/core/defs.hpp"

namespace eeos {

// One evaluate() result: U and its rho/s derivatives (what the con2prim
// Newton consumes), derived quantities, the solved table temperature, the
// optional composition potential, warm-start state, iteration count, and
// flags. POD, trivially copyable (device-compatible).
struct EOSPoint {
  real U, U_rho, U_s, U_rhorho, U_rhos; // what the con2prim Newton consumes
  real That, p, h, cs2;                 // derived (That = U_s)
  real T_F_MeV;                         // solved table temperature (cross-table physics)
  real mu_tilde;                        // U_Ye, per baryon in units of m_B* c^2
  real u_solved;                        // log10(T_F_MeV), warm start for the next call
  int iters;                            // T-solve iterations performed (0 if an s-extension short-circuited it)
  unsigned flags; // flag_clamp_ye | flag_ext_s_low | flag_ext_s_high | flag_ext_rho_low
                  // | flag_oob_rho_high | flag_maxiter | flag_cs2_acausal
                  // | flag_cs2_nonpositive (see core/defs.hpp)
                  //
                  // 1.2.0: the two cs2 bits are set by eval_at() from the
                  // returned cs2 itself, in-box and in every extension band
                  // alike; cs2 stays unclamped (see signal_cs2() below).
                  //
                  // M2d-2: flag_ext_s_low/flag_ext_s_high are now set by
                  // comparing the *solved* u against the physical [u_lo,
                  // u_hi] box (not by pre-clamping s -- see evaluate()):
                  // with the extension in place the T-solve almost always
                  // lands on a genuine (extended) root rather than pinning
                  // at the box edge, so these flags now mark "the answer
                  // is in the designed extension zone", still finite and
                  // smooth, rather than "the input was out of range and got
                  // clamped".
};

// The sound speed squared to use for characteristic speeds (Riemann-solver
// wave-speed estimates, CFL limits): `cs2` clamped into [0, cs2_hi], with a
// NaN mapped to cs2_hi (the conservative, fastest choice). Pass EOSPoint::cs2.
// For signal speeds ONLY: never feed the result back into con2prim or any
// derivative identity -- the Newton consumes the unclamped cs2 together with
// U_rho and U_rhorho (z_w = z(1 - cs2) tanh w), and a clamped value belongs
// to no single potential U (eos-causality-repair.md S1). Points where the
// clamp acts carry flag_cs2_acausal / flag_cs2_nonpositive.
EEOS_HOST_DEVICE inline real signal_cs2(real cs2, real cs2_hi = real(1)) {
  if (cs2 != cs2) {
    return cs2_hi;
  }
  return cs2 < real(0) ? real(0) : (cs2 > cs2_hi ? cs2_hi : cs2);
}

// Pointwise physical entropy range at fixed (rho*, Ye): [s(T_min), s(T_max)]
// (solver bracketing; eos-adapter-F-to-U.md S7).
struct SRange {
  real s_min, s_max;
};

namespace detail {

// ln(10): converts the fitted splines' log10-axis derivatives to physical
// (rho*, That_t) ones (S3.1's "log-axis conversions", generalized to the
// tensor-product case per this file's chain-rule stages below).
constexpr real kLn10 = real(2.302585092994045684017991454684364207601101488628772976033);

EEOS_HOST_DEVICE inline real aeval_clamp(real v, real lo, real hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// Self-compare NaN test: avoids relying on std::isnan's device availability
// (core/ must stay portable to a CUDA compile per CODE.md "Layout"), and
// works for any IEEE-754 real.
EEOS_HOST_DEVICE inline bool aeval_is_nan(real v) { return v != v; }

// --- M2d-2 domain extensions: see the module header "TAIL MATHEMATICS" ---

// One 1D "track" the mixed-derivative composition reduces a BsplineEval3
// field to: value + 1st + 2nd derivative *along the tail axis*, at the
// seam (offset d=0) on input, at the query offset d on output (same shape
// serves both, mirroring bspline_eval.hpp's Basis4-style reuse).
struct Track1D {
  real f0, f1, f2;
};

// The two-phase generic curvature-ramp construction (module header),
// unified across the low (d<0) / high (d>0) sides via sgn = sign(d): phase
// 1 (|d|<=w) blends f'' linearly from t.f2 (at d=0) to 0 (at |d|=w); phase
// 2 (|d|>w) is the linear continuation from the phase-1 endpoint (f''=0
// identically). No guard, no shape override -- the raw building block the
// two variants below configure by choosing what (t.f1, t.f2) to pass in.
//
// Monotonicity fact used by aeval_generic_track(): within phase 1, f'(d)
// is an affine, monotonic function of the "progress" phi(|d|) = |d| -
// d^2/(2w) (itself monotone increasing on [0,w]) between its two endpoints
// f'(0) = t.f1 and f'(sgn*w) = m -- so f'(d) never overshoots outside
// [min(t.f1,m), max(t.f1,m)] anywhere in the blend cell.
EEOS_HOST_DEVICE inline Track1D aeval_ramp_track(Track1D t, real d, real w) {
  const real ad = d < real(0) ? -d : d;
  const real sgn = d < real(0) ? real(-1) : real(1);
  Track1D o;
  if (ad <= w) {
    o.f0 = t.f0 + t.f1 * d + t.f2 * (real(0.5) * d * d - ad * ad * ad / (real(6) * w));
    o.f1 = t.f1 + t.f2 * (d - sgn * d * d / (real(2) * w));
    o.f2 = t.f2 * (real(1) - ad / w);
  } else {
    const real m = t.f1 + sgn * t.f2 * w * real(0.5);
    const real f_edge = t.f0 + t.f1 * sgn * w + t.f2 * w * w / real(3);
    o.f0 = f_edge + m * (d - sgn * w);
    o.f1 = m;
    o.f2 = real(0);
  }
  return o;
}

// The phase-2 (|d| > w) asymptotic slope aeval_ramp_track() will produce
// for a track already carrying its *effective* (f1, f2): m = f1 + sgn*f2*w/2.
EEOS_HOST_DEVICE inline real aeval_phase2_slope(const Track1D &t, real sgn, real w) {
  return t.f1 + sgn * t.f2 * w * real(0.5);
}

// The monotonicity guard's effective-track rewrite (module header), factored
// out of aeval_generic_track() so the M3g causal clamp and the audit hook
// (EntropyEOSView::u_high_tail_info()) reuse the identical arithmetic:
// m_floor <= 0 is a no-op (every track except the u-direction primary track
// of sigma/L); m_floor > 0 raises the effective f1 to at least m_floor, then
// caps the effective f2 so the asymptotic slope m = f1 +- f2*w/2 (sign per
// side) does not fall back below m_floor.
EEOS_HOST_DEVICE inline Track1D aeval_floor_slope(Track1D t, real sgn, real w, real m_floor) {
  if (m_floor > real(0)) {
    const real f1_eff = t.f1 < m_floor ? m_floor : t.f1;
    const real cap = real(2) * (f1_eff - m_floor) / w; // >= 0
    real f2_eff = t.f2;
    if (sgn < real(0)) {
      if (f2_eff > cap) f2_eff = cap; // low side: m = f1_eff - f2*w/2
    } else {
      if (f2_eff < -cap) f2_eff = -cap; // high side: m = f1_eff + f2*w/2
    }
    t.f1 = f1_eff;
    t.f2 = f2_eff;
  }
  return t;
}

// M3g causal slope cap -- the counterpart of aeval_floor_slope() on the HIGH
// side, and the only guard that ever lowers a slope: if the phase-2 slope
// m = f1 + f2*w/2 exceeds m_cap, lower the effective CURVATURE (f2 alone) to
// 2*(m_cap - f1)/w so it equals m_cap exactly.
//
// f1 is deliberately left alone, unlike the monotonicity guard: the seam
// value AND seam slope must keep matching the boundary spline sample, so the
// tail stays C1 there (only f'' jumps) and U/U_s are continuous across the
// seam -- check_adapter()'s class D measures exactly that. The price is that
// f'(d) inside the blend cell rides down from f1 to m_cap and can therefore
// transiently exceed the cap over that one cell, which eos-causal-tail.md S4
// anticipates and hands to the class E extension-band map to adjudicate.
// Since aeval_capped_track() only ever passes m_cap >= m_floor, and phase 1's
// f'(d) stays between f1 and m_cap, the monotonicity guarantee survives.
// Never called with m_cap <= 0.
EEOS_HOST_DEVICE inline Track1D aeval_cap_slope(Track1D t, real w, real m_cap) {
  if (aeval_phase2_slope(t, real(1), w) > m_cap) {
    t.f2 = real(2) * (m_cap - t.f1) / w;
  }
  return t;
}

// Generic tail with the optional monotonicity guard (module header):
// m_floor <= 0 skips the guard entirely; otherwise aeval_floor_slope()
// rewrites the track before aeval_ramp_track() evaluates it.
EEOS_HOST_DEVICE inline Track1D aeval_generic_track(Track1D t, real d, real w, real m_floor) {
  const real sgn = d < real(0) ? real(-1) : real(1);
  return aeval_ramp_track(aeval_floor_slope(t, sgn, w, m_floor), d, w);
}

// M3g: the generic tail with BOTH u-HIGH guards, used only for L's u-high
// primary track (module header point 2). The monotonicity floor is applied
// first and wins lexicographically: a causal cap that fell below the floor
// is raised back to it (the audit reports such points; they do not occur on
// the real tables). Only ever called with d > 0 and m_cap > 0.
EEOS_HOST_DEVICE inline Track1D aeval_capped_effective(Track1D t, real w, real m_floor, real m_cap) {
  t = aeval_floor_slope(t, real(1), w, m_floor);
  const real hi = (m_floor > real(0) && m_cap < m_floor) ? m_floor : m_cap;
  return aeval_cap_slope(t, w, hi);
}

EEOS_HOST_DEVICE inline Track1D aeval_capped_track(Track1D t, real d, real w, real m_floor, real m_cap) {
  return aeval_ramp_track(aeval_capped_effective(t, w, m_floor, m_cap), d, w);
}

// M3g: the log-space image g = ln(f) of one BsplineEval3 sample (module
// header point 1). Requires f > 0 -- aeval_extended() checks that before
// calling. Plain chain rule, field by field:
//   g = ln f, g_a = f_a/f, g_ab = f_ab/f - (f_a/f)(f_b/f).
EEOS_HOST_DEVICE inline BsplineEval3 aeval_log_sample(const BsplineEval3 &b) {
  const real inv = real(1) / b.f;
  BsplineEval3 g;
  g.f = std::log(b.f);
  g.fx = b.fx * inv;
  g.fu = b.fu * inv;
  g.fy = b.fy * inv;
  g.fxx = b.fxx * inv - g.fx * g.fx;
  g.fxu = b.fxu * inv - g.fx * g.fu;
  g.fuu = b.fuu * inv - g.fu * g.fu;
  return g;
}

// M3g: the exact inverse of aeval_log_sample() -- f = e^g, f_a = f g_a,
// f_ab = f (g_ab + g_a g_b). Applied to the tail-evolved log sample, so the
// secondary (fx) and frozen (fxx, fy) tracks are mapped back with the
// tail-evolved f, exactly as the design's composition table requires.
EEOS_HOST_DEVICE inline BsplineEval3 aeval_exp_sample(const BsplineEval3 &g) {
  const real f = std::exp(g.f);
  BsplineEval3 b;
  b.f = f;
  b.fx = f * g.fx;
  b.fu = f * g.fu;
  b.fy = f * g.fy;
  b.fxx = f * (g.fxx + g.fx * g.fx);
  b.fxu = f * (g.fxu + g.fx * g.fu);
  b.fuu = f * (g.fuu + g.fu * g.fu);
  return b;
}

// M3g: convert a cap on b = dln(eps_hat)/du into a cap on L's own phase-2
// slope at a u-high seam whose L value is L_b. With E = 10^L * inv_c2 and
// eps_hat = E - shift_hat, b = ln10 * L_u * E / eps_hat, so
// m_L_cap = b_cap * eps_hat / (ln10 * E). Returns 0 ("no cap") when
// eps_hat <= 0: there is no causal statement to make there, and the
// monotonicity floor is then the only meaningful guard.
EEOS_HOST_DEVICE inline real aeval_L_slope_cap(real L_b, real b_cap, real shift_hat, real inv_c2) {
  const real E = std::pow(real(10), L_b) * inv_c2;
  const real eps = E - shift_hat;
  if (!(eps > real(0)) || !(E > real(0))) return real(0);
  return b_cap * eps / (kLn10 * E);
}

// M3i: the largest log-space excursion |ln sigma - ln sigma_b| the x-LOW log
// tail is allowed to manufacture across the whole band (module header point
// 1). Its job is finiteness, not fidelity: e^40 ~ 2.4e17 leaves ~270 decades
// of headroom above any physical seam entropy, while a sigma_b heading for
// zero -- the u-low escape hatch's doing -- sends the log slope to -infinity
// and would otherwise overflow. Real tables measure 0.03-1.03 here.
constexpr real kXLowLogExcursionMax = real(40);

// M3i: may a log-space x-low tail be built from this seam sample? `g` is the
// sample's aeval_log_sample() image (so the caller pays for the transform
// once), `w` the x grid cell, `depth` = x_lo - x_ext_lo the band's full
// depth. False for a non-finite or exploding log slope, which sends
// aeval_extended() back to the plain linear generic tail; the phase-1
// curvature term needs no separate bound, since bounding both |g_x| and the
// phase-2 slope bounds |g_xx| w^2 by O(w/depth) as well.
EEOS_HOST_DEVICE inline bool aeval_xlow_log_ok(const BsplineEval3 &g, real w, real depth) {
  const real m = aeval_phase2_slope(Track1D{g.f, g.fx, g.fxx}, real(-1), w);
  const real a_gx = g.fx < real(0) ? -g.fx : g.fx;
  const real a_m = m < real(0) ? -m : m;
  const real span = (a_gx > a_m ? a_gx : a_m) * depth;
  return span <= kXLowLogExcursionMax; // false for NaN, which is the point
}

// M3k: width (in c_s^2) of the band below cs2_ext_cap over which the ratio
// lock is faded out (module header, "M3K U-HIGH RATIO LOCK").
constexpr real kLockGateWidth = real(0.1);

// M3k: the asymptotic c_s^2 of an L u-high tail with L-slope ratio r =
// (L's phase-2 slope)/alpha at one seam: c_inf = k0 + j0/(ln10 (1 + k0)),
// k0 = A - r B, j0 = C - r D (module header, "M3K U-HIGH RATIO LOCK"). NaN
// when 1 + k0 <= 0 (h would not stay positive) or for NaN input.
EEOS_HOST_DEVICE inline real aeval_tail_c_inf(real A, real B, real C, real D, real r) {
  const real k0 = A - r * B;
  if (!(real(1) + k0 > real(0))) return nan_real();
  return k0 + (C - r * D) / (kLn10 * (real(1) + k0));
}

// The quintic smoothstep S(z) clamped to [0, 1]; 0 for NaN. S is exactly 1
// at z = 1, but just below it rounding (and FMA contraction, e.g. g++ on
// x86-64) can land one ulp above 1.
EEOS_HOST_DEVICE inline real aeval_smoothstep(real z) {
  if (!(z > real(0))) return real(0); // also NaN
  if (z > real(1)) z = real(1);
  const real s = z * z * z * (real(10) - real(15) * z + real(6) * z * z);
  return s < real(1) ? s : real(1);
}

// M3k: the ratio lock's weight lambda in [0, 1] at one seam: the quintic
// smoothstep of (cap - c_inf)/kLockGateWidth, c_inf = aeval_tail_c_inf() of
// the locked tail. 0 (no lock) when c_inf is NaN.
EEOS_HOST_DEVICE inline real aeval_lock_weight(real A, real B, real C, real D, real r, real cap) {
  return aeval_smoothstep((cap - aeval_tail_c_inf(A, B, C, D, r)) / kLockGateWidth);
}

// 2.0.0: the M3g causal cap's weight mu in [0, 1] at one seam. M3g's trigger,
// b/alpha - 1 > cs2_ext_cap, is the tail's asymptotic c_s^2 only at a
// radiation seam (A = -1, B = -ln10 in aeval_tail_c_inf()); at an ideal-gas
// seam (the synthetic table: b/alpha - 1 ~ 15-31 against a true c_inf of
// 2/3) it fired everywhere, gave L a second-derivative jump at u_hi and drove
// c_s^2 negative across the band. So the cap is gated on the general
// asymptote of the UNCAPPED tail: mu = S((c_inf - (cap - kLockGateWidth)) /
// kLockGateWidth) -- the full cap wherever that tail would reach the cap,
// none where it stays kLockGateWidth below it, smooth in between; 1 (the
// full cap, as before) for a NaN c_inf. The NaN case, 1 + k0 <= 0, is a tail
// whose enthalpy would not stay positive, so it keeps the cap deliberately
// (unlike aeval_lock_weight(), where NaN means no lock). The price is a jump in
// mu where 1 + k0 crosses 0 with j0 < 0 (c_inf -> -inf, mu -> 0 just before):
// that needs E to fall faster than 1/rho at fixed s, which no table's u_hi seam
// does (radiation seams sit at 1 + k0 = 4/3).
EEOS_HOST_DEVICE inline real aeval_cap_weight(real c_inf, real cap) {
  if (!(c_inf == c_inf)) return real(1);
  return aeval_smoothstep((c_inf - (cap - kLockGateWidth)) / kLockGateWidth);
}

enum class TailAxis { x, u };

// One axis's tail parameters for aeval_apply_tail(): w = that axis's grid
// cell (BsplineView3::hx or hu), m_floor = the primary track's slope floor
// (<=0 to skip the guard -- every tail except a u-direction one), m_cap =
// the M3g causal cap on the primary track's phase-2 slope (<=0 to skip it --
// every tail except L's u-HIGH one). lock_alpha/lock_gxu: M3k's ratio lock
// on the secondary track (sigma's log-tail alpha and g_xu at the same seam;
// lock_alpha <= 0 skips it -- every tail except L's u-HIGH one).
struct TailSpec {
  real w;
  real m_floor;
  real m_cap;
  real lock_alpha = real(0);
  real lock_gxu = real(0);
  real lock_gx = real(0);
  real lock_gxx = real(0);
  real lock_cap = real(0); // cs2_ext_cap, against which the lock is gated
};

// The effective primary track of L's u-HIGH tail where the lock data are
// present (spec.lock_alpha > 0): the monotonicity floor, then the M3g causal
// cap weighted by aeval_cap_weight() of the uncapped tail's asymptote. A, C
// are the field's own x-structure at the seam (A = L_x + (w/3) L_xu, C =
// L_xx, as aeval_lock_weight() takes them). Where the cap does not bind, or
// mu = 0, this is exactly the floored track; where mu = 1, exactly M3g's.
EEOS_HOST_DEVICE inline Track1D aeval_u_high_effective(const Track1D &f_in, real A, real C, const TailSpec &spec) {
  const Track1D t_unc = aeval_floor_slope(f_in, real(1), spec.w, spec.m_floor);
  if (!(spec.m_cap > real(0))) return t_unc;
  const Track1D t_cap = aeval_capped_effective(f_in, spec.w, spec.m_floor, spec.m_cap);
  if (t_cap.f2 == t_unc.f2) return t_unc;
  const real r = aeval_phase2_slope(t_unc, real(1), spec.w) / spec.lock_alpha;
  const real w3 = spec.w / real(3);
  const real mu = aeval_cap_weight(
      aeval_tail_c_inf(A, spec.lock_gx + w3 * spec.lock_gxu, C, spec.lock_gxx, r), spec.lock_cap);
  Track1D t = t_unc;
  t.f2 = t_unc.f2 + mu * (t_cap.f2 - t_unc.f2);
  return t;
}

// Applies one axis's designed tail to a full BsplineEval3-shaped sample by
// splitting it into the four tracks the mixed-derivative composition needs
// (module header) and reassembling the result. `b` may itself already be
// the output of a previous aeval_apply_tail() call -- the corner case, see
// aeval_extended() below.
EEOS_HOST_DEVICE inline BsplineEval3 aeval_apply_tail(const BsplineEval3 &b, real d, TailAxis axis,
                                                       const TailSpec &spec) {
  BsplineEval3 out = b;
  if (axis == TailAxis::x) {
    const Track1D f_in{b.f, b.fx, b.fxx};
    const Track1D f_out = aeval_generic_track(f_in, d, spec.w, spec.m_floor);
    const Track1D fu_in{b.fu, b.fxu, real(0)};
    const Track1D fu_out = aeval_generic_track(fu_in, d, spec.w, real(0));
    // (m_cap is not consulted on an x-tail: M3g's clamp is a u-direction
    // statement, and M3i deliberately added no x-low counterpart -- see the
    // module header's M3i note.)
    out.f = f_out.f0;
    out.fx = f_out.f1;
    out.fxx = f_out.f2;
    out.fu = fu_out.f0;
    out.fxu = fu_out.f1;
    // fuu, fy: frozen (no fxuu available -- module header).
  } else {
    const Track1D f_in{b.f, b.fu, b.fuu};
    Track1D fx_in{b.fx, b.fxu, real(0)};
    Track1D f_out;
    if (spec.lock_alpha > real(0) && d > real(0)) {
      // M3k ratio lock (module header): ramp the secondary slope from the
      // spline's L_xu toward the drift-free r * g_xu, r = (this field's
      // phase-2 slope) / alpha, with the gate weight lambda. The primary
      // track is exactly the M3g one.
      const real w3 = spec.w / real(3);
      const Track1D t_eff = aeval_u_high_effective(f_in, b.fx + w3 * b.fxu, b.fxx, spec);
      f_out = aeval_ramp_track(t_eff, d, spec.w);
      const real r = aeval_phase2_slope(t_eff, real(1), spec.w) / spec.lock_alpha;
      const real lambda = aeval_lock_weight(b.fx + w3 * b.fxu, spec.lock_gx + w3 * spec.lock_gxu,
                                            b.fxx, spec.lock_gxx, r, spec.lock_cap);
      fx_in.f2 = real(2) * lambda * (r * spec.lock_gxu - fx_in.f1) / spec.w;
    } else {
      // M3g: the causal cap only ever applies to L's u-HIGH primary track;
      // every other track (and every d < 0) takes the pre-M3g path
      // bit-for-bit.
      f_out = (spec.m_cap > real(0) && d > real(0))
                  ? aeval_capped_track(f_in, d, spec.w, spec.m_floor, spec.m_cap)
                  : aeval_generic_track(f_in, d, spec.w, spec.m_floor);
    }
    const Track1D fx_out = aeval_generic_track(fx_in, d, spec.w, real(0));
    out.f = f_out.f0;
    out.fu = f_out.f1;
    out.fuu = f_out.f2;
    out.fx = fx_out.f0;
    out.fxu = fx_out.f1;
    // fxx, fy: frozen.
  }
  return out;
}

// Per-field extension parameters for aeval_extended(), assembled by
// EntropyEOSView::sigma_ext_spec() / L_ext_spec() (and, at build time,
// by host/adapter_build.cpp's extended eps-floor scan):
//   x_lo..u_hi          the *physical* box (the extended box is the caller's
//                       business -- see aeval_extended()'s doc comment)
//   x_ext_lo            M3i: the extended box's x floor. The ONLY extended-box
//                       coordinate this struct carries, and it is not used to
//                       locate anything -- only to measure the x-low band's
//                       depth for aeval_xlow_log_ok()'s finiteness guard, which
//                       must be the same decision at every point of the band.
//   u_m_floor           this field's u-direction monotonicity-guard floor
//                       (ext_slope_floor_sigma or _L)
//   x_low_log           M3i: build the x-LOW tail in log space (true only for
//                       sigma)
//   u_high_log          M3g: build the u-HIGH tail in log space (true only
//                       for sigma)
//   u_high_b_cap        M3g: cap on b = dln(eps_hat)/du at the u-high seam,
//                       i.e. (1 + cs2_ext_cap)*alpha (>0 only for L, and
//                       only where sigma's log tail supplied an alpha)
//   shift_hat, inv_c2   energy zero point, which turns u_high_b_cap into a
//                       cap on L's own slope (aeval_L_slope_cap())
//   u_high_lock_*       M3k: sigma's log-tail alpha, g_xu, g_x, g_xx at the
//                       u-high seam, and cs2_ext_cap, for the ratio lock on
//                       this field's secondary track and its asymptotic
//                       causal cap (alpha > 0 only for L; 0 -- the default
//                       -- reproduces the pre-1.2.0 u-high tail exactly)
struct ExtSpec {
  real x_lo, x_hi, u_lo, u_hi;
  real x_ext_lo;
  real u_m_floor;
  bool x_low_log;
  bool u_high_log;
  real u_high_b_cap;
  real shift_hat, inv_c2;
  real u_high_lock_alpha = real(0);
  real u_high_lock_gxu = real(0);
  real u_high_lock_gx = real(0);
  real u_high_lock_gxx = real(0);
  real u_high_lock_cap = real(0);
};

// Full designed-extension evaluation of one fitted spline (`field` is
// `sigma` or `L`) at a query point (x,u,y). x and u are assumed already
// clamped into the *extended* box by the caller (evaluate()'s x_use / the
// T-solve's u bracket / srange_extended() / sigma_extended() all do this --
// see their call sites); spec.x_lo/x_hi/u_lo/u_hi are the *physical* box.
// Interior points (x in [x_lo,x_hi] and u in [u_lo,u_hi]) fall through to a
// single plain bspline_eval3() call with no tail applied at all, so this
// function is exactly transparent to every existing interior evaluation.
//
// Corner composition order (module header): the raw spline sample is
// always taken at the seam clamped to the *physical* box in both
// directions, the u-tail is applied first, then the x-tail is applied to
// the (possibly already u-tailed) result. M3g's log-space u-high tail and
// M3i's log-space x-low tail each sit entirely inside their own tail step,
// so that order is unchanged (a u-high x-low corner query maps back out of
// log space after the u-tail and into it again for the x-tail; the extra
// exp/log pair costs one round-off there and keeps the two operators
// independent).
// 2.0.0: the tail half of aeval_extended(), applied to a seam sample `b`
// already taken at (x, u) clamped to the physical box. hx, hu are the blend
// widths (the field's grid spacings). Split out so that the free-energy view
// (core/free_energy_eval.hpp) can feed it seam samples DERIVED from its one
// fitted field; aeval_extended() is exactly "sample at the seam, then this".
EEOS_HOST_DEVICE inline BsplineEval3 aeval_extend_from_seam(BsplineEval3 b, real hx, real hu, real x, real u,
                                                             const ExtSpec &spec) {
  const bool u_below = u < spec.u_lo;
  const bool u_above = u > spec.u_hi;
  const bool x_below = x < spec.x_lo;
  const bool x_above = x > spec.x_hi;
  struct {
    real hx, hu;
  } field{hx, hu};

  if (u_below || u_above) {
    const real seam = u_below ? spec.u_lo : spec.u_hi;
    const real d = u - seam;
    if (u_above && spec.u_high_log && b.f > real(0)) {
      // M3g log-sigma tail: the same machinery, run on g = ln(sigma). The
      // monotonicity floor transfers as m_floor/sigma_b (module header).
      const real m_floor_g = spec.u_m_floor > real(0) ? spec.u_m_floor / b.f : real(0);
      const BsplineEval3 g = aeval_apply_tail(aeval_log_sample(b), d, TailAxis::u,
                                               TailSpec{field.hu, m_floor_g, real(0)});
      b = aeval_exp_sample(g);
    } else {
      // M3g causal clamp (L's u-high tail only; 0 everywhere else, which
      // reproduces the pre-M3g construction bit-for-bit).
      const real m_cap = (u_above && spec.u_high_b_cap > real(0))
                             ? aeval_L_slope_cap(b.f, spec.u_high_b_cap, spec.shift_hat, spec.inv_c2)
                             : real(0);
      const real lock_alpha = u_above ? spec.u_high_lock_alpha : real(0);
      b = aeval_apply_tail(b, d, TailAxis::u,
                           TailSpec{field.hu, spec.u_m_floor, m_cap, lock_alpha, spec.u_high_lock_gxu,
                                    spec.u_high_lock_gx, spec.u_high_lock_gxx, spec.u_high_lock_cap});
    }
  }
  if (x_below || x_above) {
    const real seam = x_below ? spec.x_lo : spec.x_hi;
    const real d = x - seam;
    const TailSpec xspec{field.hx, real(0), real(0)};
    bool done = false;
    if (x_below && spec.x_low_log && b.f > real(0)) {
      // M3i log-sigma x-low tail: the same machinery on g = ln(sigma), taken
      // only where the log slope stays bounded across the band (the u-LOW
      // corner guard -- module header point 1). No monotonicity floor: x is
      // clamped, never iterated.
      const BsplineEval3 g = aeval_log_sample(b);
      if (aeval_xlow_log_ok(g, field.hx, spec.x_lo - spec.x_ext_lo)) {
        b = aeval_exp_sample(aeval_apply_tail(g, d, TailAxis::x, xspec));
        done = true;
      }
    }
    if (!done) b = aeval_apply_tail(b, d, TailAxis::x, xspec);
  }
  return b;
}

EEOS_HOST_DEVICE inline BsplineEval3 aeval_extended(const BsplineView3 &field, real x, real u, real y,
                                                      const ExtSpec &spec) {
  const bool u_below = u < spec.u_lo;
  const bool u_above = u > spec.u_hi;
  const bool x_below = x < spec.x_lo;
  const bool x_above = x > spec.x_hi;
  if (!(u_below || u_above || x_below || x_above)) return bspline_eval3(field, x, u, y);
  const real u_seam = u_below ? spec.u_lo : (u_above ? spec.u_hi : u);
  const real x_seam = x_below ? spec.x_lo : (x_above ? spec.x_hi : x);
  return aeval_extend_from_seam(bspline_eval3(field, x_seam, u_seam, y), field.hx, field.hu, x, u, spec);
}

// M3g: sigma's u-HIGH log-space asymptotic (phase-2) growth rate
// alpha = dln(sigma)/du -- exactly the slope the log tail continues with,
// and the quantity L's causal clamp is measured against
// (c_s^2(tail) = b/alpha - 1). Returns 0 when the log tail is inactive
// (sigma_b <= 0 at the seam), which disables the clamp. `x_seam` must
// already be clamped to the physical [x_lo, x_hi].
// M3k: the same seam sample also supplies g_xu, the log tail's secondary
// slope, which L's ratio lock needs; both come from this one helper.
struct SigmaUHigh {
  real alpha; // 0 when the log tail is inactive (sigma_b <= 0)
  real g_xu;
  real g_x;
  real g_xx;
};

// The same from sigma's seam sample `b` at (x_seam, u_hi, y), with hu the
// u spacing (2.0.0: shared with the free-energy view's derived sigma).
EEOS_HOST_DEVICE inline SigmaUHigh aeval_sigma_u_high_from(const BsplineEval3 &b, real hu, real m_floor) {
  if (!(b.f > real(0))) return SigmaUHigh{real(0), real(0), real(0), real(0)};
  const BsplineEval3 g = aeval_log_sample(b);
  const real m_floor_g = m_floor > real(0) ? m_floor / b.f : real(0);
  const Track1D t = aeval_floor_slope(Track1D{g.f, g.fu, g.fuu}, real(1), hu, m_floor_g);
  return SigmaUHigh{aeval_phase2_slope(t, real(1), hu), g.fxu, g.fx, g.fxx};
}

EEOS_HOST_DEVICE inline SigmaUHigh aeval_sigma_u_high(const BsplineView3 &sigma, real x_seam, real u_hi,
                                                      real y, real m_floor) {
  return aeval_sigma_u_high_from(bspline_eval3(sigma, x_seam, u_hi, y), sigma.hu, m_floor);
}

EEOS_HOST_DEVICE inline real aeval_sigma_u_high_alpha(const BsplineView3 &sigma, real x_seam, real u_hi,
                                                        real y, real m_floor) {
  return aeval_sigma_u_high(sigma, x_seam, u_hi, y, m_floor).alpha;
}

// === 2.0.0 TEMPERATURE SOLVE (ported from EntropyEOS.jl 2.x) ===============
//
// The safeguarded Newton/bisection T-solve, written once for every field it
// inverts (the entropy sigma, the energy L for entropy_from_energy(), and
// the free-energy view's derived entropy). `Sampler` is any functor with an
// EEOS_HOST_DEVICE `SolveFU operator()(real u) const` returning the field
// and its u-derivative; the field must be increasing in u (the u-tails'
// slope floors guarantee it on the extended bracket).

// Residual and step tolerances of the T-solve (unchanged since M2b).
constexpr real kTSolveResidualTol = real(1e-12);
constexpr real kTSolveStepTol = real(1e-13);

struct SolveFU {
  real f, fu;
};

struct USolve {
  real u;
  int iters;
  bool converged;
  real f_lo, f_hi; // the field at the bracket ends; NaN where a lazy solve did not sample them
};

// Solve f(u) = target on [lo, hi] (CODE.md "M5a"; EntropyEOS.jl's solve_u).
//
// With need_ends = true, or without a warm start (u_guess NaN), both ends are
// sampled first, a target beyond an end returns that end with 0 iterations,
// and a cold start begins at the ends' secant. With need_ends = false and a
// warm start, an end is sampled only the first time an iterate heads for it
// while that side of the bracket is still the original end (a Newton step
// reaching it, or a slope allowing none); the target is then tested against
// it as the early return would. Inside the window the iterates are the eager
// solve's, bit for bit; a target beyond an end returns that end after the
// iterations it took.
//
// When the residual test passes, the Newton step it implies is still taken
// if it stays inside the bracket: the test admits an entropy error of
// 1e-12*|s|, which a warm start already inside it would otherwise keep, so
// the caller's outer residual would depend on the warm start.
template <class Sampler>
EEOS_HOST_DEVICE inline USolve solve_u(const Sampler &smp, real target, real lo, real hi, real u_guess,
                                       int max_iter, bool need_ends) {
  const real lo0 = lo, hi0 = hi;
  const real nan = nan_real();
  real f_lo = nan, f_hi = nan;
  const bool lazy = !(need_ends || aeval_is_nan(u_guess));
  bool lo_open = lazy, hi_open = lazy;
  if (!lazy) {
    f_lo = smp(lo).f;
    f_hi = smp(hi).f;
    if (target <= f_lo) return USolve{lo, 0, true, f_lo, f_hi};
    if (target >= f_hi) return USolve{hi, 0, true, f_lo, f_hi};
  }

  real uu;
  if (!aeval_is_nan(u_guess)) {
    uu = aeval_clamp(u_guess, lo, hi);
  } else {
    uu = aeval_clamp(lo + (hi - lo) * (target - f_lo) / (f_hi - f_lo), lo, hi);
  }

  const real f_scale = std::fabs(target) > real(1) ? std::fabs(target) : real(1);
  int iters = 0;
  bool converged = false;
  while (iters < max_iter) {
    ++iters;
    const SolveFU e = smp(uu);
    const real g = e.f - target;
    if (g < real(0)) {
      lo = uu;
    } else {
      hi = uu;
    }

    // NaN where the slope allows no step, which no comparison accepts.
    const real u_try = e.fu > real(0) ? uu - g / e.fu : nan;
    const bool step_inside = (lo < u_try) && (u_try < hi);
    if (std::fabs(g) <= kTSolveResidualTol * f_scale) {
      if (step_inside) uu = u_try;
      converged = true;
    }

    if (g > real(0) && lo_open && lo == lo0 && !(u_try > lo0)) {
      lo_open = false;
      f_lo = uu == lo0 ? e.f : smp(lo0).f;
      if (target <= f_lo) return USolve{lo0, iters, true, f_lo, f_hi};
    } else if (g < real(0) && hi_open && hi == hi0 && !(u_try < hi0)) {
      hi_open = false;
      f_hi = uu == hi0 ? e.f : smp(hi0).f;
      if (target >= f_hi) return USolve{hi0, iters, true, f_lo, f_hi};
    }
    if (converged) break;

    const real u_next = step_inside ? u_try : real(0.5) * (lo + hi);
    const real du = u_next - uu;
    uu = u_next;
    const real u_scale = std::fabs(uu) > real(1) ? std::fabs(uu) : real(1);
    if (std::fabs(du) <= kTSolveStepTol * u_scale) {
      converged = true;
      break;
    }
  }
  return USolve{uu, iters, converged, f_lo, f_hi};
}

// The extended entropy field as a solve_u() sampler.
struct ExtendedFieldSampler {
  const BsplineView3 *field;
  real x, y;
  ExtSpec spec;
  EEOS_HOST_DEVICE SolveFU operator()(real u) const {
    const BsplineEval3 e = aeval_extended(*field, x, u, y, spec);
    return SolveFU{e.f, e.fu};
  }
};

// --- WP1: the pencil (HANDOFF-EntropyEOS-cpp.md WP1, section 8) ------------
//
// x and y do not change during a T-solve, so contracting a field's
// coefficients over them once leaves a 1-D cubic B-spline along u. Six rows
// j0-1 .. j0+4 cover the three u-cells j0-1, j0, j0+1; an iterate then costs
// four coefficients instead of a 64-coefficient 3-D sample. Used only inside
// the physical box, where the extended field is the plain spline.
struct Pencil {
  real p[6];
  int j0;
  real u0, hu;
  real u_min, u_max; // the three cells' extent
};

EEOS_HOST_DEVICE inline Pencil pencil_make(const BsplineView3 &v, real x, real y, real u_start) {
  const BsplineCell cx = bspline_cell(x, v.x0, v.hx, v.nx);
  const BsplineCell cy = bspline_cell(y, v.y0, v.hy, v.ny);
  const Basis4 Bx = bspline_basis(cx.t);
  const Basis4 By = bspline_basis(cy.t);
  const real bx[4] = {Bx.b0, Bx.b1, Bx.b2, Bx.b3};
  const real by[4] = {By.b0, By.b1, By.b2, By.b3};
  Pencil pc;
  pc.j0 = bspline_clamp_int(bspline_cell(u_start, v.u0, v.hu, v.nu).i, 1, v.nu - 3);
  pc.u0 = v.u0;
  pc.hu = v.hu;
  pc.u_min = v.u0 + static_cast<real>(pc.j0 - 1) * v.hu;
  pc.u_max = v.u0 + static_cast<real>(pc.j0 + 2) * v.hu;
  const int nxp2 = v.nx + 2;
  const int nup2 = v.nu + 2;
  for (int m = 0; m < 6; ++m) {
    const int iu = pc.j0 - 1 + m;
    real acc = real(0);
    for (int r = 0; r < 4; ++r) {
      const int base = nxp2 * (iu + nup2 * (cy.i + r));
      real sx = real(0);
      for (int q = 0; q < 4; ++q) sx += bx[q] * v.c[base + cx.i + q];
      acc += by[r] * sx;
    }
    pc.p[m] = acc;
  }
  return pc;
}

// Value, first and second u-derivative of the pencil at u, which must lie in
// [u_min, u_max] (the caller checks).
EEOS_HOST_DEVICE inline Track1D pencil_eval(const Pencil &pc, real u) {
  const real xi = (u - pc.u0) / pc.hu;
  const int j = bspline_clamp_int(static_cast<int>(std::floor(xi)), pc.j0 - 1, pc.j0 + 1);
  const real t = xi - static_cast<real>(j);
  const int k = j - (pc.j0 - 1);
  const Basis4 b = bspline_basis(t);
  const Basis4 d = bspline_dbasis(t);
  const Basis4 h = bspline_d2basis(t);
  const real *q = pc.p + k;
  const real inv_h = real(1) / pc.hu;
  return Track1D{b.b0 * q[0] + b.b1 * q[1] + b.b2 * q[2] + b.b3 * q[3],
                 (d.b0 * q[0] + d.b1 * q[1] + d.b2 * q[2] + d.b3 * q[3]) * inv_h,
                 (h.b0 * q[0] + h.b1 * q[1] + h.b2 * q[2] + h.b3 * q[3]) * (inv_h * inv_h)};
}

// The pencil's entropy as a function of the pencil's field: identity for
// the two-field adapter's sigma.
struct PencilIdentity {
  EEOS_HOST_DEVICE SolveFU operator()(const Track1D &t, real /*u*/) const { return SolveFU{t.f0, t.f1}; }
};

constexpr int kPencilMaxIter = 20;

// Newton for f(u) = target on the pencil from u_start (study/local_solve.jl's
// solve_pencil). Returns false when an iterate leaves the three cells or
// meets a non-positive slope; the caller then runs solve_u() unchanged.
template <class Map>
EEOS_HOST_DEVICE inline bool pencil_solve(const Pencil &pc, const Map &map, real target, real u_start,
                                          real &u_out, int &iters_out) {
  const real f_scale = std::fabs(target) > real(1) ? std::fabs(target) : real(1);
  real u = aeval_clamp(u_start, pc.u_min, pc.u_max);
  for (int it = 1; it <= kPencilMaxIter; ++it) {
    const SolveFU e = map(pencil_eval(pc, u), u);
    if (!(e.fu > real(0))) return false;
    const real g = e.f - target;
    const real u_new = u - g / e.fu;
    if (!(u_new >= pc.u_min && u_new <= pc.u_max)) return false;
    if (std::fabs(g) <= kTSolveResidualTol * f_scale) {
      u_out = u_new;
      iters_out = it;
      return true;
    }
    const real du = u_new - u;
    u = u_new;
    const real u_scale = std::fabs(u) > real(1) ? std::fabs(u) : real(1);
    if (std::fabs(du) <= kTSolveStepTol * u_scale) {
      u_out = u;
      iters_out = it;
      return true;
    }
  }
  return false;
}

} // namespace detail

// --- 2.0.0: the temperature seed (ported from EntropyEOS.jl 2.6.0) ---------
//
// A predictor of a cold T-solve's root: u = log10(T/MeV) as a cubic B-spline
// on (x, eta, y), eta = (asinh(s/s0) - a)/(b - a) placing the entropy in its
// column's physical window, with a(x,y), b(x,y) = asinh(sigma(x,u_lo|u_hi,y)/s0)
// two 2-D cubic B-splines on the same (x, y) grid. Built at about half the
// table's resolution from the seedless view's own cold solve
// (host/adapter_build.cpp). Only a starting point: the safeguarded solve
// still finds the root. An empty seed (u.nx < 4 or a null pointer) predicts
// nothing (NaN).
struct SeedView {
  BsplineView3 u; // axes x, eta in [0,1], y
  const real *ab; // dims (u.nx+2, 2, u.ny+2), ix fastest: plane 0 = a, plane 1 = b
  real s0;
};

EEOS_HOST_DEVICE inline SeedView empty_seed_view() {
  return SeedView{BsplineView3{nullptr, 0, 0, 0, real(0), real(1), real(0), real(1), real(0), real(1)},
                  nullptr, real(1)};
}

// The seed's u at (x, y, s), NaN for an empty seed or a non-finite eta.
// Outside the box the seed predicts from its nearest point: x and y are
// clamped to its grid, eta to [0, 1].
EEOS_HOST_DEVICE inline real seed_u(const SeedView &sd, real x, real y, real s) {
  const BsplineView3 &g = sd.u;
  if (g.c == nullptr || sd.ab == nullptr || g.nx < 4 || g.nu < 4 || g.ny < 4) return nan_real();
  x = detail::aeval_clamp(x, g.x0, g.x0 + static_cast<real>(g.nx - 1) * g.hx);
  y = detail::aeval_clamp(y, g.y0, g.y0 + static_cast<real>(g.ny - 1) * g.hy);
  const detail::BsplineCell cx = detail::bspline_cell(x, g.x0, g.hx, g.nx);
  const detail::BsplineCell cy = detail::bspline_cell(y, g.y0, g.hy, g.ny);
  const detail::Basis4 Bx = detail::bspline_basis(cx.t);
  const detail::Basis4 By = detail::bspline_basis(cy.t);
  const real bx[4] = {Bx.b0, Bx.b1, Bx.b2, Bx.b3};
  const real by[4] = {By.b0, By.b1, By.b2, By.b3};
  const int nxp2 = g.nx + 2;
  real a = real(0), b = real(0);
  for (int r = 0; r < 4; ++r) {
    for (int p = 0; p < 4; ++p) {
      const real w = bx[p] * by[r];
      a += w * sd.ab[(cx.i + p) + nxp2 * (0 + 2 * (cy.i + r))];
      b += w * sd.ab[(cx.i + p) + nxp2 * (1 + 2 * (cy.i + r))];
    }
  }
  real eta = (std::asinh(s / sd.s0) - a) / (b - a);
  if (detail::aeval_is_nan(eta)) return eta;
  eta = detail::aeval_clamp(eta, real(0), real(1));
  const detail::BsplineCell ce = detail::bspline_cell(eta, real(0), g.hu, g.nu);
  const detail::Basis4 Be = detail::bspline_basis(ce.t);
  const real be[4] = {Be.b0, Be.b1, Be.b2, Be.b3};
  const int nup2 = g.nu + 2;
  real u = real(0);
  for (int r = 0; r < 4; ++r) {
    for (int q = 0; q < 4; ++q) {
      const int base = nxp2 * ((ce.i + q) + nup2 * (cy.i + r));
      real sx = real(0);
      for (int p = 0; p < 4; ++p) sx += bx[p] * g.c[base + cx.i + p];
      u += be[q] * by[r] * sx;
    }
  }
  return u;
}

// M3g audit hook: everything the u-HIGH causal slope clamp is built from at
// one seam point, so host/adapter_audit.cpp's extension-band map can report
// the (never expected, but lexicographically resolved) monotonicity-floor /
// causal-cap conflicts without duplicating the arithmetic. See
// EntropyEOSView::u_high_tail_info().
struct UHighTailInfo {
  real alpha;      // sigma's log-tail growth rate dln(sigma)/du (0: log tail inactive)
  real b_raw;      // L's asymptotic b = dln(eps_hat)/du after the monotonicity floor, before the cap
  real b_cap;      // the causal cap on b, (1 + cs2_ext_cap)*alpha (0: inactive)
  real m_L_raw;    // L's phase-2 slope after the monotonicity floor, before the cap
  real m_L_cap;    // b_cap expressed in L-slope units (0: inactive)
  real cap_weight; // 2.0.0: the cap's gate weight mu (aeval_cap_weight()); 0: the cap is gated off
  bool clamped;    // the cap actually lowers the effective slope at this point (mu > 0)
  bool floor_wins; // the cap fell below ext_slope_floor_L -- the floor wins (lexicographic)
};

// Device-portable POD view of a built EntropyEOS (see
// host/adapter_build.hpp): the two fitted splines (sigma = entropy,
// L = log10(eps_cgs + energy_shift_cgs)) plus the scalar parameters and
// physical box the run-time construction needs. sigma/L's BsplineView3::x0
// already carries the kappa density shift, so evaluate() needs no further
// kappa bookkeeping beyond the Stage C division below.
struct EntropyEOSView {
  BsplineView3 sigma, L;

  real kappa;     // <= 1; m_B* = kappa * m_B_table (eos-adapter-F-to-U.md S5)
  real shift_hat; // energy_shift_cgs / c^2
  real conv_t;    // MeV_to_erg / (m_B_table_g * c^2); That_t = conv_t * 10^u
  real inv_c2;    // 1 / c_light_cm_s^2; E = 10^L * inv_c2 = eps_hat + shift_hat

  real x_lo, x_hi; // physical box in x* = log10(rho* [g/cc])
  real u_lo, u_hi; // physical box in u = log10(T [MeV])
  real y_lo, y_hi; // physical box in y = Ye

  // M2d-2 domain extensions (eos-adapter-F-to-U.md S7 / this file's TAIL
  // MATHEMATICS): the extended box -- BuildOptions::ext_cells grid cells
  // beyond the physical box on every side of x and u -- that evaluate()
  // tails into instead of hard-clamping, plus the per-field u-direction
  // monotonicity-guard slope floors (BuildOptions::ext_slope_floor_sigma /
  // _L). Ye has no extension (never iterated -- still a hard clamp+flag).
  real x_ext_lo, x_ext_hi;
  real u_ext_lo, u_ext_hi;
  real ext_slope_floor_sigma, ext_slope_floor_L;

  // M3g (eos-causal-tail.md / this file's "CAUSAL TAILS"): the causality
  // bound the u-HIGH tail's asymptotic slopes are held to,
  // b_eff <= (1 + cs2_ext_cap)*alpha_eff, i.e. c_s^2(tail) <= cs2_ext_cap.
  // BuildOptions::cs2_ext_cap, default 0.99 (matching the M3f data-side
  // cs2_cap).
  real cs2_ext_cap;

  int max_iter; // T-solve iteration cap (default 50, set at build)

  // 2.0.0 (CODE.md "M5a"; ported from EntropyEOS.jl 2.x):
  SeedView seed;      // cold-start predictor of the T-solve's root (empty: none)
  real s_width_min;   // lower bound on srange_extended()'s width over the extended box (0: unknown)
  int use_pencil;     // WP1: run the T-solve on a 1-D pencil inside the box (0: the 1.x path)
  unsigned long long fingerprint; // identity of the raw table the view was built from (0: unknown)

  // U(rho*, s, Ye) and its derivatives. u_guess is a warm start in
  // u = log10(T/MeV), or NaN for a cold start (then the seed supplies one
  // where it can). A warm start samples the T bracket's ends only when the
  // solve needs them (EntropyEOS.jl's EOS-14).
  EEOS_HOST_DEVICE EOSPoint evaluate(real rho_star, real s, real ye, real u_guess) const;

  // evaluate(), also returning the extended entropy window at this point
  // (srange_extended()'s values, sampled by the eager solve anyway).
  EEOS_HOST_DEVICE EOSPoint evaluate_windowed(real rho_star, real s, real ye, real u_guess,
                                              SRange &window) const;

  // The shared body of the two above: with need_window false, `window` may
  // come back holding NaNs.
  EEOS_HOST_DEVICE EOSPoint evaluate_solved(real rho_star, real s, real ye, real u_guess, bool need_window,
                                            SRange &window) const;

  // Inverts the energy instead of the entropy: the state at (rho*, Ye) whose
  // U equals `U`, by one T-solve on L, with its entropy in s_out. Used by
  // con2prim's cold seed (EntropyEOS.jl 2.1.0). An energy below the extended
  // bracket returns its cold end.
  // n_iter does not apply (the solve is capped like evaluate()'s); it is
  // the generic interface's iteration cap (detail::entropy_from_energy_generic).
  EEOS_HOST_DEVICE EOSPoint entropy_from_energy(real rho_star, real ye, real U, real u_guess, int n_iter,
                                                real &s_out) const;

  // A lower bound on the width of the extended entropy window anywhere in
  // the extended box (0 if unknown); con2prim's Newton skips sampling the
  // window for a step shorter than a quarter of it.
  EEOS_HOST_DEVICE real s_width_bound() const { return s_width_min; }

  // The generic EOS interface (con2prim.hpp, state_policy.hpp).
  EEOS_HOST_DEVICE real kappa_value() const { return kappa; }
  EEOS_HOST_DEVICE real logrho_lo() const { return x_lo; }
  EEOS_HOST_DEVICE real logrho_hi() const { return x_hi; }
  EEOS_HOST_DEVICE real ye_lo() const { return y_lo; }
  EEOS_HOST_DEVICE real ye_hi() const { return y_hi; }

  // 2.0.0, for the audits that serve both representations: the fitted grid,
  // and the extended entropy with its u-derivative.
  EEOS_HOST_DEVICE const BsplineView3 &grid() const { return sigma; }
  EEOS_HOST_DEVICE detail::SolveFU sigma_fu(real x, real u, real y) const {
    const BsplineEval3 e = detail::aeval_extended(sigma, x, u, y, sigma_ext_spec());
    return detail::SolveFU{e.f, e.fu};
  }

  // Where an evaluation at (rho*, Ye) samples: x = log10(rho*) placed in the
  // extended box and Ye clamped, with the flags that placing them sets.
  EEOS_HOST_DEVICE unsigned locate(real rho_star, real ye, real &x_use, real &y) const;

  // The per-field extension parameters aeval_extended() takes (M3g; see
  // detail::ExtSpec). `b_cap` for L comes from u_high_b_cap() below, and is
  // 0 whenever the query does not sit above the u_hi seam.
  EEOS_HOST_DEVICE detail::ExtSpec sigma_ext_spec() const {
    return detail::ExtSpec{x_lo,
                           x_hi,
                           u_lo,
                           u_hi,
                           x_ext_lo,
                           ext_slope_floor_sigma,
                           /*x_low_log=*/true,
                           /*u_high_log=*/true,
                           /*u_high_b_cap=*/real(0),
                           shift_hat,
                           inv_c2};
  }
  EEOS_HOST_DEVICE detail::ExtSpec L_ext_spec(real b_cap,
                                              detail::SigmaUHigh lock = detail::SigmaUHigh{
                                                  real(0), real(0), real(0), real(0)}) const {
    return detail::ExtSpec{x_lo,
                           x_hi,
                           u_lo,
                           u_hi,
                           x_ext_lo,
                           ext_slope_floor_L,
                           /*x_low_log=*/false,
                           /*u_high_log=*/false,
                           b_cap,
                           shift_hat,
                           inv_c2,
                           lock.alpha,
                           lock.g_xu,
                           lock.g_x,
                           lock.g_xx,
                           lock.alpha > real(0) ? cs2_ext_cap : real(0)};
  }

  // M3g: the causal cap on b = dln(eps_hat)/du for an L evaluation whose u
  // sits above the u_hi seam, at the x already clamped into the extended
  // box (x_use in evaluate()). One extra sigma spline sample, taken only on
  // the u-high tail path -- in-box evaluations never call this.
  EEOS_HOST_DEVICE real u_high_b_cap(real x_use, real y) const {
    const real x_seam = detail::aeval_clamp(x_use, x_lo, x_hi);
    const real alpha =
        detail::aeval_sigma_u_high_alpha(sigma, x_seam, u_hi, y, ext_slope_floor_sigma);
    return alpha > real(0) ? (real(1) + cs2_ext_cap) * alpha : real(0);
  }

  // M3g audit hook (see UHighTailInfo): the u-high seam's clamp arithmetic
  // at (rho*, Ye), for host/adapter_audit.cpp's extension-band map.
  EEOS_HOST_DEVICE UHighTailInfo u_high_tail_info(real rho_star, real ye) const;

  // The chain-rule half of evaluate() (its steps 4-6), at an already-located
  // point: `x_use` is x = log10(rho*) clamped into the EXTENDED box, `u` the
  // solved log10(T_MeV), `y` the clamped Ye, and `flags`/`iters` are copied
  // into the returned EOSPoint verbatim. evaluate() is exactly "locate u,
  // then call this", so the two never drift apart.
  //
  // Exposed because M3g's extension-band map (host/adapter_audit.cpp class E)
  // walks a band in NATIVE (x, u, y) coordinates, where running the T-solve
  // would only re-derive the u it was handed -- 3 spline samples per point
  // instead of ~12, over tens of millions of points.
  EEOS_HOST_DEVICE EOSPoint eval_at(real x_use, real u, real y, unsigned flags, int iters) const;

  // Pointwise PHYSICAL entropy range [sigma(u_lo), sigma(u_hi)] (unchanged
  // from M2b/M2c -- see eos-adapter-F-to-U.md S7's srange definition).
  EEOS_HOST_DEVICE SRange srange(real rho_star, real ye) const;

  // M2d-2: the same pointwise range evaluated at the EXTENDED box edges
  // (x clamped to [x_ext_lo,x_ext_hi], u = u_ext_lo/u_ext_hi), i.e. the
  // widest s an evaluate() call at this (rho*, Ye) can resolve before
  // hitting the hard clamp at the extended edge. Solver bracketing (M3)
  // wants both this and the physical srange().
  EEOS_HOST_DEVICE SRange srange_extended(real rho_star, real ye) const;

  // M2d-2 audit/testing hook: the extended entropy spline's *value* at an
  // arbitrary (rho*, u=log10(T_MeV), Ye) -- u need not lie in the physical
  // [u_lo,u_hi] box, only the extended one (clamped here if it does not).
  // Lets a caller pick a point in the designed extension zone by its
  // native (x,u,y) coordinates and recover the s that evaluate() would
  // need to land back on it (see tests/test_adapter.cpp's extended-T-solve
  // round trip and host/adapter_audit.cpp's extension-seam-jump audit).
  EEOS_HOST_DEVICE real sigma_extended(real rho_star, real u, real ye) const;
};

EEOS_HOST_DEVICE inline SRange EntropyEOSView::srange(real rho_star, real ye) const {
  const real x = detail::aeval_clamp(std::log10(rho_star), x_lo, x_hi);
  const real y = detail::aeval_clamp(ye, y_lo, y_hi);
  const BsplineEval3 slo = bspline_eval3(sigma, x, u_lo, y);
  const BsplineEval3 shi = bspline_eval3(sigma, x, u_hi, y);
  return SRange{slo.f, shi.f};
}

EEOS_HOST_DEVICE inline SRange EntropyEOSView::srange_extended(real rho_star, real ye) const {
  const real x = detail::aeval_clamp(std::log10(rho_star), x_ext_lo, x_ext_hi);
  const real y = detail::aeval_clamp(ye, y_lo, y_hi);
  const detail::ExtSpec spec = sigma_ext_spec();
  const BsplineEval3 slo = detail::aeval_extended(sigma, x, u_ext_lo, y, spec);
  const BsplineEval3 shi = detail::aeval_extended(sigma, x, u_ext_hi, y, spec);
  return SRange{slo.f, shi.f};
}

EEOS_HOST_DEVICE inline real EntropyEOSView::sigma_extended(real rho_star, real u, real ye) const {
  const real x = detail::aeval_clamp(std::log10(rho_star), x_ext_lo, x_ext_hi);
  const real y = detail::aeval_clamp(ye, y_lo, y_hi);
  const real uu = detail::aeval_clamp(u, u_ext_lo, u_ext_hi);
  return detail::aeval_extended(sigma, x, uu, y, sigma_ext_spec()).f;
}

namespace detail {

// The M3g/2.0.0 audit arithmetic shared by both views' u_high_tail_info():
// `sh` is sigma's log-tail data at the seam, `Lb` L's seam sample, `hu` the
// u grid cell. Mirrors aeval_u_high_effective() exactly.
EEOS_HOST_DEVICE inline UHighTailInfo aeval_u_high_tail_info(const SigmaUHigh &sh, const BsplineEval3 &Lb, real hu,
                                                              real floor_L, real cs2_ext_cap, real shift_hat,
                                                              real inv_c2) {
  UHighTailInfo info;
  info.alpha = sh.alpha;
  info.b_cap = info.alpha > real(0) ? (real(1) + cs2_ext_cap) * info.alpha : real(0);
  const Track1D t = aeval_floor_slope(Track1D{Lb.f, Lb.fu, Lb.fuu}, real(1), hu, floor_L);
  info.m_L_raw = aeval_phase2_slope(t, real(1), hu);
  info.m_L_cap = info.b_cap > real(0) ? aeval_L_slope_cap(Lb.f, info.b_cap, shift_hat, inv_c2) : real(0);

  const real E = std::pow(real(10), Lb.f) * inv_c2;
  const real eps = E - shift_hat;
  info.b_raw = eps > real(0) ? kLn10 * info.m_L_raw * E / eps : real(0);

  info.floor_wins = info.m_L_cap > real(0) && floor_L > real(0) && info.m_L_cap < floor_L;
  const real hi = info.floor_wins ? floor_L : info.m_L_cap;
  info.cap_weight = real(0);
  if (info.m_L_cap > real(0) && info.alpha > real(0)) {
    const real w3 = hu / real(3);
    const real r = info.m_L_raw / info.alpha;
    info.cap_weight = aeval_cap_weight(
        aeval_tail_c_inf(Lb.fx + w3 * Lb.fxu, sh.g_x + w3 * sh.g_xu, Lb.fxx, sh.g_xx, r), cs2_ext_cap);
  }
  info.clamped = info.m_L_cap > real(0) && info.m_L_raw > hi && info.cap_weight > real(0);
  return info;
}

} // namespace detail

// M3g: recompute the u-high seam's clamp arithmetic at one (rho*, Ye) --
// exactly the quantities aeval_extended() derives internally on the L
// u-high path, exposed for the extension-band audit.
EEOS_HOST_DEVICE inline UHighTailInfo EntropyEOSView::u_high_tail_info(real rho_star, real ye) const {
  const real x_seam = detail::aeval_clamp(std::log10(rho_star), x_lo, x_hi);
  const real y = detail::aeval_clamp(ye, y_lo, y_hi);

  const detail::SigmaUHigh sh =
      detail::aeval_sigma_u_high(sigma, x_seam, u_hi, y, ext_slope_floor_sigma);
  return detail::aeval_u_high_tail_info(sh, bspline_eval3(L, x_seam, u_hi, y), L.hu, ext_slope_floor_L,
                                        cs2_ext_cap, shift_hat, inv_c2);
}

namespace detail {

// The two-field chain rule (eos-adapter-F-to-U.md S3.1; evaluate()'s steps
// 5-6) at a located point, from the extended sigma and L samples there.
// 2.0.0: a free function so that the free-energy view's domain extensions,
// which derive sigma and L from their one field, use the same arithmetic.
EEOS_HOST_DEVICE inline EOSPoint two_field_point(const BsplineEval3 &sig, const BsplineEval3 &Lv, real x_use, real u,
                                                 real kappa, real shift_hat, real conv_t, real inv_c2, unsigned flags,
                                                 int iters) {
  // --- 5: chain rule -------------------------------------------------------
  const real lambda = kLn10;
  const real rho_eff = std::pow(real(10), x_use); // rho* at the (possibly extended) solved point
  const real That_t = conv_t * std::pow(real(10), u);

  // Stage A part 1: undo the log10-energy fit analytically.
  // E = 10^L / c^2 = eps_hat + shift_hat.
  const real E = std::pow(real(10), Lv.f) * inv_c2;
  const real eps_hat = E - shift_hat;

  const real eps_x = lambda * E * Lv.fx;
  const real eps_u = lambda * E * Lv.fu;
  const real eps_y = lambda * E * Lv.fy;
  const real eps_xx = lambda * E * (Lv.fxx + lambda * Lv.fx * Lv.fx);
  const real eps_uu = lambda * E * (Lv.fuu + lambda * Lv.fu * Lv.fu);
  const real eps_xu = lambda * E * (Lv.fxu + lambda * Lv.fx * Lv.fu);

  // Stage A part 2: (x,u) spline partials -> physical (rho*, That_t)
  // partials, for sigma and eps alike.
  const real inv_lrho = real(1) / (lambda * rho_eff);
  const real inv_lrho2 = inv_lrho * inv_lrho;
  const real inv_lT = real(1) / (lambda * That_t);
  const real inv_lT2 = inv_lT * inv_lT;

  const real sig_rho = sig.fx * inv_lrho;
  const real sig_rhorho = (sig.fxx - lambda * sig.fx) * inv_lrho2;
  const real sig_T = sig.fu * inv_lT;
  const real sig_TT = (sig.fuu - lambda * sig.fu) * inv_lT2;
  const real sig_rhoT = sig.fxu / (lambda * lambda * rho_eff * That_t);
  const real sig_y = sig.fy;

  const real eps_rho = eps_x * inv_lrho;
  const real eps_rhorho = (eps_xx - lambda * eps_x) * inv_lrho2;
  const real eps_T = eps_u * inv_lT;
  const real eps_TT = (eps_uu - lambda * eps_u) * inv_lT2;
  const real eps_rhoT = eps_xu / (lambda * lambda * rho_eff * That_t);

  // Stage B: implicit function theorem (eos-adapter-F-to-U.md S3.1), with
  // "T" meaning That_t and "e"/"sigma" the physical partials above.
  const real T_s = real(1) / sig_T;
  const real T_rho = -sig_rho / sig_T;
  const real T_rhos = -(sig_rhoT + sig_TT * T_rho) / (sig_T * sig_T);
  const real T_rhorho = -(sig_rhorho + real(2) * sig_rhoT * T_rho + sig_TT * T_rho * T_rho) / sig_T;

  const real Uh = eps_hat;
  const real Uh_s = eps_T * T_s;
  const real Uh_rho = eps_rho + eps_T * T_rho;
  const real Uh_rhos = eps_rhoT * T_s + eps_TT * T_rho * T_s + eps_T * T_rhos;
  const real Uh_rhorho = eps_rhorho + real(2) * eps_rhoT * T_rho + eps_TT * T_rho * T_rho + eps_T * T_rhorho;
  const real mu_h = eps_y + eps_T * (-sig_y / sig_T);

  // Stage C: kappa re-zeroing transform (eos-adapter-F-to-U.md S5).
  const real U = (real(1) + Uh) / kappa - real(1);
  const real U_rho = Uh_rho / kappa;
  const real U_s = Uh_s / kappa;
  const real U_rhorho = Uh_rhorho / kappa;
  const real U_rhos = Uh_rhos / kappa;
  const real mu_tilde = mu_h / kappa;

  // --- 6: derived quantities -----------------------------------------------
  const real p = rho_eff * rho_eff * U_rho;
  const real h = real(1) + U + p / rho_eff;
  const real cs2 = (real(2) * rho_eff * U_rho + rho_eff * rho_eff * U_rhorho) / h;
  if (!(cs2 < real(1))) {
    flags |= flag_cs2_acausal;
  }
  if (!(cs2 > real(0))) {
    flags |= flag_cs2_nonpositive;
  }

  EOSPoint pt;
  pt.U = U;
  pt.U_rho = U_rho;
  pt.U_s = U_s;
  pt.U_rhorho = U_rhorho;
  pt.U_rhos = U_rhos;
  pt.That = U_s;
  pt.p = p;
  pt.h = h;
  pt.cs2 = cs2;
  pt.T_F_MeV = std::pow(real(10), u);
  pt.mu_tilde = mu_tilde;
  pt.u_solved = u;
  pt.iters = iters;
  pt.flags = flags;
  return pt;
}

} // namespace detail

EEOS_HOST_DEVICE inline unsigned EntropyEOSView::locate(real rho_star, real ye, real &x_use,
                                                       real &y) const {
  unsigned flags = 0u;
  // x_use is x itself if in range, softly extended (still tailed, not
  // clamped) up to x_ext_lo/hi, hard-clamped only beyond that (S3 steps
  // 1-2 / S7, M2d-2).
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

namespace detail {
// What the T-solve's result adds to the flags. M2d-2: flag_ext_s_low/high
// are set by comparing the SOLVED u against the physical box, not by
// pre-clamping s (EOSPoint's doc comment).
EEOS_HOST_DEVICE inline unsigned aeval_landing_flags(real u, real u_lo, real u_hi, unsigned flags,
                                                     bool converged) {
  if (!converged) flags |= flag_maxiter;
  if (u < u_lo) {
    flags |= flag_ext_s_low;
  } else if (u > u_hi) {
    flags |= flag_ext_s_high;
  }
  return flags;
}
} // namespace detail

EEOS_HOST_DEVICE inline EOSPoint EntropyEOSView::evaluate(real rho_star, real s, real ye,
                                                           real u_guess) const {
  SRange window;
  return evaluate_solved(rho_star, s, ye, u_guess, false, window);
}

EEOS_HOST_DEVICE inline EOSPoint EntropyEOSView::evaluate_windowed(real rho_star, real s, real ye,
                                                                    real u_guess, SRange &window) const {
  return evaluate_solved(rho_star, s, ye, u_guess, true, window);
}

EEOS_HOST_DEVICE inline EOSPoint EntropyEOSView::evaluate_solved(real rho_star, real s, real ye,
                                                                  real u_guess, bool need_window,
                                                                  SRange &window) const {
  real x_use, y;
  unsigned flags = locate(rho_star, ye, x_use, y);

  // With no warm start, the seed table supplies one where it can; the solve
  // is the same safeguarded one either way, it only starts nearer the root.
  const real u_start = detail::aeval_is_nan(u_guess) ? seed_u(seed, x_use, y, s) : u_guess;

  // WP1: inside the physical box in x, try the pencil first; any iterate
  // leaving its three cells (or a non-positive slope) falls back to the
  // full solve below, unchanged.
  if (use_pencil != 0 && !need_window && !detail::aeval_is_nan(u_start) && x_use >= x_lo &&
      x_use <= x_hi) {
    const detail::Pencil pc = detail::pencil_make(sigma, x_use, y, u_start);
    real u;
    int iters;
    if (detail::pencil_solve(pc, detail::PencilIdentity{}, s, u_start, u, iters)) {
      const real nan = nan_real();
      window = SRange{nan, nan};
      return eval_at(x_use, u, y, detail::aeval_landing_flags(u, u_lo, u_hi, flags, true), iters);
    }
  }

  // T-solve, sigma_ext(x_use,u,y) = s for u, on the EXTENDED u bracket
  // (M2d-2). sigma_ext is monotone in u by the u-tail's slope-floor guard,
  // so the bracket is globally invertible; its ends are the extended entropy
  // window at this point.
  const detail::ExtendedFieldSampler smp{&sigma, x_use, y, sigma_ext_spec()};
  const detail::USolve r = detail::solve_u(smp, s, u_ext_lo, u_ext_hi, u_start, max_iter, need_window);
  window = SRange{r.f_lo, r.f_hi};
  flags = detail::aeval_landing_flags(r.u, u_lo, u_hi, flags, r.converged);

  // --- 4-6: chain rule and derived quantities at the located point -------
  return eval_at(x_use, r.u, y, flags, r.iters);
}

EEOS_HOST_DEVICE inline EOSPoint EntropyEOSView::entropy_from_energy(real rho_star, real ye, real U,
                                                                      real u_guess, int /*n_iter*/,
                                                                      real &s_out) const {
  real x_use, y;
  unsigned flags = locate(rho_star, ye, x_use, y);
  // U = (1 + Uh)/kappa - 1 and Uh + shift_hat = 10^L/c^2, so a target in U
  // is one in L. The causal cap on L's tail slope applies only above the
  // seam and does not depend on u, so passing it (and the lock data its
  // 2.0.0 gate needs) everywhere solves exactly the field eval_at() samples.
  const real E_target = (kappa * (real(1) + U) - real(1) + shift_hat) / inv_c2;
  real u = u_ext_lo;
  int iters = 0;
  bool converged = true;
  if (E_target > real(0)) {
    const detail::SigmaUHigh sh =
        detail::aeval_sigma_u_high(sigma, detail::aeval_clamp(x_use, x_lo, x_hi), u_hi, y, ext_slope_floor_sigma);
    const real b_cap = sh.alpha > real(0) ? (real(1) + cs2_ext_cap) * sh.alpha : real(0);
    const detail::ExtendedFieldSampler smp{&L, x_use, y, L_ext_spec(b_cap, sh)};
    const detail::USolve r =
        detail::solve_u(smp, std::log10(E_target), u_ext_lo, u_ext_hi, u_guess, max_iter, true);
    u = r.u;
    iters = r.iters;
    converged = r.converged;
  }
  flags = detail::aeval_landing_flags(u, u_lo, u_hi, flags, converged);
  s_out = detail::aeval_extended(sigma, x_use, u, y, sigma_ext_spec()).f;
  return eval_at(x_use, u, y, flags, iters);
}

EEOS_HOST_DEVICE inline EOSPoint EntropyEOSView::eval_at(real x_use, real u, real y, unsigned flags,
                                                          int iters) const {
  // --- 4: spline evaluations at the located point (extended) -------------
  const BsplineEval3 sig = detail::aeval_extended(sigma, x_use, u, y, sigma_ext_spec());
  // M3g: above the u_hi seam, L's tail slope is held to the causal bound
  // b <= (1 + cs2_ext_cap)*alpha, alpha being sigma's own log-tail growth
  // rate at the same seam (one extra sigma sample, on this path only); M3k:
  // the same sample's g_xu locks L's secondary track to the drift-free ratio.
  detail::SigmaUHigh sh{real(0), real(0), real(0), real(0)};
  if (u > u_hi) {
    sh = detail::aeval_sigma_u_high(sigma, detail::aeval_clamp(x_use, x_lo, x_hi), u_hi, y,
                                     ext_slope_floor_sigma);
  }
  const real b_cap = sh.alpha > real(0) ? (real(1) + cs2_ext_cap) * sh.alpha : real(0);
  const BsplineEval3 Lv =
      detail::aeval_extended(L, x_use, u, y, L_ext_spec(b_cap, sh));

  return detail::two_field_point(sig, Lv, x_use, u, kappa, shift_hat, conv_t, inv_c2, flags, iters);
}

} // namespace eeos
