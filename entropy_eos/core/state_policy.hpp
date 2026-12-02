// entropy_eos/core/state_policy.hpp
//
// The state policy, in two levels (2.0.0, ported from EntropyEOS.jl 2.0 and
// 2.5; CODE.md "State policy"; con2prim-entropy-rapidity.md S11). Header-only
// device code, templated on the EOS (core/analytic_eos.hpp lists the
// interface).
//
// Level 1, con2prim_safe(), never fails, for any input whatsoever --
// non-finite garbage, vacuum, a collapse state, a superluminal momentum
// demand, an energy outside anything the table can express. It returns the
// valid state closest to the input, by one rule per face of the valid range,
// and flags each face that was active. It has no notion of an atmosphere or
// of collapse.
//
// Level 2, apply_policy(), decides what a state should become. The reference
// implementation replaces it by the atmosphere where 1.x did. An application
// with its own rules replaces that function rather than configuring it.
//
//   out = con2prim_safe(eos, in, opts, proj);      // level 1: projection
//   out = apply_policy(eos, in, out, proj, pol);   // level 2: physics
//
// The valid range (ProjectionOptions): rho in [rho_min, rho_max], Ye in the
// table's range, s in the physical window srange(rho, Ye), w <= w_cap. Each
// face fixes one primitive and frees one conservative; everything else is
// kept, to the solver's tolerance:
//
//   face     flag                    what gives way
//   rho_min  flag_pol_rho_floored    S lowered to w = acosh(D'/rho_min), D raised to D' = max(D, rho_min)
//   rho_max  flag_pol_rho_ceiled     D lowered
//   Ye       flag_pol_ye_floored/    D_Y = Ye*D with Ye clamped
//            flag_pol_ye_ceiled
//   s_min    flag_pol_s_floored      tau raised
//   s_max    flag_pol_s_ceiled       tau lowered
//   w_cap    flag_pol_w_ceiled       S lowered
//
// Each face is tested with the slack kFaceSlack (1e-7, relative to the value
// for rho and w and to the window's width for s; one ulp for Ye), so that a
// state written onto a face is a fixed point; states are written exactly onto
// the face. Two outcomes are not projections: flag_pol_nonfinite (a
// non-finite input, D <= 0 or B^2 < 0) and flag_pol_not_converged (the solve
// failed, but the diagnosis finds a valid state inside the range). Both
// return a fixed valid state (rho_min, at rest, s_min) only so that a kernel
// never propagates NaN; level 2 is expected to replace it.
//
// Every output goes through primitives: the conservatives come out of
// prim2con, never edited by hand, so con2prim(returned cons) reproduces the
// returned primitives by construction. policy_flags == 0 means the input was
// already valid, and then `cons` is the input bit for bit.
//
// Units: adapter units throughout (rho = rho*, kappa-rescaled g/cc).

#pragma once

#include <cmath>

#include "entropy_eos/core/con2prim.hpp"
#include "entropy_eos/core/defs.hpp"
#include "entropy_eos/core/faces.hpp"
#include "entropy_eos/core/prim2con.hpp"

namespace eeos {

// The valid range con2prim_safe() projects onto. A zero or non-finite field
// means "not set": rho_min and rho_max then default to the EOS's density box,
// and w_cap to a Lorentz factor of 100. Densities are kappa-rescaled g/cc.
// rho_max is clamped to the top of the density box and w_cap to the default
// Con2PrimOptions::w_max (12), because con2prim never searches beyond either: a
// state projected past them could not be solved again. A caller who lowers
// Con2PrimOptions::w_max must keep it at or above w_cap.
struct ProjectionOptions {
  real rho_min = real(0);
  real rho_max = real(0);
  real w_cap = real(0);
};

// The reference physics of apply_policy(): when a state goes to the
// atmosphere, and what the atmosphere is.
//   s_atm: the atmosphere's entropy, clamped into the window at rho_min; NaN
//          means the window's minimum, the coldest atmosphere.
//   ye_atm: NaN means the incoming state's, clamped.
//   atm_trigger: a state with D < atm_trigger*rho_min goes to the atmosphere
//          (a non-positive or non-finite value means 1).
//   collapse_to_atmosphere: a state on the rho_max face goes to the atmosphere.
struct PolicyOptions {
  real s_atm = nan_real();
  real ye_atm = nan_real();
  real atm_trigger = real(1.01);
  bool collapse_to_atmosphere = false;
};

// A primitive state in the variables the projection bounds.
struct PrimState {
  real rho, s, ye, w;
};

// The never-fails result: the recovered state, *and* the conserved state that
// prim2con generates from it; the caller adopts `cons`. policy_flags, not
// base.result, is the validity signal. `solved` says whether con2prim ran,
// and base.result is then what it returned.
struct Con2PrimSafeOut {
  Con2PrimOut base;
  Prim2ConOut cons;
  unsigned policy_flags;
  bool solved;
};

// What con2prim_safe_start() hands to con2prim_safe_finish().
struct Con2PrimSafeStage {
  Con2PrimStage c2p;
  real ye;
  unsigned flags;
  int branch;
  bool done;
};

EEOS_HOST_DEVICE inline bool is_done(const Con2PrimSafeStage &st) { return st.done; }

namespace detail {

// Which branch of con2prim_safe the first stage took.
constexpr int kSafeNonfinite = 0; // no solve: the input is not a state
constexpr int kSafeRhoFloor = 1;  // D below rho_min: put at rest at rho_min
constexpr int kSafeRhoCeil = 2;   // D above rho_max*cosh(w_cap): on rho_max
constexpr int kSafeOrdinary = 3;  // solved, then diagnosed if not inside

// The conditions under which a try in con2prim_safe is the answer.
constexpr int kTryAlways = 0;    // no condition: no other face can be active
constexpr int kTryCold = 1;      // on an edge, f2 > 0: tau raised
constexpr int kTryHot = 2;       // on an edge, f2 < 0: tau lowered
constexpr int kTrySLowered = 3;  // at w_hi, phi < 0: S lowered
constexpr int kTryDLowered = 4;  // at rho_max, rho_max*cosh w < D: D lowered

// One candidate solve in con2prim_safe: an edge root, or a face solve at fixed rho.
struct FaceTry {
  bool edge;
  bool upper;
  real rho;
  real w;
  bool free_w;
  unsigned flags;
  int cond;
};

// --- Resolving unset options (positive tests, so a NaN falls through) ----

template <class EOS> EEOS_HOST_DEVICE inline real proj_rho_max(const EOS &eos, const ProjectionOptions &proj) {
  const real top = std::pow(real(10), eos.logrho_hi());
  return (c2p_is_finite(proj.rho_max) && proj.rho_max > real(0) && proj.rho_max < top) ? proj.rho_max : top;
}

template <class EOS> EEOS_HOST_DEVICE inline real proj_rho_min(const EOS &eos, const ProjectionOptions &proj) {
  const real lo = (c2p_is_finite(proj.rho_min) && proj.rho_min > real(0)) ? proj.rho_min
                                                                           : std::pow(real(10), eos.logrho_lo());
  const real hi = proj_rho_max(eos, proj);
  return lo > hi ? hi : lo;
}

EEOS_HOST_DEVICE inline real proj_w_cap(const ProjectionOptions &proj) {
  const real w = (c2p_is_finite(proj.w_cap) && proj.w_cap > real(0)) ? proj.w_cap : std::acosh(real(100));
  const real w_max = Con2PrimOptions().w_max;
  return w < w_max ? w : w_max;
}

EEOS_HOST_DEVICE inline real pol_atm_trigger(const PolicyOptions &pol) {
  return (c2p_is_finite(pol.atm_trigger) && pol.atm_trigger > real(0)) ? pol.atm_trigger : real(1);
}

EEOS_HOST_DEVICE inline bool con_finite(const Con2PrimIn &in) {
  return c2p_is_finite(in.D) && c2p_is_finite(in.tau) && c2p_is_finite(in.D_Y) && c2p_is_finite(in.S_par) &&
         c2p_is_finite(in.S_perp) && c2p_is_finite(in.B2);
}

// The Ye faces. A value within one ulp of the table's range is valid, since
// Ye*D/D can come back one ulp off.
template <class EOS> EEOS_HOST_DEVICE inline real clamp_ye(const EOS &eos, real ye, unsigned &flags) {
  const real lo = eos.ye_lo(), hi = eos.ye_hi();
  if (ye < std::nextafter(lo, -real(1) / real(0))) {
    flags = flag_pol_ye_floored;
    return lo;
  }
  if (ye > std::nextafter(hi, real(1) / real(0))) {
    flags = flag_pol_ye_ceiled;
    return hi;
  }
  flags = 0u;
  return ye;
}

// The s face that s lies beyond, to the slack, or 0 inside the window.
EEOS_HOST_DEVICE inline unsigned s_face(const SRange &sr, real s) {
  const real slack = kFaceSlack * (sr.s_max - sr.s_min);
  if (s < sr.s_min - slack) return flag_pol_s_floored;
  if (s > sr.s_max + slack) return flag_pol_s_ceiled;
  return 0u;
}

// The rapidities at which a state keeping D has rho in [rho_min, rho_max]
// and w <= w_cap; hi_is_cap says whether w_cap or rho_min bounds it above.
EEOS_HOST_DEVICE inline void valid_w_interval(real D, real rho_min, real rho_max, real w_cap, real &w_lo,
                                              real &w_hi, bool &hi_is_cap) {
  real q = D / rho_min;
  const real w_rhomin = std::acosh(q > real(1) ? q : real(1));
  hi_is_cap = w_cap <= w_rhomin;
  w_hi = hi_is_cap ? w_cap : w_rhomin;
  q = D / rho_max;
  w_lo = std::acosh(q > real(1) ? q : real(1));
  if (w_lo > w_hi) w_lo = w_hi;
}

// The placeholder output of a first stage that is not done: no EOS call, all NaN.
EEOS_HOST_DEVICE inline Con2PrimSafeOut nan_safe_out() {
  const real n = nan_real();
  return Con2PrimSafeOut{c2p_nan_out(), Prim2ConOut{n, n, n, n, n, n}, 0u, false};
}

} // namespace detail

// The valid range with everything but its floor density taken from the EOS:
// rho_max at the top of the density box, w_cap at a Lorentz factor of 100
// (proj_w_cap() clamps it to the solver's default w_max = 12).
template <class EOS> EEOS_HOST_DEVICE inline ProjectionOptions default_projection(const EOS &eos, real rho_min) {
  return ProjectionOptions{rho_min, std::pow(real(10), eos.logrho_hi()), std::acosh(real(100))};
}

// Whether s and Ye lie inside their faces of the valid range at density rho,
// to the slack con2prim_safe() tests them with. rho is not tested against a
// range. A non-finite argument or rho <= 0 gives false. This is the validity
// test for states an application makes itself (by reconstruction, say):
// every state con2prim_safe() or project_prim_state() returns passes it.
template <class EOS> EEOS_HOST_DEVICE inline bool inside_window(const EOS &eos, real rho, real s, real ye) {
  using namespace detail;
  if (!(c2p_is_finite(rho) && rho > real(0) && c2p_is_finite(s) && c2p_is_finite(ye))) return false;
  unsigned fy;
  clamp_ye(eos, ye, fy);
  if (fy != 0u) return false;
  return s_face(eos.srange(rho, ye), s) == 0u;
}

namespace detail {

// What con2prim_safe returns where there is nothing to project: at rho_min,
// at rest, at the window's minimum, with the (clamped) ye, or the middle of
// the Ye range where there is none.
template <class EOS>
EEOS_HOST_DEVICE inline PrimState fixed_state(const EOS &eos, const ProjectionOptions &proj, real ye = nan_real()) {
  const real rho = proj_rho_min(eos, proj);
  if (!c2p_is_finite(ye)) ye = real(0.5) * (eos.ye_lo() + eos.ye_hi());
  return PrimState{rho, eos.srange(rho, ye).s_min, ye, real(0)};
}

// Regenerate conserved variables from a projected primitive state. The
// velocity's direction relative to B is taken from the incoming momentum at
// the projected state's own enthalpy density, so a face that lowers S scales
// it, never turns it.
template <class EOS>
EEOS_HOST_DEVICE inline Con2PrimSafeOut package_out(const EOS &eos, const PrimState &ps, const Con2PrimIn &in,
                                                    real B2, real u, C2PResult res, int it_n, int it_f,
                                                    unsigned flags, bool solved) {
  const EOSPoint pt = eos.evaluate(ps.rho, ps.s, ps.ye, u);
  const real W = std::cosh(ps.w);
  const real v = std::tanh(ps.w);
  real cos_vB, V_unused;
  velocity_direction(in.S_par, in.S_perp, B2, ps.rho * pt.h * W * W, cos_vB, V_unused);
  const Prim2ConOut cons = prim2con_at(pt, ps.rho, ps.ye, ps.w, B2, cos_vB);
  const real sin2 = real(1) - cos_vB * cos_vB;
  const real sin_vB = std::sqrt(sin2 > real(0) ? sin2 : real(0));
  Con2PrimOut base;
  base.rho = ps.rho;
  base.s = ps.s;
  base.ye = ps.ye;
  base.w = ps.w;
  base.W = W;
  base.v_par = v * cos_vB;
  base.v_perp = v * sin_vB;
  base.eos = pt;
  base.result = res;
  base.iters_newton = it_n;
  base.iters_fallback = it_f;
  base.flags = pt.flags;
  return Con2PrimSafeOut{base, cons, flags, solved};
}

// Is a converged state inside every face, to the slack?
template <class EOS>
EEOS_HOST_DEVICE inline bool inside_faces(const EOS &eos, real rho, real s, real ye, real w, real rho_min,
                                          real rho_max, real w_cap) {
  const real d = kFaceSlack;
  if (!(c2p_is_finite(rho) && c2p_is_finite(s) && c2p_is_finite(w))) return false;
  if (!(rho >= rho_min * (real(1) - d) && rho <= rho_max * (real(1) + d) && w <= w_cap * (real(1) + d)))
    return false;
  return inside_window(eos, rho, s, ye);
}

// The atmosphere apply_policy() writes for `in`: at rest, at rho_min, with
// pol.s_atm and pol.ye_atm where set, and otherwise s_min and the input's
// Ye, or ye_fallback where the input has none.
template <class EOS>
EEOS_HOST_DEVICE inline Con2PrimSafeOut atmosphere_out(const EOS &eos, const Con2PrimIn &in, real ye_fallback,
                                                       const ProjectionOptions &proj, const PolicyOptions &pol,
                                                       unsigned flags, C2PResult res, int it_n, int it_f,
                                                       bool solved) {
  const real rho_min = proj_rho_min(eos, proj);
  real ye = pol.ye_atm;
  if (!c2p_is_finite(ye)) {
    ye = (c2p_is_finite(in.D_Y) && c2p_is_finite(in.D) && in.D > real(0)) ? in.D_Y / in.D : ye_fallback;
  }
  unsigned fy;
  ye = clamp_ye(eos, c2p_is_finite(ye) ? ye : ye_fallback, fy);
  const SRange sr = eos.srange(rho_min, ye);
  const real s = c2p_is_finite(pol.s_atm) ? aeval_clamp(pol.s_atm, sr.s_min, sr.s_max) : sr.s_min;
  const real B2 = (c2p_is_finite(in.B2) && in.B2 > real(0)) ? in.B2 : real(0);
  return package_out(eos, PrimState{rho_min, s, ye, real(0)}, in, B2, nan_real(), res, it_n, it_f, flags, solved);
}

} // namespace detail

// --- Primitive states ------------------------------------------------------

// The projection on primitives, where every face is a plain clamp: rho, then
// Ye, then s in the window at the clamped (rho, Ye), then w, each with the
// slack con2prim_safe() uses. Idempotent, bit for bit. A non-finite state,
// rho <= 0 or w < 0 has no closest valid state, and gives flag_pol_nonfinite
// with the fixed state. Returns the state; the flags go to flags_out.
template <class EOS>
EEOS_HOST_DEVICE inline PrimState project_prim_state(const EOS &eos, const PrimState &ps,
                                                     const ProjectionOptions &proj, unsigned &flags_out) {
  using namespace detail;
  if (!(c2p_is_finite(ps.rho) && c2p_is_finite(ps.s) && c2p_is_finite(ps.ye) && c2p_is_finite(ps.w) &&
        ps.rho > real(0) && ps.w >= real(0))) {
    flags_out = flag_pol_nonfinite;
    return fixed_state(eos, proj);
  }
  const real d = kFaceSlack;
  const real rho_min = proj_rho_min(eos, proj);
  const real rho_max = proj_rho_max(eos, proj);
  const real w_cap = proj_w_cap(proj);

  real rho = ps.rho, s = ps.s, w = ps.w;
  unsigned flags = 0u;
  if (rho < rho_min * (real(1) - d)) {
    rho = rho_min;
    flags |= flag_pol_rho_floored;
  } else if (rho > rho_max * (real(1) + d)) {
    rho = rho_max;
    flags |= flag_pol_rho_ceiled;
  }
  unsigned fy;
  const real ye = clamp_ye(eos, ps.ye, fy);
  flags |= fy;

  const SRange sr = eos.srange(rho, ye);
  const unsigned fs = s_face(sr, s);
  if (fs == flag_pol_s_floored) {
    s = sr.s_min;
  } else if (fs == flag_pol_s_ceiled) {
    s = sr.s_max;
  }
  flags |= fs;

  if (w > w_cap * (real(1) + d)) {
    w = w_cap;
    flags |= flag_pol_w_ceiled;
  }
  flags_out = flags;
  return PrimState{rho, s, ye, w};
}

// What project_prim_state() would change, without changing anything. No
// solves: cheap enough for every point of every timestep.
template <class EOS>
EEOS_HOST_DEVICE inline unsigned check_prim_state(const EOS &eos, const PrimState &ps,
                                                  const ProjectionOptions &proj) {
  unsigned flags;
  project_prim_state(eos, ps, proj, flags);
  return flags;
}

// Diagnose a conserved state without repairing it. Every flag it reports is
// one con2prim_safe() sets; it does not promise to report every face. By
// default pure arithmetic (no EOS evaluation): a non-finite input,
// D < rho_min (rho_floored), D > rho_max*cosh(w_cap) (rho_ceiled), and Ye
// outside the table. With check_endpoints it also runs the entropy-edge part
// of con2prim_safe()'s diagnosis and reports s_floored or s_ceiled where that
// alone decides the projection and no rho face is reported, testing the
// edges moved outward by the slack so that a state con2prim_safe() accepts as
// lying on a face is not reported.
template <class EOS>
EEOS_HOST_DEVICE inline unsigned check_con_state(const EOS &eos, const Con2PrimIn &in, const ProjectionOptions &proj,
                                                 bool check_endpoints = false,
                                                 const Con2PrimOptions &solver = Con2PrimOptions()) {
  using namespace detail;
  if (!(con_finite(in) && in.D > real(0) && in.B2 >= real(0))) return flag_pol_nonfinite;

  const real d = kFaceSlack;
  const real rho_min = proj_rho_min(eos, proj);
  const real rho_max = proj_rho_max(eos, proj);
  const real w_cap = proj_w_cap(proj);
  const real D = in.D;
  unsigned flags;
  const real ye = clamp_ye(eos, in.D_Y / D, flags);

  if (D < rho_min * (real(1) - d)) return flags | flag_pol_rho_floored;
  if (D > rho_max * std::cosh(w_cap) * (real(1) + d)) return flags | flag_pol_rho_ceiled;
  if (!check_endpoints) return flags;

  // First the branch con2prim_safe's diagnosis takes, on the edges
  // themselves; where it would run a face solve, nothing can be promised.
  // Then the cold or hot test, on the edges moved outward by the slack. One
  // call site each, as in con2prim_safe.
  const real tol = solver.tol;
  const real tol_f2 = tol;
  real w_lo, w_hi;
  bool hi_is_cap;
  valid_w_interval(D, rho_min, rho_max, w_cap, w_lo, w_hi, hi_is_cap);
  EdgeEnds e = nan_edge_ends(), es = nan_edge_ends();
  for (int pass = 1; pass <= 2; ++pass) {
    const EdgeEnds ee = edge_ends(eos, D, in.tau, ye, in.S_par, in.S_perp, in.B2, pass == 1 ? real(0) : d, w_lo,
                                  w_hi, nan_real(), solver);
    if (pass == 1) {
      e = ee;
      if (edge_phi(e.min_lo) > real(0) || edge_phi(e.max_hi) < real(0) || edge_phi(e.min_hi) < real(0))
        return flags;
    } else {
      es = ee;
    }
  }
  for (int k = 1; k <= 2; ++k) {
    const bool upper = k == 2;
    // con2prim_safe's hot test runs on the edge only where its root is in range.
    if (upper && !(edge_phi(e.max_lo) <= real(0))) break;
    const Residuals &ra = upper ? es.max_lo : es.min_lo;
    const Residuals &rb = upper ? es.max_hi : es.min_hi;
    if (!(edge_phi(ra) <= real(0) && edge_phi(rb) >= real(0))) break;
    const Residuals r = edge_root(eos, D, in.tau, ye, in.S_par, in.S_perp, in.B2, upper, d, ra, rb, solver);
    if (!c2p_f1_converged(r, tol)) break;
    if (!upper && r.f2 > tol_f2) return flags | flag_pol_s_floored;
    if (upper && r.f2 < -tol_f2) return flags | flag_pol_s_ceiled;
  }
  return flags;
}

// --- Level 1: the projection -----------------------------------------------

// The first stage of con2prim_safe(): con2prim_start() on the input with Ye
// clamped. It is done when the Newton converged on a state inside every face,
// the common case, and then the returned value is con2prim_safe()'s result.
// Otherwise it is a placeholder of NaNs, and con2prim_safe_finish() on the
// stage gives the result. Run as two kernels the same way as con2prim_start().
template <class EOS>
EEOS_HOST_DEVICE inline Con2PrimSafeOut con2prim_safe_start(const EOS &eos, const Con2PrimIn &in,
                                                            const Con2PrimOptions &opts,
                                                            const ProjectionOptions &proj, Con2PrimSafeStage &st,
                                                            real s_guess = nan_real(), real w_guess = nan_real(),
                                                            real u_guess = nan_real()) {
  using namespace detail;
  const real rho_min = proj_rho_min(eos, proj);
  const real rho_max = proj_rho_max(eos, proj);
  const real w_cap = proj_w_cap(proj);
  const real d = kFaceSlack;
  const real D = in.D, tau = in.tau, S_par = in.S_par, S_perp = in.S_perp;
  const real B2 = (c2p_is_finite(in.B2) && in.B2 > real(0)) ? in.B2 : real(0);
  const real n = nan_real();
  const Con2PrimStage none{n, n, n, 0, false};

  if (!(con_finite(in) && D > real(0) && in.B2 >= real(0))) {
    st = Con2PrimSafeStage{none, n, flag_pol_nonfinite, kSafeNonfinite, false};
    return nan_safe_out();
  }

  // 1. Ye decouples from the rest, and is clamped first.
  unsigned flags;
  const real ye = clamp_ye(eos, in.D_Y / D, flags);

  // 2. Faces decided by D alone, before any solve. Below rho_min every
  //    rapidity gives rho < rho_min, so the state is put at rest at rho_min,
  //    the least mass added; above rho_max*cosh(w_cap) none gives rho <= rho_max.
  if (D < rho_min * (real(1) - d)) {
    st = Con2PrimSafeStage{none, ye, flags, kSafeRhoFloor, false};
    return nan_safe_out();
  }
  if (D > rho_max * std::cosh(w_cap) * (real(1) + d)) {
    st = Con2PrimSafeStage{none, ye, flags, kSafeRhoCeil, false};
    return nan_safe_out();
  }

  // 3. The ordinary path. Only a state inside every face is taken from the
  //    solve; anything else is decided by the diagnosis in the second stage,
  //    so that a converged and a failed solve of neighbouring states project
  //    alike.
  const real D_Y = flags == 0u ? in.D_Y : ye * D;
  Con2PrimStage c;
  const Con2PrimOut base =
      con2prim_start(eos, Con2PrimIn{D, tau, D_Y, S_par, S_perp, B2}, opts, c, s_guess, w_guess, u_guess);
  if (is_done(c) && inside_faces(eos, base.rho, base.s, ye, base.w, rho_min, rho_max, w_cap)) {
    st = Con2PrimSafeStage{c, ye, flags, kSafeOrdinary, true};
    // The input's own B^2, so that a -0.0 also comes back bit for bit.
    return Con2PrimSafeOut{base, Prim2ConOut{D, tau, D_Y, S_par, S_perp, in.B2}, flags, true};
  }
  st = Con2PrimSafeStage{c, ye, flags, kSafeOrdinary, false};
  return nan_safe_out();
}

// The second stage of con2prim_safe(), for a stage from con2prim_safe_start():
// the fallback, the diagnosis and the face solves, and the inputs no solve
// applies to.
//
// The diagnosis (CODE.md "Which faces are active"): on the rapidities at
// which keeping D leaves rho and w in range, w in [w_lo, w_hi], the states
// keeping D and S run from cold and fast to hot and slow; along an entropy
// edge the crossing is a root of phi = tanh w - V.
//   1. phi(s_min edge, w_lo) > 0: every state keeping D and S is too cold or
//      too dense: solve on the rho_max face.
//   2. phi(s_max edge, w_hi) < 0: every such state is too hot or too fast:
//      solve on the w_hi face (w_cap or rho_min).
//   3. Too cold at the cold end: the s_min edge's root if it is in range and
//      f2 > 0 there; else the w_hi face if its state carries less momentum.
//   4. Too hot at the hot end: the s_max edge's root if in range and f2 < 0;
//      else the rho_max face if that removes mass.
//   5. Neither: a face state of 3 or 4 that solves the input to the tolerance
//      is a solution on the face; otherwise flag_pol_not_converged.
// Every solver below has exactly one call site, and the result is packaged at
// one: a GPU compiler inlines every call.
template <class EOS>
EEOS_HOST_DEVICE inline Con2PrimSafeOut con2prim_safe_finish(const EOS &eos, const Con2PrimIn &in,
                                                             const Con2PrimOptions &opts,
                                                             const ProjectionOptions &proj,
                                                             const Con2PrimSafeStage &st) {
  using namespace detail;
  C2PResult res = C2PResult::converged_newton;
  int it_n = 0, it_f = 0;
  bool solved = false;
  const real rho_min = proj_rho_min(eos, proj);
  const real rho_max = proj_rho_max(eos, proj);
  const real w_cap = proj_w_cap(proj);
  const real tol = opts.tol;
  const real D = in.D, tau = in.tau, S_par = in.S_par, S_perp = in.S_perp;
  const real B2 = (c2p_is_finite(in.B2) && in.B2 > real(0)) ? in.B2 : real(0);

  const real ye = st.ye;
  unsigned flags = st.flags;
  real u = nan_real();
  EdgeEnds e = nan_edge_ends();
  int ntry = 0;
  FaceTry try1{false, false, real(0), real(0), false, 0u, kTryAlways};
  FaceTry try2 = try1;

  if (st.branch == kSafeRhoFloor) {
    ntry = 1;
    try1 = FaceTry{false, false, rho_min, real(0), false, flag_pol_rho_floored, kTryAlways};
  } else if (st.branch == kSafeRhoCeil) {
    ntry = 1;
    try1 = FaceTry{false, false, rho_max, real(0), true, flag_pol_rho_ceiled, kTryAlways};
  } else if (st.branch == kSafeOrdinary) {
    const real D_Y = flags == 0u ? in.D_Y : ye * D;
    const Con2PrimOut base = con2prim_finish(eos, Con2PrimIn{D, tau, D_Y, S_par, S_perp, B2}, opts, st.c2p);
    res = base.result;
    it_n = base.iters_newton;
    it_f = base.iters_fallback;
    solved = true;
    const bool converged = res == C2PResult::converged_newton || res == C2PResult::converged_fallback;
    // The fallback may have converged on a state inside every face.
    if (converged && inside_faces(eos, base.rho, base.s, ye, base.w, rho_min, rho_max, w_cap)) {
      return Con2PrimSafeOut{base, Prim2ConOut{D, tau, D_Y, S_par, S_perp, in.B2}, flags, true};
    }

    // 4. The diagnosis.
    u = base.eos.u_solved;
    real w_lo, w_hi;
    bool hi_is_cap;
    valid_w_interval(D, rho_min, rho_max, w_cap, w_lo, w_hi, hi_is_cap);
    const unsigned hi_flag = hi_is_cap ? flag_pol_w_ceiled : flag_pol_rho_floored;
    const real rho_hi = hi_is_cap ? D / std::cosh(w_cap) : rho_min;
    const FaceTry on_rhomax{false, false, rho_max, real(0), true, flag_pol_rho_ceiled, kTryAlways};
    const FaceTry on_w_hi{false, false, rho_hi, w_hi, false, hi_flag, kTryAlways};
    e = edge_ends(eos, D, tau, ye, S_par, S_perp, B2, real(0), w_lo, w_hi, u, opts);
    ntry = 1;
    if (edge_phi(e.min_lo) > real(0)) {
      try1 = on_rhomax; // 4.1
    } else if (edge_phi(e.max_hi) < real(0)) {
      try1 = on_w_hi; // 4.2
    } else {
      ntry = 2; // 4.3 cold, 4.4 hot
      try1 = edge_phi(e.min_hi) >= real(0)
                 ? FaceTry{true, false, real(0), real(0), false, flag_pol_s_floored, kTryCold}
                 : FaceTry{false, false, rho_hi, w_hi, false, hi_flag, kTrySLowered};
      try2 = edge_phi(e.max_lo) <= real(0)
                 ? FaceTry{true, true, real(0), real(0), false, flag_pol_s_ceiled, kTryHot}
                 : FaceTry{false, false, rho_max, real(0), true, flag_pol_rho_ceiled, kTryDLowered};
    }
  }

  // Run the tries. A face state that fails its condition by no more than the
  // tolerance is itself a solution, and is kept in `near`.
  const real n = nan_real();
  FaceState F{n, n, n, n, n, 0u};
  bool found = false;
  FaceState near_state = F;
  real near_res = real(1) / real(0);
  for (int k = 1; k <= ntry; ++k) {
    const FaceTry &t = k == 1 ? try1 : try2;
    real resid = n;
    FaceState Ft;
    bool accept;
    if (t.edge) {
      const Residuals r = edge_root(eos, D, tau, ye, S_par, S_perp, B2, t.upper, real(0),
                                    t.upper ? e.max_lo : e.min_lo, t.upper ? e.max_hi : e.min_hi, opts);
      Ft = FaceState{r.rho, r.s, r.w, r.pt.u_solved, real(0), t.flags};
      // Only a converged edge root counts, as in check_con_state() (2.0.0 review B5):
      // an unconverged one would put a state on the s face with S changed unflagged.
      const bool conv = c2p_f1_converged(r, tol);
      resid = conv ? r.f2 : n;
      accept = conv && (t.cond == kTryCold ? r.f2 > real(0) : r.f2 < real(0));
    } else {
      const FaceState G = face_solve(eos, t.rho, t.w, t.free_w, w_cap, ye, tau, S_par, S_perp, B2, u, opts);
      Ft = FaceState{G.rho, G.s, G.w, G.u, G.phi, G.flags | t.flags};
      if (t.cond == kTrySLowered) resid = G.phi;
      if (t.cond == kTryDLowered) resid = (t.rho * std::cosh(G.w) - D) / D;
      accept = t.cond == kTryAlways || (t.cond == kTrySLowered && G.phi < real(0)) ||
               (t.cond == kTryDLowered && t.rho * std::cosh(G.w) < D);
    }
    if (accept) {
      F = Ft;
      found = true;
      break;
    }
    if (std::fabs(resid) <= tol && std::fabs(resid) < near_res) {
      near_state = Ft;
      near_res = std::fabs(resid);
    }
  }

  // 4.5 Neither cold nor hot: a face state that solves the input to the
  //     tolerance is a solution on the face. Otherwise a valid state lies
  //     inside the range, but the solve did not return it.
  if (!found && ntry > 0 && near_res <= tol) {
    F = near_state;
    found = true;
  }
  if (found && !(c2p_is_finite(F.rho) && c2p_is_finite(F.s) && c2p_is_finite(F.w))) found = false;
  if (found) {
    flags |= F.flags;
  } else if ((flags & flag_pol_nonfinite) == 0u) {
    flags |= flag_pol_not_converged;
  }
  const PrimState ps = found ? PrimState{F.rho, F.s, ye, F.w} : fixed_state(eos, proj, ye);
  return package_out(eos, ps, in, B2, found ? F.u : nan_real(), res, it_n, it_f, flags, solved);
}

// Recover primitives from conserved variables, for any input whatsoever, and
// project them onto the valid range `proj` describes (see the module header).
// con2prim_safe_start() followed, where needed, by con2prim_safe_finish();
// the same result bit for bit.
template <class EOS>
EEOS_HOST_DEVICE inline Con2PrimSafeOut con2prim_safe(const EOS &eos, const Con2PrimIn &in,
                                                      const Con2PrimOptions &opts, const ProjectionOptions &proj,
                                                      real s_guess = nan_real(), real w_guess = nan_real(),
                                                      real u_guess = nan_real()) {
  Con2PrimSafeStage st;
  const Con2PrimSafeOut out = con2prim_safe_start(eos, in, opts, proj, st, s_guess, w_guess, u_guess);
  if (is_done(st)) return out;
  return con2prim_safe_finish(eos, in, opts, proj, st);
}

// --- Level 2: the application's physics ------------------------------------

// The reference physics on top of con2prim_safe(), called on its output:
// replaces the state by the atmosphere -- at rest, at rho_min, with pol.s_atm
// and pol.ye_atm -- on flag_pol_rho_floored, for D < atm_trigger*rho_min, on
// flag_pol_nonfinite and flag_pol_not_converged, and on flag_pol_rho_ceiled
// when collapse_to_atmosphere is set. It then adds flag_pol_atmosphere to
// level 1's bits, which say why. Otherwise it returns `out` unchanged. An
// application with its own rules replaces this function.
template <class EOS>
EEOS_HOST_DEVICE inline Con2PrimSafeOut apply_policy(const EOS &eos, const Con2PrimIn &in,
                                                     const Con2PrimSafeOut &out, const ProjectionOptions &proj,
                                                     const PolicyOptions &pol) {
  using namespace detail;
  const unsigned f = out.policy_flags;
  const real rho_min = proj_rho_min(eos, proj);
  const bool atm = (f & (flag_pol_rho_floored | flag_pol_nonfinite | flag_pol_not_converged)) != 0u ||
                   !(in.D >= pol_atm_trigger(pol) * rho_min) ||
                   (pol.collapse_to_atmosphere && (f & flag_pol_rho_ceiled) != 0u);
  if (!atm) return out;
  const Con2PrimOut &b = out.base;
  return atmosphere_out(eos, in, b.ye, proj, pol, f | flag_pol_atmosphere, b.result, b.iters_newton,
                        b.iters_fallback, out.solved);
}

// Whether apply_policy() replaces the state by the atmosphere for EVERY
// output of con2prim_safe() on `in`, although level 1 would run a solve for
// it: a finite input with D > 0, B^2 >= 0 and
//   rho_min*(1 - kFaceSlack) <= D < atm_trigger*rho_min,
// and D no greater than rho_max*cosh(w_cap)*(1 + kFaceSlack). There the
// solve's answer is discarded, and policy_atmosphere() gives the result
// without it (EntropyEOS.jl 2.5.0, TreeGRRMHD's EOS-15):
//   out = policy_decides(eos, in, proj, pol) ? policy_atmosphere(eos, in, proj, pol)
//       : apply_policy(eos, in, con2prim_safe(eos, in, opts, proj), proj, pol);
template <class EOS>
EEOS_HOST_DEVICE inline bool policy_decides(const EOS &eos, const Con2PrimIn &in, const ProjectionOptions &proj,
                                            const PolicyOptions &pol) {
  using namespace detail;
  if (!(con_finite(in) && in.D > real(0) && in.B2 >= real(0))) return false;
  // Level 1's and level 2's own comparisons, term for term.
  const real rho_min = proj_rho_min(eos, proj);
  const real d = kFaceSlack;
  const real D = in.D;
  const bool solves = !(D < rho_min * (real(1) - d)) &&
                      !(D > proj_rho_max(eos, proj) * std::cosh(proj_w_cap(proj)) * (real(1) + d));
  return solves && !(D >= pol_atm_trigger(pol) * rho_min);
}

// apply_policy(eos, in, con2prim_safe(eos, in, opts, proj), proj, pol)
// without the level-1 solve, where policy_decides(): the same state,
// conservatives and EOSPoint, bit for bit. Its flags are flag_pol_atmosphere
// and level 1's Ye face bits; the face bits that would need a solve are
// absent. base.result is converged_newton with no iterations, and solved is
// false. Outside policy_decides() the result is unspecified, but finite.
template <class EOS>
EEOS_HOST_DEVICE inline Con2PrimSafeOut policy_atmosphere(const EOS &eos, const Con2PrimIn &in,
                                                          const ProjectionOptions &proj, const PolicyOptions &pol) {
  using namespace detail;
  unsigned ye_flags;
  clamp_ye(eos, in.D_Y / in.D, ye_flags);
  return atmosphere_out(eos, in, nan_real(), proj, pol, ye_flags | flag_pol_atmosphere, C2PResult::converged_newton,
                        0, 0, false);
}

} // namespace eeos
