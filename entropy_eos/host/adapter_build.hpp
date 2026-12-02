// entropy_eos/host/adapter_build.hpp
//
// Builds an EntropyEOS (M2b) from a repaired RawTable: fits the two splines
// Sigma-hat = entropy and L-hat = log10(eps_cgs + energy_shift_cgs)
// (host/bspline_fit.hpp), determines the kappa density/energy rescaling
// that makes U >= 0 by construction (eos-adapter-F-to-U.md S5), relabels
// the fitted splines' x-origin by the resulting density shift so
// core/adapter_eval.hpp's evaluate() needs no further kappa bookkeeping at
// run time, and records a monotonicity audit (Sigma_u, L_u minima and
// violation locations on a refined grid) for later reporting (M2c's
// eos_test --level adapter). Host-only: STL throughout, may throw (see
// CODE.md "Environment"). Does not repair -- build_entropy_eos assumes a
// caller has already run repair_table() (CODE.md "M2 design notes", staged
// delivery item (b)).

#pragma once

#include <cstddef>
#include <vector>

#include "entropy_eos/core/adapter_eval.hpp"
#include "entropy_eos/host/bspline_fit.hpp"
#include "entropy_eos/host/table.hpp"
#include "entropy_eos/host/units.hpp"

namespace eeos {

// Tunables for build_entropy_eos(). Defaults match CODE.md's M2b spec.
struct BuildOptions {
  // Table's declared baryon-mass convention (CODE.md "Open decisions" #2);
  // m_B* = kappa * m_B_table_g is exported by the built EntropyEOS.
  double m_B_table_g = m_amu_g;

  // Refined-grid oversampling per table cell for the kappa-floor and
  // monotonicity-audit scans below: each axis is sampled at `refine` times
  // its native resolution (e.g. refine=4 turns an (nx-1) cubic-cell run
  // into (nx-1)*4+1 sample points).
  int refine = 4;

  // Axis uniformity tolerance: max relative deviation of any consecutive
  // spacing from the axis's mean spacing.
  double uniform_tol = 1e-8;

  // kappa floor safety margin: eps_floor = min(0, eps_hat_min - (abs +
  // rel*|eps_hat_min|)) (eos-adapter-F-to-U.md S5).
  double kappa_margin_rel = 1e-6;
  double kappa_margin_abs = 1e-12;

  // M2d-2 domain extensions (eos-adapter-F-to-U.md S7 / core/adapter_eval.hpp's
  // "TAIL MATHEMATICS"): extension extent per side, in grid cells of the
  // relevant axis (x_ext_lo = x_lo - ext_cells*hx, etc.).
  int ext_cells = 8;

  // u-direction monotonicity-guard slope floors (m_floor) for the sigma/L
  // tails, per-log10-axis units (kB/baryon per decade of T for sigma;
  // log10(eps+shift) per decade of T for L). Must be > 0.
  double ext_slope_floor_sigma = 1e-6;
  double ext_slope_floor_L = 1e-8;

  // M3g causal extension tails (eos-causal-tail.md; core/adapter_eval.hpp's
  // "CAUSAL TAILS"): the causality bound the u-HIGH tail's asymptotic
  // slopes are held to, c_s^2(tail) = b/alpha - 1 <= cs2_ext_cap, enforced
  // by lowering L's effective tail slope where needed. Default 0.99 (the
  // M3f data-side RepairOptions::cs2_cap was 0.99 too until 1.3.0 lowered it
  // to 0.95). The
  // monotonicity floor ext_slope_floor_L wins lexicographically if the two
  // ever conflict (reported by check_adapter()'s extension-band map).
  double cs2_ext_cap = 0.99;

  // 1.2.0: how many of the table's hottest T rows to leave out of the fit.
  // Default 0: repair_table() already drops the unreliable top row from the
  // table itself (RepairOptions::trim_t_hi_rows, default 1), so a repaired
  // table is fitted whole. This option is for fitting a table that did NOT
  // go through repair_table(), where the fitted box's u_hi -- and with it the
  // M3g u-high tail's launch point -- becomes the last row kept, and states
  // above it are served by that causal tail (flag_ext_s_high). Must be >= 0.
  int trim_t_hi_rows = 0;

  // 2.0.0 (CODE.md "M5a"). build_seed: fit the cold-start temperature seed
  // (core/adapter_eval.hpp's SeedView; ~7% of the coefficient memory, a
  // fraction of a second per table). use_pencil: run warm and seeded
  // T-solves on a 1-D pencil inside the box (WP1). Either false restores the
  // 1.x solve path (up to the 2.0.0 final Newton step and lazy ends).
  bool build_seed = true;
  bool use_pencil = true;

  // 2.0.0, build_free_energy_eos() only: clamp the fit of Phi at the two
  // u-ends to the table's own entropy, Phi_u = -ln10*That*s, instead of
  // not-a-knot (eos-free-energy.md S2). false gives the handoff study's
  // plain fit.
  bool phi_clamped_ends = true;
};

// The 2.0.0 additions to a built EntropyEOS that are computed from its own
// view after the fit (see build_entropy_eos()).
struct EntropyEOSExtras {
  // Temperature seed (SeedView): its u-spline over (x, eta, y) and the 2-D
  // a/b planes, dims (mx+2, 2, my+2). Empty vectors: no seed.
  int seed_mx = 0, seed_meta = 0, seed_my = 0;
  double seed_x0 = 0, seed_hx = 1, seed_heta = 1, seed_y0 = 0, seed_hy = 1, seed_s0 = 0.01;
  std::vector<double> seed_u;
  std::vector<double> seed_ab;
  double s_width_min = 0.0;
  bool use_pencil = true;
  unsigned long long fingerprint = 0;
};

// A hash of every value of the table's axes and of its "logenergy" field
// (FNV-1a over the IEEE bit patterns): an identity within one process, used
// to pair a composition table with the EOS built from the same file. Taken
// before any trim. Never 0 (0 means "unknown").
unsigned long long table_fingerprint(const RawTable &table);

// One location recorded by the monotonicity audit below: the refined-grid
// point (in the *unshifted* table's own (x,u,y) coordinates -- the kappa
// density shift is determined only after this scan runs, see
// build_entropy_eos()) and the (Sigma_u or L_u) value sampled there.
struct AuditLoc {
  double x, u, y;
  double value;
};

// Sigma_u or L_u statistics over the refined grid (eos-adapter-F-to-U.md
// S10 "Invertibility"): the minimum value, how many sampled points were
// non-positive (a violation of the sigma_u>0 / e_u>0 requirement the
// T-solve relies on), and up to 10 of the worst (most negative) locations.
// Never causes build_entropy_eos to throw (CODE.md "M2 design notes": the
// safeguarded T-solve tolerates small local wiggles; this audit is the
// visibility into how many/where).
struct MonotonicityAudit {
  double min_value = 0.0;
  std::size_t violation_count = 0;
  std::vector<AuditLoc> worst; // up to 10, sorted by value ascending (worst first)
};

struct AdapterAudit {
  MonotonicityAudit sigma_u;
  MonotonicityAudit L_u;
};

// Owns the two fitted B-splines plus every scalar the adapter's run-time
// evaluate() needs (see core/adapter_eval.hpp::EntropyEOSView), and the
// audit metadata. Immutable once built; hands out a device-portable
// EntropyEOSView via view().
class EntropyEOS {
public:
  EntropyEOS(Bspline3 sigma, Bspline3 L, double kappa, double m_B_star_g, double m_B_table_g,
             double shift_hat, double conv_t, double x_lo, double x_hi, double u_lo, double u_hi,
             double y_lo, double y_hi, double x_ext_lo, double x_ext_hi, double u_ext_lo, double u_ext_hi,
             double ext_slope_floor_sigma, double ext_slope_floor_L, double cs2_ext_cap,
             AdapterAudit audit, int max_iter = 50);

  EntropyEOSView view() const;

  // Build-time only: attach the seed, window bound, pencil switch and
  // fingerprint, which are computed from this object's own view().
  void set_extras(EntropyEOSExtras extras) { extras_ = std::move(extras); }
  const EntropyEOSExtras &extras() const { return extras_; }

  // M4 device mirroring hooks (eos-device-interface.md S4a): the two
  // coefficient blobs are the ONLY memory view() points at that outlives the
  // call -- everything else in an EntropyEOSView is scalars copied by value.
  // A consumer mirrors by uploading these two vectors with its own device
  // allocator and rebinding a view onto the copies via view_with(); the
  // entropy_eos/device/ RAII mirrors are thin wrappers over exactly this.
  const std::vector<double> &sigma_coeffs() const { return sigma_.coeffs(); }
  const std::vector<double> &L_coeffs() const { return L_.coeffs(); }
  // 2.0.0: the temperature seed's two blobs (empty when there is no seed).
  const std::vector<double> &seed_u_coeffs() const { return extras_.seed_u; }
  const std::vector<double> &seed_ab_coeffs() const { return extras_.seed_ab; }

  // view() with the coefficient pointers replaced by caller-owned copies
  // (device or host): view_with(v.sigma.c, v.L.c, v.seed.u.c, v.seed.ab) ==
  // view() for v = view(). 2.0.0 added the two seed pointers (null where
  // there is no seed).
  EntropyEOSView view_with(const real *sigma_c, const real *L_c, const real *seed_u_c,
                           const real *seed_ab_c) const;

  unsigned long long fingerprint() const { return extras_.fingerprint; }

  double kappa() const { return kappa_; }
  double m_B_star_g() const { return m_B_star_g_; }
  double m_B_table_g() const { return m_B_table_g_; }
  double shift_hat() const { return shift_hat_; }
  double conv_t() const { return conv_t_; }

  double x_lo() const { return x_lo_; }
  double x_hi() const { return x_hi_; }
  double u_lo() const { return u_lo_; }
  double u_hi() const { return u_hi_; }
  double y_lo() const { return y_lo_; }
  double y_hi() const { return y_hi_; }

  // M2d-2 domain extensions (see core/adapter_eval.hpp's "TAIL MATHEMATICS"
  // and BuildOptions::ext_cells/ext_slope_floor_sigma/_L above).
  double x_ext_lo() const { return x_ext_lo_; }
  double x_ext_hi() const { return x_ext_hi_; }
  double u_ext_lo() const { return u_ext_lo_; }
  double u_ext_hi() const { return u_ext_hi_; }
  double ext_slope_floor_sigma() const { return ext_slope_floor_sigma_; }
  double ext_slope_floor_L() const { return ext_slope_floor_L_; }

  // M3g (BuildOptions::cs2_ext_cap).
  double cs2_ext_cap() const { return cs2_ext_cap_; }

  int max_iter() const { return max_iter_; }
  const AdapterAudit &audit() const { return audit_; }

private:
  Bspline3 sigma_, L_;
  double kappa_, m_B_star_g_, m_B_table_g_, shift_hat_, conv_t_;
  double x_lo_, x_hi_, u_lo_, u_hi_, y_lo_, y_hi_;
  double x_ext_lo_, x_ext_hi_, u_ext_lo_, u_ext_hi_;
  double ext_slope_floor_sigma_, ext_slope_floor_L_, cs2_ext_cap_;
  int max_iter_;
  AdapterAudit audit_;
  EntropyEOSExtras extras_;
};

// Builds an EntropyEOS from `table` (see the module comment). Steps (see
// eos-adapter-F-to-U.md S2-S5):
//   0. If opts.trim_t_hi_rows > 0, everything below works on a copy of
//      `table` cropped to its first ntemp - trim_t_hi_rows T rows (fields
//      "entropy" and "logenergy" plus the attributes, via crop_table()); the
//      built box ends at the last row kept.
//   1. Validate axis uniformity/size and the required
//      fields/attribute (see below); does not repair.
//   2. Fit Sigma-hat over "entropy" and L-hat over "logenergy" on the
//      table's native (x,u,y) grid.
//   3. kappa re-zeroing: sample eps_hat on a refine-times-refined grid over
//      the whole box from the *fitted splines* (not the raw data -- splines
//      can undershoot), PLUS (M2d-2) the same refinement over the extended
//      box (opts.ext_cells grid cells beyond the physical box on every
//      side), through the same designed-tail evaluator evaluate() itself
//      uses (core/adapter_eval.hpp's detail::aeval_extended()) -- the L
//      u-low tail can dip eps_hat below the table's own minimum by a
//      bounded amount, and kappa must cover that so U >= 0 holds on the
//      whole extended domain a converged con2prim state can actually land
//      on, not just the table interior. This runs with kappa==1 (the
//      un-shifted x0): kappa only relabels which x maps to which physical
//      rho*, it never changes the eps_hat *values* the spline produces at a
//      given (x,u,y), so the extended-domain scan (and the ext_lo/ext_hi
//      box bounds it needs) can run before kappa is known, in either order
//      relative to step 4 below. eps_floor = min(0, eps_hat_min - margin)
//      (eps_hat_min = min over the physical-box scan, now merged with the
//      extended-box scan's own min); kappa = 1 + eps_floor (<= 1; exactly 1
//      for an already-nonnegative table); m_B* = kappa * m_B_table_g. The
//      stored splines' x-origin is shifted by log10(kappa) so a later
//      evaluate() query at x = log10(rho*) against the shifted grid
//      automatically samples the correct (unshifted) table point -- no
//      refit needed; the extended box bounds shift by the same
//      log10(kappa) offset, computed once the shift is known.
//   4. Monotonicity audit (does not throw): Sigma_u/L_u minima and
//      violation locations on the same (physical-box-only; unchanged from
//      M2b/M2c) refined grid.
// Throws std::runtime_error if:
//   - the rho/T/Ye axis is not uniform to within opts.uniform_tol (relative
//     to that axis's own mean spacing), naming the offending axis;
//   - any axis has fewer than 4 points (the T axis counted after the trim),
//     or opts.trim_t_hi_rows is negative;
//   - "logenergy" or "entropy" is missing from `table`, or contains a
//     non-finite value;
//   - the "energy_shift" attribute is missing.
EntropyEOS build_entropy_eos(const RawTable &table, const BuildOptions &opts = BuildOptions());

} // namespace eeos
