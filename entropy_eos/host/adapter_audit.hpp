// entropy_eos/host/adapter_audit.hpp
//
// M2c adapter-level audit harness: `check_adapter()` runs the audit list of
// eos-adapter-F-to-U.md S10 against a *built* EntropyEOS, exercised through
// `tools/eos_test --level adapter` (CODE.md "Test harness"). Like
// `check_table()` (host/check.hpp), this is a library function first: pure
// (no I/O side effects), so an HPC consumer can validate a built adapter
// in-process. It reuses host/check.hpp's `CheckClassResult` so the two
// levels' reports share one shape (worst-offender lists, count/max/rms,
// print()-ability). Host-only: STL throughout, may throw; OpenMP where
// loops are independent (guarded by `_OPENMP`, serial otherwise -- see
// CODE.md "Environment").
//
// `check_adapter()` needs both the built `EntropyEOS` *and* the (typically
// repaired) `RawTable` it was built from: the table supplies node
// coordinates for the round-trip/fidelity audit (class B below) and the
// diagnostic-only "logpress" column, neither of which the built adapter
// retains itself.

#pragma once

#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

#include "entropy_eos/core/defs.hpp"
#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/free_energy_build.hpp"
#include "entropy_eos/host/check.hpp"
#include "entropy_eos/host/table.hpp"

namespace eeos {

// Tunables for check_adapter().
struct AdapterCheckOptions {
  // Audit every node_stride-th table node in each of (irho, jT, kYe) for
  // the class B round-trip/fidelity audit below (1 = every node).
  size_t node_stride = 1;

  // Number of random points sampled for the class C physicality soak.
  size_t soak_n = 200000;

  // Seed for the soak's deterministic per-sample PRNG (see adapter_audit.cpp:
  // no std::random_device anywhere -- reproducibility is the point).
  unsigned soak_seed = 12345u;

  // How many worst locations to keep per class (see CheckClassResult::worst).
  // Note class A's worst lists are capped by however many the build-time
  // scan itself retained (host/adapter_build.cpp's kMaxWorst == 10), since
  // that scan is not recomputed here.
  size_t worst_n = 10;

  // Relative threshold for "roundtrip_T" (|T_F/T_node - 1|) entering the
  // violation class.
  double tol_roundtrip = 1e-8;

  // M3g extension-band map (class E; eos-causal-tail.md S5): oversampling
  // per table cell along the extension axis being scanned
  // (ext_band_refine -- 8 extension cells at refine 4 give 32 samples across
  // a band) and along the two other axes (ext_band_other_refine). The band
  // axis is sampled finer because that is where the tail construction
  // actually varies; the defaults keep the whole four-band scan's cost
  // comparable to the class B node audit's on the real tables. Setting
  // either to 0 skips class E entirely (the classes are still reported, with
  // count 0 and the NaN "skipped" sentinel).
  size_t ext_band_refine = 4;
  size_t ext_band_other_refine = 2;

  // M2d-2: when true, the class C physicality soak samples the *extended*
  // box (EntropyEOSView::x_ext_lo/hi, srange_extended()) instead of the
  // physical one -- exercising the eos-adapter-F-to-U.md S7 domain
  // extensions themselves (finite, monotone-solvable, zero maxiter is the
  // bar; see AdapterReport's soak fields). Off by default so existing
  // callers/reports are unaffected.
  bool soak_extended = false;
};

// Robust distribution summary for a diagnostic metric collected at every
// audited node (currently "delta_T"/"delta_p" -- see AdapterReport below).
// CheckClassResult's max/rms are dominated by any single remaining
// sigma_T~0 pocket (a delta_T/delta_p spike there can be many orders of
// magnitude above the bulk); these quantiles answer the "how good is the
// table fidelity, typically" question without being swamped by that one
// pocket. All fields are NaN together iff the underlying class was skipped
// (delta_p with no "logpress" -- see check.hpp's NaN-sentinel "skipped"
// convention, which this mirrors) or, degenerately, zero nodes were
// audited.
struct QuantileStats {
  double p50 = 0.0, p90 = 0.0, p99 = 0.0, p999 = 0.0, max = 0.0;
};

// Result of check_adapter(). `status` is `fatal` only if some evaluate()
// call in the audit produced a non-finite EOSPoint member (see
// `fatal_messages` for where); everything else -- monotonicity violations,
// round-trip/fidelity misses, physicality violations, iteration-cap hits --
// is reported through `classes`/`maxiter_count` without making the report
// fatal (see adapter_needs_attention() below for the "should a caller
// care?" summary).
struct AdapterReport {
  Status status = Status::ok;
  std::vector<std::string> fatal_messages; // located non-finite-EOSPoint reports, if any

  double kappa = 0.0;
  double m_B_star_g = 0.0;

  // One CheckClassResult per audit below, in this fixed order:
  //   A. "spline_sigma_u_nonpositive", "spline_L_u_nonpositive"   (violation; from the stored build audit)
  //   B. "roundtrip_T" (violation, cold-start -- see check_adapter()'s doc comment), "delta_T"
  //      (diagnostic), "delta_p" (diagnostic; the check.hpp NaN-sentinel "skipped" class if the
  //      table has no "logpress")
  //   C. "That_nonpositive", "p_nonpositive", "cs2_nonpositive", "cs2_acausal" (violations)
  //   D. "extension_seam_jump" (diagnostic; M2d-2, never affects
  //      adapter_needs_attention() -- see check_adapter()'s doc comment)
  //   E. the M3g extension-band map, four classes per band in the fixed band
  //      order {u_low, u_high, x_low, x_high}:
  //      "ext_<band>_cs2_acausal", "ext_<band>_p_nonpositive",
  //      "ext_<band>_sigma_u_nonpositive" -- violations for u_low/u_high/
  //      x_low, REPORT-ONLY for x_high -- plus "ext_<band>_cs2_nonpositive",
  //      which is REPORT-ONLY in every band (see check_adapter()'s doc comment)
  std::vector<CheckClassResult> classes;

  // Quantiles {p50,p90,p99,p999,max} of "delta_T"/"delta_p" over every
  // finite-metric audited node (not just the CheckClassResult's worst_n
  // list) -- see QuantileStats's doc comment. delta_p_quantiles is the
  // all-NaN sentinel whenever the "delta_p" class itself is (no
  // "logpress" field).
  QuantileStats delta_T_quantiles;
  QuantileStats delta_p_quantiles;

  // M3g extension-band map statistics (class E). Band order is fixed:
  // {u_low, u_high, x_low, x_high}.
  size_t ext_band_n[4] = {}; // samples taken per band (0 = class E skipped)

  // u_hi seam points (sampled at the class E "other axes" resolution over
  // (x*, Ye)) where the causal slope clamp binds at all, and -- the number
  // eos-causal-tail.md S3 asks to be reported -- where the causal cap fell
  // BELOW the monotonicity floor ext_slope_floor_L, so the floor won
  // lexicographically and causality is not enforced at that seam point.
  // Expected 0 on real tables; report-only either way (any actual damage
  // shows up as an "ext_u_high_cs2_acausal" count).
  size_t ext_clamp_seam_n = 0;
  size_t ext_clamp_active = 0;
  size_t ext_clamp_floor_wins = 0;

  // Physicality-soak statistics (class C).
  size_t soak_n = 0;
  size_t maxiter_count = 0;
  size_t iters_hist[64] = {}; // cold-start T-solve iteration count histogram, index = min(iters, 63)
  double evals_per_sec = 0.0;

  // Human-readable summary: status, kappa/m_B*, any fatal messages, each
  // class's count/max/rms and worst offenders (physical rho/T/Ye), the
  // delta_T/delta_p quantiles, then the soak statistics and iteration
  // histogram.
  void print(std::ostream &os) const;
};

// Runs the eos-adapter-F-to-U.md S10 audit suite against `adapter` (built
// from `table`, typically after repair_table() -- see CODE.md "M2 design
// notes"). `table` must be the same table `adapter` was built from: its
// axes/entropy/logenergy/logpress columns supply node coordinates and the
// diagnostic-only pressure reference; check_adapter() does not re-fit or
// re-validate anything build_entropy_eos() already did.
//
//   A. Monotonicity (from the build's stored audit, not recomputed):
//      sigma_u/L_u minima, violation counts, worst locations (converted to
//      physical rho/T/Ye).
//   B. Node round trip and fidelity, every node_stride-th table node inside
//      the built box (1.2.0: rows the build trimmed off the hot end,
//      BuildOptions::trim_t_hi_rows, are skipped -- they are not part of the
//      fit), evaluate() called *cold* (u_guess = NaN, not warm-started at the
//      node's own T -- see adapter_audit.cpp's audit_nodes() for why: a
//      warm start at the exact answer made this class trivially green
//      regardless of solver robustness):
//      "roundtrip_T" (|T_F/T_node - 1| against opts.tol_roundtrip),
//      "delta_T" and "delta_p" (m_B*/consistency fidelity diagnostics of
//      eos-adapter-F-to-U.md S10, never affecting adapter_needs_attention();
//      AdapterReport::delta_T_quantiles/delta_p_quantiles report their
//      {p50,p90,p99,p999,max} distribution over every audited node, robust
//      to the max/rms being dominated by a single leftover pocket).
//   C. Physicality soak: opts.soak_n deterministic random cold-start
//      evaluate() calls uniform in the adapter's physical (x*, Ye) box and
//      in the pointwise entropy range from srange() -- or, if
//      opts.soak_extended is set (M2d-2), the *extended* box/
//      srange_extended(), to exercise the S7 domain extensions themselves;
//      "That_nonpositive", "p_nonpositive", "cs2_nonpositive",
//      "cs2_acausal" violation classes, flag_maxiter counted into
//      maxiter_count, an iters_hist histogram, and evals_per_sec timing
//      (point generation is excluded from the timed region; only the
//      evaluate() calls are timed).
//   D. Extension seam continuity (M2d-2, diagnostic only -- never affects
//      exit): at a deterministic ~40x20 grid of points per seam (all four
//      of u_lo, u_hi, x_lo, x_hi, across the other two axes), evaluates U
//      and U_s just inside and just outside the seam (offset 1e-7 in the
//      seam coordinate, via EntropyEOSView::sigma_extended() to convert a u
//      offset into the matching s) and records
//      max(|Delta U|/max(|U_inside|,tiny), |Delta U_s|/max(|U_s_inside|,tiny))
//      as "extension_seam_jump" -- small on a clean table (the tails are
//      designed C2, C1 only where the monotonicity/slope-zero overrides
//      activate), never a violation (count stays 0; see
//      adapter_needs_attention()).
//   E. Extension-band map (M3g, eos-causal-tail.md S5). A deterministic
//      refined scan of each of the four extension bands -- u_low
//      (u in (u_ext_lo, u_lo)), u_high ((u_hi, u_ext_hi]), x_low
//      ([x_ext_lo, x_lo)), x_high ((x_hi, x_ext_hi]) -- each crossed with
//      the two other axes over their PHYSICAL ranges, at
//      opts.ext_band_refine samples per cell along the band axis and
//      opts.ext_band_other_refine along the others. Points are evaluated in
//      native (x, u, y) coordinates through EntropyEOSView::eval_at(), i.e.
//      the same chain rule evaluate() runs, minus the T-solve that would
//      only re-derive the u it was handed. Per band, four classes:
//      "ext_<band>_cs2_acausal" (c_s^2 >= 1; the metric is c_s^2 - 1),
//      "ext_<band>_p_nonpositive", "ext_<band>_sigma_u_nonpositive" (the
//      extended entropy spline's own u-derivative, i.e. the tail's
//      monotonicity guard seen from outside), and "ext_<band>_cs2_nonpositive".
//
//      That fourth class is REPORT-ONLY in every band, and is one metric more
//      than eos-causal-tail.md S5 asked for. It is here because the M3g
//      log-sigma tail's measured trade is exactly this: it removes the u-high band's
//      c_s^2 >= 1 (88% of the band, saturating ~3.8) and leaves behind a ~0.5%
//      population of c_s^2 <= 0 deep in the same band. c_s^2 <= 0 is harmless
//      where c_s^2 >= 1 was fatal -- the con2prim S9 inner-solve proof needs
//      z_w = z(1-c_s^2)tanh w > 0, i.e. only c_s^2 < 1 -- and physicality in
//      the extensions is explicitly not guaranteed (eos-adapter-F-to-U.md S7).
//      Reporting it keeps a future regression visible without changing any
//      exit code.
//
//      x_high is REPORT-ONLY -- it never contributes to
//      adapter_needs_attention(). Deliberate: eos-adapter-F-to-U.md S7
//      makes a converged state above rho_max invalid outright
//      (flag_oob_rho_high is a hard failure, not an extension flag), so that
//      band's tail exists only to keep an iterate finite until the caller
//      throws the state away; causality there is nice-to-have, not
//      load-bearing. The other three bands ARE places a converged, flagged,
//      legitimately-used state can live, so their counts are violations.
//
//      The scan also walks the u_hi seam itself and counts where M3g's
//      causal slope clamp binds, and where it lost to the monotonicity floor
//      (AdapterReport::ext_clamp_active / ext_clamp_floor_wins).
//
// Never throws on its own account: a non-finite EOSPoint anywhere in B or C
// is recorded in fatal_messages (status becomes Status::fatal) and that
// point is excluded from the surrounding class's statistics, but the audit
// continues over the remaining points.
AdapterReport check_adapter(const EntropyEOS &adapter, const RawTable &table,
                             const AdapterCheckOptions &opts = AdapterCheckOptions());

// 2.0.0: the same audit of the one-field representation (host/free_energy_build.hpp).
AdapterReport check_adapter(const FreeEnergyEOS &adapter, const RawTable &table,
                             const AdapterCheckOptions &opts = AdapterCheckOptions());

// True iff the report indicates something a caller should look at:
// any monotonicity/roundtrip_T/physicality violation class has count > 0,
// any class E extension-band class of the u_low/u_high/x_low bands has
// count > 0, or maxiter_count > 0. (status == Status::fatal is a separate,
// more severe signal callers should check on its own -- see
// tools/eos_test.cpp.) "delta_T"/"delta_p", "extension_seam_jump", every
// "ext_<band>_cs2_nonpositive", and the whole x_high band are diagnostics and
// never contribute here.
bool adapter_needs_attention(const AdapterReport &report);

} // namespace eeos
