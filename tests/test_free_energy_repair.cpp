// tests/test_free_energy_repair.cpp -- the 2.0.0 free-energy repair stages
// (RepairOptions::free_energy_monotone, opt-in / first_law_refit, default; HANDOFF
// WP5) and the section 7 accuracy protocol (host/accuracy_audit.hpp), on the
// dirty synthetic preset, whose planted defects break both first-law
// diagnostics (tests/test_check.cpp).

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "entropy_eos/host/accuracy_audit.hpp"
#include "entropy_eos/host/check.hpp"
#include "entropy_eos/host/repair.hpp"
#include "entropy_eos/host/synthetic.hpp"
#include "entropy_eos/host/units.hpp"

using namespace eeos;

namespace {

size_t count_of(const RawTable &t, const std::string &name) {
  for (const CheckClassResult &c : check_table(t).classes)
    if (c.name == name) return c.count;
  return static_cast<size_t>(-1);
}

// Over the (rho, Ye) columns where `a` and `b` differ in entropy or
// logenergy: the number of such columns, of first-law-bracket violations in
// `b` (check_table()'s definition), and of columns where Phi rises in `b`.
struct EditedColumns {
  size_t columns = 0, bracket = 0, rising = 0;
};
EditedColumns edited_columns(const RawTable &a, const RawTable &b, double m_B = m_amu_g) {
  EditedColumns out;
  const double shift = b.energy_shift();
  for (size_t k = 0; k < b.nye(); ++k)
    for (size_t i = 0; i < b.nrho(); ++i) {
      bool differs = false;
      for (size_t j = 0; j < b.ntemp(); ++j) {
        const size_t n = b.index(i, j, k);
        differs = differs || a.field("entropy")[n] != b.field("entropy")[n] ||
                  a.field("logenergy")[n] != b.field("logenergy")[n];
      }
      if (!differs) continue;
      ++out.columns;
      auto m = [&](size_t j) { return MeV_to_erg / m_B * b.temp(j); };
      auto s = [&](size_t j) { return b.field("entropy")[b.index(i, j, k)]; };
      auto e = [&](size_t j) { return std::pow(10.0, b.field("logenergy")[b.index(i, j, k)]) - shift; };
      bool rise = false;
      for (size_t j = 0; j < b.ntemp(); ++j) {
        rise = rise || e(j) - m(j) * s(j) > e(0) - m(0) * s(0);
        if (j + 1 < b.ntemp() && s(j + 1) > s(j)) {
          const double th = ((e(j + 1) - e(j)) / (s(j + 1) - s(j)) - m(j)) / (m(j + 1) - m(j));
          if (!(th >= 0 && th <= 1)) ++out.bracket;
        }
      }
      out.rising += rise;
    }
  return out;
}

RepairOptions only_free_energy(bool monotone, bool refit) {
  RepairOptions o;
  o.seam_blend = o.spline_safe = o.spline_safe_3d = o.causal_cap = false;
  o.trim_t_hi_rows = 0;
  o.free_energy_monotone = monotone;
  o.first_law_refit = refit;
  return o;
}

} // namespace

TEST_CASE("defaults: the first-law refit on (entropy-only form), treatment 1 off") {
  const RepairOptions d;
  CHECK(d.first_law_refit);
  CHECK(d.first_law_entropy_only);
  CHECK(!d.free_energy_monotone);
  RawTable a = make_synthetic_table(dirty_synthetic_options());
  const RepairResult r = repair_table(a, d);
  CHECK(!r.free_energy.ran_monotone);
  CHECK(r.free_energy.ran_refit);
  CHECK(r.free_energy.guard_converged);
}

// The dirty table after the 1.x repair (the refit pinned off), so that a
// free-energy-only pass logs only its own edits (the base monotonicity stage
// always runs).
RawTable repaired_dirty() {
  RawTable t = make_synthetic_table(dirty_synthetic_options());
  RepairOptions o;
  o.first_law_refit = false;
  repair_table(t, o);
  return t;
}

TEST_CASE("treatment 1: the free energy made non-increasing, by logenergy alone, idempotently") {
  // Against the same repair without the stage: only logenergy differs.
  RawTable base = make_synthetic_table(dirty_synthetic_options());
  RawTable t = base;
  repair_table(base, only_free_energy(false, false));
  // Phi rises in the 4 x 3 columns of the negative-entropy corner and the
  // 3 x 2 of the positive low-entropy patch (tests/test_check.cpp).
  REQUIRE(count_of(base, "free_energy_rising") == 12 + 6);
  const RepairOptions o = only_free_energy(true, false);
  const RepairResult r = repair_table(t, o);
  CHECK(r.free_energy.ran_monotone);
  CHECK(!r.free_energy.ran_refit);
  CHECK(r.free_energy.rising_before == 18);
  // The patch is fixed; the negative-entropy corner, where Phi must rise,
  // is skipped and still counted.
  CHECK(r.free_energy.columns_monotone == 6);
  CHECK(r.free_energy.columns_monotone_skipped == 12);
  CHECK(r.free_energy.rising_after == 12);
  CHECK(count_of(t, "free_energy_rising") == 12);
  const EditedColumns ec = edited_columns(base, t);
  CHECK(ec.columns == 6);
  CHECK(ec.rising == 0);
  CHECK(t.field("entropy") == base.field("entropy"));
  CHECK(t.field("logenergy") != base.field("logenergy"));
  CHECK(count_of(t, "logenergy_nonmonotone_T") == 0);
  RawTable t2 = t;
  CHECK(repair_table(t2, o).entries.empty());
  RawTable c = make_synthetic_table(SyntheticOptions());
  CHECK(repair_table(c, o).entries.empty());
}

// Treatment 2 on its own (no spline-safe, 3D or causal stage for the guard
// to protect), in either form.
void check_refit_form(bool entropy_only) {
  RawTable before = repaired_dirty();
  RawTable t = before;
  REQUIRE(count_of(t, "first_law_bracket") > 0);
  RepairOptions o = only_free_energy(false, true);
  o.first_law_entropy_only = entropy_only;
  const RepairResult r = repair_table(t, o);
  CHECK(r.free_energy.ran_refit);
  CHECK(r.free_energy.guard_converged);
  CHECK(r.free_energy.columns_refit > 0);
  CHECK(r.free_energy.columns_refit_rejected == 0); // nothing for the guard to protect here
  CHECK(r.free_energy.bracket_after < r.free_energy.bracket_before);
  CHECK(count_of(t, "first_law_bracket") == r.free_energy.bracket_after);
  const EditedColumns ec = edited_columns(before, t);
  CHECK(ec.columns == r.free_energy.columns_refit);
  CHECK(ec.bracket == 0);
  // Both fields stay increasing in T, and the entropy keeps its sign.
  CHECK(count_of(t, "entropy_nonmonotone_T") == 0);
  CHECK(count_of(t, "logenergy_nonmonotone_T") == 0);
  CHECK(count_of(t, "entropy_negative") == count_of(before, "entropy_negative"));
  if (entropy_only) {
    CHECK(t.field("logenergy") == before.field("logenergy")); // an edit of entropy alone
  } else {
    CHECK(r.free_energy.columns_refit_skipped > 0); // the negative-entropy corner at least
    CHECK(ec.rising == 0);
  }
  RawTable t2 = t;
  CHECK(repair_table(t2, o).entries.empty());
  RawTable c = make_synthetic_table(SyntheticOptions());
  CHECK(repair_table(c, o).entries.empty());
}

TEST_CASE("treatment 2, entropy-only form: the bracket in every column it edits, logenergy kept, idempotent") {
  check_refit_form(true);
}

TEST_CASE("treatment 2, concave-Phi form: the bracket in every column it edits, idempotent") {
  check_refit_form(false);
}

// The default pipeline with the guarded refit, against the 1.x pipeline (the
// refit pinned off), on the dirty preset: no audited count worse -- the
// (4,4,4) fu-violations of both fields, the causal audit's c_s^2 >= cs2_max
// and c_s^2 <= 0 counts -- and no less of a fixed point than the 1.x
// pipeline (exactly one where the 1.x pipeline is one).
void check_default_pipeline(bool spline_safe_3d) {
  RepairOptions on;
  on.spline_safe_3d = spline_safe_3d;
  RepairOptions off = on;
  off.first_law_refit = false;
  RawTable a = make_synthetic_table(dirty_synthetic_options());
  RawTable b = a;
  const RepairResult ra = repair_table(a, on);
  const RepairResult rb = repair_table(b, off);
  const RepairResult::FreeEnergySummary &f = ra.free_energy;
  REQUIRE(f.ran_refit);
  CHECK(f.guard_converged);
  CHECK(f.bracket_after <= f.bracket_before);
  // The guard's own totals: none grew.
  CHECK(f.mono_entropy_after <= f.mono_entropy_before);
  CHECK(f.mono_logenergy_after <= f.mono_logenergy_before);
  CHECK(f.cs2_violations_after <= f.cs2_violations_before);
  CHECK(f.cs2_bad_after <= f.cs2_bad_before);
  // ... against the 1.x pipeline's own output, through the reports.
  for (size_t fi = 0; fi < ra.summaries.size(); ++fi)
    CHECK(ra.summaries[fi].violations3d_remaining <= rb.summaries[fi].violations3d_remaining);
  CHECK(f.cs2_violations_before == rb.causal_cap.violations_after);
  CHECK(count_of(a, "entropy_nonmonotone_T") == 0);
  CHECK(count_of(a, "logenergy_nonmonotone_T") == 0);
  // A second run.
  RawTable a2 = a, b2 = b;
  const RepairResult r2 = repair_table(a2, on);
  const RepairResult r2_off = repair_table(b2, off);
  CHECK(r2.entries.size() <= r2_off.entries.size());
  CHECK(r2.causal_cap.nodes_capped == 0);
  CHECK(r2.causal_cap.violations_after == f.cs2_violations_after);
  if (!spline_safe_3d) {
    // The 1.x pipeline is a fixed point here (tests/test_repair.cpp), and so
    // is the pipeline with the refit, which edits a part of the table.
    REQUIRE(r2_off.entries.empty());
    CHECK(r2.entries.empty());
    CHECK(f.columns_refit > 0);
    CHECK(f.bracket_after < f.bracket_before);
    CHECK(count_of(a, "first_law_bracket") < count_of(b, "first_law_bracket"));
  } else {
    // Here the guard has work to do: it turns refit columns down (2.0.0
    // review T5), and the summary says so.
    CHECK(f.columns_refit_rejected > 0);
  }
}

TEST_CASE("default pipeline with the refit, 3D stage off: fixed point, no audited count worse") {
  check_default_pipeline(false);
}

TEST_CASE("default pipeline with the refit (all defaults): no audited count worse, no less a fixed point") {
  // With the 3D stage on, the 1.x pipeline alone is not a fixed point on this
  // preset (its entropy wiggle; tests/test_repair.cpp), and the guard may
  // keep no refit at all here.
  check_default_pipeline(true);
}

TEST_CASE("the free-energy stages need a valid baryon mass") {
  // 2.0.0 review R4: with m_B_g <= 0 or NaN every theta is NaN and the refit
  // would silently do nothing.
  RawTable t = make_synthetic_table(dirty_synthetic_options());
  for (const double m : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
    RepairOptions o;
    o.m_B_g = m;
    RawTable c = t;
    CHECK_THROWS_AS(repair_table(c, o), std::invalid_argument);
    o.first_law_refit = false; // nothing then uses m_B_g
    RawTable d = t;
    CHECK_NOTHROW(repair_table(d, o));
  }
}

TEST_CASE("the accuracy protocol") {
  const RawTable t = make_synthetic_table(SyntheticOptions());
  const RawTable c = coarsen_table(t);
  CHECK(c.nrho() == (t.nrho() + 1) / 2);
  CHECK(c.ntemp() == (t.ntemp() + 1) / 2);
  CHECK(c.field("entropy")[c.index(3, 4, 2)] == t.field("entropy")[t.index(6, 8, 4)]);
  AccuracyOptions o;
  o.n_points = 2000;
  const AccuracyReport r = check_accuracy(t, o);
  REQUIRE(r.lines.size() == 5);
  // The two-field adapter at half resolution against itself (HANDOFF WP4's
  // synthetic row: U 7.7e-6 / 5.1e-4, p 6.6e-5 / 7.0e-3, T exact).
  CHECK(r.lines[0].U50 < 2e-5);
  CHECK(r.lines[0].p50 < 2e-4);
  CHECK(r.lines[0].T99 < 1e-10);
  CHECK(r.lines[0].p_off == 0);
  // The free energy with clamped ends: no unphysical points, none off by 10%.
  CHECK(r.lines[1].Us_nonpositive == 0);
  CHECK(r.lines[1].p_off == 0);
}
