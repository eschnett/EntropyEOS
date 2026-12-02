// entropy_eos/host/accuracy_audit.hpp
//
// 2.0.0 (HANDOFF-EntropyEOS-cpp.md section 7; CODE.md "M5d"): the
// half-resolution accuracy protocol that measured the free-energy
// representation in EntropyEOSTables.jl, reproduced so that the two
// implementations can be compared (eos_test --level accuracy).
//
//   1. Coarsen: keep every other point on each axis (0-based even indices).
//      Build each scheme from the coarse table, relabelled to the FULL
//      build's kappa, so that rho* means the same in both.
//   2. Reference: the same scheme built from the full table ("each scheme
//      against itself"), plus the free-energy scheme against the two-field
//      one on the full table ("the two potentials").
//   3. n points uniform in (x, u, y) inside the coarse table's physical box,
//      fixed seed; each gets s = sigma(x, u, y) of the full two-field
//      adapter, and every build is evaluated at (rho*, s, Ye), cold.
//   4. Errors |a - b|/max(|a|, |b|) for U, p, U_s and T, |a - b| for cs2;
//      the median and 99th percentile at index floor(q (n - 1)).
//   5. Among points where the reference has U_s > 0 and 0 < cs2 < 1, those
//      where the scheme under test does not; and the points whose pressure
//      error exceeds 0.1 or is not a number.

#pragma once

#include <iosfwd>
#include <string>
#include <vector>

#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/table.hpp"

namespace eeos {

struct AccuracyOptions {
  std::size_t n_points = 20000;
  unsigned seed = 1127;
  BuildOptions build; // m_B_table_g etc.; applied to every build
};

struct AccuracyLine {
  std::string label;
  double U50 = 0, U99 = 0, p50 = 0, p99 = 0, cs50 = 0, cs99 = 0, Us50 = 0, Us99 = 0, T50 = 0, T99 = 0;
  std::size_t Us_nonpositive = 0; // where the reference has U_s > 0 and 0 < cs2 < 1
  std::size_t cs2_out = 0;        // ditto, cs2 outside (0, 1)
  std::size_t p_off = 0;          // pressure error > 0.1 or NaN
};

struct AccuracyReport {
  std::size_t n_points = 0;
  double kappa_full = 0;
  std::vector<AccuracyLine> lines;
  void print(std::ostream &os) const;
};

// Runs the protocol on `table` (already repaired as the caller wants).
// Throws std::runtime_error if a build fails.
AccuracyReport check_accuracy(const RawTable &table, const AccuracyOptions &opts = AccuracyOptions());

// Every other point on each axis (0-based even indices), every field.
RawTable coarsen_table(const RawTable &table);

} // namespace eeos
