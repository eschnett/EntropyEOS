#include "entropy_eos/host/repair.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "entropy_eos/core/bspline_eval.hpp"
#include "entropy_eos/host/bspline_fit.hpp"
#include "entropy_eos/host/units.hpp"

namespace eeos {

void repair_column(std::vector<double> &col, double min_slope) {
  const size_t n = col.size();
  if (n == 0) {
    return;
  }

  // L2 isotonic regression via the stack-based pool-adjacent-violators
  // algorithm: pools carry (mean, count). Appending a new element that would
  // create a decrease merges it into the trailing pool(s) until pool means
  // are non-decreasing again ("out of order" is a strict >, so pools already
  // equal are left separate -- harmless, since expansion gives the same
  // values either way, and it keeps a non-decreasing input an exact no-op).
  std::vector<double> pool_mean;
  std::vector<size_t> pool_count;
  pool_mean.reserve(n);
  pool_count.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    double mean = col[i];
    size_t count = 1;
    while (!pool_mean.empty() && pool_mean.back() > mean) {
      const size_t merged_count = pool_count.back() + count;
      mean = (pool_mean.back() * static_cast<double>(pool_count.back()) +
              mean * static_cast<double>(count)) /
             static_cast<double>(merged_count);
      count = merged_count;
      pool_mean.pop_back();
      pool_count.pop_back();
    }
    pool_mean.push_back(mean);
    pool_count.push_back(count);
  }

  size_t idx = 0;
  for (size_t p = 0; p < pool_mean.size(); ++p) {
    for (size_t r = 0; r < pool_count[p]; ++r) {
      col[idx++] = pool_mean[p];
    }
  }

  // Strictification forward pass. Written as an explicit comparison (not
  // col[j] = std::max(col[j], lower)) so a column that already satisfies the
  // minimum slope is a true no-op: no arithmetic touches col[j], so its bits
  // cannot drift even though the "equivalent" computed value would compare
  // equal.
  for (size_t j = 1; j < n; ++j) {
    const double lower = col[j - 1] + min_slope;
    if (col[j] < lower) {
      col[j] = lower;
    }
  }
}

namespace {

double min_slope_for(const std::string &field, const RepairOptions &options) {
  if (field == "entropy") {
    return options.min_slope_entropy;
  }
  if (field == "logenergy") {
    return options.min_slope_logenergy;
  }
  throw std::invalid_argument("repair_table: no known minimum slope for field '" + field +
                               "' (only \"entropy\" and \"logenergy\" are supported)");
}

// --- M2c-prime spline-safe smoothing loop (repair.hpp step 1) --------------

// Fits `col` at unit spacing (x0=0, h=1) and samples S' at every audit point
// (repair.hpp's repair_table() doc comment, step 1b): cell j = 0..n-2 at j +
// m/refine for m = 0..refine-1, plus the column's last node. Sets
// offending[j] whenever any sample inside cell j has S' <= floor; returns
// true iff at least one cell was marked.
bool spline_audit_column(const std::vector<double> &col, int refine, double slope_floor,
                          std::vector<char> &offending) {
  const int n = static_cast<int>(col.size());
  offending.assign(static_cast<size_t>(n > 0 ? n - 1 : 0), 0);
  if (n < 2) {
    return false;
  }

  const std::vector<double> coeffs = fit_bspline_1d(col);
  const BsplineView1 view{coeffs.data(), n, 0.0, 1.0};

  bool any = false;
  const int refine_clamped = std::max(refine, 1);
  for (int j = 0; j + 1 < n; ++j) {
    for (int m = 0; m < refine_clamped; ++m) {
      const double x =
          static_cast<double>(j) + static_cast<double>(m) / static_cast<double>(refine_clamped);
      const BsplineEval1 e = bspline_eval1(view, x);
      if (e.fx <= slope_floor) {
        offending[static_cast<size_t>(j)] = 1;
        any = true;
      }
    }
  }
  // The last node (x = n-1) is never hit by the j+m/refine sweep above (its
  // m only reaches (refine-1)/refine within the last cell) -- sample it
  // explicitly, attributed to the last cell.
  {
    const BsplineEval1 e = bspline_eval1(view, static_cast<double>(n - 1));
    if (e.fx <= slope_floor) {
      offending[static_cast<size_t>(n - 2)] = 1;
      any = true;
    }
  }
  return any;
}

// One Jacobi diffusion step (repair.hpp step 1d), applied in place to every
// *interior* index marked in `marked` (column endpoints never move, even if
// marked): v_j <- v_j + alpha*(v_{j-1} - 2*v_j + v_{j+1}), using the
// pre-step snapshot on the right-hand side so the result does not depend on
// the order marked indices are visited in.
void jacobi_diffuse_step(std::vector<double> &col, const std::vector<char> &marked, double alpha) {
  const size_t n = col.size();
  if (n < 3) {
    return;
  }
  const std::vector<double> before = col;
  for (size_t j = 1; j + 1 < n; ++j) {
    if (!marked[j]) {
      continue;
    }
    col[j] = before[j] + alpha * (before[j - 1] - 2.0 * before[j] + before[j + 1]);
  }
}

// Per-column outcome of the spline-safe loop, folded into
// RepairResult::FieldSummary by repair_table().
struct SplineSafeStats {
  int rounds_used = 0;        // smoothing rounds actually run on this column
  bool needed_smoothing = false;
  bool still_violating = false; // cap reached with an audit violation remaining
};

// Runs the spline-safe smoothing loop on `col` in place (repair.hpp's
// repair_table() doc comment, step 1); `col` must already have passed
// through repair_column(col, min_slope) once (the base pass, step 0). No-op
// (returns default-constructed stats) if fit_bspline_1d() cannot fit the
// column (n < 4) -- too short to safely audit/smooth.
SplineSafeStats spline_safe_column(std::vector<double> &col, double min_slope,
                                    const RepairOptions &options) {
  SplineSafeStats stats;
  const int n = static_cast<int>(col.size());
  if (n < 4) {
    return stats;
  }

  // spline_rounds_max+1 audits bracket spline_rounds_max diffusion rounds,
  // so the *last* diffusion round's effect is itself audited before giving
  // up -- otherwise "still violating" could be wrong for a column that
  // happens to become clean on exactly the last permitted round.
  std::vector<char> offending;
  for (int round = 0; round <= options.spline_rounds_max; ++round) {
    const bool any = spline_audit_column(col, options.spline_refine, options.spline_slope_floor, offending);
    if (!any) {
      return stats; // clean: done (rounds_used/needed_smoothing reflect prior rounds, if any)
    }
    if (round == options.spline_rounds_max) {
      break; // cap reached; the loop above already confirmed a violation remains
    }

    stats.needed_smoothing = true;
    stats.rounds_used = round + 1;

    std::vector<char> marked(static_cast<size_t>(n), 0);
    for (int j = 0; j + 1 < n; ++j) {
      if (!offending[static_cast<size_t>(j)]) {
        continue;
      }
      const int lo = std::max(j - options.diffuse_window, 0);
      const int hi = std::min(j + 1 + options.diffuse_window, n - 1);
      for (int i = lo; i <= hi; ++i) {
        marked[static_cast<size_t>(i)] = 1;
      }
    }
    marked[0] = 0;                              // column endpoints never move
    marked[static_cast<size_t>(n - 1)] = 0;

    jacobi_diffuse_step(col, marked, options.diffuse_alpha);
    repair_column(col, min_slope); // restores monotonicity the diffusion may have nudged
  }

  stats.still_violating = true;
  return stats;
}

// --- M2d-1 spline-safe-3d smoothing loop (repair.hpp step 2-3) -------------

// Per-axis refined sample positions for the 3D audit (repair.hpp's
// repair_table() doc comment, step 2b): the union of every data node and
// (refine-1) points interior to each cell, i.e. i/refine for i =
// 0..(n-1)*refine -- (n-1)*refine+1 positions, unit-spacing-aligned (every
// node sits exactly at a multiple of refine). Used for all three axes
// (refine3d_u for u, refine3d_xy for x and y).
std::vector<double> refined_axis_positions(int n, int refine) {
  const int refine_c = std::max(refine, 1);
  const int count = (n - 1) * refine_c + 1;
  std::vector<double> pos(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    pos[static_cast<size_t>(i)] = static_cast<double>(i) / static_cast<double>(refine_c);
  }
  return pos;
}

// Marks the data-index box [i-w,i+1+w] x [j-w,j+1+w] x [k-w,k+1+w] (clamped
// to the grid, repair.hpp step 2d) in `marked` (sized nrho*ntemp*nye,
// RawTable::index() layout: irho fastest, then jT, then kYe).
void mark_box3d(std::vector<char> &marked, int nrho, int ntemp, int nye, int i, int j, int k, int w) {
  const int ilo = std::max(i - w, 0), ihi = std::min(i + 1 + w, nrho - 1);
  const int jlo = std::max(j - w, 0), jhi = std::min(j + 1 + w, ntemp - 1);
  const int klo = std::max(k - w, 0), khi = std::min(k + 1 + w, nye - 1);
  for (int kk = klo; kk <= khi; ++kk) {
    for (int jj = jlo; jj <= jhi; ++jj) {
      const int base = nrho * (jj + ntemp * kk);
      for (int ii = ilo; ii <= ihi; ++ii) {
        marked[static_cast<size_t>(base + ii)] = 1;
      }
    }
  }
}

// Fits `data` (a whole field, RawTable layout) as a tensor-product B-spline
// at unit spacing and audits its u-derivative on the 3D grid described by
// repair.hpp's repair_table() doc comment (step 2b), at (refine_xy,
// refine_u, refine_xy) resolution. Every violating sample (fu <=
// slope_floor) marks the data-index box around its owning cell (`window` on
// each side, clamped -- step 2d) into `marked` (must already be sized
// nrho*ntemp*nye; only ever OR'd into, never cleared, by this function) and
// is counted; returns the violation *sample* count.
//
// Performance: this is the hot path the M2d-1 work order's guardrail is
// about (~1e8 samples per main-loop round on an SRO-sized table, ~5e8 for a
// (4,4,4) verification pass), so it deliberately does *not* call
// core::bspline_eval3() (which also computes fx/fy/fxx/fxu/fuu this audit
// never needs) and hoists the u/y axes' cell/basis computation out of the
// innermost (rho) loop, which OpenMP parallelizes over -- each rho sample
// computes its own cell/basis once and then reuses every precomputed u/y
// pair, an O(count_u+count_y) cost instead of O(count_x*count_u*count_y).
// The returned count and the marked set are both independent of thread
// count/scheduling (a plain sum over independent samples and an idempotent
// OR, respectively), so the `#pragma omp critical` below -- entered only on
// an actual violation -- does not introduce any nondeterminism.
size_t audit3d_and_mark(int nrho, int ntemp, int nye, const std::vector<double> &data, int refine_xy,
                         int refine_u, double slope_floor, int window, std::vector<char> &marked,
                         std::vector<unsigned> *col_counts = nullptr) {
  const Bspline3 fit = fit_bspline_3d(nrho, ntemp, nye, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, data);
  const BsplineView3 view = fit.view();

  const std::vector<double> xs = refined_axis_positions(nrho, refine_xy);
  const std::vector<double> us = refined_axis_positions(ntemp, refine_u);
  const std::vector<double> ys = refined_axis_positions(nye, refine_xy);
  const int count_x = static_cast<int>(xs.size());
  const int count_u = static_cast<int>(us.size());
  const int count_y = static_cast<int>(ys.size());

  const int refine_xy_c = std::max(refine_xy, 1);
  const int refine_u_c = std::max(refine_u, 1);

  // Precompute the u and y axes' cell index / basis values once each (reused
  // by every rho sample below).
  std::vector<int> cu_i(static_cast<size_t>(count_u));
  std::vector<std::array<double, 4>> cu_du(static_cast<size_t>(count_u));
  for (int iu = 0; iu < count_u; ++iu) {
    const detail::BsplineCell c = detail::bspline_cell(us[static_cast<size_t>(iu)], view.u0, view.hu, view.nu);
    const detail::Basis4 d = detail::bspline_dbasis(c.t);
    cu_i[static_cast<size_t>(iu)] = c.i;
    cu_du[static_cast<size_t>(iu)] = {d.b0, d.b1, d.b2, d.b3};
  }
  std::vector<int> cy_i(static_cast<size_t>(count_y));
  std::vector<std::array<double, 4>> cy_b(static_cast<size_t>(count_y));
  for (int iy = 0; iy < count_y; ++iy) {
    const detail::BsplineCell c = detail::bspline_cell(ys[static_cast<size_t>(iy)], view.y0, view.hy, view.ny);
    const detail::Basis4 b = detail::bspline_basis(c.t);
    cy_i[static_cast<size_t>(iy)] = c.i;
    cy_b[static_cast<size_t>(iy)] = {b.b0, b.b1, b.b2, b.b3};
  }

  const int nxp2 = view.nx + 2;
  const int nup2 = view.nu + 2;

  size_t violations = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : violations) schedule(static)
#endif
  for (int ix = 0; ix < count_x; ++ix) {
    const detail::BsplineCell cx = detail::bspline_cell(xs[static_cast<size_t>(ix)], view.x0, view.hx, view.nx);
    const detail::Basis4 Bx = detail::bspline_basis(cx.t);
    const double bx[4] = {Bx.b0, Bx.b1, Bx.b2, Bx.b3};
    const int i = std::min(ix / refine_xy_c, nrho - 2);

    for (int iu = 0; iu < count_u; ++iu) {
      const int j = std::min(iu / refine_u_c, ntemp - 2);
      const int iuc = cu_i[static_cast<size_t>(iu)];
      const std::array<double, 4> &du = cu_du[static_cast<size_t>(iu)];

      for (int iy = 0; iy < count_y; ++iy) {
        const int iyc = cy_i[static_cast<size_t>(iy)];
        const std::array<double, 4> &by = cy_b[static_cast<size_t>(iy)];

        double fu = 0.0;
        for (int r = 0; r < 4; ++r) {
          const int iyy = iyc + r;
          for (int q = 0; q < 4; ++q) {
            const int iuu = iuc + q;
            const int base = nxp2 * (iuu + nup2 * iyy);
            double sf = 0.0;
            for (int p = 0; p < 4; ++p) {
              sf += bx[p] * view.c[base + cx.i + p];
            }
            fu += du[static_cast<size_t>(q)] * by[static_cast<size_t>(r)] * sf;
          }
        }
        fu /= view.hu;

        if (fu <= slope_floor) {
          ++violations;
          const int k = std::min(iy / refine_xy_c, nye - 2);
#ifdef _OPENMP
#pragma omp critical
#endif
          {
            mark_box3d(marked, nrho, ntemp, nye, i, j, k, window);
            // 2.0.0: per (irho, kYe) cell, for the first-law stage's guard.
            if (col_counts != nullptr) ++(*col_counts)[static_cast<size_t>(i + nrho * k)];
          }
        }
      }
    }
  }
  return violations;
}

// One 3D Jacobi diffusion step (repair.hpp's repair_table() doc comment,
// step 2d), applied in place to every point of `data` marked in `marked`
// that is interior in *all three* axes (points on any axis's boundary never
// move, even if marked): v_ijk <- v_ijk + alpha*(sum of the 6 axis-neighbors
// - 6*v_ijk)/6, using the pre-step snapshot on the right-hand side (so the
// result does not depend on the order marked points are visited in; the
// loop below is serial, but is written so it would give the same answer
// under any parallelization). Every point actually modified is marked in
// `ever_diffused` (sized like `data`; only ever set, never cleared, across a
// field's whole 3D stage) and, the first time, counted into
// `newly_diffused`.
void jacobi_diffuse3d_step(std::vector<double> &data, int nrho, int ntemp, int nye,
                            const std::vector<char> &marked, double alpha, std::vector<char> &ever_diffused,
                            size_t &newly_diffused) {
  if (nrho < 3 || ntemp < 3 || nye < 3) {
    return; // no point can be interior in all three axes
  }
  const std::vector<double> before = data;
  const int stride_k = nrho * ntemp;
  for (int kYe = 1; kYe + 1 < nye; ++kYe) {
    for (int jT = 1; jT + 1 < ntemp; ++jT) {
      const int row_base = nrho * (jT + ntemp * kYe);
      for (int irho = 1; irho + 1 < nrho; ++irho) {
        const int idx = row_base + irho;
        if (!marked[static_cast<size_t>(idx)]) {
          continue;
        }
        const double v = before[static_cast<size_t>(idx)];
        const double sum6 = before[static_cast<size_t>(idx - 1)] + before[static_cast<size_t>(idx + 1)] +
                             before[static_cast<size_t>(idx - nrho)] + before[static_cast<size_t>(idx + nrho)] +
                             before[static_cast<size_t>(idx - stride_k)] +
                             before[static_cast<size_t>(idx + stride_k)];
        data[static_cast<size_t>(idx)] = v + alpha * (sum6 - 6.0 * v) / 6.0;
        if (!ever_diffused[static_cast<size_t>(idx)]) {
          ever_diffused[static_cast<size_t>(idx)] = 1;
          ++newly_diffused;
        }
      }
    }
  }
}

// Re-runs the per-column pipeline (repair_column(), then -- if
// options.spline_safe -- spline_safe_column(), repair.hpp's repair_table()
// doc comment step 2d) on every (irho, kYe) column that intersects `marked`
// (has any jT marked), in place on `data`. OpenMP over the affected columns
// (each touches only its own data, so this is deterministic regardless of
// scheduling).
void rerepair_affected_columns(std::vector<double> &data, int nrho, int ntemp, int nye,
                                const std::vector<char> &marked, double min_slope,
                                const RepairOptions &options) {
  std::vector<char> affected(static_cast<size_t>(nrho) * static_cast<size_t>(nye), 0);
  for (int kYe = 0; kYe < nye; ++kYe) {
    for (int jT = 0; jT < ntemp; ++jT) {
      const int base = nrho * (jT + ntemp * kYe);
      for (int irho = 0; irho < nrho; ++irho) {
        if (marked[static_cast<size_t>(base + irho)]) {
          affected[static_cast<size_t>(irho + nrho * kYe)] = 1;
        }
      }
    }
  }

  std::vector<std::pair<int, int>> cols; // (irho, kYe), in a fixed (kYe, irho) order
  cols.reserve(affected.size());
  for (int kYe = 0; kYe < nye; ++kYe) {
    for (int irho = 0; irho < nrho; ++irho) {
      if (affected[static_cast<size_t>(irho + nrho * kYe)]) {
        cols.emplace_back(irho, kYe);
      }
    }
  }

  const long long ncols = static_cast<long long>(cols.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (long long ci = 0; ci < ncols; ++ci) {
    const int irho = cols[static_cast<size_t>(ci)].first;
    const int kYe = cols[static_cast<size_t>(ci)].second;

    std::vector<double> col(static_cast<size_t>(ntemp));
    for (int jT = 0; jT < ntemp; ++jT) {
      col[static_cast<size_t>(jT)] = data[static_cast<size_t>(irho + nrho * (jT + ntemp * kYe))];
    }

    repair_column(col, min_slope);
    if (options.spline_safe) {
      spline_safe_column(col, min_slope, options);
    }

    for (int jT = 0; jT < ntemp; ++jT) {
      data[static_cast<size_t>(irho + nrho * (jT + ntemp * kYe))] = col[static_cast<size_t>(jT)];
    }
  }
}

// Per-field outcome of the 3D spline-safe stage, folded into
// RepairResult::FieldSummary by repair_table().
struct ThreeDStats {
  int rounds_used = 0;
  size_t points_diffused = 0;
  size_t violations_remaining = 0;
  std::vector<size_t> violation_history;
};

// Runs the M2d-1 tensor-product 3D spline-safe stage on `data` (a whole
// field, RawTable layout) in place -- repair.hpp's repair_table() doc
// comment, steps 2-3. `data` must already have passed through the
// per-column stage (steps 0-1) for every column. No-op (default-constructed
// stats) if any axis has fewer than 4 points -- fit_bspline_3d()'s own
// minimum, matching the per-column stage's n < 4 no-op.
//
// Empirical finding driving the "best-tracking" logic below (repair.hpp's
// doc comment references this): plain repeated audit-diffuse-rerepair is
// *not* always monotonically improving. Two concrete cases found while
// implementing this stage: (a) a field with a wide, physically near-flat
// region (e.g. "logenergy" at low T, where eps << energy_shift makes L_u
// naturally tiny almost everywhere -- exactly SRO's real "near-flat
// plateau" pathology CODE.md already describes) has essentially no safety
// margin, so a diffusion step aimed at one violation can tip a
// barely-positive *neighboring* sample negative, and since the next round
// marks and diffuses that too, the violation count can run away outward
// instead of shrinking; (b) conversely, some genuinely-converging
// trajectories (e.g. a sharp block-edge defect) dip *up* for a few rounds
// before trending back down, so bailing out on the very first uptick would
// leave easy wins on the table. Both are handled by tracking the
// best (lowest-violation) state seen so far and only giving up after
// several consecutive rounds fail to beat it (kPatience), then reverting to
// that best state -- and, as a final backstop, never returning a field
// worse off (at the authoritative (4,4,4) resolution) than doing nothing at
// all.
ThreeDStats spline_safe_3d_field(std::vector<double> &data, size_t nrho_sz, size_t ntemp_sz, size_t nye_sz,
                                  double min_slope, const RepairOptions &options) {
  ThreeDStats stats;
  const int nrho = static_cast<int>(nrho_sz);
  const int ntemp = static_cast<int>(ntemp_sz);
  const int nye = static_cast<int>(nye_sz);
  if (nrho < 4 || ntemp < 4 || nye < 4) {
    return stats;
  }

  // The state this whole stage started from -- the final backstop (below)
  // never leaves a field worse off, at (4,4,4), than this.
  const std::vector<double> original = data;

  std::vector<char> ever_diffused(data.size(), 0);
  std::vector<char> marked(data.size(), 0);

  // audit_pass: re-fits and re-audits `data` at (refine_xy, refine_u,
  // refine_xy), overwriting `marked` with the freshly found violating boxes
  // (cleared first, so a caller always sees exactly this pass's marks).
  auto audit_pass = [&](int refine_xy, int refine_u) -> size_t {
    std::fill(marked.begin(), marked.end(), 0);
    return audit3d_and_mark(nrho, ntemp, nye, data, refine_xy, refine_u, options.spline_slope_floor,
                             options.diffuse_window, marked);
  };
  // apply_fix: diffuses the points `marked` last flagged, then re-repairs
  // every column that intersects them (repair.hpp step 2d).
  auto apply_fix = [&]() {
    size_t newly = 0;
    jacobi_diffuse3d_step(data, nrho, ntemp, nye, marked, options.diffuse_alpha, ever_diffused, newly);
    stats.points_diffused += newly;
    rerepair_affected_columns(data, nrho, ntemp, nye, marked, min_slope, options);
  };

  // Step 2: main loop at the (cheaper) loop-audit resolution, tracking the
  // best (lowest-violation) state seen and giving up early -- reverting to
  // that best state -- after kPatience consecutive rounds fail to beat it.
  constexpr int kPatience = 4;
  size_t best_violations = std::numeric_limits<size_t>::max(); // sentinel: "not measured yet"
  std::vector<double> best_data;
  std::vector<char> best_ever_diffused;
  size_t best_points_diffused = 0;
  int best_rounds_used = 0;
  int patience = 0;
  int rounds_applied = 0;

  for (int round = 0; round < options.rounds3d_max; ++round) {
    const size_t violations = audit_pass(options.refine3d_xy, options.refine3d_u);
    stats.violation_history.push_back(violations);
    if (violations == 0) {
      best_violations = 0;
      best_data = data;
      best_ever_diffused = ever_diffused;
      best_points_diffused = stats.points_diffused;
      best_rounds_used = rounds_applied;
      break;
    }
    if (best_violations == std::numeric_limits<size_t>::max() || violations < best_violations) {
      best_violations = violations;
      best_data = data;
      best_ever_diffused = ever_diffused;
      best_points_diffused = stats.points_diffused;
      best_rounds_used = rounds_applied;
      patience = 0;
    } else if (++patience >= kPatience) {
      break; // stuck (or worsening): stop trying, revert to the best state below
    }
    apply_fix();
    ++rounds_applied;
  }
  if (best_violations != std::numeric_limits<size_t>::max()) { // at least one round ran
    data = best_data;
    ever_diffused = std::move(best_ever_diffused);
    stats.points_diffused = best_points_diffused;
    stats.rounds_used = best_rounds_used;
  }

  // Step 3: final verification, always at (4,4,4) regardless of the main
  // loop's refine settings, plus up to 3 extra fix rounds if it finds
  // anything -- again tracking the best state and stopping (reverting) the
  // instant a round fails to improve on it, since there is no round budget
  // left to recover from a bad one here.
  size_t violations = audit_pass(4, 4);
  stats.violation_history.push_back(violations);
  size_t best_verify_violations = violations;
  std::vector<double> best_verify_data = data;
  std::vector<char> best_verify_ever_diffused = ever_diffused;
  size_t best_verify_points_diffused = stats.points_diffused;
  int best_verify_rounds_used = stats.rounds_used;
  for (int extra = 0; extra < 3 && violations > 0; ++extra) {
    apply_fix();
    violations = audit_pass(4, 4);
    stats.violation_history.push_back(violations);
    if (violations < best_verify_violations) {
      best_verify_violations = violations;
      best_verify_data = data;
      best_verify_ever_diffused = ever_diffused;
      best_verify_points_diffused = stats.points_diffused;
      best_verify_rounds_used = stats.rounds_used + extra + 1;
    } else {
      break;
    }
  }
  data = std::move(best_verify_data);
  ever_diffused = std::move(best_verify_ever_diffused);
  stats.points_diffused = best_verify_points_diffused;
  stats.rounds_used = best_verify_rounds_used;
  size_t final_violations = best_verify_violations;

  // Final backstop: never report (or leave in `data`) a worse (4,4,4)
  // outcome than skipping this stage entirely. Only costs an extra (4,4,4)
  // audit of `original` when there is still something to check against
  // (final_violations == 0 is already optimal).
  if (final_violations > 0) {
    std::vector<char> baseline_marked(data.size(), 0);
    const size_t baseline_violations = audit3d_and_mark(
        nrho, ntemp, nye, original, 4, 4, options.spline_slope_floor, options.diffuse_window, baseline_marked);
    if (final_violations > baseline_violations) {
      data = original;
      final_violations = baseline_violations;
      stats.points_diffused = 0;
      stats.rounds_used = 0;
    }
  }
  stats.violations_remaining = final_violations;

  return stats;
}

// --- M3f causal-cap stage (repair.hpp's repair_table() doc comment, steps
// 5-10; eos-causality-repair.md) --------------------------------------------

// ln(10). The table stores its rho and T axes as log10, while the causality
// identities of eos-causality-repair.md S3 live in x = ln rho; every
// conversion below is one factor of this per order of x-differentiation.
constexpr double kLn10 = 2.30258509299404568402;

// c^2 in cgs. Together with the table's own energy_shift this is the *only*
// physical input the audit needs: c_s^2 is invariant under the adapter's
// kappa rescaling (which multiplies h by 1/kappa, a constant) and under the
// table's m_B convention, so auditing the raw-variable fit is exactly
// auditing the production adapter's interior (repair.hpp, step 5).
constexpr double kCLightSq = c_light_cm_s * c_light_cm_s;

// The six derivatives of one fitted field at one sample, with respect to the
// table's stored log10 axes (X = log10 rho, U = log10 T). fy is deliberately
// absent: Ye is a spectator of the causality chain rule (adiabats are taken
// at fixed Ye), so it is never differentiated here.
struct CausalDerivs {
  double f = 0.0, fx = 0.0, fu = 0.0, fxx = 0.0, fxu = 0.0, fuu = 0.0;
};

// c_s^2 at one sample, plus the two quantities it was assembled from (the
// projection reuses `h` along the traced adiabat; `eps` is carried for
// symmetry and for debugging, since the projection takes the node's own
// exact stored value rather than this spline-evaluated one).
struct CausalSample {
  // False when the chain rule has no answer at all here -- sigma_u <= 0 (no
  // adiabat through this point), h <= 0, or a non-finite intermediate. Such
  // a sample is neither a violation nor a repair target; the audit counts it
  // as `indeterminate` and moves on.
  bool ok = false;
  double cs2 = 0.0;
  double h = 0.0;   // 1 + eps + deps/dx|_s, dimensionless
  double eps = 0.0; // dimensionless specific internal energy (eps_cgs / c^2)
};

// eos-causality-repair.md S3, written out in the table's stored variables.
// With the adiabat's implicit slope U' = -sigma_X/sigma_U and curvature
// U'' = -(sigma_XX + 2 sigma_XU U' + sigma_UU U'^2)/sigma_U (the
// implicit-function derivatives of eos-adapter-F-to-U.md S3.1, in log10
// axes), and E = 10^L = eps_cgs + energy_shift:
//
//   dE/dX|_s   = E_X + E_U U'
//   d2E/dX2|_s = E_XX + 2 E_XU U' + E_UU U'^2 + E_U U''
//   eps = (E - shift)/c^2,  eps_x = (dE/dX|_s)/(ln10 c^2),
//   eps_xx = (d2E/dX2|_s)/(ln10^2 c^2)      [x = ln rho]
//   h = 1 + eps + eps_x,   c_s^2 = (eps_x + eps_xx)/h
//
// The last line is eos-adapter-F-to-U.md S3.2's h c_s^2 = 2 rho U_rho + rho^2
// U_rhorho rewritten in logs (rho U_rho = eps_x, rho^2 U_rhorho = eps_xx -
// eps_x), i.e. exactly c_s^2 = d ln h / dx|_s.
CausalSample causal_sample(const CausalDerivs &sg, const CausalDerivs &lg, double energy_shift) {
  CausalSample out;
  if (!(sg.fu > 0.0) || !std::isfinite(sg.fx)) {
    return out;
  }
  const double up = -sg.fx / sg.fu;
  const double upp = -(sg.fxx + 2.0 * sg.fxu * up + sg.fuu * up * up) / sg.fu;

  const double e_val = std::pow(10.0, lg.f); // eps_cgs + energy_shift, erg/g
  const double e_x = kLn10 * e_val * lg.fx;
  const double e_u = kLn10 * e_val * lg.fu;
  const double e_xx = kLn10 * e_val * (lg.fxx + kLn10 * lg.fx * lg.fx);
  const double e_xu = kLn10 * e_val * (lg.fxu + kLn10 * lg.fx * lg.fu);
  const double e_uu = kLn10 * e_val * (lg.fuu + kLn10 * lg.fu * lg.fu);

  const double d1 = e_x + e_u * up;
  const double d2 = e_xx + 2.0 * e_xu * up + e_uu * up * up + e_u * upp;

  const double eps = (e_val - energy_shift) / kCLightSq;
  const double eps_x = d1 / (kLn10 * kCLightSq);
  const double eps_xx = d2 / (kLn10 * kLn10 * kCLightSq);
  const double h = 1.0 + eps + eps_x;
  if (!(h > 0.0) || !std::isfinite(h)) {
    return out;
  }
  const double cs2 = (eps_x + eps_xx) / h;
  if (!std::isfinite(cs2)) {
    return out;
  }
  out.ok = true;
  out.cs2 = cs2;
  out.h = h;
  out.eps = eps;
  return out;
}

// What one causal audit pass measured. Sample counts, not node counts (the
// audit lives on the refined grid, exactly like the 3D stage's).
struct CausalAuditCounts {
  size_t violations = 0;         // c_s^2 >= cs2_max
  size_t interior_untouched = 0; // violating samples in non-edge-anchored runs
  size_t nonpositive = 0;        // c_s^2 <= 0
  size_t indeterminate = 0;      // CausalSample::ok == false
  size_t near_cap = 0;           // c_s^2 >= cs2_cap
  size_t treated_runs = 0;       // edge-anchored runs, i.e. runs in scope
  double cs2_max_seen = 0.0;
};

// Audits c_s^2 of the fitted `sv` (entropy) / `lv` (logenergy) splines on the
// refined grid (repair.hpp step 5), scopes the violations into runs along x
// (step 6), and -- when `node_start` is non-null (sized ntemp*nye, each entry
// pre-set to nrho) -- records, per (jT, kYe) data column, the lowest irho any
// treated (edge-anchored) run asks the projection to start from.
//
// Performance note, same spirit as audit3d_and_mark() above: this is a hot
// path (~2.6e8 samples for an SRO-sized (4,4,4) pass, each needing SIX
// derivatives of TWO fields), so it does not call bspline_eval3() per sample.
// Instead, for each refined (u, y) row it contracts the coefficient block
// along u and y once into three arrays indexed by the x coefficient index --
// value, d/du, d2/du2 -- after which every x sample on that row costs six
// length-4 dot products instead of a full 4x4x4 contraction. Rows are
// independent (-> OpenMP over the y axis); the counters are plain sums and
// the node_start updates are minima, so the result does not depend on thread
// count or scheduling.
CausalAuditCounts causal_audit(const BsplineView3 &sv, const BsplineView3 &lv, int nrho, int ntemp,
                                int nye, double energy_shift, int refine_xy, int refine_u,
                                double cs2_max, double cs2_cap, std::vector<int> *node_start,
                                std::vector<unsigned> *col_viol = nullptr,
                                std::vector<unsigned> *col_bad = nullptr) {
  const int refine_x = std::max(refine_xy, 1);
  const int refine_uc = std::max(refine_u, 1);
  const int count_x = (nrho - 1) * refine_x + 1;
  const int count_u = (ntemp - 1) * refine_uc + 1;
  const int count_y = (nye - 1) * refine_x + 1;

  // Per-x-sample cell index and the three basis quadruples, hoisted out of
  // every row (they depend only on ix).
  std::vector<int> cx_i(static_cast<size_t>(count_x));
  std::vector<std::array<double, 4>> cx_b(static_cast<size_t>(count_x)),
      cx_d(static_cast<size_t>(count_x)), cx_h(static_cast<size_t>(count_x));
  for (int ix = 0; ix < count_x; ++ix) {
    const double x = sv.x0 + static_cast<double>(ix) * sv.hx / static_cast<double>(refine_x);
    const detail::BsplineCell c = detail::bspline_cell(x, sv.x0, sv.hx, sv.nx);
    const detail::Basis4 b = detail::bspline_basis(c.t);
    const detail::Basis4 d = detail::bspline_dbasis(c.t);
    const detail::Basis4 h = detail::bspline_d2basis(c.t);
    cx_i[static_cast<size_t>(ix)] = c.i;
    cx_b[static_cast<size_t>(ix)] = {b.b0, b.b1, b.b2, b.b3};
    cx_d[static_cast<size_t>(ix)] = {d.b0, d.b1, d.b2, d.b3};
    cx_h[static_cast<size_t>(ix)] = {h.b0, h.b1, h.b2, h.b3};
  }

  const int nxp2 = sv.nx + 2;
  const int nup2 = sv.nu + 2;
  const double inv_hx = 1.0 / sv.hx;
  const double inv_hu = 1.0 / sv.hu;

  size_t violations = 0, interior = 0, nonpositive = 0, indeterminate = 0, near_cap = 0,
         treated_runs = 0;
  double cs2_max_seen = 0.0;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) reduction(+ : violations, interior, nonpositive,           \
                                                          indeterminate, near_cap, treated_runs)      \
    reduction(max : cs2_max_seen)
#endif
  for (int iy = 0; iy < count_y; ++iy) {
    const double y = sv.y0 + static_cast<double>(iy) * sv.hy / static_cast<double>(refine_x);
    const detail::BsplineCell cy = detail::bspline_cell(y, sv.y0, sv.hy, sv.ny);
    const detail::Basis4 By = detail::bspline_basis(cy.t);
    const double by[4] = {By.b0, By.b1, By.b2, By.b3};
    const int ky = std::min(iy / refine_x, nye - 2);

    // Per-row workspace: the (u, y)-contracted coefficient lines, one triple
    // per field.
    std::vector<double> sb(static_cast<size_t>(nxp2)), sbu(static_cast<size_t>(nxp2)),
        sbuu(static_cast<size_t>(nxp2));
    std::vector<double> lb(static_cast<size_t>(nxp2)), lbu(static_cast<size_t>(nxp2)),
        lbuu(static_cast<size_t>(nxp2));

    for (int iu = 0; iu < count_u; ++iu) {
      const double u = sv.u0 + static_cast<double>(iu) * sv.hu / static_cast<double>(refine_uc);
      const detail::BsplineCell cu = detail::bspline_cell(u, sv.u0, sv.hu, sv.nu);
      const detail::Basis4 Bu = detail::bspline_basis(cu.t);
      const detail::Basis4 Du = detail::bspline_dbasis(cu.t);
      const detail::Basis4 Hu = detail::bspline_d2basis(cu.t);
      const double bu[4] = {Bu.b0, Bu.b1, Bu.b2, Bu.b3};
      const double du[4] = {Du.b0, Du.b1, Du.b2, Du.b3};
      const double hu4[4] = {Hu.b0, Hu.b1, Hu.b2, Hu.b3};
      const int ju = std::min(iu / refine_uc, ntemp - 2);

      std::fill(sb.begin(), sb.end(), 0.0);
      std::fill(sbu.begin(), sbu.end(), 0.0);
      std::fill(sbuu.begin(), sbuu.end(), 0.0);
      std::fill(lb.begin(), lb.end(), 0.0);
      std::fill(lbu.begin(), lbu.end(), 0.0);
      std::fill(lbuu.begin(), lbuu.end(), 0.0);
      for (int r = 0; r < 4; ++r) {
        for (int q = 0; q < 4; ++q) {
          const int base = nxp2 * ((cu.i + q) + nup2 * (cy.i + r));
          const double w = bu[q] * by[r];
          const double wu = du[q] * by[r];
          const double wuu = hu4[q] * by[r];
          for (int m = 0; m < nxp2; ++m) {
            const double cs = sv.c[base + m];
            sb[static_cast<size_t>(m)] += w * cs;
            sbu[static_cast<size_t>(m)] += wu * cs;
            sbuu[static_cast<size_t>(m)] += wuu * cs;
            const double cl = lv.c[base + m];
            lb[static_cast<size_t>(m)] += w * cl;
            lbu[static_cast<size_t>(m)] += wu * cl;
            lbuu[static_cast<size_t>(m)] += wuu * cl;
          }
        }
      }

      int run_start = -1; // first ix of the current maximal violation run
      for (int ix = 0; ix < count_x; ++ix) {
        const int ci = cx_i[static_cast<size_t>(ix)];
        const std::array<double, 4> &bx = cx_b[static_cast<size_t>(ix)];
        const std::array<double, 4> &dx = cx_d[static_cast<size_t>(ix)];
        const std::array<double, 4> &hx4 = cx_h[static_cast<size_t>(ix)];

        CausalDerivs sg, lg;
        for (int p = 0; p < 4; ++p) {
          const size_t m = static_cast<size_t>(ci + p);
          sg.f += bx[static_cast<size_t>(p)] * sb[m];
          sg.fx += dx[static_cast<size_t>(p)] * sb[m];
          sg.fxx += hx4[static_cast<size_t>(p)] * sb[m];
          sg.fu += bx[static_cast<size_t>(p)] * sbu[m];
          sg.fxu += dx[static_cast<size_t>(p)] * sbu[m];
          sg.fuu += bx[static_cast<size_t>(p)] * sbuu[m];
          lg.f += bx[static_cast<size_t>(p)] * lb[m];
          lg.fx += dx[static_cast<size_t>(p)] * lb[m];
          lg.fxx += hx4[static_cast<size_t>(p)] * lb[m];
          lg.fu += bx[static_cast<size_t>(p)] * lbu[m];
          lg.fxu += dx[static_cast<size_t>(p)] * lbu[m];
          lg.fuu += bx[static_cast<size_t>(p)] * lbuu[m];
        }
        sg.fx *= inv_hx;
        sg.fxx *= inv_hx * inv_hx;
        sg.fu *= inv_hu;
        sg.fxu *= inv_hx * inv_hu;
        sg.fuu *= inv_hu * inv_hu;
        lg.fx *= inv_hx;
        lg.fxx *= inv_hx * inv_hx;
        lg.fu *= inv_hu;
        lg.fxu *= inv_hx * inv_hu;
        lg.fuu *= inv_hu * inv_hu;

        const CausalSample cs = causal_sample(sg, lg, energy_shift);
        bool violating = false, bad = false;
        if (!cs.ok) {
          ++indeterminate;
          bad = true;
        } else {
          if (cs.cs2 > cs2_max_seen) {
            cs2_max_seen = cs.cs2;
          }
          if (cs.cs2 <= 0.0) {
            ++nonpositive;
            bad = true;
          }
          if (cs.cs2 >= cs2_cap) {
            ++near_cap;
          }
          if (cs.cs2 >= cs2_max) {
            violating = true;
            ++violations;
          }
        }
        // 2.0.0: per (irho, kYe) cell, for the first-law stage's guard.
        if ((violating && col_viol != nullptr) || (bad && col_bad != nullptr)) {
          const size_t cell = static_cast<size_t>(std::min(ix / refine_x, nrho - 2) + nrho * ky);
          std::vector<unsigned> *target = violating ? col_viol : col_bad;
          if (target != nullptr) {
#ifdef _OPENMP
#pragma omp atomic
#endif
            ++(*target)[cell];
          }
        }

        if (violating) {
          if (run_start < 0) {
            run_start = ix;
          }
        } else if (run_start >= 0) {
          // A run that ends before the x_hi edge is interior: reported, never
          // edited (repair.hpp step 6).
          interior += static_cast<size_t>(ix - run_start);
          run_start = -1;
        }
      }

      if (run_start >= 0) {
        ++treated_runs;
      }
      if (run_start >= 0 && node_start != nullptr) {
        // Edge-anchored: every node at or above the run's first refined x
        // position, on the 2x2 (jT, kYe) node corners of this row's owning
        // cell, is a projection target.
        const int i_start = std::min((run_start + refine_x - 1) / refine_x, nrho - 1);
        const int j_hi = std::min(ju + 1, ntemp - 1);
        const int k_hi = std::min(ky + 1, nye - 1);
#ifdef _OPENMP
#pragma omp critical(eeos_causal_node_start)
#endif
        {
          for (int k = ky; k <= k_hi; ++k) {
            for (int j = ju; j <= j_hi; ++j) {
              int &slot = (*node_start)[static_cast<size_t>(j + ntemp * k)];
              if (i_start < slot) {
                slot = i_start;
              }
            }
          }
        }
      }
    }
  }

  CausalAuditCounts out;
  out.violations = violations;
  out.interior_untouched = interior;
  out.nonpositive = nonpositive;
  out.indeterminate = indeterminate;
  out.near_cap = near_cap;
  out.treated_runs = treated_runs;
  out.cs2_max_seen = cs2_max_seen;
  return out;
}

// sigma and its u-derivative only: the inner loop of the adiabat trace's
// 1D T-solve. Deliberately cheaper than bspline_eval3() (which would also
// compute five derivatives the solve never looks at).
struct SigmaVal {
  double f = 0.0, fu = 0.0;
};

SigmaVal eval_sigma_fu(const BsplineView3 &v, double x, double u, double y) {
  const detail::BsplineCell cx = detail::bspline_cell(x, v.x0, v.hx, v.nx);
  const detail::BsplineCell cu = detail::bspline_cell(u, v.u0, v.hu, v.nu);
  const detail::BsplineCell cy = detail::bspline_cell(y, v.y0, v.hy, v.ny);
  const detail::Basis4 Bx = detail::bspline_basis(cx.t);
  const detail::Basis4 Bu = detail::bspline_basis(cu.t);
  const detail::Basis4 Du = detail::bspline_dbasis(cu.t);
  const detail::Basis4 By = detail::bspline_basis(cy.t);
  const double bx[4] = {Bx.b0, Bx.b1, Bx.b2, Bx.b3};
  const double bu[4] = {Bu.b0, Bu.b1, Bu.b2, Bu.b3};
  const double du[4] = {Du.b0, Du.b1, Du.b2, Du.b3};
  const double by[4] = {By.b0, By.b1, By.b2, By.b3};

  const int nxp2 = v.nx + 2;
  const int nup2 = v.nu + 2;
  double f = 0.0, fu = 0.0;
  for (int r = 0; r < 4; ++r) {
    for (int q = 0; q < 4; ++q) {
      const int base = nxp2 * ((cu.i + q) + nup2 * (cy.i + r));
      double sf = 0.0;
      for (int p = 0; p < 4; ++p) {
        sf += bx[p] * v.c[base + cx.i + p];
      }
      f += bu[q] * by[r] * sf;
      fu += du[q] * by[r] * sf;
    }
  }
  SigmaVal out;
  out.f = f;
  out.fu = fu / v.hu;
  return out;
}

// Solves sigma(x, u, y) = s for u in [u_lo, u_hi] (safeguarded Newton on a
// maintained bracket, warm-started from u_guess). When s lies outside
// [sigma(u_lo), sigma(u_hi)] the adiabat has left the box through that edge:
// the solve returns the edge value and sets *on_edge (repair.hpp step 7a --
// the u_min case is the fully degenerate regime where following the edge
// approximates the adiabat excellently, eos-causality-repair.md S6).
double solve_u_on_adiabat(const BsplineView3 &v, double x, double y, double s, double u_lo,
                           double u_hi, double u_guess, bool *on_edge) {
  *on_edge = false;
  const SigmaVal lo = eval_sigma_fu(v, x, u_lo, y);
  if (!(lo.f < s)) {
    *on_edge = true;
    return u_lo;
  }
  const SigmaVal hi = eval_sigma_fu(v, x, u_hi, y);
  if (!(hi.f > s)) {
    *on_edge = true;
    return u_hi;
  }

  double a = u_lo, b = u_hi;
  double u = std::min(std::max(u_guess, u_lo), u_hi);
  const double span = u_hi - u_lo;
  for (int it = 0; it < 80; ++it) {
    const SigmaVal e = eval_sigma_fu(v, x, u, y);
    const double r = e.f - s;
    if (r > 0.0) {
      b = u;
    } else if (r < 0.0) {
      a = u;
    } else {
      return u;
    }
    if (b - a <= 1e-15 * span) {
      break;
    }
    double next = (e.fu > 0.0) ? (u - r / e.fu) : (0.5 * (a + b));
    if (!(next > a) || !(next < b)) {
      next = 0.5 * (a + b);
    }
    if (std::fabs(next - u) <= 1e-15 * (1.0 + std::fabs(u))) {
      return next;
    }
    u = next;
  }
  return 0.5 * (a + b);
}

// The integrating-factor step factor (e^{c d} - e^{-d}) / (1 + c), written as
// e^{-d} * d * expm1(z)/z with z = (1+c) d so that the c -> -1 limit (where
// the closed form is 0/0) is handled by the same expression rather than a
// special case, and so that small z keeps full relative accuracy.
double ode_step_factor(double one_plus_c, double delta) {
  const double z = one_plus_c * delta;
  const double ratio = (std::fabs(z) < 1e-8) ? (1.0 + 0.5 * z) : (std::expm1(z) / z);
  return std::exp(-delta) * delta * ratio;
}

// Outcome of one node's projection (repair.hpp step 7).
enum class ProjectResult { unchanged, changed, gave_up };

// Projects the single data node (irho, jT, kYe) -- s and the node's own
// stored logenergy passed in -- onto the causal envelope along its adiabat.
// `h_orig` / `h_env` are caller-owned scratch buffers, reused across the
// nodes of a column so the per-node cost carries no allocation.
ProjectResult project_node(const BsplineView3 &sv, const BsplineView3 &lv, int irho, int jT,
                            int ntemp, double y, double s, double logenergy_node,
                            double energy_shift, const RepairOptions &options,
                            std::vector<double> &h_orig, double *new_logenergy) {
  const int refine_x = std::max(options.refine3d_xy, 1);
  const double dx_log10 = sv.hx / static_cast<double>(refine_x);
  const double delta = dx_log10 * kLn10; // one refined step in x = ln rho, > 0
  const double u_lo = sv.u0;
  const double u_hi = sv.u0 + static_cast<double>(ntemp - 1) * sv.hu;
  const int ix_node = irho * refine_x; // refined x index of the node
  const int max_steps = std::min(options.trace_depth_max * refine_x, ix_node);
  const int pad = std::max(options.anchor_pad, 1);

  h_orig.clear();
  double u_prev = sv.u0 + static_cast<double>(jT) * sv.hu;
  int anchor = -1;
  int causal_run = 0;
  for (int m = 0; m <= max_steps; ++m) {
    const double x = sv.x0 + static_cast<double>(ix_node - m) * dx_log10;
    double u = u_prev;
    if (m > 0) {
      bool on_edge = false;
      u = solve_u_on_adiabat(sv, x, y, s, u_lo, u_hi, u_prev, &on_edge);
    }
    u_prev = u;

    const BsplineEval3 se = bspline_eval3(sv, x, u, y);
    const BsplineEval3 le = bspline_eval3(lv, x, u, y);
    const CausalDerivs sg{se.f, se.fx, se.fu, se.fxx, se.fxu, se.fuu};
    const CausalDerivs lg{le.f, le.fx, le.fu, le.fxx, le.fxu, le.fuu};
    const CausalSample cs = causal_sample(sg, lg, energy_shift);
    if (!cs.ok) {
      return ProjectResult::gave_up; // no adiabat here: report, do not edit
    }
    h_orig.push_back(cs.h);

    if (cs.cs2 <= options.cs2_cap) {
      if (++causal_run >= pad) {
        anchor = m;
        break;
      }
    } else {
      causal_run = 0;
    }
  }
  if (anchor < 0) {
    return ProjectResult::gave_up; // trace_depth_max, or the low-rho edge
  }
  if (anchor == 0) {
    return ProjectResult::unchanged; // the node itself anchors: nothing above it
  }

  // March back up: the envelope + energy-consistency ODE (repair.hpp step
  // 7c), on the traced stretch [node .. anchor].
  const double e_orig = std::pow(10.0, logenergy_node);
  const double eps_orig = (e_orig - energy_shift) / kCLightSq;
  h_orig.resize(static_cast<size_t>(anchor) + 1);
  const CausalEnvelope env = causal_envelope(h_orig, eps_orig, options.cs2_cap, delta);
  if (!env.ok) {
    return ProjectResult::gave_up;
  }
  if (!env.bound) {
    return ProjectResult::unchanged;
  }
  const double eps_new = env.eps_node;
  if (!std::isfinite(eps_new) || !(eps_new < eps_orig)) {
    return ProjectResult::unchanged;
  }
  const double e_new = eps_new * kCLightSq + energy_shift;
  if (!(e_new > 0.0) || !std::isfinite(e_new)) {
    return ProjectResult::unchanged; // would break eps + shift > 0: leave it alone
  }
  const double l_new = std::log10(e_new);
  if (!std::isfinite(l_new) || !(l_new < logenergy_node)) {
    return ProjectResult::unchanged;
  }
  *new_logenergy = l_new;
  return ProjectResult::changed;
}

struct CausalProjectOutcome {
  size_t nodes_written = 0;
  size_t gave_up = 0;
};

// Runs project_node() over every node the audit scoped in (repair.hpp step
// 7), writing the results into `data` and marking every changed index in
// `touched` (for the per-column re-repair of step 8). Columns are
// independent and every trace reads only the pre-round fits plus its own
// node's stored value, so the outcome does not depend on scheduling.
CausalProjectOutcome causal_project(const BsplineView3 &sv, const BsplineView3 &lv, int nrho,
                                     int ntemp, int nye, const std::vector<double> &sigma,
                                     std::vector<double> &data, const std::vector<int> &node_start,
                                     double energy_shift, const RepairOptions &options,
                                     std::vector<char> &touched) {
  std::vector<std::pair<int, int>> cols; // (jT, kYe), fixed (kYe, jT) order
  for (int k = 0; k < nye; ++k) {
    for (int j = 0; j < ntemp; ++j) {
      if (node_start[static_cast<size_t>(j + ntemp * k)] < nrho) {
        cols.emplace_back(j, k);
      }
    }
  }

  size_t written = 0, gave_up = 0;
  const long long ncols = static_cast<long long>(cols.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) reduction(+ : written, gave_up)
#endif
  for (long long ci = 0; ci < ncols; ++ci) {
    const int jT = cols[static_cast<size_t>(ci)].first;
    const int kYe = cols[static_cast<size_t>(ci)].second;
    const double y = sv.y0 + static_cast<double>(kYe) * sv.hy;
    const int i0 = node_start[static_cast<size_t>(jT + ntemp * kYe)];

    std::vector<double> h_orig;
    h_orig.reserve(static_cast<size_t>(options.trace_depth_max) *
                   static_cast<size_t>(std::max(options.refine3d_xy, 1)) + 2);

    for (int irho = i0; irho < nrho; ++irho) {
      const size_t idx = static_cast<size_t>(irho) +
                         static_cast<size_t>(nrho) *
                             (static_cast<size_t>(jT) + static_cast<size_t>(ntemp) *
                                                             static_cast<size_t>(kYe));
      double l_new = 0.0;
      const ProjectResult r =
          project_node(sv, lv, irho, jT, ntemp, y, sigma[idx], data[idx], energy_shift, options,
                       h_orig, &l_new);
      if (r == ProjectResult::gave_up) {
        ++gave_up;
      } else if (r == ProjectResult::changed) {
        data[idx] = l_new;
        touched[idx] = 1;
        ++written;
      }
    }
  }

  CausalProjectOutcome out;
  out.nodes_written = written;
  out.gave_up = gave_up;
  return out;
}

// The whole causal-cap stage (repair.hpp steps 5-10), run once per
// repair_table() call after every field has been through both monotonicity
// stages. Edits only `logenergy_data`; `sigma_data` is read-only, so node
// adiabat labels are stable across rounds and the T-solve's sigma_u > 0
// guarantee is untouched.
//
// `pre_mono_entropy` / `pre_mono_logenergy`, when non-null, supply the
// pre-stage (4,4,4) fu-monotonicity counts the backstop compares against;
// repair_table() passes the 3D stage's own violations3d_remaining there when
// that stage ran, so the common path costs no extra audit. When null, the
// counts are measured here.
void causal_cap_stage(const RawTable &table, const std::vector<double> &sigma_data,
                       std::vector<double> &logenergy_data, const RepairOptions &options,
                       const size_t *pre_mono_entropy, const size_t *pre_mono_logenergy,
                       RepairResult::CausalCapSummary &out) {
  const int nrho = static_cast<int>(table.nrho());
  const int ntemp = static_cast<int>(table.ntemp());
  const int nye = static_cast<int>(table.nye());
  if (nrho < 4 || ntemp < 4 || nye < 4) {
    return;
  }
  if (!table.has_attribute("energy_shift")) {
    return;
  }
  const double energy_shift = table.attribute("energy_shift");
  if (!std::isfinite(energy_shift)) {
    return;
  }

  // Axis geometry, exactly as adapter_build.cpp derives it: the fit is
  // uniform-knot, so only the first value and the average spacing enter
  // (uniformity itself is the adapter build's precondition, CODE.md "M2
  // design notes"; a non-uniform axis is already outside this library's
  // contract).
  const double x0 = table.logrho().front();
  const double hx = (table.logrho().back() - x0) / static_cast<double>(nrho - 1);
  const double u0 = table.logtemp().front();
  const double hu = (table.logtemp().back() - u0) / static_cast<double>(ntemp - 1);
  const double y0 = table.ye().front();
  const double hy = (table.ye().back() - y0) / static_cast<double>(nye - 1);
  if (!(hx > 0.0) || !(hu > 0.0) || !(hy > 0.0)) {
    return;
  }

  out.ran = true;

  // sigma is never edited by this stage, so its fit is built once and reused
  // by every round's audit and every node's trace.
  const Bspline3 sfit = fit_bspline_3d(nrho, ntemp, nye, x0, hx, u0, hu, y0, hy, sigma_data);
  const BsplineView3 sv = sfit.view();

  const std::vector<double> pre_stage = logenergy_data;

  // Step 9's main loop: M2d-1's best-state tracking, run *while the stage
  // keeps improving* rather than for a fixed number of rounds (M3j).
  //
  // Why the patience is 2 here where spline_safe_3d_field() uses 4: the two
  // loops have measurably different trajectories, and 4 buys that one
  // something it does not buy this one. The 3D stage diffuses, which is a
  // noisy operation -- see its own doc comment: some of its converging
  // trajectories dip *up* for a few rounds before trending back down (SRO's
  // "entropy" field walks ..., 1010, 976, 976, 995, 1039, 997), so a short
  // patience there risks stopping before a recovery it would have found. The
  // causal-cap loop instead re-solves the same envelope from progressively
  // deeper anchors, and no measured trajectory ever turns back up while it is
  // still descending: every one falls monotonically and then flattens (LS220
  // 1035875, 2452, 2176, 2061, 2008, 1967, 1961, 1956, then a plateau; SFHo
  // 333862, 113887, 60713, ..., 11446, then a plateau; SRO wobbles by a
  // single sample, 6050 -> 6051, inside its own). Two non-improving rounds
  // here therefore already ARE the plateau, and rounds 3 and 4 would each pay
  // a full fit + audit + project to confirm it. Measured to settle it: 2 and
  // 4 give bit-identical output on all four real tables and on both synthetic
  // presets -- see CODE.md "DD2 / SFHo empirical findings".
  constexpr int kPatience = 2;
  size_t best_violations = std::numeric_limits<size_t>::max();
  std::vector<double> best_data;
  size_t best_gave_up = 0;
  int best_rounds = 0;
  int patience = 0;
  int rounds_applied = 0;
  size_t gave_up_total = 0;
  std::vector<int> node_start(static_cast<size_t>(ntemp) * static_cast<size_t>(nye), nrho);

  // options.causal_rounds_max is the runaway backstop, not the working
  // budget (repair.hpp): every exit below is a property of the data, so a
  // loop that leaves through this `for`'s own condition is the one case
  // where the stage can still have work left for a second run.
  for (int round = 0; round < options.causal_rounds_max; ++round) {
    const Bspline3 lfit =
        fit_bspline_3d(nrho, ntemp, nye, x0, hx, u0, hu, y0, hy, logenergy_data);
    std::fill(node_start.begin(), node_start.end(), nrho);
    const CausalAuditCounts counts =
        causal_audit(sv, lfit.view(), nrho, ntemp, nye, energy_shift, options.refine3d_xy,
                     options.refine3d_u, options.cs2_max, options.cs2_cap, &node_start);
    out.rounds_violation_history.push_back(counts.violations);

    if (best_violations == std::numeric_limits<size_t>::max() ||
        counts.violations < best_violations) {
      best_violations = counts.violations;
      best_data = logenergy_data;
      best_gave_up = gave_up_total;
      best_rounds = rounds_applied;
      patience = 0;
    } else if (++patience >= kPatience) {
      break; // plateaued or worsening: revert to the best state below
    }
    if (counts.violations == 0 || counts.treated_runs == 0) {
      // Clean, or nothing left in scope: every remaining violation sits in
      // an interior run (repair.hpp step 6), which this stage never edits.
      break;
    }

    std::vector<char> touched(logenergy_data.size(), 0);
    const CausalProjectOutcome po =
        causal_project(sv, lfit.view(), nrho, ntemp, nye, sigma_data, logenergy_data, node_start,
                       energy_shift, options, touched);
    gave_up_total += po.gave_up;
    if (po.nodes_written == 0) {
      break; // nothing left this stage can act on; further rounds would repeat
    }
    rerepair_affected_columns(logenergy_data, nrho, ntemp, nye, touched,
                              options.min_slope_logenergy, options);
    ++rounds_applied;
  }
  if (best_violations != std::numeric_limits<size_t>::max()) {
    logenergy_data = best_data;
    out.rounds_used = best_rounds;
    out.trace_giveups = best_gave_up;
  } else {
    out.trace_giveups = gave_up_total;
  }

  // Step 10: verification at (4,4,4) plus the lexicographic backstop.
  const bool unchanged = (logenergy_data == pre_stage);
  const Bspline3 lfit_after =
      fit_bspline_3d(nrho, ntemp, nye, x0, hx, u0, hu, y0, hy, logenergy_data);
  const CausalAuditCounts after = causal_audit(sv, lfit_after.view(), nrho, ntemp, nye,
                                                energy_shift, 4, 4, options.cs2_max,
                                                options.cs2_cap, nullptr);
  out.rounds_violation_history.push_back(after.violations);

  CausalAuditCounts before = after;
  if (!unchanged) {
    const Bspline3 lfit_pre = fit_bspline_3d(nrho, ntemp, nye, x0, hx, u0, hu, y0, hy, pre_stage);
    before = causal_audit(sv, lfit_pre.view(), nrho, ntemp, nye, energy_shift, 4, 4,
                          options.cs2_max, options.cs2_cap, nullptr);
  }

  std::vector<char> scratch(logenergy_data.size(), 0);
  out.mono_entropy = pre_mono_entropy != nullptr
                          ? *pre_mono_entropy
                          : audit3d_and_mark(nrho, ntemp, nye, sigma_data, 4, 4,
                                             options.spline_slope_floor, options.diffuse_window,
                                             scratch);
  out.mono_logenergy_before =
      pre_mono_logenergy != nullptr
          ? *pre_mono_logenergy
          : audit3d_and_mark(nrho, ntemp, nye, pre_stage, 4, 4, options.spline_slope_floor,
                             options.diffuse_window, scratch);
  out.mono_logenergy_after =
      unchanged ? out.mono_logenergy_before
                : audit3d_and_mark(nrho, ntemp, nye, logenergy_data, 4, 4,
                                   options.spline_slope_floor, options.diffuse_window, scratch);

  out.projected_violations = after.violations;
  out.projected_mono_logenergy = out.mono_logenergy_after;

  // 1.3.0 tolerance (RepairOptions::causal_mono_slack): a proportional
  // allowance on the monotonicity count, granted only to a projection that
  // strictly reduced the c_s^2 count (causal_backstop_keeps()).
  out.mono_slack = static_cast<size_t>(options.causal_mono_slack *
                                       static_cast<double>(out.mono_logenergy_before));
  const CausalAuditCounts *kept = &after;
  if (!unchanged &&
      !causal_backstop_keeps(before.violations, after.violations, out.mono_logenergy_before,
                             out.mono_logenergy_after, out.mono_slack)) {
    logenergy_data = pre_stage;
    out.reverted = true;
    out.rounds_used = 0;
    out.mono_logenergy_after = out.mono_logenergy_before;
    kept = &before;
  }

  out.violations_before = before.violations;
  out.violations_after = kept->violations;
  out.interior_untouched = kept->interior_untouched;
  out.cs2_nonpositive = kept->nonpositive;
  out.cs2_indeterminate = kept->indeterminate;
  out.cs2_near_cap = kept->near_cap;
  out.cs2_max_seen = kept->cs2_max_seen;

  size_t capped = 0;
  for (size_t i = 0; i < logenergy_data.size(); ++i) {
    if (logenergy_data[i] != pre_stage[i]) {
      ++capped;
    }
  }
  out.nodes_capped = capped;
}

// --- 1.2.0 seam-blend stage (repair.hpp, repair_table() steps S1-S3) -------

// Fraction of seam_tol down to which a detected seam's row range keeps
// growing (step S1's theta = seam_tol/100), so the blend fades out with the
// step instead of switching off abruptly in T.
constexpr double kSeamFadeRatio = 1e-2;

// "Quiet ground" (step S1): every other second difference near a seam must
// be at most this fraction of the weaker of the two seam edges.
constexpr double kSeamQuietRatio = 0.1;

// Widest seam considered, b - a (DD2/SFHo: 2).
constexpr int kSeamMaxWidth = 3;

struct SeamSpec {
  int a = 0, b = 0;                  // the seam's own cells
  int j_lo = 0, j_hi = 0;            // rows to blend (inclusive)
  int j_detect_lo = 0;               // lowest row detected at the full seam_tol
};

// A quadratic in (x - xm), fitted by least squares (step S2).
struct SeamQuad {
  double xm = 0.0, c0 = 0.0, c1 = 0.0, c2 = 0.0;
  double operator()(double x) const {
    const double d = x - xm;
    return c0 + d * (c1 + d * c2);
  }
};

double det3(double a, double b, double c, double d, double e, double f, double g, double h,
            double i) {
  return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

// Least-squares quadratic through (x[n], y[n]), n < count (count >= 3,
// distinct x), centred on the mean of x for conditioning; the 3x3 normal
// equations are solved by Cramer's rule.
SeamQuad fit_quadratic(const std::vector<double> &x, const std::vector<double> &y) {
  const size_t count = x.size();
  SeamQuad q;
  for (double v : x) {
    q.xm += v;
  }
  q.xm /= static_cast<double>(count);
  double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, t0 = 0.0, t1 = 0.0, t2 = 0.0;
  for (size_t n = 0; n < count; ++n) {
    const double d = x[n] - q.xm;
    const double dd = d * d;
    s1 += d;
    s2 += dd;
    s3 += dd * d;
    s4 += dd * dd;
    t0 += y[n];
    t1 += d * y[n];
    t2 += dd * y[n];
  }
  const double s0 = static_cast<double>(count);
  const double det = det3(s0, s1, s2, s1, s2, s3, s2, s3, s4);
  q.c0 = det3(t0, s1, s2, t1, s2, s3, t2, s3, s4) / det;
  q.c1 = det3(s0, t0, s2, s1, t1, s3, s2, t2, s4) / det;
  q.c2 = det3(s0, s1, t0, s1, s2, t1, s2, s3, t2) / det;
  return q;
}

// Step S1's pattern test for cells a..b in one (jT, kYe) row of logpress.
// Any non-finite value makes a comparison false and so fails the test.
bool seam_pattern(const RawTable &table, const std::vector<double> &logpress, int a, int b,
                  size_t jT, size_t kYe, int fit_cells, double theta) {
  const auto d2 = [&](int i) {
    return logpress[table.index(static_cast<size_t>(i + 1), jT, kYe)] -
           2.0 * logpress[table.index(static_cast<size_t>(i), jT, kYe)] +
           logpress[table.index(static_cast<size_t>(i - 1), jT, kYe)];
  };
  const double da = d2(a);
  const double db = d2(b);
  if (!(da * db < 0.0)) {
    return false;
  }
  const double m = std::min(std::fabs(da), std::fabs(db));
  if (!(m >= theta)) {
    return false;
  }
  const double quiet = kSeamQuietRatio * m;
  const auto loud = [&](int i) { return !(std::fabs(d2(i)) <= quiet); };
  for (int i = a + 1; i < b; ++i) {
    if (loud(i)) {
      return false;
    }
  }
  for (int i = a - fit_cells + 1; i <= a - 1; ++i) {
    if (loud(i)) {
      return false;
    }
  }
  for (int i = b + 1; i <= b + fit_cells - 1; ++i) {
    if (loud(i)) {
      return false;
    }
  }
  return true;
}

bool seam_pattern_every_ye(const RawTable &table, const std::vector<double> &logpress, int a,
                           int b, size_t jT, int fit_cells, double theta) {
  for (size_t kYe = 0; kYe < table.nye(); ++kYe) {
    if (!seam_pattern(table, logpress, a, b, jT, kYe, fit_cells, theta)) {
      return false;
    }
  }
  return true;
}

// Step S1's end test: the seam has faded in row jT if both of its edges are
// below theta at every kYe, whatever the shape around them. (A non-finite
// edge is not faded.)
bool seam_faded(const RawTable &table, const std::vector<double> &logpress, int a, int b,
                size_t jT, double theta) {
  for (size_t kYe = 0; kYe < table.nye(); ++kYe) {
    const auto d2 = [&](int i) {
      return logpress[table.index(static_cast<size_t>(i + 1), jT, kYe)] -
             2.0 * logpress[table.index(static_cast<size_t>(i), jT, kYe)] +
             logpress[table.index(static_cast<size_t>(i - 1), jT, kYe)];
    };
    if (!(std::min(std::fabs(d2(a)), std::fabs(d2(b))) < theta)) {
      return false;
    }
  }
  return true;
}

// Step S1: every seam to blend, in increasing a, with its row range. Seams
// that do not fade at both ends of their range go to `unfaded` instead, and
// seams whose fit range overlaps an earlier blended one's are counted in
// `skipped_overlap`.
std::vector<SeamSpec> detect_seams(const RawTable &table, const std::vector<double> &logpress,
                                   const RepairOptions &options, std::vector<SeamSpec> &unfaded,
                                   size_t &skipped_overlap) {
  const int nrho = static_cast<int>(table.nrho());
  const int ntemp = static_cast<int>(table.ntemp());
  const int F = options.seam_fit_cells;
  const int margin = std::max(F, options.seam_halfwidth + 1);

  // Detected rows per (a, b), in the deterministic order of the scan.
  std::vector<SeamSpec> found;
  std::vector<std::vector<int>> found_rows;
  for (int jT = 0; jT < ntemp; ++jT) {
    for (int a = margin; a + 1 + margin <= nrho - 1; ++a) {
      for (int w = 1; w <= kSeamMaxWidth && a + w + margin <= nrho - 1; ++w) {
        const int b = a + w;
        if (!seam_pattern_every_ye(table, logpress, a, b, static_cast<size_t>(jT), F,
                                   options.seam_tol)) {
          continue;
        }
        size_t s = 0;
        while (s < found.size() && !(found[s].a == a && found[s].b == b)) {
          ++s;
        }
        if (s == found.size()) {
          SeamSpec spec;
          spec.a = a;
          spec.b = b;
          found.push_back(spec);
          found_rows.emplace_back();
        }
        found_rows[s].push_back(jT);
        a = b; // resume the scan past this seam
        break;
      }
    }
  }

  const double fade = options.seam_tol * kSeamFadeRatio;
  for (size_t s = 0; s < found.size(); ++s) {
    SeamSpec &spec = found[s];
    spec.j_detect_lo = found_rows[s].front();
    spec.j_lo = found_rows[s].front();
    spec.j_hi = found_rows[s].back();
    while (spec.j_lo > 0 && seam_pattern_every_ye(table, logpress, spec.a, spec.b,
                                                   static_cast<size_t>(spec.j_lo - 1), F, fade)) {
      --spec.j_lo;
    }
    while (spec.j_hi + 1 < ntemp &&
           seam_pattern_every_ye(table, logpress, spec.a, spec.b,
                                 static_cast<size_t>(spec.j_hi + 1), F, fade)) {
      ++spec.j_hi;
    }
  }
  std::sort(found.begin(), found.end(),
            [](const SeamSpec &l, const SeamSpec &r) { return l.a < r.a; });

  std::vector<SeamSpec> kept;
  for (const SeamSpec &spec : found) {
    const bool lo_ok = spec.j_lo == 0 || seam_faded(table, logpress, spec.a, spec.b,
                                                    static_cast<size_t>(spec.j_lo - 1), fade);
    const bool hi_ok = spec.j_hi + 1 == ntemp ||
                       seam_faded(table, logpress, spec.a, spec.b,
                                  static_cast<size_t>(spec.j_hi + 1), fade);
    if (!lo_ok || !hi_ok) {
      unfaded.push_back(spec);
      continue;
    }
    if (!kept.empty() && spec.a - F <= kept.back().b + F) {
      ++skipped_overlap;
      continue;
    }
    kept.push_back(spec);
  }
  return kept;
}

// Step S2 for one field in one (jT, kYe) row: fits the two sides (in ln v if
// `log_domain`) and rewrites [a-W, b+W] with the smoothstep blend. Returns
// |q_R - q_L| at the seam centre, in the fitted variable.
double blend_seam_row(std::vector<double> &data, const RawTable &table, const SeamSpec &spec,
                      size_t jT, size_t kYe, int fit_cells, int halfwidth, bool log_domain) {
  const std::vector<double> &X = table.logrho();
  const auto value = [&](int i) {
    const double v = data[table.index(static_cast<size_t>(i), jT, kYe)];
    return log_domain ? std::log(v) : v;
  };
  std::vector<double> xs(static_cast<size_t>(fit_cells)), ys(static_cast<size_t>(fit_cells));
  for (int n = 0; n < fit_cells; ++n) {
    xs[static_cast<size_t>(n)] = X[static_cast<size_t>(spec.a - fit_cells + n)];
    ys[static_cast<size_t>(n)] = value(spec.a - fit_cells + n);
  }
  const SeamQuad left = fit_quadratic(xs, ys);
  for (int n = 0; n < fit_cells; ++n) {
    xs[static_cast<size_t>(n)] = X[static_cast<size_t>(spec.b + 1 + n)];
    ys[static_cast<size_t>(n)] = value(spec.b + 1 + n);
  }
  const SeamQuad right = fit_quadratic(xs, ys);

  const double xl = X[static_cast<size_t>(spec.a - halfwidth - 1)];
  const double xr = X[static_cast<size_t>(spec.b + halfwidth + 1)];
  for (int i = spec.a - halfwidth; i <= spec.b + halfwidth; ++i) {
    const double x = X[static_cast<size_t>(i)];
    const double z = (x - xl) / (xr - xl);
    const double w = z * z * z * (10.0 - 15.0 * z + 6.0 * z * z);
    const double v = (1.0 - w) * left(x) + w * right(x);
    data[table.index(static_cast<size_t>(i), jT, kYe)] = log_domain ? std::exp(v) : v;
  }
  const double xc = 0.5 * (X[static_cast<size_t>(spec.a)] + X[static_cast<size_t>(spec.b)]);
  return std::fabs(right(xc) - left(xc));
}

// The whole seam-blend stage (repair.hpp steps S1-S2). The caller has
// checked that "entropy" and "logenergy" are listed and "logpress" exists.
void seam_blend_stage(RawTable &table, const RepairOptions &options,
                      RepairResult::SeamBlendSummary &out) {
  out.ran = true;
  std::vector<double> &entropy = table.field("entropy");
  std::vector<double> &logenergy = table.field("logenergy");
  std::vector<double> &logpress = table.field("logpress");
  const int F = options.seam_fit_cells;
  const int W = options.seam_halfwidth;
  const size_t nye = table.nye();

  std::vector<SeamSpec> unfaded;
  const std::vector<SeamSpec> specs =
      detect_seams(table, logpress, options, unfaded, out.seams_skipped_overlap);
  for (const SeamSpec &spec : unfaded) {
    RepairResult::SeamBlendSummary::Seam seam;
    seam.irho_lo = static_cast<size_t>(spec.a);
    seam.irho_hi = static_cast<size_t>(spec.b);
    seam.jT_lo = static_cast<size_t>(spec.j_lo);
    seam.jT_hi = static_cast<size_t>(spec.j_hi);
    seam.jT_detect_lo = static_cast<size_t>(spec.j_detect_lo);
    out.seams_unfaded.push_back(seam);
  }
  for (const SeamSpec &spec : specs) {
    const size_t nj = static_cast<size_t>(spec.j_hi - spec.j_lo + 1);
    const long long nrows = static_cast<long long>(nj * nye);
    std::vector<double> steps(static_cast<size_t>(nrows), 0.0);
    std::vector<char> blended(static_cast<size_t>(nrows), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long long r = 0; r < nrows; ++r) {
      const size_t jT = static_cast<size_t>(spec.j_lo) + static_cast<size_t>(r) % nj;
      const size_t kYe = static_cast<size_t>(r) / nj;
      bool finite = true;
      bool positive = true;
      for (int i = spec.a - F; i <= spec.b + F; ++i) {
        const size_t idx = table.index(static_cast<size_t>(i), jT, kYe);
        finite = finite && std::isfinite(entropy[idx]) && std::isfinite(logenergy[idx]) &&
                 std::isfinite(logpress[idx]);
        positive = positive && entropy[idx] > 0.0;
      }
      if (!finite) {
        continue;
      }
      blend_seam_row(entropy, table, spec, jT, kYe, F, W, positive);
      blend_seam_row(logenergy, table, spec, jT, kYe, F, W, false);
      steps[static_cast<size_t>(r)] = blend_seam_row(logpress, table, spec, jT, kYe, F, W, false);
      blended[static_cast<size_t>(r)] = 1;
    }

    RepairResult::SeamBlendSummary::Seam seam;
    seam.irho_lo = static_cast<size_t>(spec.a);
    seam.irho_hi = static_cast<size_t>(spec.b);
    seam.jT_lo = static_cast<size_t>(spec.j_lo);
    seam.jT_hi = static_cast<size_t>(spec.j_hi);
    seam.jT_detect_lo = static_cast<size_t>(spec.j_detect_lo);
    for (size_t r = 0; r < steps.size(); ++r) {
      seam.max_step = std::max(seam.max_step, steps[r]);
      if (blended[r] != 0) {
        ++out.columns_blended;
      } else {
        ++out.columns_skipped;
      }
    }
    out.seams.push_back(seam);
  }
}

} // namespace

bool causal_backstop_keeps(size_t cs2_before, size_t cs2_after, size_t mono_before,
                           size_t mono_after, size_t mono_slack) {
  const size_t mono_limit = mono_before + (cs2_after < cs2_before ? mono_slack : 0);
  return mono_after <= mono_limit && cs2_after <= cs2_before;
}

CausalEnvelope causal_envelope(const std::vector<double> &h, double eps_node, double cs2_cap,
                                double delta) {
  CausalEnvelope out;
  out.eps_node = eps_node;
  if (h.size() < 2 || !(delta > 0.0) || !std::isfinite(delta)) {
    out.ok = h.size() < 2; // nothing above the anchor is a well-posed no-op
    return out;
  }

  const int anchor = static_cast<int>(h.size()) - 1;
  const double decay = std::exp(-delta);
  const double cap_growth = std::exp(cs2_cap * delta);

  // Marching up from the anchor, carrying only the previous step's envelope
  // value (the envelope is a one-term recurrence) and the running deficit
  // D = eps_orig - eps_env, which starts at exactly 0 at the anchor. On a
  // step where the envelope does not bind, h_env == h_orig *bitwise*, so the
  // two integrating-factor terms cancel exactly and D is only decayed --
  // hence D stays exactly 0 while the original stays causal, and a causal
  // node is left bit-identical (this is what makes the stage idempotent).
  double h_env_prev = h[static_cast<size_t>(anchor)];
  double deficit = 0.0;
  for (int m = anchor - 1; m >= 0; --m) {
    const double h_prev_orig = h[static_cast<size_t>(m + 1)];
    const double h_here_orig = h[static_cast<size_t>(m)];
    if (!(h_env_prev > 0.0) || !(h_prev_orig > 0.0) || !(h_here_orig > 0.0) ||
        !std::isfinite(h_here_orig)) {
      return out; // ok stays false: an ill-posed step
    }
    const double h_capped = h_env_prev * cap_growth;
    double h_here_env = h_here_orig;
    if (h_capped < h_here_env) {
      h_here_env = h_capped;
      out.bound = true;
    }

    const double a_term =
        h_prev_orig * ode_step_factor(1.0 + std::log(h_here_orig / h_prev_orig) / delta, delta);
    const double b_term =
        h_env_prev * ode_step_factor(1.0 + std::log(h_here_env / h_env_prev) / delta, delta);
    deficit = decay * deficit + (a_term - b_term);
    h_env_prev = h_here_env;
  }

  if (!std::isfinite(deficit)) {
    return out;
  }
  out.ok = true;
  if (out.bound) {
    out.eps_node = eps_node - deficit;
  }
  return out;
}

// --- 2.0.0 free-energy consistency stages (repair.hpp, RepairOptions::
// free_energy_monotone / first_law_refit; HANDOFF WP5) ------------------------

namespace {

// Pool-adjacent-violators: the weighted least-squares projection of v onto
// non-increasing sequences.
std::vector<double> pava_nonincreasing(const std::vector<double> &v, const std::vector<double> &w) {
  std::vector<double> val, wt;
  std::vector<size_t> len;
  for (size_t i = 0; i < v.size(); ++i) {
    val.push_back(v[i]);
    wt.push_back(w[i]);
    len.push_back(1);
    while (val.size() >= 2 && val[val.size() - 2] < val.back()) {
      const size_t n = val.size();
      const double W = wt[n - 2] + wt[n - 1];
      val[n - 2] = (wt[n - 2] * val[n - 2] + wt[n - 1] * val[n - 1]) / W;
      wt[n - 2] = W;
      len[n - 2] += len[n - 1];
      val.pop_back();
      wt.pop_back();
      len.pop_back();
    }
  }
  std::vector<double> out;
  for (size_t b = 0; b < val.size(); ++b)
    for (size_t k = 0; k < len[b]; ++k) out.push_back(val[b]);
  return out;
}

// Counts of check_table()'s first_law_bracket intervals and
// free_energy_rising columns over the whole table (the same definitions:
// no tolerance).
void fe_counts(const RawTable &t, double m_B, size_t &bracket, size_t &rising) {
  const std::vector<double> &S = t.field("entropy"), &L = t.field("logenergy");
  const double shift = t.energy_shift();
  bracket = rising = 0;
  for (size_t k = 0; k < t.nye(); ++k)
    for (size_t i = 0; i < t.nrho(); ++i) {
      double phi0 = 0;
      bool rise = false;
      for (size_t j = 0; j < t.ntemp(); ++j) {
        const double m = MeV_to_erg / m_B * t.temp(j);
        const double e = std::pow(10.0, L[t.index(i, j, k)]) - shift;
        const double phi = e - m * S[t.index(i, j, k)];
        if (j == 0) phi0 = phi;
        if (phi0 - phi < 0) rise = true;
        if (j + 1 < t.ntemp()) {
          const double m1 = MeV_to_erg / m_B * t.temp(j + 1);
          const double ds = S[t.index(i, j + 1, k)] - S[t.index(i, j, k)];
          if (ds > 0) {
            const double e1 = std::pow(10.0, L[t.index(i, j + 1, k)]) - shift;
            const double th = ((e1 - e) / ds - m) / (m1 - m);
            if (!(th >= 0 && th <= 1)) ++bracket;
          }
        }
      }
      rising += rise;
    }
}

// One (rho, Ye) column in the stages' variables: m_j = T_j MeV/m_B, the
// stored entropy s_j and logenergy L_j, eps_j = 10^L_j - shift, Phi_j =
// eps_j - m_j s_j, and r_j, a bound on the rounding error of Phi_j as
// computed from the stored representation (the error of 10^L grows like
// |L| ln 10 ulps of eps + shift). Every test and margin below is per row:
// a column-wide bound would be set by the hottest rows (m s up to ~1e24
// erg/g at low density), swamp the cold rows' Phi differences, and make
// the margins larger than the cold rows' energy steps.
struct FeColumn {
  size_t n = 0;
  std::vector<double> m, s, L, e, phi, r;
  void load(const std::vector<double> &S, const std::vector<double> &Lf, const RawTable &t, size_t i, size_t k,
            const std::vector<double> &mm, double shift) {
    n = mm.size();
    m = mm;
    s.resize(n);
    L.resize(n);
    e.resize(n);
    phi.resize(n);
    r.resize(n);
    const double u = std::numeric_limits<double>::epsilon();
    for (size_t j = 0; j < n; ++j) {
      s[j] = S[t.index(i, j, k)];
      L[j] = Lf[t.index(i, j, k)];
      const double p = std::pow(10.0, L[j]);
      e[j] = p - shift;
      phi[j] = e[j] - m[j] * s[j];
      r[j] = 8 * u * ((1 + 2.302585092994046 * std::fabs(L[j])) * p + std::fabs(m[j] * s[j]));
    }
  }
  double r2(size_t j) const { return std::max(r[j], r[j + 1]); } // interval j, j+1
};

// The new logenergy of a column whose eps changes to e_new at the rows
// flagged in `changed` (other rows keep their stored L bit for bit), if it
// stays finite and increasing in T by at least min_slope at every pair that
// touches a changed row; false otherwise.
bool new_logenergy(const FeColumn &c, const std::vector<double> &e_new, const std::vector<char> &changed,
                   double shift, double min_slope, std::vector<double> &L_new) {
  L_new = c.L;
  for (size_t j = 0; j < c.n; ++j) {
    if (!changed[j]) continue;
    const double v = e_new[j] + shift;
    if (!(v > 0) || !std::isfinite(v)) return false;
    L_new[j] = std::log10(v);
  }
  for (size_t j = 1; j < c.n; ++j)
    if ((changed[j] || changed[j - 1]) && !(L_new[j] >= L_new[j - 1] + min_slope)) return false;
  return true;
}

// The first-law bracket's theta for interval j of a column, and its
// rounding noise (from r_j, r_{j+1}); ds must be > 0.
double fe_theta(const FeColumn &c, size_t j, double &noise) {
  const double ds = c.s[j + 1] - c.s[j], dm = c.m[j + 1] - c.m[j];
  noise = 2 * (c.r[j] + c.r[j + 1]) / (dm * ds);
  return ((c.e[j + 1] - c.e[j]) / ds - c.m[j]) / dm;
}

// `edited`, when non-null (sized nrho*nye, (irho, kYe) layout), gets bit 1
// set for every column treatment 1 edits and bit 2 for every column
// treatment 2 edits.
void free_energy_stages(RawTable &table, const RepairOptions &opts, RepairResult::FreeEnergySummary &sum,
                        std::vector<char> *edited = nullptr) {
  std::vector<double> &S = table.field("entropy");
  std::vector<double> &L = table.field("logenergy");
  const double shift = table.energy_shift();
  const size_t nT = table.ntemp();
  sum.ran_monotone = opts.free_energy_monotone;
  sum.ran_refit = opts.first_law_refit;
  fe_counts(table, opts.m_B_g, sum.bracket_before, sum.rising_before);
  if (nT < 2) {
    sum.bracket_after = sum.bracket_before;
    sum.rising_after = sum.rising_before;
    return;
  }
  std::vector<double> m(nT);
  for (size_t j = 0; j < nT; ++j) m[j] = MeV_to_erg / opts.m_B_g * table.temp(j);
  const double min_slope = opts.min_slope_logenergy;

  for (size_t k = 0; k < table.nye(); ++k)
    for (size_t i = 0; i < table.nrho(); ++i) {
      FeColumn c;
      c.load(S, L, table, i, k, m, shift);

      if (opts.free_energy_monotone) {
        bool rises = false;
        for (size_t j = 0; j + 1 < nT; ++j) rises = rises || c.phi[j + 1] > c.phi[j] + c.r2(j);
        if (rises) {
          std::vector<double> ph = pava_nonincreasing(c.phi, std::vector<double>(nT, 1.0));
          // Strictly decreasing by a few rounding units, so that a pooled
          // (equal) run cannot come back rising through log10/pow.
          for (size_t j = 1; j < nT; ++j) ph[j] = std::min(ph[j], ph[j - 1] - 4 * c.r2(j - 1));
          std::vector<double> e_new(nT), L_new;
          std::vector<char> changed(nT);
          for (size_t j = 0; j < nT; ++j) {
            changed[j] = ph[j] != c.phi[j];
            e_new[j] = ph[j] + c.m[j] * c.s[j];
          }
          // eps' = Phi' + m s must still increase with T: where s is small
          // or negative (Phi then legitimately rises: dPhi/dm = -s), the
          // projection cannot be written as an edit of logenergy alone.
          if (new_logenergy(c, e_new, changed, shift, min_slope, L_new)) {
            for (size_t j = 0; j < nT; ++j) L[table.index(i, j, k)] = L_new[j];
            ++sum.columns_monotone;
            if (edited != nullptr) (*edited)[i + table.nrho() * k] |= 1;
            c.load(S, L, table, i, k, m, shift);
          } else {
            ++sum.columns_monotone_skipped;
          }
        }
      }

      if (opts.first_law_refit) {
        // The column violates the bracket (beyond each interval's rounding
        // noise) or Phi rises (beyond its rounding).
        bool bad = false, negative = false;
        for (size_t j = 0; j < nT; ++j) negative = negative || c.s[j] < 0;
        for (size_t j = 0; j + 1 < nT && !bad; ++j) {
          if (c.phi[j + 1] > c.phi[j] + c.r2(j)) bad = true;
          if (!(c.s[j + 1] > c.s[j])) continue;
          double noise;
          const double th = fe_theta(c, j, noise);
          if (noise < 0.5 && !(th >= -noise && th <= 1 + noise)) bad = true;
        }
        // A column with negative entropy is left alone in either form: the
        // handoff's choice for that corner is to crop it or leave it, and
        // either refit would change the sign of s there.
        if (bad && negative) {
          ++sum.columns_refit_skipped;
        } else if (bad && opts.first_law_entropy_only) {
          // Entropy only (RepairOptions::first_law_entropy_only): per interval
          // outside the bracket beyond its noise, the entropy step that puts
          // theta at the nearest point of [delta, 1 - delta] with the energy
          // kept; s' summed down from the hottest row.
          std::vector<double> s_new(c.s);
          bool below = false;
          for (size_t j = nT - 1; j-- > 0;) {
            double ds = c.s[j + 1] - c.s[j];
            const double de = c.e[j + 1] - c.e[j];
            if (ds > 0 && de > 0) {
              double noise;
              const double th = fe_theta(c, j, noise);
              if (noise < 0.25 && !(th >= -noise && th <= 1 + noise)) {
                const double dm = c.m[j + 1] - c.m[j];
                double delta = std::max(0.01, 2 * noise);
                const double thc = std::min(std::max(th, delta), 1 - delta);
                ds = de / (c.m[j] + thc * dm);
                below = true;
              }
            }
            s_new[j] = below ? s_new[j + 1] - ds : c.s[j];
          }
          bool ok = below;
          for (size_t j = 0; j < nT && ok; ++j)
            ok = s_new[j] >= 0 && (j == 0 || s_new[j] >= s_new[j - 1] + opts.min_slope_entropy);
          if (ok) {
            for (size_t j = 0; j < nT; ++j) S[table.index(i, j, k)] = s_new[j];
            ++sum.columns_refit;
            if (edited != nullptr) (*edited)[i + table.nrho() * k] |= 2;
          } else {
            // Also a bad column with no interval the rule acts on (noise in
            // [0.25, 0.5), or only Phi rising): bad, but left alone.
            ++sum.columns_refit_skipped;
          }
        } else if (bad) {
          // Interval slopes g_j = dPhi/dm, made non-increasing (Phi concave
          // in T) by weighted PAVA, then <= -margin and strictly decreasing
          // by margin_j, a thousand rounding units of interval j: a node's
          // entropy interval [-g_{j-1}, -g_j] is then wide enough that theta
          // is not rounding noise.
          std::vector<double> g(nT - 1), dm(nT - 1);
          for (size_t j = 0; j + 1 < nT; ++j) {
            dm[j] = c.m[j + 1] - c.m[j];
            g[j] = (c.phi[j + 1] - c.phi[j]) / dm[j];
          }
          g = pava_nonincreasing(g, dm);
          for (size_t j = 0; j + 1 < nT; ++j) {
            const double margin = 1e3 * c.r2(j) / dm[j];
            g[j] = std::min(g[j], -margin);
            if (j > 0) g[j] = std::min(g[j], g[j - 1] - margin);
          }
          // Phi' = offset + cumulative sum of g dm, offset to the column's
          // own Phi in the least-squares sense.
          std::vector<double> cum(nT, 0.0);
          for (size_t j = 1; j < nT; ++j) cum[j] = cum[j - 1] + g[j - 1] * dm[j - 1];
          double off = 0;
          for (size_t j = 0; j < nT; ++j) off += c.phi[j] - cum[j];
          off /= static_cast<double>(nT);
          // Each node's entropy moves the least amount into [-g_{j-1}, -g_j],
          // kept a tenth of the interval's width inside it (at an end, of the
          // neighbouring interval's; at the cold end also at most half way
          // to zero, so that s stays positive); eps' = Phi' + m s'.
          std::vector<double> s_new(nT), e_new(nT), L_new;
          for (size_t j = 0; j < nT; ++j) {
            double lo, hi;
            if (j == 0) {
              hi = -g[0];
              lo = hi - (nT > 2 ? g[0] - g[1] : std::fabs(g[0]));
            } else if (j + 1 == nT) {
              lo = -g[j - 1];
              hi = lo + (nT > 2 ? g[j - 2] - g[j - 1] : std::fabs(g[j - 1]));
            } else {
              lo = -g[j - 1];
              hi = -g[j];
            }
            double w = 0.1 * (hi - lo);
            if (j == 0) w = std::min(w, 0.5 * hi);
            const double sl = j == 0 ? -INFINITY : lo + w;
            const double sh = j + 1 == nT ? INFINITY : hi - w;
            s_new[j] = std::min(std::max(c.s[j], sl), sh);
            e_new[j] = off + cum[j] + c.m[j] * s_new[j];
          }
          // Both fields must stay increasing in T by their floors, and s >= 0.
          const std::vector<char> all(nT, 1);
          bool ok = new_logenergy(c, e_new, all, shift, min_slope, L_new);
          for (size_t j = 0; j < nT && ok; ++j)
            ok = s_new[j] >= 0 && (j == 0 || s_new[j] >= s_new[j - 1] + opts.min_slope_entropy);
          if (ok) {
            for (size_t j = 0; j < nT; ++j) {
              L[table.index(i, j, k)] = L_new[j];
              S[table.index(i, j, k)] = s_new[j];
            }
            ++sum.columns_refit;
            if (edited != nullptr) (*edited)[i + table.nrho() * k] |= 2;
          } else {
            ++sum.columns_refit_skipped;
          }
        }
      }
    }
  fe_counts(table, opts.m_B_g, sum.bracket_after, sum.rising_after);
}


// The per-field monotonicity stages and the causal cap (repair.hpp's
// repair_table() doc comment, steps 0-10), in place: what repair_table()
// runs between the seam blend and the free-energy stages, and what the
// first-law stage's guard re-runs to check that a refit survives them.
struct MonoCausalStats {
  std::vector<std::vector<SplineSafeStats>> per_column_spline_by_field;
  std::vector<ThreeDStats> stats3d_by_field;
  RepairResult::CausalCapSummary causal_cap;
};

void mono_causal_stages(RawTable &table, const RepairOptions &options, MonoCausalStats &st) {
  const size_t nrho = table.nrho();
  const size_t ntemp = table.ntemp();
  const size_t nye = table.nye();
  const size_t ncol = nrho * nye;
  const auto field_index = [&](const std::string &name) -> size_t {
    for (size_t fi = 0; fi < options.fields.size(); ++fi) {
      if (options.fields[fi] == name) {
        return fi;
      }
    }
    return options.fields.size();
  };
  const bool both_fields = field_index("entropy") < options.fields.size() &&
                           field_index("logenergy") < options.fields.size();

  std::vector<std::vector<SplineSafeStats>> &per_column_spline_by_field = st.per_column_spline_by_field;
  per_column_spline_by_field.clear();
  per_column_spline_by_field.reserve(options.fields.size());
  std::vector<ThreeDStats> &stats3d_by_field = st.stats3d_by_field;
  stats3d_by_field.assign(options.fields.size(), ThreeDStats());

  for (size_t fi = 0; fi < options.fields.size(); ++fi) {
    const std::string &field = options.fields[fi];
    const double min_slope = min_slope_for(field, options);
    std::vector<double> &data = table.field(field);

    per_column_spline_by_field.emplace_back(ncol);
    std::vector<SplineSafeStats> &per_column_spline = per_column_spline_by_field.back();

    // Per-column stage (repair.hpp steps 0-1), independently on every
    // (irho, kYe) column.
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (size_t icol = 0; icol < ncol; ++icol) {
      const size_t kYe = icol / nrho;
      const size_t irho = icol % nrho;

      std::vector<double> column(ntemp);
      for (size_t jT = 0; jT < ntemp; ++jT) {
        column[jT] = data[table.index(irho, jT, kYe)];
      }

      // Step 0: base pass (PAVA + strictify).
      repair_column(column, min_slope);

      // Step 1: spline-safe smoothing loop (repair.hpp doc comment).
      if (options.spline_safe) {
        per_column_spline[icol] = spline_safe_column(column, min_slope, options);
      }

      for (size_t jT = 0; jT < ntemp; ++jT) {
        data[table.index(irho, jT, kYe)] = column[jT];
      }
    }

    // Field-wide 3D stage (M2d-1, repair.hpp steps 2-3), once per field.
    if (options.spline_safe_3d) {
      stats3d_by_field[fi] = spline_safe_3d_field(data, nrho, ntemp, nye, min_slope, options);
    }
  }

  // Causal-cap stage (M3f, repair.hpp steps 5-10): once, over BOTH fields,
  // after every field has been through the two monotonicity stages. It reads
  // "entropy" and edits only "logenergy", so it must run before the
  // write-back below.
  if (options.causal_cap) {
    const size_t si = field_index("entropy");
    const size_t li = field_index("logenergy");
    if (both_fields) {
      // The 3D stage's own final (4,4,4) count IS the pre-causal-stage
      // monotonicity count for that field (it measured exactly the state it
      // left behind, and nothing has touched either field since), so reuse
      // it rather than paying for two more (4,4,4) audits.
      const bool have_s = !stats3d_by_field[si].violation_history.empty();
      const bool have_l = !stats3d_by_field[li].violation_history.empty();
      const size_t mono_s = stats3d_by_field[si].violations_remaining;
      const size_t mono_l = stats3d_by_field[li].violations_remaining;
      causal_cap_stage(table, table.field("entropy"), table.field("logenergy"), options,
                       have_s ? &mono_s : nullptr, have_l ? &mono_l : nullptr, st.causal_cap);
    }
  }

}

// --- 2.0.0 first-law stage: the free-energy stages under a guard ------------
//
// The free-energy stages run after every other stage, so on their own they
// would break the guarantees the earlier stages give: a second repair_table()
// would find columns the refit left non-spline-safe or acausal and re-edit
// them (no fixed point), and the refit's own edits could add (4,4,4)
// fu-violations or c_s^2 problems the earlier stages never see. The guard
// keeps a refit only where all of those stages would leave it alone:
//
//   round: from the current state X, run the free-energy stages (candidate
//     columns). Then check, repeatedly: first the audited totals at (4,4,4)
//     -- fu <= floor of either field (with the 3D stage on), c_s^2 >= cs2_max,
//     and c_s^2 <= 0 or indeterminate (with the causal cap on) -- each must
//     not exceed X's total, and where one does, the columns where it grew are
//     problems; once the counts hold, mono_causal_stages() re-run on a copy,
//     and every column it changes is a problem (columns it also changes in X
//     itself are the stages' own, not the refit's: the 1.x stages are not a
//     fixed point on every table, e.g. the dirty preset with the 3D stage).
//     Revert to X the candidates nearest each problem (the smallest window of
//     1, 2, 4, ... cells in rho and Ye holding any; the starting window
//     doubles every four checks), until no problem is left (accept the rest)
//     or kGuardChecks checks have not settled it (accept nothing).
//   Rounds repeat from the new state until one accepts nothing; a round's
//   baseline is its own start, X.
//
// The last round ran on exactly the state returned, with every column that
// still violates as a candidate, and accepted nothing; a second
// repair_table() repeats that same computation (its earlier stages leave
// the state alone, which the guard checked) and so changes nothing: the
// one-run fixed point (as far as the 1.x stages are one on the table). No
// accepted state has a larger audited total than the one before it, so the
// result has none larger than the earlier stages' output. If kGuardRounds
// rounds all accept something, FreeEnergySummary::guard_converged is false
// and the fixed point is not guaranteed (not seen on any table measured).
constexpr int kGuardRounds = 6;
constexpr int kGuardChecks = 24;
constexpr int kGuardWindow = 1;

struct GuardCounts {
  std::vector<unsigned> mono_s, mono_l, cs2_viol, cs2_bad;
};

GuardCounts guard_counts(const RawTable &t, const RepairOptions &options) {
  const int nrho = static_cast<int>(t.nrho()), ntemp = static_cast<int>(t.ntemp()),
            nye = static_cast<int>(t.nye());
  const size_t ncol = t.nrho() * t.nye();
  GuardCounts g;
  if (nrho < 4 || ntemp < 4 || nye < 4) return g;
  std::vector<char> scratch(t.field("entropy").size(), 0);
  if (options.spline_safe_3d) {
    g.mono_s.assign(ncol, 0);
    g.mono_l.assign(ncol, 0);
    audit3d_and_mark(nrho, ntemp, nye, t.field("entropy"), 4, 4, options.spline_slope_floor, 0, scratch,
                     &g.mono_s);
    audit3d_and_mark(nrho, ntemp, nye, t.field("logenergy"), 4, 4, options.spline_slope_floor, 0, scratch,
                     &g.mono_l);
  }
  if (options.causal_cap && t.has_attribute("energy_shift") && std::isfinite(t.energy_shift())) {
    const double x0 = t.logrho().front(), hx = (t.logrho().back() - x0) / (nrho - 1);
    const double u0 = t.logtemp().front(), hu = (t.logtemp().back() - u0) / (ntemp - 1);
    const double y0 = t.ye().front(), hy = (t.ye().back() - y0) / (nye - 1);
    const Bspline3 sfit = fit_bspline_3d(nrho, ntemp, nye, x0, hx, u0, hu, y0, hy, t.field("entropy"));
    const Bspline3 lfit = fit_bspline_3d(nrho, ntemp, nye, x0, hx, u0, hu, y0, hy, t.field("logenergy"));
    g.cs2_viol.assign(ncol, 0);
    g.cs2_bad.assign(ncol, 0);
    causal_audit(sfit.view(), lfit.view(), nrho, ntemp, nye, t.energy_shift(), 4, 4, options.cs2_max,
                 options.cs2_cap, nullptr, &g.cs2_viol, &g.cs2_bad);
  }
  return g;
}

// A copy of `t` with only its axes, attributes and `fields`: everything the
// stages read.
RawTable slim_copy(const RawTable &t, const std::vector<std::string> &fields) {
  RawTable s;
  s.set_axes(t.logrho(), t.logtemp(), t.ye());
  for (const std::string &f : fields) s.add_field(f, t.field(f));
  for (const std::string &a : t.attribute_names()) s.add_attribute(a, t.attribute(a));
  return s;
}

void first_law_stage(RawTable &table, const RepairOptions &options, RepairResult::FreeEnergySummary &sum) {
  const size_t nrho = table.nrho(), ntemp = table.ntemp(), nye = table.nye(), ncol = nrho * nye;
  std::vector<std::string> fields = options.fields;
  sum.ran_monotone = options.free_energy_monotone;
  sum.ran_refit = options.first_law_refit;
  fe_counts(table, options.m_B_g, sum.bracket_before, sum.rising_before);

  // Copy column (i, k) of every field in `fields` from `from` to `to`.
  auto copy_column = [&](const RawTable &from, RawTable &to, size_t i, size_t k) {
    for (const std::string &f : fields) {
      const std::vector<double> &a = from.field(f);
      std::vector<double> &b = to.field(f);
      for (size_t j = 0; j < ntemp; ++j) b[table.index(i, j, k)] = a[table.index(i, j, k)];
    }
  };

  RawTable X = slim_copy(table, fields);
  RepairResult::FreeEnergySummary last;
  GuardCounts first_base;
  bool converged = false;
  // Columns accepted in any round, so that a column kept in two rounds counts
  // once in columns_monotone / columns_refit ("columns edited").
  std::vector<char> ever(ncol, 0);
  for (int round = 0; round < kGuardRounds; ++round) {
    ++sum.guard_rounds;
    const GuardCounts base = guard_counts(X, options);
    if (round == 0) first_base = base;
    RawTable Y = X;
    RepairResult::FreeEnergySummary rs;
    std::vector<char> edited(ncol, 0);
    free_energy_stages(Y, options, rs, &edited);
    last = rs;
    std::vector<char> accepted = edited;
    size_t n_acc = 0;
    for (char e : accepted) n_acc += e != 0;
    bool clean = n_acc == 0;
    std::vector<char> inherent;
    for (int check = 0; check < kGuardChecks && !clean && n_acc > 0; ++check) {
      ++sum.guard_checks;
      std::vector<char> problem(ncol, 0);
      bool any = false;
      // First the audited counts (cheap): a count is worse when its total
      // grew, and its problems are then the columns where it grew.
      const GuardCounts now = guard_counts(Y, options);
      auto worse = [&](const std::vector<unsigned> &x, const std::vector<unsigned> &b0) {
        size_t tx = 0, tb = 0;
        for (size_t c = 0; c < x.size() && c < b0.size(); ++c) {
          tx += x[c];
          tb += b0[c];
        }
        if (tx <= tb) return;
        for (size_t c = 0; c < x.size() && c < b0.size(); ++c)
          if (x[c] > b0[c]) {
            problem[c] = 1;
            any = true;
          }
      };
      worse(now.mono_s, base.mono_s);
      worse(now.mono_l, base.mono_l);
      worse(now.cs2_viol, base.cs2_viol);
      worse(now.cs2_bad, base.cs2_bad);
      // Then, once the counts hold, the earlier stages themselves: every
      // column they would change is a problem.
      if (!any) {
        ++sum.guard_stage_runs;
        RawTable Z = Y;
        MonoCausalStats st;
        mono_causal_stages(Z, options, st);
        std::vector<char> changed(ncol, 0);
        bool any_changed = false;
        for (const std::string &f : fields) {
          const std::vector<double> &a = Y.field(f), &b = Z.field(f);
          for (size_t n = 0; n < a.size(); ++n)
            if (a[n] != b[n]) {
              changed[n % nrho + nrho * (n / (nrho * ntemp))] = 1;
              any_changed = true;
            }
        }
        // Columns the earlier stages change in X itself (they are not a
        // fixed point of their own on every table: the dirty preset's
        // entropy wiggle with the 3D stage on) are theirs, not the refit's.
        // Measured once per round, and only when needed.
        if (any_changed && inherent.empty()) {
          ++sum.guard_stage_runs;
          inherent.assign(ncol, 0);
          RawTable Zx = X;
          MonoCausalStats stx;
          mono_causal_stages(Zx, options, stx);
          for (const std::string &f : fields) {
            const std::vector<double> &a = X.field(f), &b = Zx.field(f);
            for (size_t n = 0; n < a.size(); ++n)
              if (a[n] != b[n]) inherent[n % nrho + nrho * (n / (nrho * ntemp))] = 1;
          }
        }
        for (size_t c = 0; c < ncol; ++c)
          if (changed[c] && !inherent[c]) {
            problem[c] = 1;
            any = true;
          }
      }
      if (!any) {
        clean = true;
        break;
      }
      // Blame: for each problem column, the candidates within the smallest
      // window (1, 2, 4, ... cells in rho and Ye) that holds any; the first
      // window doubles every four checks, so that a long tail of small
      // problems still settles within kGuardChecks.
      std::vector<char> blamed(ncol, 0);
      const int nr = static_cast<int>(nrho), ny = static_cast<int>(nye);
      for (int k = 0; k < ny; ++k)
        for (int i = 0; i < nr; ++i) {
          if (!problem[static_cast<size_t>(i + nr * k)]) continue;
          for (int W = kGuardWindow << std::min(check / 4, 4); W < 2 * std::max(nr, ny); W *= 2) {
            bool found = false;
            for (int kk = std::max(k - W, 0); kk <= std::min(k + W, ny - 1); ++kk)
              for (int ii = std::max(i - W, 0); ii <= std::min(i + W, nr - 1); ++ii) {
                const size_t c = static_cast<size_t>(ii + nr * kk);
                if (accepted[c]) {
                  found = true;
                  blamed[c] = 1;
                }
              }
            if (found) break;
          }
        }
      for (size_t c = 0; c < ncol; ++c)
        if (blamed[c]) {
          copy_column(X, Y, c % nrho, c / nrho);
          accepted[c] = 0;
          --n_acc;
        }
    }
    if (!clean) {
      for (size_t c = 0; c < ncol; ++c)
        if (accepted[c]) {
          copy_column(X, Y, c % nrho, c / nrho);
          accepted[c] = 0;
        }
      n_acc = 0;
    }
    size_t ed_mono = 0, ed_refit = 0;
    for (size_t c = 0; c < ncol; ++c) {
      ed_mono += (edited[c] & 1) != 0;
      ed_refit += (edited[c] & 2) != 0;
    }
    if (n_acc == 0) {
      // This round's candidates are what the guard turns down for good.
      sum.columns_monotone_rejected = ed_mono;
      sum.columns_refit_rejected = ed_refit;
      converged = true;
      break;
    }
    for (size_t c = 0; c < ncol; ++c) ever[c] |= accepted[c];
    X = std::move(Y);
  }
  for (size_t c = 0; c < ncol; ++c) {
    sum.columns_monotone += (ever[c] & 1) != 0;
    sum.columns_refit += (ever[c] & 2) != 0;
  }
  sum.guard_converged = converged;
  // Skips by the stages' own rules, as counted on the state returned (the
  // last round's input) when the guard converged.
  sum.columns_monotone_skipped = last.columns_monotone_skipped;
  sum.columns_refit_skipped = last.columns_refit_skipped;
  for (const std::string &f : fields) table.field(f) = X.field(f);
  fe_counts(table, options.m_B_g, sum.bracket_after, sum.rising_after);
  // The audited totals before (the earlier stages' output) and after.
  auto total = [](const std::vector<unsigned> &x) {
    size_t n = 0;
    for (unsigned v : x) n += v;
    return n;
  };
  const GuardCounts after = guard_counts(X, options);
  sum.mono_entropy_before = total(first_base.mono_s);
  sum.mono_logenergy_before = total(first_base.mono_l);
  sum.cs2_violations_before = total(first_base.cs2_viol);
  sum.cs2_bad_before = total(first_base.cs2_bad);
  sum.mono_entropy_after = total(after.mono_s);
  sum.mono_logenergy_after = total(after.mono_l);
  sum.cs2_violations_after = total(after.cs2_viol);
  sum.cs2_bad_after = total(after.cs2_bad);
}

} // namespace

RepairResult repair_table(RawTable &table, const RepairOptions &options) {
  // Validate every listed field before touching any of them, so a throw
  // leaves `table` completely untouched (CODE.md: structural problems mean
  // a broken file and must not be partially "fixed" on the way to being
  // reported).
  for (const std::string &field : options.fields) {
    if (!table.has_field(field)) {
      throw std::runtime_error("repair_table: table has no field '" + field + "'");
    }
    min_slope_for(field, options); // throws std::invalid_argument if unknown
    for (double v : table.field(field)) {
      if (!std::isfinite(v)) {
        throw std::runtime_error("repair_table: field '" + field + "' has a non-finite value");
      }
    }
  }

  // The causal-cap stage's own precondition: the cap must be a physical sound
  // speed strictly below the audit threshold, or its hysteresis (the whole
  // mechanism that converges the refit ringing) is gone. Reported the same way
  // an unknown field name is -- a caller error, not table noise.
  if (options.causal_cap && (!(options.cs2_cap > 0.0) || !(options.cs2_cap < options.cs2_max))) {
    throw std::invalid_argument("repair_table: causal_cap requires 0 < cs2_cap < cs2_max");
  }
  if (options.causal_cap &&
      (!(options.causal_mono_slack >= 0.0) || !std::isfinite(options.causal_mono_slack))) {
    throw std::invalid_argument("repair_table: causal_cap requires a finite causal_mono_slack >= 0");
  }
  if (options.seam_blend &&
      (!(options.seam_tol > 0.0) || options.seam_fit_cells < 3 || options.seam_halfwidth < 1 ||
       options.seam_halfwidth > options.seam_fit_cells)) {
    throw std::invalid_argument("repair_table: seam_blend requires seam_tol > 0, "
                                "seam_fit_cells >= 3 and 1 <= seam_halfwidth <= seam_fit_cells");
  }
  if (options.trim_t_hi_rows < 0) {
    throw std::invalid_argument("repair_table: trim_t_hi_rows must be >= 0");
  }
  if ((options.first_law_refit || options.free_energy_monotone) &&
      !(std::isfinite(options.m_B_g) && options.m_B_g > 0.0)) {
    throw std::invalid_argument("repair_table: the free-energy stages need a finite m_B_g > 0");
  }

  RepairResult result;

  // T-row trim (repair.hpp, RepairOptions::trim_t_hi_rows): drop the hottest
  // rows the table has not already had dropped, before anything else looks
  // at it, and record the running total in the table itself.
  {
    const double already_d =
        table.has_attribute(kTHiRowsDroppedAttr) ? table.attribute(kTHiRowsDroppedAttr) : 0.0;
    const size_t already = already_d > 0.0 ? static_cast<size_t>(already_d) : 0;
    const size_t want = static_cast<size_t>(options.trim_t_hi_rows);
    const size_t drop = want > already ? want - already : 0;
    result.logtemp_max_before = table.logtemp().back();
    if (drop > 0 && table.ntemp() >= drop + 4) {
      table = crop_table(table, 0, table.nrho() - 1, 0, table.ntemp() - 1 - drop, 0, table.nye() - 1);
      table.add_attribute(kTHiRowsDroppedAttr, static_cast<double>(already + drop));
      result.t_hi_rows_dropped = drop;
    }
    result.logtemp_max_after = table.logtemp().back();
  }

  const size_t nrho = table.nrho();
  const size_t ntemp = table.ntemp();
  const size_t nye = table.nye();
  const size_t ncol = nrho * nye;

  const auto field_index = [&](const std::string &name) -> size_t {
    for (size_t fi = 0; fi < options.fields.size(); ++fi) {
      if (options.fields[fi] == name) {
        return fi;
      }
    }
    return options.fields.size();
  };
  const bool both_fields = field_index("entropy") < options.fields.size() &&
                           field_index("logenergy") < options.fields.size();
  const bool run_seam_blend = options.seam_blend && both_fields && table.has_field("logpress");

  // Snapshots taken before ANY stage runs, so the final write-back below can
  // diff against the true original regardless of how many stages/rounds
  // touched a given index (repair.hpp's repair_table() doc comment, "Final
  // write-back"). Held for every listed field at once because the seam-blend
  // stage runs *before* all of them and the causal-cap stage *after*, and
  // both can change a field outside its own per-field pass; "logpress" too
  // when the seam-blend stage will run (it is the only stage that edits it).
  std::vector<std::vector<double>> originals;
  originals.reserve(options.fields.size());
  for (const std::string &field : options.fields) {
    originals.push_back(table.field(field));
  }
  std::vector<double> logpress_original;
  if (run_seam_blend) {
    logpress_original = table.field("logpress");
    seam_blend_stage(table, options, result.seam_blend);
  }

  // The monotonicity stages and the causal cap (steps 0-10).
  MonoCausalStats stages;
  mono_causal_stages(table, options, stages);
  std::vector<std::vector<SplineSafeStats>> &per_column_spline_by_field = stages.per_column_spline_by_field;
  std::vector<ThreeDStats> &stats3d_by_field = stages.stats3d_by_field;
  result.causal_cap = stages.causal_cap;

  // 2.0.0: the free-energy consistency stages, last, under the guard that
  // keeps every guarantee of the stages above (first_law_stage()).
  if ((options.free_energy_monotone || options.first_law_refit) && both_fields &&
      table.has_attribute("energy_shift")) {
    first_law_stage(table, options, result.free_energy);
    // The fields' (4,4,4) counts as left in the table (the guard never lets
    // them grow, and an accepted refit can lower them).
    if (options.spline_safe_3d && (result.free_energy.columns_refit + result.free_energy.columns_monotone) > 0) {
      const size_t si = field_index("entropy"), li = field_index("logenergy");
      if (!stats3d_by_field[si].violation_history.empty())
        stats3d_by_field[si].violations_remaining = result.free_energy.mono_entropy_after;
      if (!stats3d_by_field[li].violation_history.empty())
        stats3d_by_field[li].violations_remaining = result.free_energy.mono_logenergy_after;
    }
  }

  // Final write-back, per field: diff the FINAL data (after every stage
  // above) against the pre-repair original, in the fixed (field, kYe, irho,
  // jT) order RepairResult::entries documents -- independent of how any
  // stage above scheduled its OpenMP work.
  for (size_t fi = 0; fi < options.fields.size(); ++fi) {
    const std::string &field = options.fields[fi];
    const std::vector<double> &data = table.field(field);
    const std::vector<double> &original_field = originals[fi];
    const std::vector<SplineSafeStats> &per_column_spline = per_column_spline_by_field[fi];

    RepairResult::FieldSummary summary;
    summary.field = field;
    double sum_sq = 0.0;
    for (size_t kYe = 0; kYe < nye; ++kYe) {
      for (size_t irho = 0; irho < nrho; ++irho) {
        for (size_t jT = 0; jT < ntemp; ++jT) {
          const size_t idx = table.index(irho, jT, kYe);
          if (data[idx] != original_field[idx]) {
            result.entries.push_back(RepairEntry{field, irho, jT, kYe, original_field[idx], data[idx]});
            ++summary.modified;
            const double abs_change = std::fabs(data[idx] - original_field[idx]);
            summary.max_abs_change = std::max(summary.max_abs_change, abs_change);
            sum_sq += abs_change * abs_change;
          }
        }
      }
    }
    summary.rms_change =
        summary.modified > 0 ? std::sqrt(sum_sq / static_cast<double>(summary.modified)) : 0.0;

    if (options.spline_safe) {
      summary.spline_rounds_histogram.assign(static_cast<size_t>(options.spline_rounds_max) + 1, 0);
    }
    for (size_t icol = 0; icol < ncol; ++icol) {
      const SplineSafeStats &s = per_column_spline[icol];
      summary.spline_rounds_used_max = std::max(summary.spline_rounds_used_max, s.rounds_used);
      if (s.needed_smoothing) {
        ++summary.spline_columns_smoothed;
      }
      if (s.still_violating) {
        ++summary.spline_columns_still_violating;
      }
      if (options.spline_safe) {
        ++summary.spline_rounds_histogram[static_cast<size_t>(s.rounds_used)];
      }
    }

    summary.rounds3d_used = stats3d_by_field[fi].rounds_used;
    summary.points_diffused_3d = stats3d_by_field[fi].points_diffused;
    summary.violations3d_remaining = stats3d_by_field[fi].violations_remaining;
    summary.rounds3d_violation_history = std::move(stats3d_by_field[fi].violation_history);

    result.summaries.push_back(std::move(summary));
  }

  // "logpress" last: only the seam-blend stage edits it.
  if (run_seam_blend) {
    const std::vector<double> &data = table.field("logpress");
    for (size_t kYe = 0; kYe < nye; ++kYe) {
      for (size_t irho = 0; irho < nrho; ++irho) {
        for (size_t jT = 0; jT < ntemp; ++jT) {
          const size_t idx = table.index(irho, jT, kYe);
          if (data[idx] != logpress_original[idx]) {
            result.entries.push_back(
                RepairEntry{"logpress", irho, jT, kYe, logpress_original[idx], data[idx]});
            ++result.seam_blend.logpress_modified;
            result.seam_blend.logpress_max_abs_change =
                std::max(result.seam_blend.logpress_max_abs_change,
                         std::fabs(data[idx] - logpress_original[idx]));
          }
        }
      }
    }
  }

  result.status =
      result.entries.empty() && result.t_hi_rows_dropped == 0 ? Status::ok : Status::repaired;
  return result;
}

void RepairResult::print(std::ostream &os) const {
  os << "repair_table: " << (status == Status::ok ? "no changes (already monotone)" : "repaired")
     << "\n";
  if (t_hi_rows_dropped > 0) {
    os << "  t-trim: dropped " << t_hi_rows_dropped << " hottest T row(s), log10(T_max/MeV) "
       << logtemp_max_before << " -> " << logtemp_max_after << "\n";
  }
  const SeamBlendSummary &b = seam_blend;
  if (b.ran) {
    os << "  seam-blend: seams=" << b.seams.size() << " columns_blended=" << b.columns_blended
       << " columns_skipped=" << b.columns_skipped
       << " skipped_overlap=" << b.seams_skipped_overlap
       << " logpress_changed=" << b.logpress_modified;
    if (b.logpress_modified > 0) {
      os << " max |change| = " << b.logpress_max_abs_change;
    }
    os << "\n";
    for (const SeamBlendSummary::Seam &s : b.seams) {
      os << "    seam: irho [" << s.irho_lo << "," << s.irho_hi << "] jT [" << s.jT_lo << ","
         << s.jT_hi << "] detected_from_jT=" << s.jT_detect_lo
         << " max_step(logpress)=" << s.max_step << "\n";
    }
    for (const SeamBlendSummary::Seam &s : b.seams_unfaded) {
      os << "    seam NOT blended (does not fade at an end of its detectable rows): irho ["
         << s.irho_lo << "," << s.irho_hi << "] jT [" << s.jT_lo << "," << s.jT_hi << "]\n";
    }
  }
  for (const FieldSummary &s : summaries) {
    os << "  " << s.field << ": " << s.modified << " value(s) changed";
    if (s.modified > 0) {
      os << ", max |change| = " << s.max_abs_change << ", rms change = " << s.rms_change;
    }
    os << "\n";
    os << "    spline-safe: rounds_used(max)=" << s.spline_rounds_used_max
       << " columns_smoothed=" << s.spline_columns_smoothed
       << " columns_still_violating=" << s.spline_columns_still_violating << "\n";
    if (!s.spline_rounds_histogram.empty()) {
      os << "    spline-safe rounds histogram:";
      for (size_t r = 0; r < s.spline_rounds_histogram.size(); ++r) {
        if (s.spline_rounds_histogram[r] > 0) {
          os << " rounds=" << r << ":" << s.spline_rounds_histogram[r];
        }
      }
      os << "\n";
    }
    os << "    spline-safe-3d: rounds_used=" << s.rounds3d_used
       << " points_diffused=" << s.points_diffused_3d
       << " violations_remaining=" << s.violations3d_remaining << "\n";
  }

  const FreeEnergySummary &f = free_energy;
  if (f.ran_monotone || f.ran_refit) {
    os << "  free-energy stages:" << (f.ran_monotone ? " monotone" : "") << (f.ran_refit ? " first-law-refit" : "")
       << " columns_monotone=" << f.columns_monotone << " (skipped " << f.columns_monotone_skipped
       << ") columns_refit=" << f.columns_refit << " (skipped " << f.columns_refit_skipped << ")"
       << " first_law_bracket " << f.bracket_before << " -> " << f.bracket_after << " free_energy_rising "
       << f.rising_before << " -> " << f.rising_after << "\n";
    os << "    first-law guard: rejected monotone=" << f.columns_monotone_rejected
       << " refit=" << f.columns_refit_rejected << " rounds=" << f.guard_rounds << " checks=" << f.guard_checks
       << " stage_reruns=" << f.guard_stage_runs
       << (f.guard_converged ? " converged" : " NOT CONVERGED") << "\n";
    os << "    first-law guard totals (4,4,4) before -> after: entropy " << f.mono_entropy_before << " -> "
       << f.mono_entropy_after << " logenergy " << f.mono_logenergy_before << " -> " << f.mono_logenergy_after
       << " cs2_violations " << f.cs2_violations_before << " -> " << f.cs2_violations_after
       << " cs2_nonpositive_or_indeterminate " << f.cs2_bad_before << " -> " << f.cs2_bad_after << "\n";
  }

  const CausalCapSummary &c = causal_cap;
  if (c.ran) {
    os << "  causal-cap: rounds_used=" << c.rounds_used << " nodes_capped=" << c.nodes_capped
       << " cs2_violations " << c.violations_before << " -> " << c.violations_after << " (4,4,4)"
       << (c.reverted ? " [REVERTED]" : "") << "\n";
    os << "    causal-cap scope: interior_untouched=" << c.interior_untouched
       << " cs2_nonpositive=" << c.cs2_nonpositive << " cs2_indeterminate=" << c.cs2_indeterminate
       << " cs2_ge_cap=" << c.cs2_near_cap << " cs2_max=" << c.cs2_max_seen
       << " trace_giveups=" << c.trace_giveups << "\n";
    os << "    causal-cap monotonicity (4,4,4): entropy=" << c.mono_entropy
       << " logenergy " << c.mono_logenergy_before << " -> " << c.mono_logenergy_after
       << " (slack " << c.mono_slack << ")\n";
    if (c.reverted) {
      os << "    causal-cap rejected state (4,4,4): cs2_violations=" << c.projected_violations
         << " logenergy_monotonicity=" << c.projected_mono_logenergy << "\n";
    }
  }
}

} // namespace eeos
