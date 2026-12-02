// tests/test_free_energy.cpp -- the one-field free-energy representation
// (core/free_energy_eval.hpp, host/free_energy_build.hpp; HANDOFF WP3,
// eos-free-energy.md). Checks: the U derivatives against finite differences,
// inside the box and in every extension band; agreement with the two-field
// adapter where the table obeys the first law; continuity across the seams;
// sigma increasing in the extension bands; con2prim and the state policy on
// the view; the device-mirroring hooks; and (guarded) the handoff's measured
// agreement on SRO LS220.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

#include "entropy_eos/core/con2prim.hpp"
#include "entropy_eos/core/free_energy_eval.hpp"
#include "entropy_eos/core/prim2con.hpp"
#include "entropy_eos/core/state_policy.hpp"
#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/free_energy_build.hpp"
#include "entropy_eos/host/io_stellarcollapse.hpp"
#include "entropy_eos/host/synthetic.hpp"
#include "entropy_eos/host/units.hpp"
#include "test_scale.hpp"

using namespace eeos;

namespace {

double nan() { return std::numeric_limits<double>::quiet_NaN(); }

const RawTable &synthetic_table() {
  static const RawTable t = make_synthetic_table(SyntheticOptions());
  return t;
}
const FreeEnergyEOS &fe() {
  static const FreeEnergyEOS e = build_free_energy_eos(synthetic_table());
  return e;
}
const EntropyEOS &tf() {
  static const EntropyEOS e = build_entropy_eos(synthetic_table());
  return e;
}

double rel(double a, double b) { return std::fabs(a - b) / std::max(std::max(std::fabs(a), std::fabs(b)), 1e-300); }

// Fourth-order central difference.
template <class F> double fd(F f, double x, double h) {
  return (f(x - 2 * h) - 8 * f(x - h) + 8 * f(x + h) - f(x + 2 * h)) / (12 * h);
}

// U's derivatives at (rho, s) against differences of evaluate() itself,
// each warm-started from the point's own temperature. Returns the worst
// error over U_rho, U_s, U_rhorho, U_rhos, the second derivatives measured
// against their natural scales U_rho/rho and U_s/rho (they cross zero).
template <class View> double derivative_error(const View &v, double rho, double s, double ye) {
  const EOSPoint pt = v.evaluate(rho, s, ye, nan());
  const double u = pt.u_solved;
  auto U = [&](double r, double ss) { return v.evaluate(r, ss, ye, u).U; };
  auto Ur = [&](double r, double ss) { return v.evaluate(r, ss, ye, u).U_rho; };
  auto err = [](double a, double b, double scale) { return std::fabs(a - b) / std::max(std::fabs(a), scale); };
  // The better of two step sizes: a difference straddling a knot, where the
  // cubic's third derivative jumps, is accurate only to the step.
  double best = INFINITY;
  for (double f : {1e-4, 1e-6}) {
    const double hr = f * rho, hs = f * std::max(std::fabs(s), 1.0);
    double e = 0;
    e = std::max(e, err(pt.U_rho, fd([&](double r) { return U(r, s); }, rho, hr), 1e-300));
    e = std::max(e, err(pt.U_s, fd([&](double ss) { return U(rho, ss); }, s, hs), 1e-300));
    e = std::max(e, err(pt.U_rhorho, fd([&](double r) { return Ur(r, s); }, rho, hr), std::fabs(pt.U_rho) / rho));
    e = std::max(e, err(pt.U_rhos, fd([&](double ss) { return Ur(rho, ss); }, s, hs), std::fabs(pt.U_s) / rho));
    best = std::min(best, e);
  }
  return best;
}

} // namespace

TEST_CASE("free energy: build and the EOS interface") {
  const FreeEnergyEOS &e = fe();
  const FreeEnergyEOSView v = e.view();
  CHECK(v.kappa <= 1.0);
  // Its own eps floor (the derived tails), close to the two-field one.
  CHECK(std::fabs(v.kappa - tf().kappa()) < 1e-4);
  CHECK(e.fingerprint() == tf().fingerprint());
  CHECK(e.phi_coeffs().size() == tf().sigma_coeffs().size());
  CHECK(v.s_width_bound() > 0);
  CHECK(v.seed.u.nx >= 4);
  // On the synthetic gas, which obeys the first law, sigma_Phi increases
  // with T everywhere on the refined grid.
  CHECK(e.audit().sigma_u.violation_count == 0);
  CHECK(e.audit().L_u.violation_count == 0);
}

TEST_CASE("free energy: U derivatives against finite differences, in the box and every band") {
  // In the box U is an exact potential and the derivatives agree to the
  // differences' own accuracy. In the extension bands neither view is one:
  // the tails freeze the cross derivatives they cannot carry (M2d-2). Measured
  // 0.043 here against the two-field view's 0.046 (eos-free-energy.md S6.1);
  // bounded, not equal.
  const FreeEnergyEOSView v = fe().view();
  const EntropyEOSView w = tf().view();
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> U(0, 1);
  double worst_in = 0, worst_band = 0, worst_band_two = 0;
  for (int i = 0; i < static_cast<int>(eeos_n(400, 60)); ++i) {
    const bool band = i % 2 == 1;
    double x = v.x_lo + (0.05 + 0.9 * U(rng)) * (v.x_hi - v.x_lo);
    double u = v.u_lo + (0.05 + 0.9 * U(rng)) * (v.u_hi - v.u_lo);
    if (band) {
      const int b = static_cast<int>(4 * U(rng)) % 4;
      const double dx = (0.3 + 1.5 * U(rng)) * v.phi.hx, du = (0.3 + 1.5 * U(rng)) * v.phi.hu;
      if (b == 0) x = v.x_lo - dx;
      if (b == 1) x = v.x_hi + dx;
      if (b == 2) u = v.u_lo - du;
      if (b == 3) u = v.u_hi + du;
    }
    const double y = v.y_lo + (0.05 + 0.9 * U(rng)) * (v.y_hi - v.y_lo);
    const double rho = std::pow(10.0, x);
    const double err = derivative_error(v, rho, v.sigma_extended(rho, u, y), y);
    if (band) {
      worst_band = std::max(worst_band, err);
      worst_band_two = std::max(worst_band_two, derivative_error(w, rho, w.sigma_extended(rho, u, y), y));
    } else {
      worst_in = std::max(worst_in, err);
    }
  }
  MESSAGE("worst derivative error: box " << worst_in << ", bands " << worst_band << " (two-field view: "
                                         << worst_band_two << ")");
  CHECK(worst_in < 1e-6);
  CHECK(worst_band < 0.1);
}

TEST_CASE("free energy: agrees with the two-field adapter where the first law holds") {
  const FreeEnergyEOSView v = fe().view();
  const EntropyEOSView w = tf().view();
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> U(0, 1);
  std::vector<double> ep, eT;
  for (int i = 0; i < static_cast<int>(eeos_n(2000, 200)); ++i) {
    const double rho = std::pow(10.0, w.x_lo + (0.02 + 0.96 * U(rng)) * (w.x_hi - w.x_lo));
    const double ye = w.y_lo + U(rng) * (w.y_hi - w.y_lo);
    const SRange sr = w.srange(rho, ye);
    const double s = sr.s_min + (0.02 + 0.96 * U(rng)) * (sr.s_max - sr.s_min);
    const EOSPoint a = v.evaluate(rho, s, ye, nan()), b = w.evaluate(rho, s, ye, nan());
    ep.push_back(rel(a.p, b.p));
    eT.push_back(rel(a.T_F_MeV, b.T_F_MeV));
  }
  std::sort(ep.begin(), ep.end());
  std::sort(eT.begin(), eT.end());
  const double p50 = ep[ep.size() / 2], p99 = ep[static_cast<std::size_t>(0.99 * (ep.size() - 1))];
  MESSAGE("Phi vs two-field on the synthetic gas: p50/p99 p " << p50 << " / " << p99 << ", T "
                                                              << eT[eT.size() / 2] << " / "
                                                              << eT[static_cast<std::size_t>(0.99 * (eT.size() - 1))]);
  // The synthetic grid is coarse in T (0.1 dex per cell), where a fit of
  // Phi is less accurate than the two-field fit (HANDOFF WP3).
  CHECK(p50 < 3e-3);
  CHECK(p99 < 1e-2);
}

TEST_CASE("free energy: continuous across every seam; sigma increasing in the bands") {
  // U and p are continuous across each seam to rounding; cs2 as continuous as
  // the two-field view's (whose u-high causal cap acts on the second
  // derivative at the seam, M3g).
  const FreeEnergyEOSView v = fe().view();
  const EntropyEOSView w = tf().view();
  std::mt19937 rng(13);
  std::uniform_real_distribution<double> U(0, 1);
  double worst_U = 0, worst_p = 0, worst_cs2 = 0, worst_cs2_two = 0;
  int nonincreasing = 0;
  for (int i = 0; i < 400; ++i) {
    const double y = v.y_lo + U(rng) * (v.y_hi - v.y_lo);
    const int b = i % 4;
    double x = v.x_lo + (0.05 + 0.9 * U(rng)) * (v.x_hi - v.x_lo);
    double u = v.u_lo + (0.05 + 0.9 * U(rng)) * (v.u_hi - v.u_lo);
    double dx = 0, du = 0;
    const double eps = 1e-9;
    if (b == 0) {
      x = v.x_lo;
      dx = -eps;
    } else if (b == 1) {
      x = v.x_hi;
      dx = eps;
    } else if (b == 2) {
      u = v.u_lo;
      du = -eps;
    } else {
      u = v.u_hi;
      du = eps;
    }
    const EOSPoint in = v.eval_at(x, u, y, 0u, 0), out = v.eval_at(x + dx, u + du, y, 0u, 0);
    worst_U = std::max(worst_U, rel(in.U, out.U));
    worst_p = std::max(worst_p, rel(in.p, out.p));
    worst_cs2 = std::max(worst_cs2, std::fabs(in.cs2 - out.cs2));
    const double xw = x - v.x_lo + w.x_lo;
    const EOSPoint win = w.eval_at(xw, u, y, 0u, 0), wout = w.eval_at(xw + dx, u + du, y, 0u, 0);
    worst_cs2_two = std::max(worst_cs2_two, std::fabs(win.cs2 - wout.cs2));
    for (int k = 1; k <= 8; ++k) {
      const double xx = b < 2 ? x + (b == 0 ? -1 : 1) * k * v.phi.hx : x;
      const double uu = b >= 2 ? u + (b == 2 ? -1 : 1) * k * v.phi.hu : u;
      if (!(v.sigma_fu(xx, uu, y).fu > 0)) ++nonincreasing;
    }
  }
  MESSAGE("seam jumps: U " << worst_U << ", p " << worst_p << ", cs2 " << worst_cs2 << " (two-field cs2 "
                           << worst_cs2_two << ")");
  CHECK(worst_U < 1e-8);
  CHECK(worst_p < 1e-6);
  // Absolute: since 2.0.0's gate on M3g's cap the two-field view is C2 at
  // u_hi on this table too (its 0.36 jump there was that cap; ~3e-10 now).
  CHECK(worst_cs2 < 1e-6);
  CHECK(worst_cs2_two < 1e-6);
  CHECK(nonincreasing == 0);
}

TEST_CASE("free energy: cs2 continuous across the u knots inside the x-bands") {
  // 2.0.0 review B1: the x-bands' seam slides along u across the cubic's knots,
  // where Phi_uuu jumps. Before the fix (fe_fuuu_continuous) cs2 jumped there by
  // 3.9e-3 / 2.3e-2 / 5.5e-2 at depth 0.1 / 0.5 / 1 of the x-low band on this
  // table (and by up to 4 on DD2 repaired). Now as small as the two-field view's.
  const FreeEnergyEOSView v = fe().view();
  const EntropyEOSView w = tf().view();
  const double eps = 1e-9;
  double worst = 0, worst_two = 0;
  for (const double y : {v.y_lo + 0.3 * (v.y_hi - v.y_lo), v.y_lo + 0.5 * (v.y_hi - v.y_lo)})
    for (const double depth : {0.1, 0.5, 1.0})
      for (int side = 0; side < 2; ++side) {
        const double x = side == 0 ? v.x_lo - depth * (v.x_lo - v.x_ext_lo) : v.x_hi + depth * (v.x_ext_hi - v.x_hi);
        const double xw = side == 0 ? w.x_lo - depth * (w.x_lo - w.x_ext_lo) : w.x_hi + depth * (w.x_ext_hi - w.x_hi);
        for (int k = 1; k < v.phi.nu - 1; ++k) {
          const double uk = v.phi.u0 + k * v.phi.hu;
          const EOSPoint a = v.eval_at(x, uk - eps, y, 0u, 0), b = v.eval_at(x, uk + eps, y, 0u, 0);
          worst = std::max(worst, std::fabs(a.cs2 - b.cs2));
          const EOSPoint c = w.eval_at(xw, uk - eps, y, 0u, 0), d = w.eval_at(xw, uk + eps, y, 0u, 0);
          worst_two = std::max(worst_two, std::fabs(c.cs2 - d.cs2));
        }
      }
  MESSAGE("worst cs2 jump across u knots in the x-bands: " << worst << " (two-field view: " << worst_two << ")");
  CHECK(worst < 1e-7);
}

TEST_CASE("free energy: con2prim, entropy_from_energy and the state policy run on the view") {
  const FreeEnergyEOSView v = fe().view();
  const Con2PrimOptions opts;
  const ProjectionOptions proj = default_projection(v, std::pow(10.0, v.x_lo));
  std::mt19937 rng(17);
  std::uniform_real_distribution<double> U(0, 1);
  int nfail = 0, ntouched = 0;
  double worst = 0, worst_e = 0;
  for (int i = 0; i < static_cast<int>(eeos_n(1000, 100)); ++i) {
    const double rho = std::pow(10.0, v.x_lo + (0.05 + 0.9 * U(rng)) * (v.x_hi - v.x_lo));
    const double ye = v.y_lo + (0.05 + 0.9 * U(rng)) * (v.y_hi - v.y_lo);
    const SRange sr = v.srange(rho, ye);
    const double s = sr.s_min + (0.05 + 0.9 * U(rng)) * (sr.s_max - sr.s_min);
    const double w = 4 * U(rng);
    const EOSPoint pt = v.evaluate(rho, s, ye, nan());
    const double B2 = U(rng) < 0.5 ? 0.0 : rho * pt.h * std::pow(10.0, -3 + 4 * U(rng));
    const Prim2ConOut c = prim2con(v, rho, s, ye, w, B2, 2 * U(rng) - 1);
    const Con2PrimIn cin{c.D, c.tau, c.D_Y, c.S_par, c.S_perp, c.B2};
    for (int warm = 0; warm < 2; ++warm) {
      const Con2PrimOut out =
          warm ? con2prim(v, cin, opts, s * (1 + 1e-3), w + 1e-3, pt.u_solved) : con2prim(v, cin, opts);
      if (out.result != C2PResult::converged_newton && out.result != C2PResult::converged_fallback) ++nfail;
      worst = std::max(worst, rel(out.rho, rho) / (pt.h * std::cosh(w) * std::cosh(w)));
    }
    const unsigned f = con2prim_safe(v, cin, opts, proj).policy_flags;
    ntouched += f != 0u;
    double s_out;
    const EOSPoint pe = v.entropy_from_energy(rho, ye, pt.U, nan(), 16, s_out);
    worst_e = std::max(worst_e, rel(pe.U, pt.U));
  }
  CHECK(nfail == 0);
  CHECK(ntouched == 0);
  CHECK(worst < 1e-10);
  CHECK(worst_e < 1e-11);
}

TEST_CASE("free energy: the pencil and the seed reach the full solve's root") {
  const FreeEnergyEOSView vp = fe().view();
  FreeEnergyEOSView v0 = vp;
  v0.use_pencil = 0;
  v0.seed = empty_seed_view();
  std::mt19937 rng(19);
  std::uniform_real_distribution<double> U(0, 1);
  double worst = 0;
  for (int i = 0; i < 1000; ++i) {
    const double rho = std::pow(10.0, vp.x_lo + U(rng) * (vp.x_hi - vp.x_lo));
    const double ye = vp.y_lo + U(rng) * (vp.y_hi - vp.y_lo);
    const SRange sr = vp.srange(rho, ye);
    const double s = sr.s_min + U(rng) * (sr.s_max - sr.s_min);
    const EOSPoint ref = v0.evaluate(rho, s, ye, nan());
    for (double du : {0.0, 0.02, -0.4}) {
      const EOSPoint a = vp.evaluate(rho, s, ye, du == 0.0 ? nan() : ref.u_solved + du);
      worst = std::max(worst, std::fabs(a.u_solved - ref.u_solved));
    }
  }
  CHECK(worst < 1e-10);
}

TEST_CASE("free energy: view_with rebinds onto copies, bit for bit") {
  const FreeEnergyEOS &e = fe();
  const FreeEnergyEOSView v = e.view();
  const std::vector<double> phi = e.phi_coeffs(), su = e.seed_u_coeffs(), sab = e.seed_ab_coeffs();
  const FreeEnergyEOSView m = e.view_with(phi.data(), su.data(), sab.data());
  CHECK(m.phi.c == phi.data());
  CHECK(m.seed.u.c == su.data());
  CHECK(m.seed.ab == sab.data());
  for (double x : {0.2, 0.5, 0.8}) {
    const double rho = std::pow(10.0, v.x_lo + x * (v.x_hi - v.x_lo));
    const SRange sr = v.srange(rho, 0.3);
    const EOSPoint a = v.evaluate(rho, 0.5 * (sr.s_min + sr.s_max), 0.3, nan());
    const EOSPoint b = m.evaluate(rho, 0.5 * (sr.s_min + sr.s_max), 0.3, nan());
    CHECK(a.U == b.U);
    CHECK(a.p == b.p);
  }
}

TEST_CASE("free energy: SRO LS220 against the two-field adapter (guarded)") {
  const char *file = "tables/LS220_3335_rho391_temp163_ye66_repaired.h5";
  std::ifstream f(file);
  if (!f.good() || eeos_skip_big_table(file)) {
    MESSAGE("skipping " << std::string(file));
    return;
  }
  const RawTable raw = read_stellarcollapse(file);
  BuildOptions bo;
  bo.m_B_table_g = m_neutron_g;
  const FreeEnergyEOS fe_sro = build_free_energy_eos(raw, bo);
  const FreeEnergyEOSView v = fe_sro.view();
  const EntropyEOS two = build_entropy_eos(raw, bo);
  const EntropyEOSView w = two.view();
  std::mt19937 rng(1127);
  std::uniform_real_distribution<double> U(0, 1);
  std::vector<double> ep;
  int bad = 0;
  for (int i = 0; i < 20000; ++i) {
    const double x = w.x_lo + U(rng) * (w.x_hi - w.x_lo);
    const double u = w.u_lo + U(rng) * (w.u_hi - w.u_lo);
    const double y = w.y_lo + U(rng) * (w.y_hi - w.y_lo);
    const double rho = std::pow(10.0, x);
    const double s = w.sigma_extended(rho, u, y);
    const EOSPoint a = v.evaluate(rho, s, y, nan()), b = w.evaluate(rho, s, y, nan());
    const double e = rel(a.p, b.p);
    ep.push_back(e);
    bad += !(e <= 0.1);
  }
  std::sort(ep.begin(), ep.end());
  MESSAGE("SRO LS220, Phi vs two-field: p50 " << ep[ep.size() / 2] << ", p99 " << ep[static_cast<std::size_t>(0.99 * 19999)]
                                             << ", off by > 0.1: " << bad);
  // HANDOFF section 3: p50 of the pressure difference 2e-5; 11 of 20000
  // points off by more than 10%.
  CHECK(ep[ep.size() / 2] < 1e-4);
  CHECK(bad < 100);
}
