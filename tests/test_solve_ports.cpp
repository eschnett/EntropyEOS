// tests/test_solve_ports.cpp -- the 2.0.0 ports from EntropyEOS.jl 2.x to the
// temperature solve and con2prim (CODE.md "M5a"): lazy bracket ends, the
// final Newton step, the WP1 pencil, the temperature seed,
// entropy_from_energy(), the window-width bound, the confined search, the
// two stages, and the bracket fixes. Each test case is the C++ counterpart of
// a Julia testset of the same name (EntropyEOS.jl test/test_adapter.jl,
// test/test_con2prim.jl).

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <random>

#include "entropy_eos/core/adapter_eval.hpp"
#include "entropy_eos/core/con2prim.hpp"
#include "entropy_eos/core/prim2con.hpp"
#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/synthetic.hpp"
#include "test_scale.hpp"

using namespace eeos;

namespace {

const EntropyEOS &synthetic_eos() {
  static const EntropyEOS eos = build_entropy_eos(make_synthetic_table(SyntheticOptions()));
  return eos;
}

double nan() { return std::numeric_limits<double>::quiet_NaN(); }

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

bool same_point(const EOSPoint &a, const EOSPoint &b, bool iters = true) {
  return same_bits(a.U, b.U) && same_bits(a.U_rho, b.U_rho) && same_bits(a.U_s, b.U_s) &&
         same_bits(a.U_rhorho, b.U_rhorho) && same_bits(a.U_rhos, b.U_rhos) && same_bits(a.That, b.That) &&
         same_bits(a.p, b.p) && same_bits(a.h, b.h) && same_bits(a.cs2, b.cs2) &&
         same_bits(a.T_F_MeV, b.T_F_MeV) && same_bits(a.mu_tilde, b.mu_tilde) &&
         same_bits(a.u_solved, b.u_solved) && a.flags == b.flags && (!iters || a.iters == b.iters);
}

bool same_out(const Con2PrimOut &a, const Con2PrimOut &b) {
  return same_bits(a.rho, b.rho) && same_bits(a.s, b.s) && same_bits(a.ye, b.ye) && same_bits(a.w, b.w) &&
         same_bits(a.W, b.W) && same_bits(a.v_par, b.v_par) && same_bits(a.v_perp, b.v_perp) &&
         same_point(a.eos, b.eos) && a.result == b.result && a.iters_newton == b.iters_newton &&
         a.iters_fallback == b.iters_fallback && a.flags == b.flags;
}

// The view without the 2.0.0 accelerations that change no root: no pencil
// (it finds the same root only to the solve's tolerance), optionally no seed.
EntropyEOSView plain(EntropyEOSView v, bool keep_seed) {
  v.use_pencil = 0;
  if (!keep_seed) v.seed = empty_seed_view();
  return v;
}

struct State {
  double rho, s, ye, w, B2, cos_vB;
};

State random_state(const EntropyEOSView &v, std::mt19937 &rng) {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  State st;
  st.rho = std::pow(10.0, v.x_lo + (0.05 + 0.9 * U(rng)) * (v.x_hi - v.x_lo));
  st.ye = v.y_lo + (0.05 + 0.9 * U(rng)) * (v.y_hi - v.y_lo);
  const SRange sr = v.srange(st.rho, st.ye);
  st.s = sr.s_min + (0.05 + 0.9 * U(rng)) * (sr.s_max - sr.s_min);
  st.w = 4.0 * U(rng);
  st.B2 = U(rng) < 0.5 ? 0.0 : st.rho * std::pow(10.0, -3.0 + 4.0 * U(rng));
  st.cos_vB = 2.0 * U(rng) - 1.0;
  return st;
}

Con2PrimIn forward(const EntropyEOSView &v, const State &st, EOSPoint *pt_out = nullptr) {
  const Prim2ConOut c = prim2con(v, st.rho, st.s, st.ye, st.w, st.B2, st.cos_vB);
  if (pt_out) *pt_out = v.evaluate(st.rho, st.s, st.ye, nan());
  return Con2PrimIn{c.D, c.tau, c.D_Y, c.S_par, c.S_perp, c.B2};
}

} // namespace

TEST_CASE("a warm evaluation samples its bracket's ends only when needed") {
  const EntropyEOSView v = plain(synthetic_eos().view(), true);
  std::mt19937 rng(2024);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int inside = 0, outside = 0, near_ends = 0;
  const int n = eeos_n(300, 60);
  for (int i = 0; i < n; ++i) {
    const double x = v.x_ext_lo + (v.x_ext_hi - v.x_ext_lo) * U(rng);
    const double y = v.y_lo + (v.y_hi - v.y_lo) * U(rng);
    const double rho = std::pow(10.0, x);
    SRange sr;
    v.evaluate_windowed(rho, 1.0, y, nan(), sr);
    const double width = sr.s_max - sr.s_min;
    const double s = sr.s_min - width / 4 + 1.5 * width * U(rng);
    const bool in_window = sr.s_min < s && s < sr.s_max;
    const double u_root = v.evaluate(rho, s, y, nan()).u_solved;
    double x_use, y_use;
    v.locate(rho, y, x_use, y_use);
    for (double delta : {0.0, 1e-12, 1e-6, 1e-3, 0.1, 1.0, 10.0}) {
      for (double sgn : {1.0, -1.0}) {
        const double ug = u_root + sgn * delta;
        const EOSPoint a = v.evaluate(rho, s, y, ug);
        SRange w;
        const EOSPoint b = v.evaluate_windowed(rho, s, y, ug, w);
        if (in_window) {
          if (!same_point(a, b)) ++inside;
          if (delta <= 1e-3) {
            const detail::ExtendedFieldSampler smp{&v.sigma, x_use, y_use, v.sigma_ext_spec()};
            const detail::USolve r = detail::solve_u(smp, s, v.u_ext_lo, v.u_ext_hi, ug, v.max_iter, false);
            near_ends += !std::isnan(r.f_lo) + !std::isnan(r.f_hi);
          }
        } else if (!same_point(a, b, false)) {
          ++outside;
        }
      }
    }
  }
  CHECK(inside == 0);
  CHECK(outside == 0);
  CHECK(near_ends == 0);

  // A target beyond an end returns that end exactly, from either side.
  const double rho = std::pow(10.0, 0.5 * (v.x_lo + v.x_hi)), ye = 0.3;
  SRange sr;
  v.evaluate_windowed(rho, 1.0, ye, nan(), sr);
  const double u_mid = 0.5 * (v.u_ext_lo + v.u_ext_hi);
  CHECK(v.evaluate(rho, sr.s_min - 1, ye, u_mid).u_solved == v.u_ext_lo);
  CHECK(v.evaluate(rho, sr.s_max + 1, ye, u_mid).u_solved == v.u_ext_hi);
}

TEST_CASE("a warm start inside the residual tolerance no longer leaks into U") {
  // The final Newton step: U from a warm start a hair off the root agrees
  // with the cold solve to a few ulp.
  const EntropyEOSView v = plain(synthetic_eos().view(), true);
  const double rho = std::pow(10.0, v.x_lo + 0.4 * (v.x_hi - v.x_lo)), ye = 0.3;
  const SRange sp = v.srange(rho, ye);
  for (double s : {0.5 * (sp.s_min + sp.s_max), sp.s_min, sp.s_max}) {
    const EOSPoint ref = v.evaluate(rho, s, ye, nan());
    for (double du : {-1e-11, -1e-12, 1e-12, 1e-11}) {
      const EOSPoint pt = v.evaluate(rho, s, ye, ref.u_solved + du);
      CHECK(std::fabs(pt.U - ref.U) <= 16 * std::numeric_limits<double>::epsilon() * (1 + ref.U));
    }
  }
}

TEST_CASE("the temperature seed") {
  const EntropyEOS &eos = synthetic_eos();
  const EntropyEOSView v = eos.view();
  const SyntheticOptions so;
  auto half = [](int n) { return std::max(4, n / 2 + 1); };
  CHECK(v.seed.u.nx == half(static_cast<int>(so.nrho)));
  CHECK(v.seed.u.nu == half(static_cast<int>(so.ntemp)));
  CHECK(v.seed.u.ny == half(static_cast<int>(so.nye)));

  const double rho = std::pow(10.0, v.x_lo + 0.5 * (v.x_hi - v.x_lo)), ye = 0.3;
  double x, y;
  v.locate(rho, ye, x, y);
  const SRange sp = v.srange(rho, ye);
  const double s = sp.s_min + 0.37 * (sp.s_max - sp.s_min);
  CHECK(std::isnan(seed_u(empty_seed_view(), x, y, s)));
  CHECK(std::isnan(seed_u(v.seed, x, y, nan())));
  CHECK(std::fabs(seed_u(v.seed, x, y, s) - v.evaluate(rho, s, ye, nan()).u_solved) < 0.01);
  CHECK(seed_u(v.seed, x, y, sp.s_max + 1) == seed_u(v.seed, x, y, 2 * sp.s_max + 1));

  // Seeded or not, a cold solve reaches the same root, to the solve's own
  // tolerances carried into u.
  const EntropyEOSView v1 = plain(v, true), v0 = plain(v, false);
  std::mt19937 rng(77);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int far = 0, maxiter = 0;
  long iters0 = 0, iters1 = 0;
  const int n = eeos_n(400, 80);
  for (int i = 0; i < n; ++i) {
    const double xx = v.x_ext_lo + (v.x_ext_hi - v.x_ext_lo) * U(rng);
    const double yy = v.y_lo + (v.y_hi - v.y_lo) * U(rng);
    const double r = std::pow(10.0, xx);
    SRange sr;
    v0.evaluate_windowed(r, 1.0, yy, nan(), sr);
    const double width = sr.s_max - sr.s_min;
    const double ss = sr.s_min - width / 4 + 1.5 * width * U(rng);
    const EOSPoint a = v0.evaluate(r, ss, yy, nan());
    const EOSPoint b = v1.evaluate(r, ss, yy, nan());
    if ((b.flags & flag_maxiter) && !(a.flags & flag_maxiter)) ++maxiter;
    const SRange spp = v.srange(r, yy);
    if (xx >= v.x_lo && xx <= v.x_hi && ss >= spp.s_min && ss <= spp.s_max) {
      iters0 += a.iters;
      iters1 += b.iters;
      double xu, yu;
      v.locate(r, yy, xu, yu);
      const double su = bspline_eval3(v.sigma, xu, a.u_solved, yu).fu;
      const double tol = detail::kTSolveStepTol * std::max(std::fabs(a.u_solved), 1.0) +
                         2 * detail::kTSolveResidualTol * std::max(std::fabs(ss), 1.0) / su;
      if (!(std::fabs(a.u_solved - b.u_solved) <= tol)) ++far;
    }
  }
  CHECK(far == 0);
  CHECK(maxiter == 0);
  MESSAGE("cold iterations inside the box: unseeded " << iters0 << ", seeded " << iters1);
}

TEST_CASE("the pencil finds the full solve's root") {
  // WP1: from a warm start or the seed, the pencil reaches the same root as
  // the safeguarded solve to within the solve's own tolerances, and falls
  // back outside the box.
  const EntropyEOSView vp = synthetic_eos().view();
  REQUIRE(vp.use_pencil == 1);
  const EntropyEOSView v0 = plain(vp, true);
  std::mt19937 rng(91);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int far = 0;
  double max_rel_U = 0.0;
  const int n = eeos_n(2000, 200);
  for (int i = 0; i < n; ++i) {
    const double x = vp.x_lo + (vp.x_hi - vp.x_lo) * U(rng);
    const double y = vp.y_lo + (vp.y_hi - vp.y_lo) * U(rng);
    const double rho = std::pow(10.0, x);
    const SRange sp = vp.srange(rho, y);
    const double s = sp.s_min + (sp.s_max - sp.s_min) * U(rng);
    const EOSPoint ref = v0.evaluate(rho, s, y, nan());
    for (double du : {0.0, 0.01, -0.3, 1.0}) {
      const double ug = du == 0.0 ? nan() : ref.u_solved + du;
      const EOSPoint a = vp.evaluate(rho, s, y, ug);
      double xu, yu;
      vp.locate(rho, y, xu, yu);
      const double su = bspline_eval3(vp.sigma, xu, ref.u_solved, yu).fu;
      const double tol = detail::kTSolveStepTol * std::max(std::fabs(ref.u_solved), 1.0) +
                         2 * detail::kTSolveResidualTol * std::max(std::fabs(s), 1.0) / su;
      if (!(std::fabs(a.u_solved - ref.u_solved) <= tol)) ++far;
      max_rel_U = std::max(max_rel_U, std::fabs(a.U - ref.U) / std::max(std::fabs(ref.U), 1e-300));
      CHECK((a.flags & flag_maxiter) == 0u);
    }
  }
  CHECK(far == 0);
  CHECK(max_rel_U < 1e-10);

  // The pencil itself, on the plain spline: Newton converges in a few steps
  // from inside its cells.
  const double rho = std::pow(10.0, vp.x_lo + 0.5 * (vp.x_hi - vp.x_lo)), ye = 0.25;
  double xu, yu;
  vp.locate(rho, ye, xu, yu);
  const SRange sp = vp.srange(rho, ye);
  const double s = sp.s_min + 0.5 * (sp.s_max - sp.s_min);
  const EOSPoint ref = v0.evaluate(rho, s, ye, nan());
  const detail::Pencil pc = detail::pencil_make(vp.sigma, xu, yu, ref.u_solved + 0.2 * vp.sigma.hu);
  double u = 0;
  int it = 0;
  REQUIRE(detail::pencil_solve(pc, detail::PencilIdentity{}, s, ref.u_solved + 0.2 * vp.sigma.hu, u, it));
  CHECK(std::fabs(u - ref.u_solved) < 1e-12);
  CHECK(it <= 6);
}

TEST_CASE("entropy_from_energy inverts the energy field") {
  const EntropyEOSView v = synthetic_eos().view();
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  const int n = eeos_n(300, 60);
  for (int i = 0; i < n; ++i) {
    const double rho = std::pow(10.0, v.x_lo + (v.x_hi - v.x_lo) * U(rng));
    const double ye = v.y_lo + (v.y_hi - v.y_lo) * U(rng);
    const SRange sp = v.srange(rho, ye);
    const double s = sp.s_min + (sp.s_max - sp.s_min) * U(rng);
    const EOSPoint ref = v.evaluate(rho, s, ye, nan());
    double s_out = 0;
    const EOSPoint pt = v.entropy_from_energy(rho, ye, ref.U, nan(), 16, s_out);
    CHECK(std::fabs(pt.U - ref.U) <= 1e-11 * std::max(ref.U, 1e-300) + 1e-15);
    CHECK(std::fabs(s_out - s) <= 1e-8 * std::max(std::fabs(s), 1.0));
    // The generic Newton in s agrees.
    double s_gen = 0;
    const EOSPoint pg = detail::entropy_from_energy_generic(v, rho, ye, ref.U, nan(), 40, s_gen);
    CHECK(std::fabs(pg.U - ref.U) <= 1e-11 * std::max(ref.U, 1e-300) + 1e-15);
  }
}

TEST_CASE("a short Newton step needs no entropy window") {
  // The bound lies below every window, and con2prim with it is con2prim
  // without it, bit for bit.
  const EntropyEOSView v = synthetic_eos().view();
  CHECK(v.s_width_bound() > 0);
  std::mt19937 rng(41);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int below = 0;
  for (int i = 0; i < static_cast<int>(eeos_n(2000, 200)); ++i) {
    const double x = v.x_ext_lo - 0.5 + (v.x_ext_hi - v.x_ext_lo + 1.0) * U(rng);
    const double y = v.y_lo + (v.y_hi - v.y_lo) * U(rng);
    const SRange r = v.srange_extended(std::pow(10.0, x), y);
    if (!(r.s_max - r.s_min >= v.s_width_bound())) ++below;
  }
  CHECK(below == 0);

  EntropyEOSView v_nobound = v;
  v_nobound.s_width_min = 0.0;
  const Con2PrimOptions opts;
  int differ = 0;
  for (int i = 0; i < static_cast<int>(eeos_n(100, 20)); ++i) {
    State st = random_state(v, rng);
    Con2PrimIn cin = forward(v, st);
    if (i % 3 == 0) cin.tau *= std::pow(10.0, -1.0 - 2.0 * U(rng)); // colder than the table
    for (int warm = 0; warm < 2; ++warm) {
      const double sg = warm ? st.s * (1 + 1e-3) : nan();
      const double wg = warm ? st.w + 1e-3 : nan();
      const Con2PrimOut a = con2prim(v, cin, opts, sg, wg);
      const Con2PrimOut b = con2prim(v_nobound, cin, opts, sg, wg);
      if (!same_bits(a.rho, b.rho) || !same_bits(a.s, b.s) || !same_bits(a.w, b.w) || a.result != b.result)
        ++differ;
    }
  }
  CHECK(differ == 0);
}

TEST_CASE("two stages") {
  // The second stage rebuilds the first stage's iterate from (s, w, u), so
  // finishing any stage gives con2prim's own result bit for bit.
  const EntropyEOSView v = synthetic_eos().view();
  std::mt19937 rng(31);
  int ndone = 0, npending = 0;
  Con2PrimOptions o1, o2, o3;
  o2.max_iter_newton = 2;
  o3.max_iter_newton = 0;
  for (const Con2PrimOptions &o : {o1, o2, o3}) {
    for (int i = 0; i < static_cast<int>(eeos_n(150, 30)); ++i) {
      const State st = random_state(v, rng);
      EOSPoint pt;
      const Con2PrimIn cin = forward(v, st, &pt);
      for (int warm = 0; warm < 2; ++warm) {
        const double sg = warm ? st.s * (1 + 1e-3) : nan();
        const double wg = warm ? st.w + 1e-3 : nan();
        const double ug = warm ? pt.u_solved : nan();
        Con2PrimStage stage;
        const Con2PrimOut out = con2prim_start(v, cin, o, stage, sg, wg, ug);
        const Con2PrimOut ref = con2prim(v, cin, o, sg, wg, ug);
        CHECK(same_out(con2prim_finish(v, cin, o, stage), ref));
        if (is_done(stage)) {
          ++ndone;
          CHECK(same_out(out, ref));
        } else {
          ++npending;
          CHECK(std::isnan(out.rho));
          CHECK(stage.iters_newton == ref.iters_newton);
        }
      }
    }
  }
  CHECK(ndone > 0);
  CHECK(npending > 0);
  CHECK(sizeof(Con2PrimStage) <= 40);
}

TEST_CASE("cold states on the edges of the entropy window") {
  // A state put at rest, or nearly, with its entropy exactly on an edge of
  // the physical window -- what the projection produces.
  const EntropyEOSView v = synthetic_eos().view();
  const Con2PrimOptions opts;
  int nfail = 0;
  double max_rho = 0, max_s = 0;
  for (double x : {v.x_lo, 0.5 * (v.x_lo + v.x_hi)}) {
    for (int k = 0; k < 9; ++k) {
      const double ye = v.y_lo + (v.y_hi - v.y_lo) * k / 8.0;
      for (int edge = 0; edge < 2; ++edge) {
        for (double w : {0.0, 1e-3}) {
          const double rho = std::pow(10.0, x);
          const SRange sr = v.srange(rho, ye);
          const double s = edge ? sr.s_max : sr.s_min;
          const Con2PrimIn cin = forward(v, State{rho, s, ye, w, 0.0, 0.0});
          const Con2PrimOut out = con2prim(v, cin, opts);
          if (out.result != C2PResult::converged_newton && out.result != C2PResult::converged_fallback) ++nfail;
          max_rho = std::max(max_rho, std::fabs(out.rho - rho) / rho);
          max_s = std::max(max_s, std::fabs(out.s - s) / std::fabs(s));
        }
      }
    }
  }
  CHECK(nfail == 0);
  CHECK(max_rho < 1e-11);
  CHECK(max_s < 1e-11);
}

TEST_CASE("the search stays inside the density box") {
  const EntropyEOSView v = synthetic_eos().view();
  const Con2PrimOptions opts;
  const double rho_max = std::pow(10.0, v.x_hi);
  const double rho_top = rho_max * (1 + kFaceSlack);
  CHECK(detail::c2p_w_floor(v, 0.5 * rho_max, opts.w_max) == 0.0);
  CHECK(detail::c2p_w_floor(v, rho_top, opts.w_max) == 0.0);
  CHECK(3 * rho_max / std::cosh(detail::c2p_w_floor(v, 3 * rho_max, opts.w_max)) ==
        doctest::Approx(rho_top).epsilon(1e-14));
  CHECK(detail::c2p_w_floor(v, rho_max * 1e10, opts.w_max) == opts.w_max);

  // above_floor may say no above the floor but never yes below it.
  CHECK(detail::c2p_above_floor(v, rho_top, 0.0));
  CHECK(detail::c2p_above_floor(v, 3 * rho_max, 1.1 * std::acosh(3.0)));
  CHECK(!detail::c2p_above_floor(v, 3 * rho_max, 0.9 * std::acosh(3.0)));
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int wrong = 0;
  for (int i = 0; i < 10000; ++i) {
    const double D = rho_max * std::pow(10.0, 3 * U(rng) - 1);
    const double w = opts.w_max * U(rng);
    if (detail::c2p_above_floor(v, D, w) && w < detail::c2p_w_floor(v, D, opts.w_max)) ++wrong;
  }
  CHECK(wrong == 0);

  // A state above the box: confined, f1 >= 0 on the rho_max face, and the
  // inner solve returns the face after testing it once.
  const double ye = 0.3;
  const double cases[3][3] = {{0.5, 2.0, 0.5}, {0.2, 1.0, 0.2}, {1.0, 3.0, 0.9}};
  for (const auto &c : cases) {
    const double rho = std::pow(10.0, v.x_hi + c[0]);
    const SRange sr = v.srange(rho, ye);
    const double s = sr.s_min + c[2] * (sr.s_max - sr.s_min);
    const Con2PrimIn cin = forward(v, State{rho, s, ye, c[1], 0.0, 0.0});
    const double w_lo = detail::c2p_w_floor(v, cin.D, opts.w_max);
    int iters = 0;
    const detail::Residuals r =
        detail::c2p_inner_solve_w(v, cin.D, cin.tau, ye, cin.S_par, cin.S_perp, cin.B2, s, w_lo, opts.w_max,
                                  opts.tau_floor_rel, 3.0, nan(), opts.max_iter_1d, opts.tol, iters);
    CHECK(r.w == w_lo);
    CHECK(r.f1 > 0);
    CHECK(iters <= 3);
    const detail::Residuals r0 =
        detail::c2p_inner_solve_w(v, cin.D, cin.tau, ye, cin.S_par, cin.S_perp, cin.B2, s, 0.0, opts.w_max,
                                  opts.tau_floor_rel, 3.0, nan(), opts.max_iter_1d, opts.tol, iters);
    CHECK(r0.rho == doctest::Approx(rho).epsilon(1e-10));
    const Con2PrimOut out = con2prim(v, cin, opts);
    CHECK(out.result == C2PResult::failed_no_bracket);
    CHECK(out.rho <= rho_top * (1 + 1e-12));
  }

  // A fast state just inside the box still solves, cold and warm.
  std::mt19937 rng2(17);
  double max_rho = 0;
  for (int i = 0; i < static_cast<int>(eeos_n(40, 10)); ++i) {
    const double rho = std::pow(10.0, v.x_hi - 0.2 * U(rng2));
    const SRange sr = v.srange(rho, ye);
    const double s = sr.s_min + (sr.s_max - sr.s_min) * (0.05 + 0.9 * U(rng2));
    const double w = 2 + 4 * U(rng2);
    const double B2 = U(rng2) < 0.5 ? 0.0 : rho * std::pow(10.0, -2 + 3 * U(rng2));
    EOSPoint pt;
    const Con2PrimIn cin = forward(v, State{rho, s, ye, w, B2, 2 * U(rng2) - 1}, &pt);
    CHECK(cin.D > rho_max);
    const Con2PrimOut outs[3] = {con2prim(v, cin, opts), con2prim(v, cin, opts, s * (1 + 1e-3), w + 1e-3, pt.u_solved),
                                 con2prim(v, cin, opts, s * (1 + 1e-3), 0.0, pt.u_solved)};
    for (const Con2PrimOut &out : outs) {
      CHECK((out.result == C2PResult::converged_newton || out.result == C2PResult::converged_fallback));
      max_rho = std::max(max_rho, std::fabs(out.rho - rho) / rho);
    }
  }
  CHECK(max_rho < 1e-9);
}

TEST_CASE("bracket_scan never returns an empty bracket") {
  const EntropyEOSView v = synthetic_eos().view();
  const Con2PrimOptions opts;
  int nempty = 0;
  for (int ix = 0; ix < 4; ++ix) {
    const double x = v.x_lo + (v.x_hi - v.x_lo) * ix / 3.0;
    for (double ye : {0.1, 0.3, 0.5}) {
      for (int edge = 0; edge < 2; ++edge) {
        const double rho = std::pow(10.0, x);
        const SRange sr = v.srange(rho, ye);
        const double s = edge ? sr.s_max : sr.s_min;
        EOSPoint pt;
        const Con2PrimIn cin = forward(v, State{rho, s, ye, 0.0, 0.0, 0.0}, &pt);
        for (double u : {nan(), pt.u_solved - 1e-11, pt.u_solved + 1e-11}) {
          const detail::BracketScanResult scan = detail::c2p_bracket_scan(
              v, cin.D, cin.tau, ye, cin.S_par, cin.S_perp, cin.B2, detail::c2p_w_floor(v, cin.D, opts.w_max),
              opts.w_max, opts.tau_floor_rel, opts.bracket_scan, s, 0.0, 0.0, u, opts.max_iter_1d, opts.tol);
          if (scan.bracketed && !(scan.s_lo < scan.s_hi)) ++nempty;
        }
      }
    }
  }
  CHECK(nempty == 0);
}
