// tests/test_composition.cpp -- the composition view and the cold
// beta-equilibrium slice (CODE.md "Composition", "beta-equilibrium"); the
// C++ counterpart of EntropyEOS.jl's test/test_composition.jl and
// test/test_beta_equilibrium.jl. The synthetic table's composition is
// multilinear, so trilinear interpolation reproduces it to round-off; its
// chemical potentials are set analytically so that every beta-equilibrium
// root, and one phase transition, is known exactly.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "entropy_eos/core/composition_eval.hpp"
#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/beta_equilibrium.hpp"
#include "entropy_eos/host/composition_build.hpp"
#include "entropy_eos/host/io_stellarcollapse.hpp"
#include "entropy_eos/host/synthetic.hpp"
#include "entropy_eos/host/units.hpp"
#include "test_scale.hpp"

using namespace eeos;

namespace {

double nan() { return std::numeric_limits<double>::quiet_NaN(); }

SyntheticOptions comp_opts() {
  SyntheticOptions o;
  o.with_composition = true;
  return o;
}

// The synthetic composition's closed forms in (a, b, c) on [0, 1]^3.
struct Exact {
  double mue, muh, xn, xp, xa, xl, xh, A, Z;
};
Exact exact(double a, double b, double c) {
  Exact e;
  e.mue = 5 + 20 * a + 3 * b + 40 * c + 2 * a * b * c;
  e.muh = 2 + 30 * a - b + 10 * c;
  e.xn = 0.1 + 0.2 * a;
  e.xp = 0.1 + 0.1 * b;
  e.xa = 0.1 + 0.1 * c;
  e.xl = 0.05 * a * b;
  e.xh = 1 - e.xn - e.xp - e.xa - e.xl;
  // A and Z are X_h-weighted: X_h*A is the interpolant of the product, which
  // is not multilinear; checked against the product's own interpolation below.
  e.A = 50 + 10 * a + 20 * c + 5 * a * b;
  e.Z = 20 + 5 * b + 8 * c;
  return e;
}

} // namespace

TEST_CASE("composition: build, nodes, multilinear fields, clamping") {
  const RawTable tbl = make_synthetic_table(comp_opts());
  const EntropyEOS eos = build_entropy_eos(tbl);
  const CompositionTable ct = build_composition(tbl, eos);
  const CompositionView cv = ct.view();
  CHECK(ct.munu_offset() == 0.0);
  CHECK(ct.light_fields() == std::vector<std::string>{"Xl"});
  CHECK(matches(cv, eos.view()));
  CHECK(matches(ct, eos));
  CHECK(cv.q_np == q_np_MeV);
  CHECK(cv.kappa == eos.kappa());
  CHECK(cv.x0 == doctest::Approx(eos.x_lo()).epsilon(1e-14));

  // Nodes are the datasets, bitwise.
  const std::vector<double> &mue = tbl.field("mu_e"), &Xh = tbl.field("Xh");
  for (std::size_t k = 0; k < tbl.nye(); k += 3) {
    for (std::size_t j = 0; j < tbl.ntemp(); j += 5) {
      for (std::size_t i = 0; i < tbl.nrho(); i += 7) {
        const Composition r = composition_index(cv, double(i), double(j), double(k));
        CHECK(r.mu_e == mue[tbl.index(i, j, k)]);
        CHECK(r.X_h == Xh[tbl.index(i, j, k)]);
        CHECK(r.mu_nu == r.mu_e - r.mu_hat);
      }
    }
  }
  // Multilinear fields are exact anywhere, through the physical entry point.
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> U(0, 1);
  double worst = 0;
  for (int n = 0; n < 2000; ++n) {
    const double a = U(rng), b = U(rng), c = U(rng);
    const double x = tbl.logrho().front() + a * (tbl.logrho().back() - tbl.logrho().front());
    const double u = tbl.logtemp().front() + b * (tbl.logtemp().back() - tbl.logtemp().front());
    const double y = tbl.ye().front() + c * (tbl.ye().back() - tbl.ye().front());
    const Composition r = composition(cv, std::pow(10.0, x) * eos.kappa(), std::pow(10.0, u), y);
    const Exact e = exact(a, b, c);
    for (double d : {r.mu_e - e.mue, r.mu_hat - e.muh, r.X_n - e.xn, r.X_p - e.xp, r.X_alpha - e.xa,
                     r.X_l - e.xl, r.X_h - e.xh})
      worst = std::max(worst, std::fabs(d));
    CHECK(r.A_bar >= 50.0 - 1e-9);
    CHECK(r.A_bar <= 85.0 + 1e-9);
  }
  CHECK(worst < 1e-11);

  // Clamped to the table's box: outside equals the nearest face.
  const double rlo = std::pow(10.0, tbl.logrho().front()) * eos.kappa();
  const Composition in = composition(cv, rlo, std::pow(10.0, tbl.logtemp().front()), tbl.ye().front());
  const Composition out = composition(cv, rlo * 1e-3, std::pow(10.0, tbl.logtemp().front() - 2), -1.0);
  CHECK(out.mu_e == in.mu_e);
  CHECK(out.X_h == in.X_h);
  // A NaN input gives NaN, not an out-of-bounds read.
  CHECK(std::isnan(composition(cv, nan(), 1.0, 0.3).mu_e));
}

TEST_CASE("composition: the edge of the heavy nuclei, and table identity") {
  RawTable tbl = make_synthetic_table(comp_opts());
  // Remove the heavy nuclei over half the table: X_h = 0 there, with fill
  // values in A and Z that must never enter.
  std::vector<double> &Xh = tbl.field("Xh"), &A = tbl.field("Abar");
  for (std::size_t k = 0; k < tbl.nye(); ++k)
    for (std::size_t j = 0; j < tbl.ntemp(); ++j)
      for (std::size_t i = 0; i < tbl.nrho() / 2; ++i) {
        Xh[tbl.index(i, j, k)] = 0.0;
        A[tbl.index(i, j, k)] = 4.0;
      }
  const EntropyEOS eos = build_entropy_eos(tbl);
  const CompositionTable comp = build_composition(tbl, eos);
  const CompositionView cv = comp.view();
  const double edge = static_cast<double>(tbl.nrho() / 2);
  std::mt19937 rng(9);
  std::uniform_real_distribution<double> U(0, 1);
  for (int n = 0; n < 1000; ++n) {
    const double fi = edge - 1 + U(rng), fj = U(rng) * (tbl.ntemp() - 1), fk = U(rng) * (tbl.nye() - 1);
    const Composition r = composition_index(cv, fi, fj, fk);
    if (r.X_h == 0) {
      CHECK(r.A_bar == 1.0);
      CHECK(r.Z_bar == 0.0);
    } else {
      CHECK(r.A_bar >= 50.0 - 1e-9); // the fill value 4 never enters
    }
  }
  // A pure X_h = 0 region gives the fallback.
  const Composition r0 = composition_index(cv, 1.5, 3.5, 2.5);
  CHECK(r0.X_h == 0.0);
  CHECK(r0.A_bar == 1.0);

  // Another table's EOS is refused.
  SyntheticOptions o2 = comp_opts();
  o2.energy_shift *= 2;
  const RawTable other = make_synthetic_table(o2);
  CHECK_THROWS_AS(build_composition(other, eos), std::runtime_error);
  CHECK(!matches(build_composition(other, build_entropy_eos(other)), eos));
  CompositionView none = cv;
  none.fingerprint = 0;
  CHECK(!matches(none, eos.view()));
}

TEST_CASE("composition: munu_offset and the build's checks") {
  RawTable tbl = make_synthetic_table(comp_opts());
  const EntropyEOS eos = build_entropy_eos(tbl);
  // munu subtracting Q: the offset follows it (no ideal-gas region here).
  std::vector<double> &munu = tbl.field("munu");
  for (double &x : munu) x -= q_np_MeV;
  const CompositionTable ct = build_composition(tbl, eos);
  CHECK(ct.munu_offset() == doctest::Approx(-q_np_MeV));
  const Composition r = composition_index(ct.view(), 3, 4, 5);
  CHECK(r.mu_nu == doctest::Approx(munu[tbl.index(3, 4, 5)]).epsilon(1e-12));
  // Neither 0 nor -Q: refused, unless given explicitly.
  for (double &x : munu) x += 0.5;
  CHECK_THROWS_AS(build_composition(tbl, eos), std::runtime_error);
  CHECK(build_composition(tbl, eos, 0.0).munu_offset() == 0.0);
  // A missing or non-finite field is refused.
  RawTable bad = make_synthetic_table(comp_opts());
  bad.field("Xn")[7] = nan();
  CHECK_THROWS_AS(build_composition(bad, build_entropy_eos(bad)), std::runtime_error);
  const RawTable plain = make_synthetic_table(SyntheticOptions());
  CHECK_THROWS_AS(build_composition(plain, build_entropy_eos(plain)), std::runtime_error);
}

namespace {

struct BetaFixture {
  RawTable tbl = make_synthetic_table(SyntheticOptions());
  EntropyEOS eos = build_entropy_eos(tbl);
  EntropyEOSView v = eos.view();
  double lk = std::log10(v.kappa);
  double cF = v.conv_t / v.kappa; // MeV per baryon in U units

  // mu_nu = mu_e - muhat (+ the offset); muhat = 0 throughout.
  void set_mu(const std::function<double(double, double)> &f,
              const std::function<double(double, double)> &munu = nullptr) {
    const std::size_t n = tbl.nrho() * tbl.ntemp() * tbl.nye();
    std::vector<double> mue(n), muh(n, 0.0), mn(n);
    for (std::size_t k = 0; k < tbl.nye(); ++k)
      for (std::size_t j = 0; j < tbl.ntemp(); ++j)
        for (std::size_t i = 0; i < tbl.nrho(); ++i) {
          const double x = tbl.logrho()[i], y = tbl.ye()[k];
          mue[tbl.index(i, j, k)] = f(x, y);
          mn[tbl.index(i, j, k)] = munu ? munu(x, y) : f(x, y);
        }
    put("mu_e", mue);
    put("muhat", muh);
    put("munu", mn);
  }
  void put(const std::string &name, const std::vector<double> &data) {
    if (tbl.has_field(name)) {
      tbl.field(name) = data;
    } else {
      tbl.add_field(name, data);
    }
  }
  bool monotone(const ColdBetaSlice &sl) const {
    return std::is_sorted(sl.rho_star.begin(), sl.rho_star.end()) && std::is_sorted(sl.p.begin(), sl.p.end()) &&
           std::is_sorted(sl.g.begin(), sl.g.end());
  }
  // A state on the cold edge at log rho* = xs, Ye = y, with g for energy offset cE.
  struct Cand {
    double rho, y, s, p, g;
  };
  Cand cand(double xs, double y, double cE) const {
    const double rho = std::pow(10.0, xs);
    const double s = v.srange(rho, y).s_min;
    const EOSPoint pt = v.evaluate(rho, s, y, v.u_lo);
    return Cand{rho, y, s, pt.p, 1 + pt.U - pt.That * s + pt.p / rho + cF * cE * y};
  }
};

} // namespace

TEST_CASE("beta-equilibrium: one branch, exact roots, lookups") {
  BetaFixture F;
  auto Y0 = [](double x) { return 0.1 + 0.03 * (x - 5); };
  F.set_mu([&](double x, double y) { return 100 * (y - Y0(x)); });
  const ColdBetaSlice sl = cold_beta_slice(F.tbl, F.eos, 8, nan(), 0.0);
  CHECK(sl.munu_offset == 0);
  CHECK(sl.munu_mismatch == 0);
  CHECK(sl.jumps.empty());
  CHECK(F.monotone(sl));
  CHECK(sl.rho_star.front() == doctest::Approx(std::pow(10.0, F.v.x_lo)));
  CHECK(sl.rho_star.back() == doctest::Approx(std::pow(10.0, F.v.x_hi)));
  for (std::size_t i = 0; i < sl.rho_star.size(); ++i) {
    CHECK(sl.ye[i] == doctest::Approx(Y0(std::log10(sl.rho_star[i]) - F.lk)).epsilon(1e-12));
    CHECK(sl.clamped[i] == 0);
  }
  for (double x : {6.0, 9.37, 12.5, 14.9}) {
    const BetaEquilibrium r = beta_equilibrium_at_rho(sl, std::pow(10.0, x + F.lk));
    CHECK(r.rho_star == doctest::Approx(std::pow(10.0, x + F.lk)).epsilon(1e-14));
    CHECK(r.ye == doctest::Approx(Y0(x)).epsilon(1e-12));
    CHECK(r.s == F.v.srange(r.rho_star, r.ye).s_min);
    CHECK(r.point.T_F_MeV == doctest::Approx(std::pow(10.0, F.tbl.logtemp().front())).epsilon(1e-6));
    CHECK(r.g == doctest::Approx(1 + r.point.U - r.point.That * r.s + r.point.p / r.rho_star).epsilon(1e-14));
    CHECK((r.flags & flag_clamp_ye) == 0u);
    const BetaEquilibrium rp = beta_equilibrium_at_p(sl, r.point.p);
    CHECK(rp.rho_star == doctest::Approx(r.rho_star).epsilon(1e-10));
    const BetaEquilibrium rg = beta_equilibrium_at_g(sl, r.g);
    CHECK(rg.rho_star == doctest::Approx(r.rho_star).epsilon(1e-8));
  }
  const BetaEquilibrium r17 = beta_equilibrium_at_p(sl, sl.p[16]);
  CHECK(r17.rho_star == sl.rho_star[16]);
  CHECK(r17.ye == sl.ye[16]);
  CHECK_THROWS_AS(beta_equilibrium_at_p(sl, sl.p.back() * 1.01), std::runtime_error);
  CHECK_THROWS_AS(beta_equilibrium_at_rho(sl, sl.rho_star.front() / 2), std::runtime_error);
}

TEST_CASE("beta-equilibrium: energy offset, clamped roots, munu offset") {
  BetaFixture F;
  F.set_mu([](double, double y) { return 100 * (y - 0.3); });
  const ColdBetaSlice s0 = cold_beta_slice(F.tbl, F.eos, 8, nan(), 0.0);
  const ColdBetaSlice s1 = cold_beta_slice(F.tbl, F.eos, 8, nan(), 2.0);
  CHECK(s1.energy_offset == 2.0);
  CHECK(s1.rho_star == s0.rho_star);
  for (std::size_t i = 0; i < s0.g.size(); ++i)
    CHECK(s1.g[i] == doctest::Approx(s0.g[i] + 2.0 * F.cF * 0.3).epsilon(1e-14));

  F.set_mu([](double, double y) { return 100 * (y - 0.01); });
  ColdBetaSlice sl = cold_beta_slice(F.tbl, F.eos, 8, nan(), 0.0);
  CHECK(std::all_of(sl.clamped.begin(), sl.clamped.end(), [](char c) { return c != 0; }));
  CHECK(std::all_of(sl.ye.begin(), sl.ye.end(), [&](double y) { return y == F.tbl.ye().front(); }));
  CHECK((beta_equilibrium_at_rho(sl, 1e10 * F.v.kappa).flags & flag_clamp_ye) != 0u);
  F.set_mu([&](double, double y) { return 100 * (y - F.tbl.ye().back()); });
  sl = cold_beta_slice(F.tbl, F.eos, 8, nan(), 0.0);
  CHECK(std::none_of(sl.clamped.begin(), sl.clamped.end(), [](char c) { return c != 0; }));

  // munu subtracts Q above 10^9 only: the offset is the majority's.
  const double Q = 1.29333;
  F.set_mu([](double, double y) { return 100 * (y - 0.3); },
           [&](double x, double y) { return 100 * (y - 0.3) - (x >= 9 ? Q : 0.0); });
  sl = cold_beta_slice(F.tbl, F.eos, 8, nan(), 0.0);
  double frac = 0;
  for (double x : F.tbl.logrho()) frac += x >= 9;
  frac /= static_cast<double>(F.tbl.nrho());
  CHECK(sl.munu_offset == doctest::Approx(-Q));
  CHECK(sl.munu_mismatch == doctest::Approx(1 - frac));
  for (double y : sl.ye) CHECK(y == doctest::Approx(0.3 + Q / 100).epsilon(1e-12));
  CHECK(cold_beta_slice(F.tbl, F.eos, 8, 0.0, 0.0).ye.front() == doctest::Approx(0.3).epsilon(1e-12));
  F.set_mu([](double, double y) { return 100 * (y - 0.3); }, [](double, double y) { return 100 * (y - 0.3) + 0.5; });
  CHECK_THROWS_AS(cold_beta_slice(F.tbl, F.eos, 8, nan(), 0.0), std::runtime_error);
}

TEST_CASE("beta-equilibrium: the electron-mass check") {
  // The synthetic eps = 1.5 (1 + Ye) kT / m_B, so m_B d(eps)/dYe = 1.5 T.
  BetaFixture F;
  const double T = std::pow(10.0, F.tbl.logtemp().front());
  F.set_mu([&](double, double) { return 1.5 * T + m_electron_MeV; });
  const ColdBetaSlice sl = cold_beta_slice(F.tbl, F.eos);
  CHECK(sl.energy_offset == doctest::Approx(sl.munu_offset + m_electron_MeV));
  F.set_mu([&](double, double) { return 1.5 * T; });
  CHECK_THROWS_AS(cold_beta_slice(F.tbl, F.eos), std::runtime_error);
  CHECK_NOTHROW(cold_beta_slice(F.tbl, F.eos, 8, nan(), 0.0));
}

TEST_CASE("beta-equilibrium: a phase transition where two branches' g cross") {
  BetaFixture F;
  const std::vector<double> &Y = F.tbl.ye();
  const double a = Y[2], b = Y[4], c = Y[7];
  F.set_mu([&](double, double y) { return 1000 * (y - a) * (y - b) * (y - c); });
  const double xa = 10.0 + F.lk;
  const BetaFixture::Cand A = F.cand(xa, a, 0.0);
  double lo = xa - 1, hi = xa; // the Ye = c state at A's pressure
  for (int i = 0; i < 200; ++i) {
    const double mid = 0.5 * (lo + hi);
    if (F.cand(mid, c, 0.0).p < A.p) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const BetaFixture::Cand C = F.cand(0.5 * (lo + hi), c, 0.0);
  const double cE = -(C.g - A.g) / (F.cF * (c - a));
  const ColdBetaSlice sl = cold_beta_slice(F.tbl, F.eos, 8, nan(), cE);
  CHECK(F.monotone(sl));
  REQUIRE(sl.jumps.size() == 1);
  const ColdBetaJump &j = sl.jumps[0];
  CHECK(j.p == doctest::Approx(A.p).epsilon(1e-8));
  CHECK(j.g_mismatch == 0);
  CHECK(j.ye_lo == c);
  CHECK(j.ye_hi == a);
  CHECK(j.rho_star_lo == doctest::Approx(C.rho).epsilon(1e-8));
  CHECK(j.rho_star_hi == doctest::Approx(A.rho).epsilon(1e-8));
  const std::size_t k =
      static_cast<std::size_t>(std::find(sl.jump_after.begin(), sl.jump_after.end(), 1) - sl.jump_after.begin());
  CHECK(sl.p[k] == sl.p[k + 1]);
  CHECK(sl.p[k] == j.p);
  CHECK(sl.g[k] == sl.g[k + 1]);
  CHECK(beta_equilibrium_at_p(sl, 0.999 * j.p).ye == c);
  CHECK(beta_equilibrium_at_p(sl, j.p).ye == a);
  CHECK(beta_equilibrium_at_p(sl, 1.001 * j.p).ye == a);
  CHECK_THROWS_AS(beta_equilibrium_at_rho(sl, std::sqrt(j.rho_star_lo * j.rho_star_hi)), std::runtime_error);
}

TEST_CASE("beta-equilibrium: bad inputs") {
  BetaFixture F;
  F.set_mu([](double, double y) { return y - 0.3; });
  const std::vector<std::string> fields = F.tbl.field_names();
  const RawTable c1 = crop_table(F.tbl, 1, F.tbl.nrho() - 1, 0, F.tbl.ntemp() - 1, 0, F.tbl.nye() - 1, &fields);
  CHECK_THROWS_AS(cold_beta_slice(c1, F.eos, 8, nan(), 0.0), std::runtime_error);
  const RawTable c2 = crop_table(F.tbl, 0, F.tbl.nrho() - 1, 0, F.tbl.ntemp() - 1, 0, F.tbl.nye() - 2, &fields);
  CHECK_THROWS_AS(cold_beta_slice(c2, F.eos, 8, nan(), 0.0), std::runtime_error);
  CHECK_THROWS_AS(cold_beta_slice(F.tbl, F.eos, 0, nan(), 0.0), std::runtime_error);
  RawTable plain = make_synthetic_table(SyntheticOptions());
  CHECK_THROWS_AS(cold_beta_slice(plain, F.eos, 8, nan(), 0.0), std::runtime_error);
  plain.add_field("mu_e", F.tbl.field("mu_e"));
  plain.add_field("muhat", F.tbl.field("muhat"));
  CHECK_THROWS_AS(cold_beta_slice(plain, F.eos, 8, nan(), 0.0), std::runtime_error); // no munu
  CHECK(std::isnan(cold_beta_slice(plain, F.eos, 8, 0.0, 0.0).munu_mismatch));
  for (double &x : plain.field("mu_e")) x = nan();
  CHECK_THROWS_AS(cold_beta_slice(plain, F.eos, 8, 0.0, 0.0), std::runtime_error);
}

TEST_CASE("real tables: composition conventions and the cold slice (guarded)") {
  struct T {
    const char *file;
    double m_B;
    bool beta;
  };
  const T tables[] = {
      {"tables/Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817_repaired.h5", m_amu_g, true},
      {"tables/Hempel_SFHoEOS_rho222_temp180_ye60_version_1.1_20120817_repaired.h5", m_amu_g, true},
      {"tables/LS220_3335_rho391_temp163_ye66_repaired.h5", m_neutron_g, true},
      {"tables/LS220_234r_136t_50y_analmu_20091212_SVNr26_repaired.h5", m_amu_g, false},
  };
  for (const T &t : tables) {
    std::ifstream f(t.file);
    if (!f.good() || eeos_skip_big_table(t.file)) {
      MESSAGE("skipping " << std::string(t.file));
      continue;
    }
    const RawTable raw = read_stellarcollapse(t.file);
    BuildOptions bo;
    bo.m_B_table_g = t.m_B;
    const EntropyEOS eos = build_entropy_eos(raw, bo);
    const CompositionTable ct = build_composition(raw, eos);
    // Every table's muhat includes Q.
    CHECK(ct.munu_offset() == 0.0);
    // mu_nu = mu_e - mu_hat reproduces munu at the nodes (except O'Connor-Ott
    // LS220 above 1e8 g/cc, whose munu subtracts a further Q).
    if (t.beta) {
      const std::vector<double> &munu = raw.field("munu");
      double worst = 0;
      for (std::size_t k = 0; k < raw.nye(); k += 5)
        for (std::size_t j = 0; j < raw.ntemp(); j += 7)
          for (std::size_t i = 0; i < raw.nrho(); i += 11)
            worst = std::max(worst, std::fabs(composition_index(ct.view(), double(i), double(j), double(k)).mu_nu -
                                              munu[raw.index(i, j, k)]));
      CHECK(worst < 1e-9);
      const ColdBetaSlice sl = cold_beta_slice(raw, eos);
      MESSAGE(std::string(t.file) << ": slice of " << sl.rho_star.size() << " vertices, " << sl.jumps.size()
                                  << " jumps; Ye at log rho 8, 10, 12: "
                                  << beta_equilibrium_at_rho(sl, 1e8 * eos.kappa()).ye << ", "
                                  << beta_equilibrium_at_rho(sl, 1e10 * eos.kappa()).ye << ", "
                                  << beta_equilibrium_at_rho(sl, 1e12 * eos.kappa()).ye);
      CHECK(std::is_sorted(sl.p.begin(), sl.p.end()));
      // EntropyEOS.jl's measured Ye at log rho = 8 and 10 (CODE.md "beta-equilibrium").
      CHECK(std::fabs(beta_equilibrium_at_rho(sl, 1e8 * eos.kappa()).ye - 0.45) < 0.01);
      CHECK(std::fabs(beta_equilibrium_at_rho(sl, 1e10 * eos.kappa()).ye - 0.40) < 0.01);
    } else {
      // O'Connor-Ott LS220's energy does not fit the electron-mass check.
      CHECK_THROWS_AS(cold_beta_slice(raw, eos), std::runtime_error);
      CHECK_NOTHROW(cold_beta_slice(raw, eos, 8, nan(), m_electron_MeV));
    }
  }
}
