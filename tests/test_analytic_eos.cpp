// tests/test_analytic_eos.cpp -- the analytic EOSs (core/analytic_eos.hpp,
// host/analytic_eos.hpp) and the generic EOS interface the solver is written
// against (CODE.md "M5b"); the C++ counterpart of EntropyEOS.jl's
// test/test_analytic_eos.jl. Finite differences (fourth order) stand in for
// Julia's automatic differentiation.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "entropy_eos/core/analytic_eos.hpp"
#include "entropy_eos/core/con2prim.hpp"
#include "entropy_eos/core/prim2con.hpp"
#include "entropy_eos/host/analytic_eos.hpp"
#include "test_scale.hpp"

using namespace eeos;

namespace {

double nan() { return std::numeric_limits<double>::quiet_NaN(); }

// A test-only EOS implementing the interface contract and nothing else: a
// Gamma = 5/3 gas written out independently of IdealGasEOS. That the solver
// runs on it end to end is the proof that the contract is sufficient.
struct ToyEOS {
  EOSPoint evaluate(double rho, double s, double, double) const {
    EOSPoint pt;
    pt.U = 1.5 * std::exp(2.0 / 3.0 * s) * std::pow(std::cbrt(rho), 2) * 1e-3;
    pt.p = 2.0 / 3.0 * rho * pt.U;
    pt.h = 1 + pt.U + pt.p / rho;
    pt.U_rho = pt.p / (rho * rho);
    pt.U_rhorho = -2.0 / 9.0 * pt.U / (rho * rho);
    pt.U_s = 2.0 / 3.0 * pt.U;
    pt.U_rhos = 4.0 / 9.0 * pt.U / rho;
    pt.That = pt.U_s;
    pt.cs2 = 5.0 / 3.0 * pt.p / (rho * pt.h);
    pt.T_F_MeV = nan();
    pt.mu_tilde = 0;
    pt.u_solved = nan();
    pt.iters = 0;
    pt.flags = 0;
    return pt;
  }
  SRange srange(double, double) const { return SRange{2, 12}; }
  SRange srange_extended(double, double) const { return SRange{1, 14}; }
  EOSPoint entropy_from_energy(double rho, double ye, double U, double ug, int n, double &s) const {
    return detail::entropy_from_energy_generic(*this, rho, ye, U, ug, n, s);
  }
  double s_width_bound() const { return 0; }
  double logrho_lo() const { return -8; }
  double logrho_hi() const { return -2; }
  double ye_lo() const { return 0; }
  double ye_hi() const { return 1; }
  double kappa_value() const { return 1; }
};

// A wrapper that records the highest density at which the solver evaluates
// the EOS inside it, and otherwise passes everything through.
template <class E> struct SpyEOS {
  E eos;
  mutable double rho_seen = 0;
  EOSPoint evaluate(double rho, double s, double ye, double u) const {
    rho_seen = std::max(rho_seen, rho);
    return eos.evaluate(rho, s, ye, u);
  }
  SRange srange(double r, double y) const { return eos.srange(r, y); }
  SRange srange_extended(double r, double y) const { return eos.srange_extended(r, y); }
  EOSPoint entropy_from_energy(double rho, double ye, double U, double ug, int n, double &s) const {
    return detail::entropy_from_energy_generic(*this, rho, ye, U, ug, n, s);
  }
  double s_width_bound() const { return eos.s_width_bound(); }
  double logrho_lo() const { return eos.logrho_lo(); }
  double logrho_hi() const { return eos.logrho_hi(); }
  double ye_lo() const { return eos.ye_lo(); }
  double ye_hi() const { return eos.ye_hi(); }
  double kappa_value() const { return eos.kappa_value(); }
};

// The SLy crust of O'Boyle et al. (2020), Table II. The table prints 1.826e6
// for the second break, inconsistent with its own K, Lambda and a columns:
// 1.826e8 reproduces all three.
const std::vector<double> kSlyRho = {6.285e5, 1.826e8, 3.350e11, 5.317e11};
const std::vector<double> kSlyGamma = {1.611, 1.440, 1.269, -1.841, 1.382};
const std::vector<double> kSlyK = {5.214e-9, 5.726e-8, 1.662e-6, -7.957e29, 1.746e-8};
const std::vector<double> kSlyLambda = {0.0, -1.354, -6.025e3, 1.193e9, 7.077e8};
const std::vector<double> kSlyA = {0.0, -1.861e-5, -5.278e-4, 1.035e-2, 8.208e-3};

// Their eq. B1: where a core (K1, G1) meets the crust's last piece with a
// continuous dp/drho.
double gpp_match_density(double Kc, double Gc, double K1, double G1) {
  return std::pow(K1 * G1 / (Kc * Gc), 1 / (Gc - G1));
}

HybridEOS sly_hybrid() {
  const double K_crust = gpp_constants(kSlyRho, kSlyK[0], kSlyGamma).K.back();
  const double rho0 = gpp_match_density(K_crust, kSlyGamma.back(), std::pow(10.0, -31.350), 3.045);
  std::vector<double> breaks = kSlyRho;
  breaks.push_back(rho0);
  breaks.push_back(std::pow(10.0, 14.87));
  breaks.push_back(std::pow(10.0, 14.99));
  std::vector<double> gammas = kSlyGamma;
  gammas.push_back(3.045);
  gammas.push_back(2.884);
  gammas.push_back(2.773);
  return make_hybrid_eos(breaks, kSlyK[0], gammas, 1.75, 2.4e-12, 20.0, AnalyticBounds{1.0, 20.0, 1e6, 2e15});
}

IdealGasEOS ideal_gas(double Gamma, double s_min = 1.0, double s_max = 20.0) {
  return make_ideal_gas_eos(Gamma, 100.0, 5.0, AnalyticBounds{s_min, s_max, 1e-10, 1e-2});
}

// Independent closed forms of the potentials.
double hybrid_U(const HybridEOS &eos, double rho, double s) {
  const GPPConstants g = gpp_constants(eos);
  std::size_t i = 0;
  for (std::size_t k = 0; k < g.rho_lo.size(); ++k)
    if (g.rho_lo[k] <= rho) i = k;
  const double U_cold = g.K[i] * std::pow(rho, g.Gamma[i] - 1) / (g.Gamma[i] - 1) + g.a[i] - g.Lambda[i] / rho;
  const double K_th = std::exp(eos.log_K_th_ref + (eos.Gamma_th - 1) * (s - eos.s_ref));
  return U_cold + K_th * std::pow(rho, eos.Gamma_th - 1) / (eos.Gamma_th - 1);
}
double ideal_U(const IdealGasEOS &eos, double rho, double s) {
  return std::exp(eos.log_K_ref + (eos.Gamma - 1) * (s - eos.s_ref)) * std::pow(rho, eos.Gamma - 1) /
         (eos.Gamma - 1);
}

// Fourth-order central difference of f at x with step h.
template <class F> double fd(F f, double x, double h) {
  return (f(x - 2 * h) - 8 * f(x - h) + 8 * f(x + h) - f(x + 2 * h)) / (12 * h);
}

bool close(double a, double b, double rtol, double atol = 0) {
  return std::fabs(a - b) <= rtol * std::max(std::fabs(a), std::fabs(b)) + atol;
}

template <class EOS, class Uref> bool check_derivatives(const EOS &eos, Uref uref, double rho, double s) {
  const EOSPoint pt = eos.evaluate(rho, s, 0.5, nan());
  // Differences in log rho stay on one piece at a break when taken to its
  // right; the caller passes rho at or above every break it tests.
  const double hr = 1e-4 * rho, hs = 1e-3;
  auto U_rho = [&](double r, double sig) { return fd([&](double rr) { return uref(eos, rr, sig); }, r, hr); };
  bool ok = close(pt.U, uref(eos, rho, s), 1e-13);
  ok = ok && close(pt.U_rho, U_rho(rho, s), 1e-8);
  // U_s is a small difference of U where U_th << U_cold: the difference
  // quotient's own noise is ~eps*U/hs.
  ok = ok && close(pt.U_s, fd([&](double sig) { return uref(eos, rho, sig); }, s, hs), 1e-8, 1e-11 * std::fabs(pt.U));
  // Second derivatives against differences of evaluate()'s own first
  // derivatives, which the lines above check against the closed form.
  ok = ok && close(pt.U_rhorho, fd([&](double r) { return eos.evaluate(r, s, 0.5, nan()).U_rho; }, rho, hr),
                   1e-7, 1e-9 * std::fabs(pt.U_rho) / rho);
  ok = ok && close(pt.U_rhos, fd([&](double sig) { return eos.evaluate(rho, sig, 0.5, nan()).U_rho; }, s, hs),
                   1e-8, 1e-11 * std::fabs(pt.U_rho));
  // The identities every EOSPoint owes the solver.
  ok = ok && pt.p == rho * rho * pt.U_rho && pt.h == 1 + pt.U + pt.p / rho && pt.That == pt.U_s &&
       pt.cs2 == (2 * rho * pt.U_rho + rho * rho * pt.U_rhorho) / pt.h;
  return ok;
}

struct RoundTrip {
  int nfail = 0;
  double erho = 0, es = 0;
};

// Round trip con2prim o prim2con over the EOS's box, the worst errors each
// scaled by the condition number of the quantity it measures (EntropyEOS.jl's
// round_trip: when U << 1 the entropy is ill-determined by the
// conservatives, and when hW^2 >> 1 the rest mass is).
template <class EOS> RoundTrip round_trip(const EOS &eos, int n, bool cold, unsigned seed = 1) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> U(0, 1);
  const Con2PrimOptions opts;
  const double x_lo = eos.logrho_lo(), x_hi = eos.logrho_hi(), w_max = std::acosh(10.0);
  RoundTrip r;
  for (int i = 0; i < n; ++i) {
    const double rho = std::pow(10.0, x_lo + (x_hi - x_lo) * (0.05 + 0.9 * U(rng)));
    const SRange sr = eos.srange(rho, 0.5);
    const double s = sr.s_min + (sr.s_max - sr.s_min) * (0.05 + 0.9 * U(rng));
    const double w = w_max * U(rng);
    const double B2 = U(rng) < 0.5 ? rho * std::pow(10.0, -2 + 4 * U(rng)) : 0.0;
    const EOSPoint pt = eos.evaluate(rho, s, 0.5, nan());
    const Prim2ConOut c = prim2con(eos, rho, s, 0.5, w, B2, 2 * U(rng) - 1, pt.u_solved);
    const Con2PrimIn cin{c.D, c.tau, c.D_Y, c.S_par, c.S_perp, c.B2};
    const Con2PrimOut out = cold ? con2prim(eos, cin, opts) : con2prim(eos, cin, opts, s * (1 + 1e-3), w * (1 + 1e-3));
    if (out.result != C2PResult::converged_newton && out.result != C2PResult::converged_fallback) ++r.nfail;
    const double W2 = std::cosh(w) * std::cosh(w);
    const double k_rho = pt.h * W2;
    const double k_s = (1 + c.tau / (rho * W2 * pt.U)) * std::max(1.0, pt.U / (s * pt.U_s));
    r.erho = std::max(r.erho, std::max(std::fabs(out.rho - rho) / rho, std::fabs(out.w - w) / std::max(w, 1.0)) / k_rho);
    r.es = std::max(r.es, std::fabs(out.s - s) / s / k_s);
  }
  return r;
}

} // namespace

TEST_CASE("a toy EOS implementing only the contract runs the whole solver") {
  const RoundTrip r = round_trip(ToyEOS{}, static_cast<int>(eeos_n(300, 60)), true);
  CHECK(r.nfail == 0);
  CHECK(r.erho < 1e-11);
  CHECK(r.es < 1e-10);
}

TEST_CASE("ideal gas") {
  for (double G : {4.0 / 3.0, 5.0 / 3.0, 2.0}) {
    const IdealGasEOS eos = ideal_gas(G);
    CHECK(eos.kappa_value() == 1.0);
    for (double rho : {1e-9, 1e-5, 1e-2}) {
      for (double s : {1.0, 7.0, 20.0}) {
        CHECK(check_derivatives(eos, ideal_U, rho, s));
        const EOSPoint pt = eos.evaluate(rho, s, 0.5, nan());
        CHECK(close(pt.That, (G - 1) * pt.U, 1e-14));
        CHECK(close(pt.That, pt.p / rho, 1e-14));
        CHECK(close(pt.h, 1 + G * pt.U, 1e-14));
        CHECK(close(pt.cs2, G * pt.p / (rho * pt.h), 1e-14));
        CHECK(pt.mu_tilde == 0);
        CHECK(std::isnan(pt.T_F_MeV));
        CHECK(std::isnan(pt.u_solved));
        CHECK(pt.flags == 0u);
      }
    }
  }
  // TOV's polytrope, p = 100 rho^2, is the Gamma = 2 gas at one entropy.
  const IdealGasEOS eos = ideal_gas(2.0);
  const double s = polytropic_entropy(eos, 100.0);
  for (double rho : {1e-8, 1.28e-3}) CHECK(close(eos.evaluate(rho, s, 0.5, nan()).p, 100 * rho * rho, 1e-14));
  CHECK(polytropic_entropy(ideal_gas(5.0 / 3.0), 100.0 * std::exp(2.0)) == doctest::Approx(8.0));
  // Flags say where the point lies; nothing is clamped.
  CHECK(eos.evaluate(1e-11, 5.0, 0.5, nan()).flags == flag_ext_rho_low);
  CHECK(eos.evaluate(1.0, 5.0, 0.5, nan()).flags == flag_oob_rho_high);
  CHECK(eos.evaluate(1e-5, 0.5, 0.5, nan()).flags == flag_ext_s_low);
  CHECK(eos.evaluate(1e-5, 25.0, 0.5, nan()).flags == flag_ext_s_high);
  CHECK(close(eos.evaluate(1.0, 5.0, 0.5, nan()).p, 100.0, 1e-14));
  CHECK(std::isnan(eos.evaluate(-1.0, 5.0, 0.5, nan()).U));
  CHECK(std::isnan(eos.evaluate(nan(), 5.0, 0.5, nan()).U));
}

TEST_CASE("generalized piecewise polytrope reproduces O'Boyle et al. (2020)") {
  // Their Table II from its first row alone; the tolerance is the table's
  // own rounding.
  const GPPConstants g = gpp_constants(kSlyRho, kSlyK[0], kSlyGamma);
  for (std::size_t i = 0; i < kSlyK.size(); ++i) {
    CHECK(close(g.K[i], kSlyK[i], 0.015));
    CHECK(close(g.Lambda[i], kSlyLambda[i], 0.01));
    CHECK(close(g.a[i], kSlyA[i], 0.01));
  }
  // Their Table III densities follow from Table II's crust by eq. B1.
  const double rows[3][3] = {{13.980, -31.350, 3.045}, {14.040, -33.210, 3.169}, {14.088, -40.301, 3.662}};
  for (const auto &r : rows) {
    CHECK(std::fabs(std::log10(gpp_match_density(kSlyK.back(), kSlyGamma.back(), std::pow(10.0, r[1]), r[2])) -
                    r[0]) < 2e-3);
  }
  CHECK(std::log10(gpp_constants(sly_hybrid()).K[5]) == doctest::Approx(-31.350).epsilon(1e-12));
}

TEST_CASE("hybrid: p, eps and cs2 are continuous at every break; the cold part is physical") {
  const HybridEOS eos = sly_hybrid();
  auto cold = [&](double rho) { return eos.evaluate(rho, -1e3, 0.5, nan()); }; // U_th underflows
  const GPPConstants g = gpp_constants(eos);
  for (std::size_t i = 1; i < g.rho_lo.size(); ++i) {
    const double rb = g.rho_lo[i];
    const EOSPoint lo = cold(std::nextafter(rb, 0.0)), hi = cold(rb);
    CHECK(close(lo.U, hi.U, 1e-13));
    CHECK(close(lo.p, hi.p, 1e-13));
    CHECK(close(lo.cs2, hi.cs2, 1e-13));
  }
  double prevU = -1, prevp = -1, max_cs2 = 0;
  bool phys = true, sorted = true;
  for (int i = 0; i < 400; ++i) {
    const double rho = std::pow(10.0, -10 + (std::log10(2e15) + 10) * i / 399.0);
    const EOSPoint pt = cold(rho);
    phys = phys && pt.p > 0 && pt.U > 0 && pt.cs2 > 0;
    sorted = sorted && pt.U >= prevU && pt.p >= prevp;
    prevU = pt.U;
    prevp = pt.p;
    max_cs2 = std::max(max_cs2, pt.cs2);
  }
  CHECK(phys);
  CHECK(sorted);
  CHECK(max_cs2 < 1);
  CHECK(cold(1e-30).U < 1e-25);

  for (double rho : {1e6, 3e9, 1e13, 2e14, 1.5e15}) {
    for (double s : {1.0, 10.0, 20.0}) CHECK(check_derivatives(eos, hybrid_U, rho, s));
  }
  // At the breaks, differences taken from just above (rho >= break: one piece).
  for (std::size_t i = 1; i < g.rho_lo.size(); ++i) CHECK(check_derivatives(eos, hybrid_U, g.rho_lo[i] * 1.001, 10.0));

  const HybridEOS one = make_hybrid_eos({}, 100.0, {2.0}, 5.0 / 3.0, 1.0, 0.0, AnalyticBounds{1.0, 10.0, 1e-10, 1e-3});
  CHECK(close(one.evaluate(1e-3, -1e3, 0.5, nan()).p, 100 * 1e-6, 1e-14));
  CHECK(check_derivatives(one, hybrid_U, 1e-4, 3.0));
}

TEST_CASE("con2prim o prim2con is the identity on the analytic EOSs") {
  const int n = static_cast<int>(eeos_n(1000, 100));
  for (bool cold : {false, true}) {
    for (double G : {4.0 / 3.0, 5.0 / 3.0, 2.0}) {
      const RoundTrip r = round_trip(ideal_gas(G), n, cold);
      CHECK(r.nfail == 0);
      CHECK(r.erho < 3e-11);
      CHECK(r.es < 1e-10);
    }
    const RoundTrip r = round_trip(sly_hybrid(), n, cold);
    CHECK(r.nfail == 0);
    CHECK(r.erho < 3e-11);
    CHECK(r.es < 1e-10);
  }
}

TEST_CASE("con2prim stays inside the density box") {
  // The hybrid's last polytrope continues above its box and turns acausal; a
  // search reaching down to rest swept densities up to D = rho W through it.
  SpyEOS<HybridEOS> spy{sly_hybrid()};
  const double x_hi = spy.logrho_hi();
  const double rho_top = std::pow(10.0, x_hi) * (1 + kFaceSlack);
  const Con2PrimOptions opts;
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> U(0, 1);
  auto cons = [&](double rho, double w, EOSPoint &pt) {
    const SRange sr = spy.eos.srange(rho, 0.5);
    const double s = sr.s_min + (sr.s_max - sr.s_min) * (0.02 + 0.96 * U(rng));
    pt = spy.eos.evaluate(rho, s, 0.5, nan());
    const double B2 = U(rng) < 0.5 ? pt.p * std::pow(10.0, -3 + 4 * U(rng)) : 0.0;
    const Prim2ConOut c = prim2con(spy.eos, rho, s, 0.5, w, B2, 2 * U(rng) - 1);
    return Con2PrimIn{c.D, c.tau, c.D_Y, c.S_par, c.S_perp, c.B2};
  };
  int nfail = 0;
  double erho = 0;
  for (int i = 0; i < static_cast<int>(eeos_n(300, 60)); ++i) {
    const double rho = std::pow(10.0, x_hi - 0.3 * U(rng));
    const double w = 2.5 + 3.5 * U(rng);
    EOSPoint pt;
    const Con2PrimIn cin = cons(rho, w, pt);
    const Con2PrimOut out = con2prim(spy, cin, opts);
    if (out.result != C2PResult::converged_newton && out.result != C2PResult::converged_fallback) ++nfail;
    const double t = std::tanh(w);
    erho = std::max(erho, std::fabs(out.rho - rho) / rho * (1 - pt.cs2 * t * t) / (pt.h * std::cosh(w) * std::cosh(w)));
  }
  CHECK(nfail == 0);
  CHECK(erho < 2e-11);
  CHECK(spy.rho_seen <= rho_top * (1 + 1e-12));

  // Above the box there is nothing to find.
  spy.rho_seen = 0;
  int nconv = 0;
  for (int i = 0; i < static_cast<int>(eeos_n(100, 20)); ++i) {
    EOSPoint pt;
    const Con2PrimIn cin = cons(std::pow(10.0, x_hi + U(rng)), 4 * U(rng), pt);
    const Con2PrimOut out = con2prim(spy, cin, opts);
    if (out.result == C2PResult::converged_newton || out.result == C2PResult::converged_fallback) ++nconv;
    CHECK(out.rho <= rho_top * (1 + 1e-12));
  }
  CHECK(nconv < static_cast<int>(eeos_n(100, 20)) / 2);
  CHECK(spy.rho_seen <= rho_top * (1 + 1e-12));
}

TEST_CASE("constructors validate") {
  const AnalyticBounds good{1.0, 20.0, 1e-10, 1e-2};
  CHECK_NOTHROW(make_ideal_gas_eos(2.0, 100.0, 5.0, good));
  CHECK_THROWS_AS(make_ideal_gas_eos(1.0, 100.0, 5.0, good), std::invalid_argument);
  CHECK_THROWS_AS(make_ideal_gas_eos(nan(), 100.0, 5.0, good), std::invalid_argument);
  CHECK_THROWS_AS(make_ideal_gas_eos(2.0, -1.0, 5.0, good), std::invalid_argument);
  CHECK_THROWS_AS(make_ideal_gas_eos(2.0, 100.0, 5.0, AnalyticBounds{0.0, 1.0, 1e-10, 1e-2}), std::invalid_argument);
  CHECK_THROWS_AS(make_ideal_gas_eos(2.0, 100.0, 5.0, AnalyticBounds{2.0, 1.0, 1e-10, 1e-2}), std::invalid_argument);
  CHECK_THROWS_AS(make_ideal_gas_eos(2.0, 100.0, 5.0, AnalyticBounds{1.0, 20.0, 1e-2, 1e-10}), std::invalid_argument);
  CHECK_THROWS_AS(make_ideal_gas_eos(2.0, 100.0, 5.0, AnalyticBounds{1.0, 20.0, 1e-10, 1e-2, 1.0, 0.0}),
                  std::invalid_argument);
  CHECK_THROWS_AS(make_ideal_gas_eos(2.0, 100.0, 5.0, AnalyticBounds{1.0, INFINITY, 1e-10, 1e-2}),
                  std::invalid_argument);
  // A stiff gas is acausal once hot enough.
  CHECK_THROWS_AS(make_ideal_gas_eos(3.0, 100.0, 5.0, good), std::invalid_argument);
  CHECK_NOTHROW(make_ideal_gas_eos(3.0, 100.0, 5.0, AnalyticBounds{1.0, 2.0, 1e-10, 1e-2}));

  const AnalyticBounds hb{1.0, 5.0, 1e-10, 1e-3};
  CHECK_NOTHROW(make_hybrid_eos({1e-4}, 100.0, {2.0, 2.5}, 5.0 / 3.0, 1.0, 0.0, hb));
  CHECK_THROWS_AS(make_hybrid_eos({1e-4}, 100.0, {1.0, 2.5}, 5.0 / 3.0, 1.0, 0.0, hb), std::invalid_argument);
  CHECK_THROWS_AS(make_hybrid_eos({1e-4}, 100.0, {2.0, 1.0}, 5.0 / 3.0, 1.0, 0.0, hb), std::invalid_argument);
  CHECK_THROWS_AS(make_hybrid_eos({1e-4}, 100.0, {2.0, 0.0}, 5.0 / 3.0, 1.0, 0.0, hb), std::invalid_argument);
  CHECK_THROWS_AS(make_hybrid_eos({1e-4}, 0.0, {2.0, 2.5}, 5.0 / 3.0, 1.0, 0.0, hb), std::invalid_argument);
  CHECK_THROWS_AS(make_hybrid_eos({1e-4}, 100.0, {2.0, 2.5}, 1.0, 1.0, 0.0, hb), std::invalid_argument);
  CHECK_THROWS_AS(make_hybrid_eos({-1.0}, 100.0, {2.0, 2.5}, 5.0 / 3.0, 1.0, 0.0, hb), std::invalid_argument);
  CHECK_THROWS_AS(make_hybrid_eos({1e-4, 1e-5}, 100.0, {2.0, 2.5, 2.2}, 5.0 / 3.0, 1.0, 0.0, hb),
                  std::invalid_argument);
  CHECK_THROWS_AS(make_hybrid_eos({1e-4}, 100.0, {2.0, 2.5, 2.2}, 5.0 / 3.0, 1.0, 0.0, hb), std::invalid_argument);
  // A core that stiffens without bound is acausal at the top of the box.
  CHECK_THROWS_AS(make_hybrid_eos({1e-4}, 100.0, {2.0, 4.0}, 5.0 / 3.0, 1.0, 0.0, AnalyticBounds{1.0, 5.0, 1e-10, 1.0}),
                  std::invalid_argument);
}
