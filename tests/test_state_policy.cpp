// tests/test_state_policy.cpp -- the 2.0.0 two-level state policy
// (core/state_policy.hpp, core/faces.hpp; CODE.md "State policy"), the C++
// counterpart of EntropyEOS.jl's test/test_state_policy.jl. Every projection
// is judged by policy_violations(), which checks the contract: the output is
// finite and valid, untouched states come back bit for bit, every output is a
// fixed point, each set face flag means the state lies on that face, and each
// face frees only its own conservative, moving it the documented way.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "entropy_eos/core/analytic_eos.hpp"
#include "entropy_eos/core/con2prim.hpp"
#include "entropy_eos/core/prim2con.hpp"
#include "entropy_eos/core/state_policy.hpp"
#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/analytic_eos.hpp"
#include "entropy_eos/host/io_stellarcollapse.hpp"
#include "entropy_eos/host/synthetic.hpp"
#include "test_scale.hpp"

using namespace eeos;

namespace {

double nan() { return std::numeric_limits<double>::quiet_NaN(); }
bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }
bool has(unsigned f, unsigned bits) { return (f & bits) != 0u; }

const EntropyEOS &synthetic_eos() {
  static const EntropyEOS eos = build_entropy_eos(make_synthetic_table(SyntheticOptions()));
  return eos;
}

Con2PrimIn cin_of(const Prim2ConOut &c) { return Con2PrimIn{c.D, c.tau, c.D_Y, c.S_par, c.S_perp, c.B2}; }
double Smag(double a, double b) { return std::hypot(a, b); }

bool same_point(const EOSPoint &a, const EOSPoint &b) {
  return same_bits(a.U, b.U) && same_bits(a.U_rho, b.U_rho) && same_bits(a.U_s, b.U_s) &&
         same_bits(a.U_rhorho, b.U_rhorho) && same_bits(a.U_rhos, b.U_rhos) && same_bits(a.p, b.p) &&
         same_bits(a.h, b.h) && same_bits(a.cs2, b.cs2) && same_bits(a.u_solved, b.u_solved) && a.flags == b.flags &&
         a.iters == b.iters;
}

bool same_safe(const Con2PrimSafeOut &a, const Con2PrimSafeOut &b) {
  const Con2PrimOut &x = a.base, &y = b.base;
  return same_bits(x.rho, y.rho) && same_bits(x.s, y.s) && same_bits(x.ye, y.ye) && same_bits(x.w, y.w) &&
         same_bits(x.W, y.W) && same_bits(x.v_par, y.v_par) && same_bits(x.v_perp, y.v_perp) &&
         same_point(x.eos, y.eos) && x.result == y.result && x.iters_newton == y.iters_newton &&
         x.iters_fallback == y.iters_fallback && x.flags == y.flags && same_bits(a.cons.D, b.cons.D) &&
         same_bits(a.cons.tau, b.cons.tau) && same_bits(a.cons.D_Y, b.cons.D_Y) &&
         same_bits(a.cons.S_par, b.cons.S_par) && same_bits(a.cons.S_perp, b.cons.S_perp) &&
         same_bits(a.cons.B2, b.cons.B2) && a.policy_flags == b.policy_flags && a.solved == b.solved;
}

// The projection's contract (EntropyEOS.jl test/testutil.jl's
// policy_violations); returns the list of what is violated.
template <class EOS>
std::vector<std::string> policy_violations(const EOS &eos, const ProjectionOptions &proj, const Con2PrimOptions &opts,
                                           const Con2PrimIn &cin, const Con2PrimSafeOut &out) {
  std::vector<std::string> bad;
  const unsigned f = out.policy_flags;
  const double rho_min = detail::proj_rho_min(eos, proj), rho_max = detail::proj_rho_max(eos, proj);
  const double w_cap = detail::proj_w_cap(proj);
  const double d = kFaceSlack;
  const Con2PrimOut &b = out.base;
  const Prim2ConOut &c = out.cons;
  for (double x : {b.rho, b.s, b.ye, b.w, c.D, c.tau, c.D_Y, c.S_par, c.S_perp, c.B2}) {
    if (!std::isfinite(x)) {
      bad.push_back("non-finite");
      break;
    }
  }
  // The output is valid ...
  if (check_prim_state(eos, PrimState{b.rho, b.s, b.ye, b.w}, proj) != 0u) bad.push_back("invalid");
  if (!inside_window(eos, b.rho, b.s, b.ye)) bad.push_back("outside the window");
  // ... the input itself where nothing was flagged ...
  if (f == 0u) {
    if (!(same_bits(c.D, cin.D) && same_bits(c.tau, cin.tau) && same_bits(c.D_Y, cin.D_Y) &&
          same_bits(c.S_par, cin.S_par) && same_bits(c.S_perp, cin.S_perp) && same_bits(c.B2, cin.B2)))
      bad.push_back("flags 0 but not the input");
  }
  // ... and a fixed point, fed back with its own primitives as the guess.
  const Con2PrimSafeOut out2 = con2prim_safe(eos, cin_of(c), opts, proj, b.s, b.w, b.eos.u_solved);
  if (out2.policy_flags != 0u) bad.push_back("not a fixed point");
  if (has(f, flag_pol_nonfinite | flag_pol_not_converged)) return bad;

  // A set face flag means the state lies on that face, to the slack.
  const SRange sr = eos.srange(b.rho, b.ye);
  const double ds = d * (sr.s_max - sr.s_min);
  if (has(f, flag_pol_s_floored) && !(std::fabs(b.s - sr.s_min) <= ds)) bad.push_back("off s_min");
  if (has(f, flag_pol_s_ceiled) && !(std::fabs(b.s - sr.s_max) <= ds)) bad.push_back("off s_max");
  if (has(f, flag_pol_w_ceiled) && !(std::fabs(b.w - w_cap) <= d * w_cap)) bad.push_back("off w_cap");
  if (has(f, flag_pol_rho_floored) && !(std::fabs(b.rho - rho_min) <= d * rho_min)) bad.push_back("off rho_min");
  if (has(f, flag_pol_rho_ceiled) && !(std::fabs(b.rho - rho_max) <= d * rho_max)) bad.push_back("off rho_max");

  // Each face frees one conservative and moves it one way; the others are
  // kept, to the solver's tolerance (bars at 100 times it).
  const double cos_vB = b.v_par / std::max(std::hypot(b.v_par, b.v_perp), 1e-300);
  const double sin2 = std::max(1 - cos_vB * cos_vB, 1e-300);
  const bool along_B = sin2 < 1e-8;
  const double z = c.D * b.eos.h * b.W;
  if (!has(f, flag_pol_rho_clamped)) {
    if (!(std::fabs(c.D - cin.D) <= 1e-12 * cin.D)) bad.push_back("D not kept");
  } else if (has(f, flag_pol_rho_floored)) {
    if (!(std::fabs(c.D - std::max(cin.D, rho_min)) <= 1e-12 * c.D)) bad.push_back("D != max(D, rho_min)");
  } else if (!(c.D <= cin.D * (1 + 1e-12))) {
    bad.push_back("rho_max raised D");
  }
  const double S0 = Smag(cin.S_par, cin.S_perp), S1 = Smag(c.S_par, c.S_perp);
  if (!has(f, flag_pol_rho_floored | flag_pol_w_ceiled)) {
    const double scaleS = std::max(S0, z);
    if (!(std::fabs(c.S_par - cin.S_par) <= 1e-10 * scaleS &&
          std::fabs(c.S_perp - cin.S_perp) <= (1e-10 + 100 * 2.220446049250313e-16 / sin2) * scaleS))
      bad.push_back("S not kept");
  } else {
    if (!(S1 <= S0 * (1 + 1e-10))) bad.push_back("S raised");
    if (!along_B && !(std::fabs(c.S_par * cin.S_perp - c.S_perp * cin.S_par) <= 1e-7 * S0 * S1))
      bad.push_back("S turned");
  }
  const double scale_tau = std::max(cin.tau, opts.tau_floor_rel * cin.D);
  if (!has(f, flag_pol_s_floored | flag_pol_s_ceiled)) {
    if (!(std::fabs(c.tau - cin.tau) <= 1e-10 * scale_tau)) bad.push_back("tau not kept");
  } else {
    if (has(f, flag_pol_s_floored) && !(c.tau >= cin.tau - 1e-10 * scale_tau)) bad.push_back("s_min lowered tau");
    if (has(f, flag_pol_s_ceiled) && !(c.tau <= cin.tau + 1e-10 * scale_tau)) bad.push_back("s_max raised tau");
  }
  if (!has(f, flag_pol_ye_clamped)) {
    if (!(std::fabs(c.D_Y / c.D - cin.D_Y / cin.D) <= 1e-14)) bad.push_back("Ye not kept");
  }
  return bad;
}

std::string join(const std::vector<std::string> &v) {
  std::string s;
  for (const std::string &x : v) s += x + "; ";
  return s;
}

struct Fixture {
  EntropyEOSView v = synthetic_eos().view();
  Con2PrimOptions opts;
  ProjectionOptions proj;
  PolicyOptions pol;
  double rho_min, rho_max, w_cap;
  Fixture() {
    proj = default_projection(v, 1e3 * v.kappa);
    rho_min = detail::proj_rho_min(v, proj);
    rho_max = detail::proj_rho_max(v, proj);
    w_cap = detail::proj_w_cap(proj);
  }
  std::vector<std::string> violations(const Con2PrimIn &cin, const Con2PrimSafeOut &out) const {
    return policy_violations(v, proj, opts, cin, out);
  }
  // Fed back without a guess, an output is still a fixed point where the
  // re-solve is well conditioned; the slack is sized for that.
  bool cold_fixed(const Con2PrimSafeOut &out) const {
    return con2prim_safe(v, cin_of(out.cons), opts, proj).policy_flags == 0u;
  }
  Con2PrimIn valid_state(std::mt19937 &rng, double w_max = 2.0, bool magnetized = true) const {
    std::uniform_real_distribution<double> U(0, 1);
    const double rho = std::pow(10.0, v.x_lo + (v.x_hi - v.x_lo) * U(rng));
    const double ye = v.y_lo + (v.y_hi - v.y_lo) * U(rng);
    const SRange sr = v.srange(rho, ye);
    const double s = sr.s_min + (0.1 + 0.8 * U(rng)) * (sr.s_max - sr.s_min);
    const double h = v.evaluate(rho, s, ye, nan()).h;
    const double B2 = magnetized && U(rng) < 0.5 ? rho * h * std::pow(10.0, -3 + 4 * U(rng)) : 0.0;
    return cin_of(prim2con(v, rho, s, ye, w_max * U(rng), B2, 2 * U(rng) - 1));
  }
  // A known-good conserved state to drive onto each face.
  double rho0() const { return std::pow(10.0, 0.5 * (v.x_lo + v.x_hi)); }
  Con2PrimIn g() const {
    const SRange sr = v.srange(rho0(), 0.35);
    return cin_of(prim2con(v, rho0(), 0.5 * (sr.s_min + sr.s_max), 0.35, 0.8, 0.0, 0.0));
  }
};

} // namespace

TEST_CASE("options") {
  const Fixture F;
  CHECK(F.proj.rho_max == doctest::Approx(std::pow(10.0, F.v.x_hi)));
  CHECK(F.proj.w_cap == doctest::Approx(std::acosh(100.0)));
  CHECK(F.proj.w_cap < F.opts.w_max);
  const ProjectionOptions p0;
  CHECK(detail::proj_rho_min(F.v, p0) == doctest::Approx(std::pow(10.0, F.v.x_lo)));
  CHECK(detail::proj_rho_max(F.v, p0) == doctest::Approx(std::pow(10.0, F.v.x_hi)));
  CHECK(detail::proj_w_cap(p0) == doctest::Approx(std::acosh(100.0)));
  CHECK(std::isnan(F.pol.s_atm));
  CHECK(std::isnan(F.pol.ye_atm));
  CHECK(F.pol.atm_trigger == 1.01);
  CHECK(!F.pol.collapse_to_atmosphere);
  // The flag group stays contiguous and disjoint from the point flags.
  CHECK(flag_pol_any == (((1u << 18) - 1) & ~((1u << 8) - 1)));
  CHECK((flag_cs2_out_of_range & flag_pol_any) == 0u);
}

TEST_CASE("valid states are untouched") {
  const Fixture F;
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> U(0, 1);
  int touched = 0, reported = 0;
  for (int i = 0; i < static_cast<int>(eeos_n(500, 100)); ++i) {
    const Con2PrimIn cin = F.valid_state(rng);
    const Con2PrimSafeOut out = con2prim_safe(F.v, cin, F.opts, F.proj);
    touched += out.policy_flags != 0u;
    reported += check_con_state(F.v, cin, F.proj, true) != 0u;
    if (out.policy_flags == 0u) {
      CHECK(same_bits(out.cons.D, cin.D));
      CHECK(same_bits(out.cons.tau, cin.tau));
      CHECK(same_bits(out.cons.D_Y, cin.D_Y));
      CHECK(same_bits(out.cons.S_par, cin.S_par));
      CHECK(same_bits(out.cons.S_perp, cin.S_perp));
      CHECK(out.solved);
    }
  }
  CHECK(touched == 0);
  CHECK(reported == 0);

  // States exactly on an edge of the entropy window, as con2prim_safe itself
  // writes them onto an s face: valid, to the slack, and not reported.
  touched = 0;
  int nfalse = 0;
  for (int i = 0; i < static_cast<int>(eeos_n(400, 80)); ++i) {
    const double rho = std::pow(10.0, F.v.x_lo + (F.v.x_hi - F.v.x_lo) * (0.05 + 0.9 * U(rng)));
    const double ye = F.v.y_lo + (F.v.y_hi - F.v.y_lo) * U(rng);
    const SRange sr = F.v.srange(rho, ye);
    const double s = U(rng) < 0.5 ? sr.s_min : sr.s_max;
    const double w = U(rng) < 0.5 ? 0.0 : 2 * U(rng);
    const double h = F.v.evaluate(rho, s, ye, nan()).h;
    const double B2 = U(rng) < 0.5 ? rho * h * std::pow(10.0, -3 + 4 * U(rng)) : 0.0;
    const Con2PrimIn cin = cin_of(prim2con(F.v, rho, s, ye, w, B2, 2 * U(rng) - 1));
    const Con2PrimSafeOut out = con2prim_safe(F.v, cin, F.opts, F.proj);
    touched += out.policy_flags != 0u;
    nfalse += (check_con_state(F.v, cin, F.proj, true) & ~out.policy_flags) != 0u;
  }
  CHECK(touched == 0);
  CHECK(nfalse == 0);
}

TEST_CASE("each face") {
  const Fixture F;
  const EntropyEOSView &v = F.v;
  const Con2PrimIn g = F.g();
  const double ye0 = 0.35;

  // Untouched bit for bit, including the sign of a zero field.
  {
    Con2PrimIn cin = g;
    cin.B2 = -0.0;
    const Con2PrimSafeOut out = con2prim_safe(v, cin, F.opts, F.proj);
    CHECK(out.policy_flags == 0u);
    CHECK(std::signbit(out.cons.B2));
  }
  // Too hot for the table, in a thin cell: tau lowered onto s_max, D kept.
  {
    const double r = 3 * F.rho_min;
    Con2PrimIn cin = cin_of(prim2con(v, r, v.srange(r, ye0).s_max, ye0, 0.5, 0.0, 0.0));
    cin.tau *= 1e3;
    const Con2PrimSafeOut out = con2prim_safe(v, cin, F.opts, F.proj);
    CHECK(out.policy_flags == flag_pol_s_ceiled);
    CHECK(out.cons.D == doctest::Approx(cin.D).epsilon(1e-12));
    CHECK_MESSAGE(F.violations(cin, out).empty(), join(F.violations(cin, out)));
    CHECK(F.cold_fixed(out));
  }
  // Too cold: tau raised onto s_min.
  {
    Con2PrimIn cin = g;
    cin.tau *= 1e-10;
    const Con2PrimSafeOut out = con2prim_safe(v, cin, F.opts, F.proj);
    CHECK(out.policy_flags == flag_pol_s_floored);
    CHECK_MESSAGE(F.violations(cin, out).empty(), join(F.violations(cin, out)));
    CHECK(F.cold_fixed(out));
  }
  // A cold state at W = 1000, capped to W = 100 with tau kept.
  {
    const SRange sr = v.srange(F.rho0(), ye0);
    const Con2PrimIn cin =
        cin_of(prim2con(v, F.rho0(), sr.s_min + 0.01 * (sr.s_max - sr.s_min), ye0, std::acosh(1000.0), 0.0, 0.0));
    const Con2PrimSafeOut out = con2prim_safe(v, cin, F.opts, F.proj);
    CHECK(has(out.policy_flags, flag_pol_w_ceiled));
    CHECK(out.base.w == F.w_cap);
    CHECK((has(out.policy_flags, flag_pol_s_ceiled) || std::fabs(out.cons.tau - cin.tau) <= 1e-10 * cin.tau));
    CHECK_MESSAGE(F.violations(cin, out).empty(), join(F.violations(cin, out)));
    CHECK(F.cold_fixed(out));
  }
  // A superluminal momentum demand.
  {
    Con2PrimIn cin = g;
    cin.S_par = 1e30;
    const Con2PrimSafeOut out = con2prim_safe(v, cin, F.opts, F.proj);
    CHECK(has(out.policy_flags, flag_pol_w_ceiled));
    CHECK_MESSAGE(F.violations(cin, out).empty(), join(F.violations(cin, out)));
    CHECK(F.cold_fixed(out));
  }
  // Below rho_min: at rest at rho_min, the least mass added.
  {
    const double r = 0.5 * F.rho_min;
    const Con2PrimIn cin = cin_of(prim2con(v, r, v.srange(r, ye0).s_min, ye0, 0.3, 0.0, 0.0));
    const Con2PrimSafeOut out = con2prim_safe(v, cin, F.opts, F.proj);
    CHECK(has(out.policy_flags, flag_pol_rho_floored));
    CHECK(out.base.w == 0);
    CHECK(out.cons.D == F.rho_min);
    CHECK_MESSAGE(F.violations(cin, out).empty(), join(F.violations(cin, out)));
    CHECK(F.cold_fixed(out));
  }
  // Above rho_min but too fast for it: slowed down until rho = rho_min.
  {
    const SRange sr = v.srange(F.rho_min, ye0);
    const Con2PrimIn cin =
        cin_of(prim2con(v, 0.5 * F.rho_min, sr.s_min + 0.5 * (sr.s_max - sr.s_min), ye0, 2.0, 0.0, 0.0));
    const Con2PrimSafeOut out = con2prim_safe(v, cin, F.opts, F.proj);
    CHECK(has(out.policy_flags, flag_pol_rho_floored));
    CHECK(out.base.w == doctest::Approx(std::acosh(cin.D / F.rho_min)).epsilon(1e-12));
    CHECK(out.cons.D == doctest::Approx(cin.D).epsilon(1e-12));
    CHECK_MESSAGE(F.violations(cin, out).empty(), join(F.violations(cin, out)));
    CHECK(F.cold_fixed(out));
  }
  // Above rho_max: D lowered. Both the path decided by D alone and the one
  // through the diagnosis.
  {
    const SRange sr = v.srange(F.rho0(), ye0);
    const Con2PrimIn c = cin_of(prim2con(v, F.rho_max, 0.5 * (sr.s_min + sr.s_max), ye0, 0.0, 0.0, 0.0));
    const double fs[2] = {3.0, 1e3 * std::cosh(F.w_cap)};
    std::vector<Con2PrimIn> cases;
    for (double fct : fs) cases.push_back(Con2PrimIn{fct * c.D, c.tau, fct * c.D_Y, c.S_par, c.S_perp, c.B2});
    Con2PrimIn big = g;
    big.D = 1e30;
    big.D_Y = 0.35e30;
    cases.push_back(big);
    for (const Con2PrimIn &cin : cases) {
      const Con2PrimSafeOut out = con2prim_safe(v, cin, F.opts, F.proj);
      CHECK(has(out.policy_flags, flag_pol_rho_ceiled));
      CHECK(out.cons.D < cin.D);
      CHECK_MESSAGE(F.violations(cin, out).empty(), join(F.violations(cin, out)));
    }
  }
  // Ye outside the table: D_Y follows Ye*D, nothing else changes.
  {
    const double DYs[2] = {1.5 * v.y_hi * g.D, 0.0};
    const unsigned bits[2] = {flag_pol_ye_ceiled, flag_pol_ye_floored};
    const double ys[2] = {v.y_hi, v.y_lo};
    for (int k = 0; k < 2; ++k) {
      Con2PrimIn cin = g;
      cin.D_Y = DYs[k];
      const Con2PrimSafeOut out = con2prim_safe(v, cin, F.opts, F.proj);
      CHECK(out.policy_flags == bits[k]);
      CHECK(out.base.ye == ys[k]);
      CHECK(out.cons.D_Y == ys[k] * cin.D);
      CHECK(same_bits(out.cons.tau, cin.tau));
      CHECK_MESSAGE(F.violations(cin, out).empty(), join(F.violations(cin, out)));
      CHECK(F.cold_fixed(out));
    }
  }
}

TEST_CASE("continuity at D = rho_min") {
  const Fixture F;
  const double ye0 = 0.35;
  const SRange sr = F.v.srange(F.rho_min, ye0);
  const Con2PrimIn c =
      cin_of(prim2con(F.v, F.rho_min, sr.s_min + 0.5 * (sr.s_max - sr.s_min), ye0, 0.5, 0.0, 0.0));
  Con2PrimIn clo = c, chi = c;
  clo.D = F.rho_min * (1 - 1e-10);
  clo.D_Y = ye0 * clo.D;
  chi.D = F.rho_min * (1 + 1e-10);
  chi.D_Y = ye0 * chi.D;
  const Con2PrimSafeOut lo = con2prim_safe(F.v, clo, F.opts, F.proj);
  const Con2PrimSafeOut hi = con2prim_safe(F.v, chi, F.opts, F.proj);
  CHECK(has(lo.policy_flags, flag_pol_rho_floored));
  CHECK(has(hi.policy_flags, flag_pol_rho_floored));
  CHECK(lo.base.w == 0);
  CHECK(hi.base.w < 1e-4);
  CHECK(hi.cons.tau == doctest::Approx(lo.cons.tau).epsilon(1e-6));
  CHECK(hi.base.s == doctest::Approx(lo.base.s).epsilon(1e-6));
  CHECK(Smag(hi.cons.S_par, hi.cons.S_perp) < 1e-4 * Smag(c.S_par, c.S_perp));
}

TEST_CASE("random invalid states") {
  // Valid states pushed off in D, tau, S and Ye by up to four decades each.
  const Fixture F;
  std::mt19937 rng(23);
  std::uniform_real_distribution<double> U(0, 1);
  int nbad = 0, nfalse = 0, nsplit = 0, ndone = 0;
  unsigned seen = 0u;
  const int n = static_cast<int>(eeos_n(3000, 300));
  for (int i = 0; i < n; ++i) {
    const Con2PrimIn c = F.valid_state(rng, 6.0);
    const int k = 1 + static_cast<int>(6 * U(rng));
    auto r = [&]() { return std::pow(10.0, -4 + 8 * U(rng)); };
    const double fD = (k == 3 || k == 5 || k == 6) ? r() : 1.0;
    const double ft = (k == 1 || k == 5 || k == 6) ? r() : 1.0;
    const double fS = (k == 2 || k == 6) ? r() : 1.0;
    const double fY = k == 4 ? 0.5 + U(rng) : 1.0;
    const Con2PrimIn cin{fD * c.D, ft * c.tau, fY * fD * c.D_Y, fS * c.S_par, fS * c.S_perp, c.B2};
    const Con2PrimSafeOut out = con2prim_safe(F.v, cin, F.opts, F.proj);
    seen |= out.policy_flags;
    Con2PrimSafeStage st;
    const Con2PrimSafeOut first = con2prim_safe_start(F.v, cin, F.opts, F.proj, st);
    nsplit += !same_safe(con2prim_safe_finish(F.v, cin, F.opts, F.proj, st), out) ||
              (is_done(st) && !same_safe(first, out));
    ndone += is_done(st);
    const std::vector<std::string> bad = F.violations(cin, out);
    if (!bad.empty()) {
      ++nbad;
      if (nbad <= 5) MESSAGE("violated: flags=" << out.policy_flags << " " << join(bad));
    }
    nfalse += (check_con_state(F.v, cin, F.proj, true) & ~out.policy_flags) != 0u;
  }
  CHECK(nbad == 0);
  CHECK(nfalse == 0);
  CHECK(nsplit == 0);
  CHECK(ndone > 0);
  CHECK(ndone < n);
  for (unsigned bit : {flag_pol_rho_floored, flag_pol_rho_ceiled, flag_pol_ye_floored, flag_pol_ye_ceiled,
                       flag_pol_s_floored, flag_pol_s_ceiled, flag_pol_w_ceiled}) {
    CHECK(has(seen, bit));
  }
  CHECK(!has(seen, flag_pol_atmosphere));
}

TEST_CASE("options and inputs beyond the documented range (2.0.0 review B2, B3, D4)") {
  const Fixture F;
  // rho_max above the box and w_cap above the solver's w_max are clamped:
  // con2prim never searches there, so a state projected there would not solve
  // again.
  ProjectionOptions wide = F.proj;
  wide.rho_max = 10 * std::pow(10.0, F.v.x_hi);
  wide.w_cap = 14;
  CHECK(detail::proj_rho_max(F.v, wide) == std::pow(10.0, F.v.x_hi));
  CHECK(detail::proj_w_cap(wide) == F.opts.w_max);
  std::mt19937 rng(29);
  std::uniform_real_distribution<double> U(0, 1);
  int nbad = 0, nneg = 0, ninf = 0;
  const double inf = std::numeric_limits<double>::infinity();
  const int n = static_cast<int>(eeos_n(1000, 150));
  for (int i = 0; i < n; ++i) {
    const Con2PrimIn c = F.valid_state(rng, 8.0);
    const int k = 1 + static_cast<int>(6 * U(rng));
    auto r = [&]() { return std::pow(10.0, -4 + 8 * U(rng)); };
    const double fD = (k == 3 || k == 5 || k == 6) ? r() : 1.0;
    const double ft = (k == 1 || k == 5 || k == 6) ? r() : 1.0;
    const double fS = (k == 2 || k == 6) ? r() : 1.0;
    const Con2PrimIn cin{fD * c.D, ft * c.tau, fD * c.D_Y, fS * c.S_par, fS * c.S_perp, c.B2};
    const Con2PrimSafeOut out = con2prim_safe(F.v, cin, F.opts, wide);
    nbad += !policy_violations(F.v, wide, F.opts, cin, out).empty();
    // A negative S_perp is read as its magnitude: the same primitives and flags.
    Con2PrimIn neg = cin;
    neg.S_perp = -cin.S_perp;
    const Con2PrimSafeOut on = con2prim_safe(F.v, neg, F.opts, F.proj);
    const Con2PrimSafeOut op = con2prim_safe(F.v, cin, F.opts, F.proj);
    nneg += !(same_bits(on.base.rho, op.base.rho) && same_bits(on.base.s, op.base.s) &&
              same_bits(on.base.w, op.base.w) && on.policy_flags == op.policy_flags);
    // Non-finite guesses count as missing: the cold path, bit for bit.
    ninf += !same_safe(con2prim_safe(F.v, cin, F.opts, F.proj, inf, -inf, inf), op);
  }
  CHECK(nbad == 0);
  CHECK(nneg == 0);
  CHECK(ninf == 0);
}

TEST_CASE("non-finite input") {
  const Fixture F;
  const PrimState fx = detail::fixed_state(F.v, F.proj);
  CHECK(check_prim_state(F.v, fx, F.proj) == 0u);
  CHECK(fx.s == F.v.srange(fx.rho, fx.ye).s_min);
  const Con2PrimIn g = F.g();
  std::vector<Con2PrimIn> cases(5, g);
  cases[0].tau = nan();
  cases[1].S_par = INFINITY;
  cases[2].D = nan();
  cases[3].D = -1.0;
  cases[4].B2 = -1.0;
  for (const Con2PrimIn &cin : cases) {
    const Con2PrimSafeOut out = con2prim_safe(F.v, cin, F.opts, F.proj);
    Con2PrimSafeStage st;
    con2prim_safe_start(F.v, cin, F.opts, F.proj, st);
    CHECK(!is_done(st));
    CHECK(same_safe(con2prim_safe_finish(F.v, cin, F.opts, F.proj, st), out));
    CHECK(out.policy_flags == flag_pol_nonfinite);
    CHECK(!out.solved);
    CHECK(out.base.rho == fx.rho);
    CHECK(out.base.s == fx.s);
    CHECK(out.base.ye == fx.ye);
    CHECK(out.base.w == fx.w);
    CHECK_MESSAGE(F.violations(cin, out).empty(), join(F.violations(cin, out)));
  }
}

TEST_CASE("NOT_CONVERGED") {
  // A solver starved of iterations fails on a valid state; the diagnosis then
  // finds it inside the range, so there is nothing to project onto.
  const Fixture F;
  Con2PrimOptions starved;
  starved.max_iter_newton = 0;
  starved.max_iter_1d = 1;
  starved.seed_passes = 1;
  std::mt19937 rng(41);
  int n = 0;
  for (int i = 0; i < 50; ++i) {
    const Con2PrimIn cin = F.valid_state(rng);
    const Con2PrimOut base = con2prim(F.v, cin, starved);
    if (base.result == C2PResult::converged_newton || base.result == C2PResult::converged_fallback) continue;
    const Con2PrimSafeOut out = con2prim_safe(F.v, cin, starved, F.proj);
    if (!has(out.policy_flags, flag_pol_not_converged)) continue;
    ++n;
    const PrimState fx = detail::fixed_state(F.v, F.proj, cin.D_Y / cin.D);
    CHECK(out.policy_flags == flag_pol_not_converged);
    CHECK(out.solved);
    CHECK(out.base.rho == fx.rho);
    CHECK(out.base.s == fx.s);
    CHECK(out.base.ye == fx.ye);
    CHECK(out.base.w == fx.w);
    CHECK(out.base.result == base.result);
    Con2PrimIn hi = cin;
    hi.D_Y = 1.5 * F.v.y_hi * cin.D;
    const Con2PrimSafeOut o2 = con2prim_safe(F.v, hi, starved, F.proj);
    if (has(o2.policy_flags, flag_pol_not_converged)) {
      CHECK(o2.policy_flags == (flag_pol_not_converged | flag_pol_ye_ceiled));
      CHECK(o2.base.ye == F.v.y_hi);
    }
  }
  CHECK(n > 0);
}

TEST_CASE("check_con_state") {
  const Fixture F;
  const Con2PrimIn g = F.g();
  CHECK(check_con_state(F.v, g, F.proj) == 0u);
  Con2PrimIn c = g;
  c.tau = nan();
  CHECK(check_con_state(F.v, c, F.proj) == flag_pol_nonfinite);
  c = g;
  c.D = 0.5 * F.rho_min;
  c.D_Y = 0.5 * 0.35 * F.rho_min;
  CHECK(check_con_state(F.v, c, F.proj) == flag_pol_rho_floored);
  c = g;
  c.D = 1e30;
  c.D_Y = 0.35e30;
  CHECK(check_con_state(F.v, c, F.proj) == flag_pol_rho_ceiled);
  c = g;
  c.D_Y = 0.0;
  CHECK(check_con_state(F.v, c, F.proj) == flag_pol_ye_floored);
  c = g;
  c.tau *= 1e-10;
  CHECK(check_con_state(F.v, c, F.proj) == 0u);
  CHECK(check_con_state(F.v, c, F.proj, true) == flag_pol_s_floored);
}

TEST_CASE("apply_policy") {
  const Fixture F;
  const EntropyEOSView &v = F.v;
  const Con2PrimIn g = F.g();
  const double ye0 = 0.35;
  auto level2 = [&](const Con2PrimIn &cin, const PolicyOptions &p) {
    return apply_policy(v, cin, con2prim_safe(v, cin, F.opts, F.proj), F.proj, p);
  };
  // A valid state, and a projection that needs no physics, pass through.
  {
    const Con2PrimSafeOut out = con2prim_safe(v, g, F.opts, F.proj);
    CHECK(same_safe(apply_policy(v, g, out, F.proj, F.pol), out));
    Con2PrimIn cin = g;
    cin.tau *= 1e-10;
    const Con2PrimSafeOut o2 = con2prim_safe(v, cin, F.opts, F.proj);
    CHECK(same_safe(apply_policy(v, cin, o2, F.proj, F.pol), o2));
  }
  // The atmosphere, with level 1's bits saying why.
  const double r = 0.5 * F.rho_min;
  const Con2PrimIn thin = cin_of(prim2con(v, r, v.srange(r, ye0).s_min, ye0, 0.3, 0.0, 0.0));
  Con2PrimIn bad = g;
  bad.tau = nan();
  Con2PrimIn near = g;
  near.D = 1.005 * F.rho_min;
  near.D_Y = 1.005 * ye0 * F.rho_min;
  const Con2PrimIn cases[3] = {thin, bad, near};
  const unsigned whys[3] = {flag_pol_rho_floored, flag_pol_nonfinite, 0u};
  for (int k = 0; k < 3; ++k) {
    const Con2PrimSafeOut out = level2(cases[k], F.pol);
    CHECK(has(out.policy_flags, flag_pol_atmosphere));
    CHECK((out.policy_flags & whys[k]) == whys[k]);
    CHECK(out.base.rho == F.rho_min);
    CHECK(out.base.w == 0);
    CHECK(out.base.s == v.srange(F.rho_min, out.base.ye).s_min);
    CHECK(check_prim_state(v, PrimState{out.base.rho, out.base.s, out.base.ye, out.base.w}, F.proj) == 0u);
  }
  CHECK(level2(thin, F.pol).base.ye == doctest::Approx(ye0));
  const SRange sr = v.srange(F.rho_min, 0.3);
  PolicyOptions p2;
  p2.s_atm = 0.5 * (sr.s_min + sr.s_max);
  p2.ye_atm = 0.3;
  const Con2PrimSafeOut o3 = level2(thin, p2);
  CHECK(o3.base.ye == 0.3);
  CHECK(o3.base.s == 0.5 * (sr.s_min + sr.s_max));

  // Collapse goes to the atmosphere only when asked to.
  Con2PrimIn col = g;
  col.D = 1e30;
  col.D_Y = 0.35e30;
  CHECK(!has(level2(col, F.pol).policy_flags, flag_pol_atmosphere));
  PolicyOptions pc;
  pc.collapse_to_atmosphere = true;
  const Con2PrimSafeOut o4 = level2(col, pc);
  CHECK(has(o4.policy_flags, flag_pol_atmosphere));
  CHECK(has(o4.policy_flags, flag_pol_rho_ceiled));
}

TEST_CASE("policy_decides and policy_atmosphere") {
  // Where the policy discards every level-1 output, the pair gives
  // apply_policy's state without the solve, bit for bit.
  const Fixture F;
  const EntropyEOSView &v = F.v;
  for (double trigger : {10.0, 1.01}) {
    const ProjectionOptions proj = default_projection(v, 100 * std::pow(10.0, v.x_lo));
    PolicyOptions pol;
    pol.atm_trigger = trigger;
    const double rho_min = detail::proj_rho_min(v, proj);
    const double lo = rho_min * (1 - kFaceSlack), hi = detail::pol_atm_trigger(pol) * rho_min;
    std::mt19937 rng(trigger > 2 ? 61 : 63);
    std::uniform_real_distribution<double> U(0, 1);
    int decides = 0, state = 0, yes = 0, no = 0;
    for (int k = 1; k <= static_cast<int>(eeos_n(600, 120)); ++k) {
      const double rho = std::pow(10.0, v.x_lo + (v.x_hi - v.x_lo) * U(rng));
      const double ye = v.y_lo + (v.y_hi - v.y_lo) * U(rng);
      const SRange sr = v.srange(rho, ye);
      const double s = sr.s_min + (sr.s_max - sr.s_min) * U(rng);
      const double h = v.evaluate(rho, s, ye, nan()).h;
      const double B2 = U(rng) < 0.3 ? 0.0 : std::pow(10.0, -3 + 4 * U(rng)) * rho * h;
      const Prim2ConOut c = prim2con(v, rho, s, ye, 2 * U(rng), B2, 2 * U(rng) - 1);
      const double edge = U(rng) < 0.5 ? lo : hi;
      double D;
      if (k % 3 == 0) {
        D = std::exp(std::log(lo / 3) + U(rng) * std::log(9 * hi / lo));
      } else if (k % 3 == 1) {
        D = edge;
      } else {
        D = edge;
        const int steps = 1 + static_cast<int>(3 * U(rng));
        const bool up = U(rng) < 0.5;
        for (int j = 0; j < steps; ++j) D = std::nextafter(D, up ? INFINITY : 0.0);
      }
      const double f = D / c.D;
      const double ye_in = U(rng) < 0.2 ? v.y_lo + (v.y_hi - v.y_lo) * (3 * U(rng) - 1) : ye;
      const double tfac[3] = {1, 1e-3, 1e3};
      const Con2PrimIn cin{D, c.tau * f * tfac[static_cast<int>(3 * U(rng)) % 3], ye_in * D, c.S_par * f,
                           c.S_perp * f, c.B2 * f};
      const Con2PrimSafeOut ref = apply_policy(v, cin, con2prim_safe(v, cin, F.opts, proj), proj, pol);
      const bool dec = policy_decides(v, cin, proj, pol);
      dec ? ++yes : ++no;
      if (dec != (ref.solved && !(cin.D >= detail::pol_atm_trigger(pol) * rho_min))) ++decides;
      if (!dec) continue;
      const Con2PrimSafeOut out = policy_atmosphere(v, cin, proj, pol);
      const Con2PrimOut &a = out.base, &b = ref.base;
      const bool same = same_bits(a.rho, b.rho) && same_bits(a.s, b.s) && same_bits(a.ye, b.ye) &&
                        same_bits(a.w, b.w) && same_bits(a.W, b.W) && same_bits(a.v_par, b.v_par) &&
                        same_bits(a.v_perp, b.v_perp) && same_point(a.eos, b.eos) && a.flags == b.flags &&
                        same_bits(out.cons.D, ref.cons.D) && same_bits(out.cons.tau, ref.cons.tau) &&
                        same_bits(out.cons.D_Y, ref.cons.D_Y) && same_bits(out.cons.S_par, ref.cons.S_par) &&
                        same_bits(out.cons.S_perp, ref.cons.S_perp) && same_bits(out.cons.B2, ref.cons.B2) &&
                        out.policy_flags == (flag_pol_atmosphere | (ref.policy_flags & flag_pol_ye_clamped)) &&
                        a.result == C2PResult::converged_newton && a.iters_newton == 0 && a.iters_fallback == 0 &&
                        !out.solved;
      if (!same) ++state;
    }
    CHECK(decides == 0);
    CHECK(state == 0);
    CHECK(yes > static_cast<int>(eeos_n(50, 10)));
    CHECK(no > static_cast<int>(eeos_n(50, 10)));
  }

  // Never for an input level 1 does not solve, and never a throw.
  PolicyOptions p10;
  p10.atm_trigger = 10;
  const double D = 2 * F.rho_min;
  const Con2PrimIn good{D, 1e-3 * D, 0.3 * D, 0.0, 0.0, 0.0};
  CHECK(policy_decides(v, good, F.proj, p10));
  CHECK(policy_atmosphere(v, good, F.proj, p10).policy_flags == flag_pol_atmosphere);
  const Con2PrimIn bads[6] = {{nan(), 1e-3 * D, 0.3 * D, 0, 0, 0}, {0, 0, 0, 0, 0, 0},
                              {-D, 1e-3 * D, 0.3 * D, 0, 0, 0},    {D, 1e-3 * D, 0.3 * D, 0, 0, -1.0},
                              {D, INFINITY, 0.3 * D, 0, 0, 0},     {0.5 * F.rho_min, 1e-3 * D, 0.3 * D, 0, 0, 0}};
  for (const Con2PrimIn &b : bads) {
    CHECK(!policy_decides(v, b, F.proj, p10));
    policy_atmosphere(v, b, F.proj, p10);
  }
  PolicyOptions huge;
  huge.atm_trigger = 1e30;
  const double Dc = 2 * F.rho_max * std::cosh(F.w_cap);
  CHECK(!policy_decides(v, Con2PrimIn{Dc, 1e-3 * Dc, 0.3 * Dc, 0, 0, 0}, F.proj, huge));
}

TEST_CASE("primitive states") {
  const Fixture F;
  const EntropyEOSView &v = F.v;
  std::mt19937 rng(31);
  std::uniform_real_distribution<double> U(0, 1);
  for (int i = 0; i < 200; ++i) {
    const double rho = std::pow(10.0, v.x_lo - 1 + (v.x_hi - v.x_lo + 2) * U(rng));
    const double ye = v.y_lo - 0.05 + (v.y_hi - v.y_lo + 0.1) * U(rng);
    const SRange sr = v.srange(std::min(std::max(rho, std::pow(10.0, v.x_lo)), std::pow(10.0, v.x_hi)),
                               std::min(std::max(ye, v.y_lo), v.y_hi));
    const double s = sr.s_min - 1 + (sr.s_max - sr.s_min + 2) * U(rng);
    const PrimState ps{rho, s, ye, 7 * U(rng)};
    const unsigned flags = check_prim_state(v, ps, F.proj);
    unsigned flags2, flags3;
    const PrimState ps2 = project_prim_state(v, ps, F.proj, flags2);
    CHECK(flags == flags2);
    CHECK(check_prim_state(v, ps2, F.proj) == 0u);
    CHECK(inside_window(v, ps2.rho, ps2.s, ps2.ye));
    const PrimState ps3 = project_prim_state(v, ps2, F.proj, flags3);
    CHECK(flags3 == 0u);
    CHECK((same_bits(ps3.rho, ps2.rho) && same_bits(ps3.s, ps2.s) && same_bits(ps3.ye, ps2.ye) &&
           same_bits(ps3.w, ps2.w)));
  }
  const double rm = std::pow(10.0, 0.5 * (v.x_lo + v.x_hi));
  const SRange srm = v.srange(rm, 0.35);
  const double sm = 0.5 * (srm.s_min + srm.s_max);
  auto chk = [&](double r, double s, double y, double w) { return check_prim_state(v, PrimState{r, s, y, w}, F.proj); };
  CHECK(chk(rm, sm, 0.35, 0.5) == 0u);
  CHECK((chk(rm * 1e9, sm, 0.35, 0.5) & flag_pol_rho_clamped) == flag_pol_rho_ceiled);
  CHECK((chk(0.5 * F.rho_min, sm, 0.35, 0.5) & flag_pol_rho_clamped) == flag_pol_rho_floored);
  CHECK((chk(rm, sm, v.y_hi + 0.2, 0.5) & flag_pol_ye_clamped) == flag_pol_ye_ceiled);
  CHECK((chk(rm, sm, v.y_lo - 0.2, 0.5) & flag_pol_ye_clamped) == flag_pol_ye_floored);
  CHECK(chk(rm, srm.s_min - 5, 0.35, 0.5) == flag_pol_s_floored);
  CHECK(chk(rm, srm.s_max + 5, 0.35, 0.5) == flag_pol_s_ceiled);
  CHECK(chk(rm, sm, 0.35, 99.0) == flag_pol_w_ceiled);
  CHECK(chk(nan(), sm, 0.35, 0.5) == flag_pol_nonfinite);
  CHECK(chk(0.0, sm, 0.35, 0.5) == flag_pol_nonfinite);
  CHECK(chk(rm, sm, 0.35, -0.1) == flag_pol_nonfinite);
}

TEST_CASE("inside_window") {
  const Fixture F;
  const EntropyEOSView &v = F.v;
  const double rm = std::pow(10.0, 0.5 * (v.x_lo + v.x_hi));
  const SRange srm = v.srange(rm, 0.35);
  const double slack = kFaceSlack * (srm.s_max - srm.s_min);
  const double sm = 0.5 * (srm.s_min + srm.s_max);
  const ProjectionOptions open{std::numeric_limits<double>::min(), std::numeric_limits<double>::max(),
                               std::numeric_limits<double>::max()};
  std::mt19937 rng(37);
  std::uniform_real_distribution<double> U(0, 1);
  for (int i = 0; i < 500; ++i) {
    const double rho = std::pow(10.0, v.x_lo - 1 + (v.x_hi - v.x_lo + 2) * U(rng));
    const double ye = v.y_lo - 0.05 + (v.y_hi - v.y_lo + 0.1) * U(rng);
    const SRange sr = v.srange(rho, ye);
    const double width = sr.s_max - sr.s_min;
    const double s = U(rng) < 0.5 ? sr.s_min - 1 + (width + 2) * U(rng)
                                  : (U(rng) < 0.5 ? sr.s_min : sr.s_max) + (4 * U(rng) - 2) * kFaceSlack * width;
    // inside_window() does not test rho; the open range's rho_max is clamped to
    // the box top (proj_rho_max()), so the density flags are masked out here.
    CHECK(inside_window(v, rho, s, ye) ==
          ((check_prim_state(v, PrimState{rho, s, ye, 0.0}, open) & ~flag_pol_rho_clamped) == 0u));
  }
  CHECK(inside_window(v, rm, sm, 0.35));
  CHECK(inside_window(v, rm, srm.s_min - slack / 2, 0.35));
  CHECK(!inside_window(v, rm, srm.s_min - 2 * slack, 0.35));
  CHECK(inside_window(v, rm, srm.s_max + slack / 2, 0.35));
  CHECK(!inside_window(v, rm, srm.s_max + 2 * slack, 0.35));
  const double y_in[2] = {std::nextafter(v.y_hi, 1.0), std::nextafter(v.y_lo, 0.0)};
  const double y_out[2] = {std::nextafter(y_in[0], 1.0), std::nextafter(y_in[1], 0.0)};
  for (int k = 0; k < 2; ++k) {
    const SRange sr = v.srange(rm, y_in[k]);
    const double s = 0.5 * (sr.s_min + sr.s_max);
    CHECK(inside_window(v, rm, s, y_in[k]));
    CHECK(!inside_window(v, rm, s, y_out[k]));
  }
  for (double rho : {1e-3 * F.rho_min, 1e3 * F.rho_max}) {
    const SRange sr = v.srange(rho, 0.35);
    CHECK(inside_window(v, rho, 0.5 * (sr.s_min + sr.s_max), 0.35));
  }
  CHECK(!inside_window(v, nan(), sm, 0.35));
  CHECK(!inside_window(v, INFINITY, sm, 0.35));
  CHECK(!inside_window(v, 0.0, sm, 0.35));
  CHECK(!inside_window(v, -rm, sm, 0.35));
  CHECK(!inside_window(v, rm, nan(), 0.35));
  CHECK(!inside_window(v, rm, INFINITY, 0.35));
  CHECK(!inside_window(v, rm, sm, nan()));
  // A state within the slack of an s face comes back from con2prim_safe
  // unflagged and outside the exact window, and passes.
  for (int k = 0; k < 2; ++k) {
    const double s0 = k == 0 ? srm.s_min - slack / 2 : srm.s_max + slack / 2;
    const Con2PrimSafeOut out = con2prim_safe(v, cin_of(prim2con(v, rm, s0, 0.35, 0.4, 0.0, 1.0)), F.opts, F.proj);
    CHECK(out.policy_flags == 0u);
    CHECK((k == 0 ? out.base.s < srm.s_min : out.base.s > srm.s_max));
    CHECK(inside_window(v, out.base.rho, out.base.s, out.base.ye));
  }
}

TEST_CASE("analytic EOSs: projection") {
  const AnalyticBounds gb{1.0, 20.0, 1e-10, 1e-2};
  const IdealGasEOS ig = make_ideal_gas_eos(2.0, 100.0, 5.0, gb);
  const double x_lo = ig.logrho_lo(), x_hi = ig.logrho_hi();
  const double rho_min = std::pow(10.0, x_lo + 1);
  const ProjectionOptions proj = default_projection(ig, rho_min);
  const Con2PrimOptions opts;
  const double rho = std::pow(10.0, 0.5 * (x_lo + x_hi));
  const SRange sr = ig.srange(rho, 0.5);
  const Con2PrimIn g = cin_of(prim2con(ig, rho, 0.5 * (sr.s_min + sr.s_max), 0.5, 0.8, 0.0, 0.0));
  std::vector<std::pair<Con2PrimIn, unsigned>> cases;
  Con2PrimIn c = g;
  c.tau = nan();
  cases.push_back({c, flag_pol_nonfinite});
  cases.push_back({Con2PrimIn{rho_min * 1e-3, g.tau * 1e-20, 0, 0, 0, 0}, flag_pol_rho_floored});
  c = g;
  c.tau *= 1e-10;
  cases.push_back({c, flag_pol_s_floored});
  c = g;
  c.tau *= 1e6;
  cases.push_back({c, flag_pol_s_ceiled});
  c = g;
  c.S_par = 1e30;
  c.S_perp = 0;
  cases.push_back({c, flag_pol_w_ceiled});
  c = g;
  c.D = 1e30;
  c.D_Y = 0.5e30;
  cases.push_back({c, flag_pol_rho_ceiled});
  for (const auto &kv : cases) {
    const Con2PrimSafeOut out = con2prim_safe(ig, kv.first, opts, proj);
    CHECK((out.policy_flags & kv.second) == kv.second);
    const std::vector<std::string> bad = policy_violations(ig, proj, opts, kv.first, out);
    CHECK_MESSAGE(bad.empty(), join(bad));
  }
  // A downstream state the projection puts on the rho_min face: the Newton
  // and the fallback both run, and the scan finds no bracket.
  const ProjectionOptions p2 = default_projection(ig, 1e-10);
  const double D = 5e-10;
  const Con2PrimIn cin{D, 1e-9 - 5e-13, D / 2, 0.0, 1e-8, 0.0};
  Con2PrimSafeStage st;
  con2prim_safe_start(ig, cin, opts, p2, st);
  CHECK(!is_done(st));
  const Con2PrimSafeOut out = con2prim_safe(ig, cin, opts, p2);
  CHECK(out.base.result == C2PResult::failed_no_bracket);
  CHECK(out.policy_flags == (flag_pol_rho_floored | flag_pol_s_floored));
}

TEST_CASE("real tables: valid states untouched, random invalid states projected (guarded)") {
  struct T {
    const char *file;
    double m_B;
  };
  const T tables[] = {{"tables/LS220_234r_136t_50y_analmu_20091212_SVNr26_repaired.h5", 0},
                      {"tables/Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817_repaired.h5", 0}};
  for (const T &t : tables) {
    std::ifstream f(t.file);
    if (!f.good() || eeos_skip_big_table(t.file)) {
      MESSAGE("skipping " << std::string(t.file));
      continue;
    }
    BuildOptions bo;
    const EntropyEOS eos = build_entropy_eos(read_stellarcollapse(t.file), bo);
    const EntropyEOSView v = eos.view();
    const Con2PrimOptions opts;
    const ProjectionOptions proj = default_projection(v, 10 * std::pow(10.0, v.x_lo));
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> U(0, 1);
    int nbad = 0;
    const int n = static_cast<int>(eeos_n(1000, 100));
    for (int i = 0; i < n; ++i) {
      const double rho = std::pow(10.0, v.x_lo + (v.x_hi - v.x_lo) * (0.05 + 0.9 * U(rng)));
      const double ye = v.y_lo + (v.y_hi - v.y_lo) * (0.05 + 0.9 * U(rng));
      const SRange sr = v.srange(rho, ye);
      const double s = sr.s_min + (0.05 + 0.9 * U(rng)) * (sr.s_max - sr.s_min);
      const Con2PrimIn c = cin_of(prim2con(v, rho, s, ye, 3 * U(rng), 0.0, 0.0));
      const int k = static_cast<int>(4 * U(rng));
      const double r = std::pow(10.0, -4 + 8 * U(rng));
      const Con2PrimIn cin{k == 0 ? r * c.D : c.D, k == 1 ? r * c.tau : c.tau, k == 0 ? r * c.D_Y : c.D_Y,
                           k == 2 ? r * c.S_par : c.S_par, k == 2 ? r * c.S_perp : c.S_perp, c.B2};
      const Con2PrimSafeOut out = con2prim_safe(v, cin, opts, proj);
      if (!policy_violations(v, proj, opts, cin, out).empty()) ++nbad;
    }
    MESSAGE(std::string(t.file) << ": " << nbad << " of " << n << " projections violate the contract");
    // The contract holds where the inner root is unique; the real tables'
    // acausal corners (CODE.md "Where the answer is not unique") allow a few.
    CHECK(nbad <= n / 100);
  }
}
