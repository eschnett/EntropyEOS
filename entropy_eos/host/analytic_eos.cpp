// entropy_eos/host/analytic_eos.cpp -- see analytic_eos.hpp.

#include "entropy_eos/host/analytic_eos.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace eeos {

namespace {

void require(bool cond, const std::string &msg) {
  if (!cond) throw std::invalid_argument(msg);
}

bool finite(double v) { return std::isfinite(v); }

AnalyticBox make_box(const AnalyticBounds &b) {
  require(finite(b.s_min) && finite(b.s_max) && finite(b.rho_min) && finite(b.rho_max) && finite(b.ye_min) &&
              finite(b.ye_max),
          "analytic EOS: the bounds must be finite");
  require(0 < b.s_min && b.s_min < b.s_max, "analytic EOS: s_window must satisfy 0 < s_min < s_max");
  require(0 < b.rho_min && b.rho_min < b.rho_max, "analytic EOS: rho_bounds must satisfy 0 < rho_min < rho_max");
  require(b.ye_min <= b.ye_max, "analytic EOS: ye_bounds must satisfy ye_min <= ye_max");
  const double d = (b.s_max - b.s_min) / 10;
  AnalyticBox box;
  box.rho_lo = b.rho_min;
  box.rho_hi = b.rho_max;
  box.x_lo = std::log10(b.rho_min);
  box.x_hi = std::log10(b.rho_max);
  box.y_lo = b.ye_min;
  box.y_hi = b.ye_max;
  box.s_min = b.s_min;
  box.s_max = b.s_max;
  box.s_ext_lo = std::max(b.s_min - d, b.s_min / 2);
  box.s_ext_hi = b.s_max + d;
  return box;
}

// Causality on a log-spaced density grid at both ends of the entropy window,
// plus both sides of every break. For the ideal gas cs2 rises monotonically
// with U, so the grid's corner (rho_max, s_max) makes this exact.
template <class EOS> void check_causal(const EOS &eos, const std::vector<double> &extra_rho) {
  const AnalyticBox &b = eos.box;
  std::vector<double> rhos;
  for (int i = 0; i < 64; ++i) rhos.push_back(std::pow(10.0, b.x_lo + (b.x_hi - b.x_lo) * i / 63.0));
  rhos.push_back(b.rho_lo);
  rhos.push_back(b.rho_hi);
  for (double r : extra_rho) {
    if (b.rho_lo <= r && r <= b.rho_hi) {
      rhos.push_back(std::nextafter(r, 0.0));
      rhos.push_back(r);
    }
  }
  for (double r : rhos) {
    for (double s : {b.s_min, b.s_max}) {
      const double cs2 = eos.evaluate(r, s, b.y_lo, nan_real()).cs2;
      if (!(cs2 < 1)) {
        std::ostringstream os;
        os << "analytic EOS: acausal on its box: cs2 = " << cs2 << " at rho = " << r << ", s = " << s;
        throw std::invalid_argument(os.str());
      }
    }
  }
}

} // namespace

IdealGasEOS make_ideal_gas_eos(double Gamma, double K_ref, double s_ref, const AnalyticBounds &bounds) {
  require(finite(Gamma) && finite(K_ref) && finite(s_ref), "IdealGasEOS: Gamma, K_ref and s_ref must be finite");
  require(Gamma > 1, "IdealGasEOS: Gamma must exceed 1");
  require(K_ref > 0, "IdealGasEOS: K_ref must be positive");
  IdealGasEOS eos;
  eos.box = make_box(bounds);
  eos.Gamma = Gamma;
  eos.log_K_ref = std::log(K_ref);
  eos.s_ref = s_ref;
  check_causal(eos, {});
  return eos;
}

double polytropic_entropy(const IdealGasEOS &eos, double K) {
  require(K > 0, "polytropic_entropy: K must be positive");
  return eos.s_ref + (std::log(K) - eos.log_K_ref) / (eos.Gamma - 1);
}

GPPConstants gpp_constants(const std::vector<double> &rho_breaks, double K0, const std::vector<double> &Gammas) {
  const std::size_t N = Gammas.size();
  GPPConstants c;
  double K = K0, Lambda = 0, a = 0;
  c.rho_lo.push_back(0.0);
  c.K.push_back(K);
  c.Gamma.push_back(Gammas[0]);
  c.Lambda.push_back(Lambda);
  c.a.push_back(a);
  for (std::size_t i = 0; i + 1 < N; ++i) {
    const double rb = rho_breaks[i], g = Gammas[i], G = Gammas[i + 1];
    const double P = K * std::pow(rb, g);                     // the polytropic part of p at the break
    Lambda += (1 - g / G) * P;                                // p continuous
    a += g * (G - g) / ((G - 1) * (g - 1)) * P / rb;          // eps continuous
    K *= (g / G) * std::pow(rb, g - G);                       // dp/drho continuous
    c.rho_lo.push_back(rb);
    c.K.push_back(K);
    c.Gamma.push_back(G);
    c.Lambda.push_back(Lambda);
    c.a.push_back(a);
  }
  return c;
}

GPPConstants gpp_constants(const HybridEOS &eos) {
  GPPConstants c;
  for (int i = 0; i < eos.n_pieces; ++i) {
    const GPPPiece &q = eos.pieces[i];
    c.rho_lo.push_back(q.rho_lo);
    c.K.push_back(q.c / std::pow(q.rho_bar, q.Gamma - 1));
    c.Gamma.push_back(q.Gamma);
    c.Lambda.push_back(q.Lambda);
    c.a.push_back(q.a);
  }
  return c;
}

HybridEOS make_hybrid_eos(const std::vector<double> &rho_breaks, double K0, const std::vector<double> &Gammas,
                          double Gamma_th, double K_th_ref, double s_ref, const AnalyticBounds &bounds) {
  const std::size_t N = Gammas.size();
  require(N >= 1 && N <= static_cast<std::size_t>(kHybridMaxPieces),
          "HybridEOS: Gammas must have 1 to kHybridMaxPieces entries");
  require(rho_breaks.size() + 1 == N, "HybridEOS: rho_breaks must have one entry fewer than Gammas");
  bool all_finite = finite(K0) && finite(Gamma_th) && finite(K_th_ref) && finite(s_ref);
  for (double g : Gammas) all_finite = all_finite && finite(g);
  for (double r : rho_breaks) all_finite = all_finite && finite(r);
  require(all_finite, "HybridEOS: every parameter must be finite");
  require(K0 > 0, "HybridEOS: K0 must be positive");
  require(Gammas[0] > 1, "HybridEOS: the first exponent must exceed 1 so that eps_cold(0) = 0");
  for (double g : Gammas) require(g != 0 && g != 1, "HybridEOS: no exponent may be 0 or 1");
  require(Gamma_th > 1, "HybridEOS: Gamma_th must exceed 1");
  require(K_th_ref > 0, "HybridEOS: K_th_ref must be positive");
  for (std::size_t i = 0; i < rho_breaks.size(); ++i) {
    require(rho_breaks[i] > 0 && (i == 0 || rho_breaks[i] > rho_breaks[i - 1]),
            "HybridEOS: rho_breaks must be positive and strictly increasing");
  }
  HybridEOS eos;
  eos.box = make_box(bounds);
  const GPPConstants g = gpp_constants(rho_breaks, K0, Gammas);
  eos.n_pieces = static_cast<int>(N);
  for (int i = 0; i < kHybridMaxPieces; ++i) eos.pieces[i] = GPPPiece{0, 1, 0, 2, 0, 0};
  for (std::size_t i = 0; i < N; ++i) {
    // Scale each piece to a density where it is evaluated: its own lower
    // break, or for the first piece the first break (or the box's top).
    const double rho_bar = i > 0 ? g.rho_lo[i] : (N > 1 ? g.rho_lo[1] : eos.box.rho_hi);
    eos.pieces[i] =
        GPPPiece{g.rho_lo[i], rho_bar, g.K[i] * std::pow(rho_bar, g.Gamma[i] - 1), g.Gamma[i], g.a[i], g.Lambda[i]};
  }
  eos.Gamma_th = Gamma_th;
  eos.log_K_th_ref = std::log(K_th_ref);
  eos.s_ref = s_ref;
  check_causal(eos, std::vector<double>(g.rho_lo.begin() + 1, g.rho_lo.end()));
  return eos;
}

} // namespace eeos
