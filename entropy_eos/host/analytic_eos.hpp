// entropy_eos/host/analytic_eos.hpp
//
// 2.0.0 (CODE.md "M5b"): validating constructors for the analytic EOSs of
// core/analytic_eos.hpp. They throw std::invalid_argument for invalid
// parameters, including any that make the EOS acausal (cs2 >= 1) on its box
// (checked once here, so the kernels never have to), and derive the
// generalized piecewise polytrope's constants.

#pragma once

#include <vector>

#include "entropy_eos/core/analytic_eos.hpp"

namespace eeos {

// The box both constructors take. s_window = [s_min, s_max] with 0 < s_min
// (the bracket scan works in relative steps of s, so keep s of order 1-10);
// rho_bounds sets con2prim's search ceiling and the projection's default
// rho_min/rho_max (rho* = rho, kappa = 1); ye_bounds only bounds the passive Ye.
struct AnalyticBounds {
  double s_min, s_max;
  double rho_min, rho_max;
  double ye_min = 0.0, ye_max = 1.0;
};

// The Gamma-law ideal gas; acausal on its box needs Gamma > 2.
IdealGasEOS make_ideal_gas_eos(double Gamma, double K_ref, double s_ref, const AnalyticBounds &bounds);

// The entropy at which `eos` is the polytrope p = K rho^Gamma.
double polytropic_entropy(const IdealGasEOS &eos, double K);

// The per-piece constants of a generalized piecewise polytrope (O'Boyle et
// al. 2020, eqs. 4.6-4.8), starting from Lambda = a = 0 on the first piece
// so that eps(0) = 0. One entry per piece; rho_lo is where it starts.
struct GPPConstants {
  std::vector<double> rho_lo, K, Gamma, Lambda, a;
};
GPPConstants gpp_constants(const std::vector<double> &rho_breaks, double K0, const std::vector<double> &Gammas);
GPPConstants gpp_constants(const HybridEOS &eos);

// rho_breaks has N-1 strictly increasing positive entries, Gammas N <=
// kHybridMaxPieces; the first Gamma must exceed 1, none may be 0 or 1.
HybridEOS make_hybrid_eos(const std::vector<double> &rho_breaks, double K0, const std::vector<double> &Gammas,
                          double Gamma_th, double K_th_ref, double s_ref, const AnalyticBounds &bounds);

} // namespace eeos
