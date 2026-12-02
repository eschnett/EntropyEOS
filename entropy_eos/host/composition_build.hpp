// entropy_eos/host/composition_build.hpp
//
// 2.0.0 (ported from EntropyEOS.jl 2.4.0-2.4.1; CODE.md "Composition"):
// building the composition view (core/composition_eval.hpp) from a raw
// table. The tables agree on what they tabulate but not on its conventions,
// and those are resolved here, once:
//
//   * mu_hat. Whether `muhat` includes the neutron-proton mass difference Q
//     is read off the table's own free nucleons where they are a hot, dilute
//     ideal gas (muhat_offset()), not off its `munu`: O'Connor-Ott LS220's
//     `munu` subtracts a further Q above 1e8 g/cc. Stored mu_hat always
//     includes Q, so mu_nu = mu_e - mu_hat.
//   * The light clusters (Hempel's Xd, Xt, X3he, X4li; SRO's Xl) are summed
//     into X_l.
//   * A_bar, Z_bar where there are no heavy nuclei: stored as 1 and 0; the
//     kernel weights by X_h, so the tables' fill values never enter.
//
// Opt-in: nine fields per node (180 MB on DD2), carried only by a code that
// asks for them.

#pragma once

#include <limits>
#include <string>
#include <vector>

#include "entropy_eos/core/composition_eval.hpp"
#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/table.hpp"

namespace eeos {

// Q = m_n - m_p in MeV (CODATA 2018).
constexpr double q_np_MeV = 1.29333236;

// The constant c in mu_nu = mu_e - muhat + c, in MeV: 0 if the table's
// `muhat` includes Q, -Q if it does not. Read from the ideal-gas limit of
// the free nucleons (T 2-10 MeV, log10 rho <= 10, Xn and Xp > 0.05), where a
// `muhat` that includes Q is Q + T ln[(Xn/Xp)(m_p/m_n)^{3/2}]: the median
// residual must be within 0.1 MeV of 0 or -Q. Without such nodes (or with
// residuals spread by more than 0.05 MeV, as on the synthetic tables) it
// falls back to the median of munu - (mu_e - muhat) on the coldest row, which
// must be within 10 keV of 0 or -Q. Throws std::runtime_error otherwise
// (`who` prefixes the message); `explicit_offset` (finite) bypasses both.
double muhat_offset(const RawTable &table, const std::string &who,
                    double explicit_offset = std::numeric_limits<double>::quiet_NaN());

// A built composition: owns the interleaved array; view() hands out the
// device-portable CompositionView.
class CompositionTable {
public:
  CompositionView view() const;
  // view() over caller-owned copies of coeffs() (a device mirror).
  CompositionView view_with(const real *c) const;
  const std::vector<double> &coeffs() const { return c_; }
  double munu_offset() const { return munu_offset_; }
  const std::vector<std::string> &light_fields() const { return light_fields_; }
  unsigned long long fingerprint() const { return fingerprint_; }

  friend CompositionTable build_composition(const RawTable &raw, const EntropyEOS &eos, double munu_offset);

private:
  std::vector<double> c_;
  int nx_ = 0, nu_ = 0, ny_ = 0;
  double x0_ = 0, hx_ = 1, u0_ = 0, hu_ = 1, y0_ = 0, hy_ = 1, kappa_ = 1;
  double munu_offset_ = 0;
  std::vector<std::string> light_fields_;
  unsigned long long fingerprint_ = 0;
};

// The composition of `raw`, for evaluation next to `eos`, which must have
// been built from the same file (table_fingerprint()); otherwise throws
// std::runtime_error. Reads mu_e, muhat, Xn, Xp, Xa, Xh, Abar, Zbar and those
// of Xd, Xt, X3he, X4li, Xl the table has; every one must be finite. Mass
// fractions are clamped to [0, 1] at the nodes, and A_bar, Z_bar to >= 0.
// munu_offset: NaN (default) reads it via muhat_offset().
CompositionTable build_composition(const RawTable &raw, const EntropyEOS &eos,
                                   double munu_offset = std::numeric_limits<double>::quiet_NaN());

bool matches(const CompositionTable &ct, const EntropyEOS &eos);

} // namespace eeos
