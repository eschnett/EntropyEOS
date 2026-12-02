// entropy_eos/host/free_energy_build.hpp
//
// 2.0.0 (HANDOFF-EntropyEOS-cpp.md WP3; eos-free-energy.md; CODE.md "M5d"):
// builds the one-field representation, core/free_energy_eval.hpp's
// FreeEnergyEOSView. Opt-in; build_entropy_eos() (the two-field
// representation) stays the default.
//
// Steps, mirroring build_entropy_eos():
//   0. Trim (BuildOptions::trim_t_hi_rows) and validate exactly as
//      build_entropy_eos() does (same throws).
//   1. At every node, Phi = 10^logenergy/c^2 - shift_hat - conv_t*T*entropy
//      (the TABLE's entropy and energy), and fit it with the same not-a-knot
//      tensor B-spline on the same knots.
//   2. kappa: the least eps_hat = Phi - Phi_u/ln10 over the refine-times-
//      refined physical box and, through the derived domain extensions, the
//      extended box; kappa = 1 + min(0, eps_min - margin), x0 relabelled.
//   3. Audit: d sigma_Phi/du and dL/du on the refined physical box, as
//      AdapterAudit{sigma_u, L_u} (nothing enforces sigma_Phi increasing).
//   4. The 2.0.0 extras: the window-width bound, the temperature seed, the
//      pencil switch and the table fingerprint.

#pragma once

#include <vector>

#include "entropy_eos/core/free_energy_eval.hpp"
#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/bspline_fit.hpp"
#include "entropy_eos/host/table.hpp"

namespace eeos {

class FreeEnergyEOS {
public:
  FreeEnergyEOS(Bspline3 phi, FreeEnergyEOSView scalars, double m_B_star_g, double m_B_table_g, AdapterAudit audit)
      : phi_(std::move(phi)), v_(scalars), m_B_star_g_(m_B_star_g), m_B_table_g_(m_B_table_g),
        audit_(std::move(audit)) {}

  FreeEnergyEOSView view() const;
  // Device mirroring hooks, as EntropyEOS's: the coefficient blobs, and
  // view() rebound onto caller-owned copies of them.
  const std::vector<double> &phi_coeffs() const { return phi_.coeffs(); }
  const std::vector<double> &seed_u_coeffs() const { return extras_.seed_u; }
  const std::vector<double> &seed_ab_coeffs() const { return extras_.seed_ab; }
  FreeEnergyEOSView view_with(const real *phi_c, const real *seed_u_c, const real *seed_ab_c) const;

  void set_extras(EntropyEOSExtras extras) { extras_ = std::move(extras); }
  const EntropyEOSExtras &extras() const { return extras_; }

  double kappa() const { return v_.kappa; }
  double m_B_star_g() const { return m_B_star_g_; }
  double m_B_table_g() const { return m_B_table_g_; }
  double x_lo() const { return v_.x_lo; }
  double x_hi() const { return v_.x_hi; }
  double u_lo() const { return v_.u_lo; }
  double u_hi() const { return v_.u_hi; }
  double y_lo() const { return v_.y_lo; }
  double y_hi() const { return v_.y_hi; }
  unsigned long long fingerprint() const { return extras_.fingerprint; }
  const AdapterAudit &audit() const { return audit_; }

private:
  Bspline3 phi_;
  FreeEnergyEOSView v_; // every scalar; phi/seed pointers are set by view()
  double m_B_star_g_, m_B_table_g_;
  AdapterAudit audit_;
  EntropyEOSExtras extras_;
};

// Builds a FreeEnergyEOS from `table` (see the module comment). Takes the
// same BuildOptions as build_entropy_eos() and throws std::runtime_error for
// the same reasons.
FreeEnergyEOS build_free_energy_eos(const RawTable &table, const BuildOptions &opts = BuildOptions());

} // namespace eeos
