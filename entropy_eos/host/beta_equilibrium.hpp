// entropy_eos/host/beta_equilibrium.hpp
//
// 2.0.0 (ported from EntropyEOS.jl 2.3-2.4; CODE.md "beta-equilibrium"): cold,
// neutrinoless beta-equilibrium -- the composition of a cold neutron star --
// for initial data. Host-only (may allocate and throw).
//
// * In a star the composition is the one of least Gibbs energy per baryon at
//   fixed PRESSURE, not of least energy at fixed density: gravity stacks
//   phases rather than mixing them, so where the composition changes the
//   density jumps at constant pressure. The result is a slice built once,
//   keyed by pressure, with its jumps explicit.
// * The selection uses the fitted EOS's own pressure and Gibbs energy (what a
//   hydro code sees), not a convex hull of the table's energy.
// * The criterion mu_nu = 0 is read from the table's chemical potentials on
//   its coldest row, not from the fitted mu_tilde (off by MeV on the cold
//   edge). The Gibbs energy is corrected for the rest masses the tables'
//   energy leaves out, so that its Ye-derivative is that same mu_nu.

#pragma once

#include <limits>
#include <vector>

#include "entropy_eos/core/adapter_eval.hpp"
#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/table.hpp"

namespace eeos {

// The electron's rest mass, MeV (CODATA 2018).
constexpr double m_electron_MeV = 0.51099895000;

// One state of a ColdBetaSlice.
//   rho_star, ye, s: the state; s = srange(rho*, Ye).s_min (the coldest row).
//   point: the EOS there.
//   g: the Gibbs free energy per unit rest mass, 1 + U - That*s + p/rho* +
//      c_E*Ye; continuous across a phase transition and non-decreasing along
//      the slice, with dg = dp/rho* (unlike point.h).
//   flags: point.flags, plus flag_clamp_ye if equilibrium lies outside the
//      table's Ye range and ye is that range's edge.
struct BetaEquilibrium {
  double rho_star, ye, s;
  EOSPoint point;
  double g;
  unsigned flags;
};

// A phase transition: at pressure p the density jumps from rho_star_lo to
// rho_star_hi and the composition from ye_lo to ye_hi. g_mismatch is the
// jump in g (high side minus low side): zero where two branches' g cross.
struct ColdBetaJump {
  double p, g, g_mismatch;
  double rho_star_lo, rho_star_hi, ye_lo, ye_hi;
};

// The cold, neutrinoless beta-equilibrium states of a tabulated EOS. Holds a
// copy of the EOS's view: the EntropyEOS must outlive the slice. Vertices are
// in order of increasing density; along them rho*, p and g are
// non-decreasing; at a phase transition two vertices share p and g.
struct ColdBetaSlice {
  EntropyEOSView eos;
  std::vector<double> logrho, ye_axis; // the raw table's axes
  std::vector<double> mu_nu;           // mu_nu on the coldest row, nrho x nye (i fastest), MeV
  double munu_offset = 0;              // c in mu_nu = mu_e - muhat + c, MeV
  double energy_offset = 0;            // c_E in E = m_B eps + c_E*Ye, MeV per baryon
  double munu_mismatch = 0;            // fraction of coldest-row nodes where munu differs by > 1 keV (NaN: no munu)
  std::vector<double> rho_star, ye, s, p, h, g;
  std::vector<char> clamped;
  std::vector<char> jump_after; // between vertex i and i + 1
  std::vector<ColdBetaJump> jumps;
};

// The cold beta-equilibrium slice of `eos`, which must have been built from
// `table` (the axes are checked). Criterion: mu_nu = mu_e - muhat +
// munu_offset = 0 on the table's coldest row, bilinear in log10 rho and Ye;
// munu_offset by default from muhat_offset() (host/composition_build.hpp).
// At `refine` densities per table cell, every upward zero crossing of mu_nu
// in Ye (and an outward-pointing table edge) is placed on the fitted EOS's
// cold edge; neighbouring crossings that are each other's nearest in Ye form
// branches, cut where p stops rising; at each p the branch of least g wins,
// and where that changes the crossing is bisected on exact states.
// energy_offset defaults to munu_offset + m_e c^2, checked: above 10^13.5
// g/cc, (mu_e - muhat) - m_B d(eps)/dYe must be m_e c^2 to within 20 keV;
// a table that fails (O'Connor-Ott LS220) throws unless energy_offset is
// given. Throws std::runtime_error on any failure.
ColdBetaSlice cold_beta_slice(const RawTable &table, const EntropyEOS &eos, int refine = 8,
                              double munu_offset = std::numeric_limits<double>::quiet_NaN(),
                              double energy_offset = std::numeric_limits<double>::quiet_NaN());

// The state at a given rescaled density rho*, pressure p (EOSPoint units) or
// Gibbs energy g. Across a phase transition, p and g give the low-density
// phase below the jump and the high-density one at and above it; a density
// inside a jump's gap, or a value outside the slice, throws std::runtime_error.
BetaEquilibrium beta_equilibrium_at_rho(const ColdBetaSlice &sl, double rho_star);
BetaEquilibrium beta_equilibrium_at_p(const ColdBetaSlice &sl, double p);
BetaEquilibrium beta_equilibrium_at_g(const ColdBetaSlice &sl, double g);

} // namespace eeos
