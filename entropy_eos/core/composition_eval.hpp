// entropy_eos/core/composition_eval.hpp
//
// 2.0.0 (ported from EntropyEOS.jl 2.4; CODE.md "Composition"): the
// composition on the device -- chemical potentials, mass fractions and the
// mean heavy nucleus -- interpolated from the table's own datasets, for
// neutrino leakage rates. Not part of the fitted potential: the fields are
// interpolated TRILINEARLY on the raw table's grid, which keeps the mass
// fractions inside [0, 1] (a cubic fit would overshoot across phase
// boundaries) and is what leakage codes do. The conventions that differ
// between tables are resolved once, when the view is built
// (host/composition_build.hpp), so a kernel sees one convention for every
// table. Header-only device code.

#pragma once

#include <cmath>
#include <limits>

#include "entropy_eos/core/adapter_eval.hpp"
#include "entropy_eos/core/defs.hpp"

namespace eeos {

// Field order in the interleaved coefficient array c[field + 9*(i + nx*(j + nu*k))].
constexpr int kCompMuE = 0;
constexpr int kCompMuHat = 1;
constexpr int kCompXn = 2;
constexpr int kCompXp = 3;
constexpr int kCompXalpha = 4;
constexpr int kCompXh = 5;
constexpr int kCompXl = 6;
constexpr int kCompAbar = 7;
constexpr int kCompZbar = 8;
constexpr int kCompNFields = 9;

// The composition at one state (POD).
//   mu_e, mu_hat, mu_nu in MeV. mu_e includes the electron's rest mass.
//     mu_hat includes the neutron-proton mass difference Q (q_np) on every
//     table, so that mu_nu = mu_e - mu_hat exactly; the nucleons' own
//     degeneracy, without rest masses, is (mu_hat - Q)/T.
//   X_n, X_p, X_alpha, X_h, X_l: mass fractions of free neutrons, free
//     protons, alpha particles, heavy nuclei, and the light clusters other
//     than alpha (0 on a table without them), each in [0, 1]; not
//     renormalized.
//   A_bar, Z_bar: the mean heavy nucleus; where X_h = 0, A_bar = 1, Z_bar = 0.
struct Composition {
  real mu_e, mu_hat, mu_nu;
  real X_n, X_p, X_alpha, X_h, X_l;
  real A_bar, Z_bar;
};

// Kernel-side view of a CompositionTable: the nine interpolated fields,
// interleaved so that one lookup's corners are contiguous, plus the grid and
// the scalars.
struct CompositionView {
  const real *c;
  int nx, nu, ny;
  real x0, hx; // log10(rho* [g/cc]) of the first node: the table's, plus log10(kappa)
  real u0, hu; // log10(T [MeV])
  real y0, hy; // Ye
  real kappa;  // the EOS's baryon-mass rescaling
  real q_np;   // m_n - m_p in MeV (CODATA 2018), included in mu_hat
  unsigned long long fingerprint;
};

// Whether the composition was built from the same raw table as the EOS (by
// fingerprint). A composition paired with another table's EOS converts rho*
// with the wrong kappa and reads the wrong composition, silently.
EEOS_HOST_DEVICE inline bool matches(const CompositionView &cv, const EntropyEOSView &eos) {
  return cv.fingerprint != 0ull && cv.fingerprint == eos.fingerprint;
}

namespace detail {

EEOS_HOST_DEVICE inline real comp_clamp01(real x) { return x < real(0) ? real(0) : (x > real(1) ? real(1) : x); }

// The cell along one axis and the position in it, for a fractional 0-based
// index f clamped to the axis. A non-finite f gives a valid cell and a
// non-finite position, so the result is NaN rather than an out-of-bounds read.
EEOS_HOST_DEVICE inline int comp_cell(real f, int n, real &t) {
  const real top = static_cast<real>(n - 1);
  const real fc = f < real(0) ? real(0) : (f > top ? top : f);
  int i = (fc == fc) ? static_cast<int>(std::floor(fc)) : 0;
  i = i < 0 ? 0 : (i > n - 2 ? n - 2 : i);
  t = fc - static_cast<real>(i);
  if (f != f) t = f;
  return i;
}

} // namespace detail

// The composition at fractional 0-based grid indices: fi = 0 is the table's
// first density, fi = nx - 1 its last. At integer indices the result is the
// stored node exactly.
EEOS_HOST_DEVICE inline Composition composition_index(const CompositionView &cv, real fi, real fj, real fk) {
  real tx, tu, ty;
  const int i = detail::comp_cell(fi, cv.nx, tx);
  const int j = detail::comp_cell(fj, cv.nu, tu);
  const int k = detail::comp_cell(fk, cv.ny, ty);
  real mue = 0, muh = 0, xn = 0, xp = 0, xa = 0, xl = 0;
  real den = 0, numA = 0, numZ = 0;
  const real inf = std::numeric_limits<real>::infinity();
  real Amin = inf, Zmin = inf, Amax = -inf, Zmax = -inf;
  for (int dk = 0; dk < 2; ++dk) {
    const real wy = dk == 0 ? real(1) - ty : ty;
    for (int dj = 0; dj < 2; ++dj) {
      const real wu = dj == 0 ? real(1) - tu : tu;
      for (int di = 0; di < 2; ++di) {
        const real wx = di == 0 ? real(1) - tx : tx;
        const real w = wx * wu * wy;
        const real *p = cv.c + kCompNFields * ((i + di) + cv.nx * ((j + dj) + cv.nu * (k + dk)));
        mue += w * p[kCompMuE];
        muh += w * p[kCompMuHat];
        xn += w * p[kCompXn];
        xp += w * p[kCompXp];
        xa += w * p[kCompXalpha];
        xl += w * p[kCompXl];
        const real wh = w * p[kCompXh];
        const real A = p[kCompAbar], Z = p[kCompZbar];
        den += wh;
        numA += wh * A;
        numZ += wh * Z;
        // The range of the corners that contribute, to bound the ratio.
        if (wh > real(0)) {
          Amin = A < Amin ? A : Amin;
          Amax = A > Amax ? A : Amax;
          Zmin = Z < Zmin ? Z : Zmin;
          Zmax = Z > Zmax ? Z : Zmax;
        }
      }
    }
  }
  // No heavy nuclei: the fallback appears only next to X_h = 0 exactly.
  const bool none = !(den >= std::numeric_limits<real>::min());
  Composition out;
  out.mu_e = mue;
  out.mu_hat = muh;
  out.mu_nu = mue - muh;
  out.X_n = detail::comp_clamp01(xn);
  out.X_p = detail::comp_clamp01(xp);
  out.X_alpha = detail::comp_clamp01(xa);
  out.X_h = none ? real(0) : (den < real(1) ? den : real(1));
  out.X_l = detail::comp_clamp01(xl);
  if (none) {
    out.A_bar = real(1);
    out.Z_bar = real(0);
  } else {
    const real A = numA / den, Z = numZ / den;
    out.A_bar = A < Amin ? Amin : (A > Amax ? Amax : A);
    out.Z_bar = Z < Zmin ? Zmin : (Z > Zmax ? Zmax : Z);
  }
  return out;
}

// The composition at rescaled density rho*, temperature T_MeV (the
// temperature the recovery landed on, EOSPoint::T_F_MeV, not That) and Ye.
// Trilinear in (log10 rho, log10 T, Ye) on the raw table's grid, with
// log10 rho = log10(rho*/kappa); each coordinate is clamped to the table's
// axes, and there is no extension and no flag (EOSPoint::flags already marks
// a state outside the box).
EEOS_HOST_DEVICE inline Composition composition(const CompositionView &cv, real rho_star, real T_MeV, real ye) {
  const real fi = (std::log10(rho_star) - cv.x0) / cv.hx;
  const real fj = (std::log10(T_MeV) - cv.u0) / cv.hu;
  const real fk = (ye - cv.y0) / cv.hy;
  return composition_index(cv, fi, fj, fk);
}

} // namespace eeos
