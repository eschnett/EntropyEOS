// entropy_eos/host/free_energy_build.cpp -- see free_energy_build.hpp.

#include "entropy_eos/host/free_energy_build.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "entropy_eos/host/build_extras.hpp"
#include "entropy_eos/host/units.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace eeos {

namespace {

void fail(const std::string &msg) { throw std::runtime_error("build_free_energy_eos: " + msg); }

void check_uniform(const std::vector<double> &a, const char *name, double tol) {
  const double h = (a.back() - a.front()) / static_cast<double>(a.size() - 1);
  if (!(h > 0)) fail(std::string("axis '") + name + "' is not increasing");
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::fabs(a[i] - (a.front() + static_cast<double>(i) * h)) > tol * h)
      fail(std::string("axis '") + name + "' is not uniform");
  }
}

void check_field(const RawTable &t, const char *name) {
  if (!t.has_field(name)) fail(std::string("table has no '") + name + "' field");
  for (double x : t.field(name))
    if (!std::isfinite(x)) fail(std::string("field '") + name + "' has a non-finite value");
}

// A 1-D cubic B-spline through f (n values, spacing h) with given end
// derivatives d0, dn (the "complete" or clamped spline): n+2 coefficients.
// S(x_i) = (c_i + 4c_{i+1} + c_{i+2})/6, S'(x_0) = (c_2 - c_0)/(2h),
// S'(x_{n-1}) = (c_{n+1} - c_{n-1})/(2h).
BandedLU clamped_factored(int n) {
  BandedLU lu(n + 2);
  lu.at(0, 0) = -1.0;
  lu.at(0, 2) = 1.0;
  for (int i = 0; i < n; ++i) {
    lu.at(i + 1, i) = 1.0 / 6.0;
    lu.at(i + 1, i + 1) = 4.0 / 6.0;
    lu.at(i + 1, i + 2) = 1.0 / 6.0;
  }
  lu.at(n + 1, n - 1) = -1.0;
  lu.at(n + 1, n + 1) = 1.0;
  lu.factor();
  return lu;
}

// The tensor fit of Phi with clamped u-ends (eos-free-energy.md S2): along
// u through the values and the end slopes dlo, dhi (each nx*ny, ix fastest),
// then not-a-knot along x and y. All three passes are linear, so the order
// is immaterial.
Bspline3 fit_phi(int nx, int nu, int ny, double x0, double hx, double u0, double hu, double y0, double hy,
                 const std::vector<double> &data, const std::vector<double> &dlo, const std::vector<double> &dhi) {
  const int nup = nu + 2, nxp = nx + 2, nyp = ny + 2;
  const BandedLU lu = clamped_factored(nu);
  std::vector<double> s1(static_cast<std::size_t>(nx) * nup * ny);
  std::vector<double> rhs(static_cast<std::size_t>(nup));
  for (int k = 0; k < ny; ++k)
    for (int i = 0; i < nx; ++i) {
      rhs[0] = 2 * hu * dlo[static_cast<std::size_t>(i + nx * k)];
      for (int j = 0; j < nu; ++j) rhs[static_cast<std::size_t>(j + 1)] = data[static_cast<std::size_t>(i + nx * (j + nu * k))];
      rhs[static_cast<std::size_t>(nu + 1)] = 2 * hu * dhi[static_cast<std::size_t>(i + nx * k)];
      lu.solve(rhs);
      for (int j = 0; j < nup; ++j) s1[static_cast<std::size_t>(i + nx * (j + nup * k))] = rhs[static_cast<std::size_t>(j)];
    }
  std::vector<double> s2(static_cast<std::size_t>(nxp) * nup * ny), line(static_cast<std::size_t>(nx));
  for (int k = 0; k < ny; ++k)
    for (int j = 0; j < nup; ++j) {
      for (int i = 0; i < nx; ++i) line[static_cast<std::size_t>(i)] = s1[static_cast<std::size_t>(i + nx * (j + nup * k))];
      const std::vector<double> c = fit_bspline_1d(line);
      for (int i = 0; i < nxp; ++i) s2[static_cast<std::size_t>(i + nxp * (j + nup * k))] = c[static_cast<std::size_t>(i)];
    }
  std::vector<double> s3(static_cast<std::size_t>(nxp) * nup * nyp), ly(static_cast<std::size_t>(ny));
  for (int j = 0; j < nup; ++j)
    for (int i = 0; i < nxp; ++i) {
      for (int k = 0; k < ny; ++k) ly[static_cast<std::size_t>(k)] = s2[static_cast<std::size_t>(i + nxp * (j + nup * k))];
      const std::vector<double> c = fit_bspline_1d(ly);
      for (int k = 0; k < nyp; ++k) s3[static_cast<std::size_t>(i + nxp * (j + nup * k))] = c[static_cast<std::size_t>(k)];
    }
  return Bspline3(nx, nu, ny, x0, hx, u0, hu, y0, hy, std::move(s3));
}

struct Minimum {
  double eps_min = std::numeric_limits<double>::infinity();
  struct Acc {
    double min_value = std::numeric_limits<double>::infinity();
    std::size_t count = 0;
    std::vector<AuditLoc> worst;
    void consider(double x, double u, double y, double v) {
      min_value = std::min(min_value, v);
      if (v <= 0) {
        ++count;
        if (worst.size() < 10) worst.push_back(AuditLoc{x, u, y, v});
      }
    }
  } sig, L;
};

MonotonicityAudit finalize(const std::vector<Minimum> &parts, bool L) {
  MonotonicityAudit m;
  m.min_value = std::numeric_limits<double>::infinity();
  for (const Minimum &p : parts) {
    const Minimum::Acc &a = L ? p.L : p.sig;
    m.min_value = std::min(m.min_value, a.min_value);
    m.violation_count += a.count;
    m.worst.insert(m.worst.end(), a.worst.begin(), a.worst.end());
  }
  std::sort(m.worst.begin(), m.worst.end(), [](const AuditLoc &a, const AuditLoc &b) { return a.value < b.value; });
  if (m.worst.size() > 10) m.worst.resize(10);
  return m;
}

} // namespace

FreeEnergyEOSView FreeEnergyEOS::view() const {
  FreeEnergyEOSView v = v_;
  v.phi = phi_.view();
  v.seed = empty_seed_view();
  if (!extras_.seed_u.empty()) {
    v.seed.u = BsplineView3{extras_.seed_u.data(), extras_.seed_mx, extras_.seed_meta, extras_.seed_my,
                            extras_.seed_x0,      extras_.seed_hx, 0.0,               extras_.seed_heta,
                            extras_.seed_y0,      extras_.seed_hy};
    v.seed.ab = extras_.seed_ab.data();
    v.seed.s0 = extras_.seed_s0;
  }
  v.s_width_min = extras_.s_width_min;
  v.use_pencil = extras_.use_pencil ? 1 : 0;
  v.fingerprint = extras_.fingerprint;
  return v;
}

FreeEnergyEOSView FreeEnergyEOS::view_with(const real *phi_c, const real *seed_u_c, const real *seed_ab_c) const {
  FreeEnergyEOSView v = view();
  v.phi.c = phi_c;
  if (!extras_.seed_u.empty()) {
    v.seed.u.c = seed_u_c;
    v.seed.ab = seed_ab_c;
  }
  return v;
}

FreeEnergyEOS build_free_energy_eos(const RawTable &table_in, const BuildOptions &opts) {
  // --- 0. Trim and validate (as build_entropy_eos()) -------------------------
  if (opts.trim_t_hi_rows < 0) fail("trim_t_hi_rows must be >= 0");
  check_field(table_in, "logenergy");
  check_field(table_in, "entropy");
  if (!table_in.has_attribute("energy_shift")) fail("table has no 'energy_shift' attribute");
  const unsigned long long fingerprint = table_fingerprint(table_in);
  RawTable trimmed;
  const RawTable *tp = &table_in;
  if (opts.trim_t_hi_rows > 0) {
    const std::size_t trim = static_cast<std::size_t>(opts.trim_t_hi_rows);
    if (table_in.ntemp() < trim + 4) fail("T axis has fewer than 4 points after trimming");
    const std::vector<std::string> fields = {"entropy", "logenergy"};
    trimmed = crop_table(table_in, 0, table_in.nrho() - 1, 0, table_in.ntemp() - 1 - trim, 0, table_in.nye() - 1,
                         &fields);
    tp = &trimmed;
  }
  const RawTable &table = *tp;
  const std::size_t nrho = table.nrho(), ntemp = table.ntemp(), nye = table.nye();
  if (nrho < 4 || ntemp < 4 || nye < 4) fail("every axis needs at least 4 points");
  check_uniform(table.logrho(), "logrho", opts.uniform_tol);
  check_uniform(table.logtemp(), "logtemp", opts.uniform_tol);
  check_uniform(table.ye(), "ye", opts.uniform_tol);

  // --- 1. Phi at the nodes, and its fit ---------------------------------------
  const double x0 = table.logrho().front();
  const double hx = (table.logrho().back() - x0) / static_cast<double>(nrho - 1);
  const double u0 = table.logtemp().front();
  const double hu = (table.logtemp().back() - u0) / static_cast<double>(ntemp - 1);
  const double y0 = table.ye().front();
  const double hy = (table.ye().back() - y0) / static_cast<double>(nye - 1);
  const int inx = static_cast<int>(nrho), inu = static_cast<int>(ntemp), iny = static_cast<int>(nye);
  const double inv_c2 = 1.0 / (c_light_cm_s * c_light_cm_s);
  const double shift_hat = table.energy_shift() * inv_c2;
  const double conv_t = MeV_to_erg / (opts.m_B_table_g * c_light_cm_s * c_light_cm_s);

  const std::vector<double> &L = table.field("logenergy"), &sigma = table.field("entropy");
  std::vector<double> phi_nodes(L.size());
  for (std::size_t k = 0; k < nye; ++k)
    for (std::size_t j = 0; j < ntemp; ++j) {
      const double That = conv_t * std::pow(10.0, table.logtemp()[j]);
      for (std::size_t i = 0; i < nrho; ++i) {
        const std::size_t n = table.index(i, j, k);
        phi_nodes[n] = std::pow(10.0, L[n]) * inv_c2 - shift_hat - That * sigma[n];
      }
    }
  // The u-ends are clamped to the table's own entropy, Phi_u = -ln10*That*s
  // (BuildOptions::phi_clamped_ends): with not-a-knot ends the end closure's
  // error in Phi_uu is magnified ~lambda*s/s_u (~20x on the synthetic gas)
  // in d sigma_Phi/du, which turned negative in the first and last cells.
  std::vector<double> dlo(nrho * nye), dhi(nrho * nye);
  const double T_lo = conv_t * std::pow(10.0, table.logtemp().front());
  const double T_hi = conv_t * std::pow(10.0, table.logtemp().back());
  for (std::size_t k = 0; k < nye; ++k)
    for (std::size_t i = 0; i < nrho; ++i) {
      dlo[i + nrho * k] = -detail::kLn10 * T_lo * sigma[table.index(i, 0, k)];
      dhi[i + nrho * k] = -detail::kLn10 * T_hi * sigma[table.index(i, ntemp - 1, k)];
    }
  Bspline3 phi_raw = opts.phi_clamped_ends ? fit_phi(inx, inu, iny, x0, hx, u0, hu, y0, hy, phi_nodes, dlo, dhi)
                                           : fit_bspline_3d(inx, inu, iny, x0, hx, u0, hu, y0, hy, phi_nodes);

  // --- 2./3. kappa and the audit, from a view with kappa = 1 -------------------
  FreeEnergyEOSView s{};
  s.kappa = 1.0;
  s.shift_hat = shift_hat;
  s.conv_t = conv_t;
  s.inv_c2 = inv_c2;
  s.x_lo = x0;
  s.x_hi = x0 + (nrho - 1) * hx;
  s.u_lo = u0;
  s.u_hi = u0 + (ntemp - 1) * hu;
  s.y_lo = y0;
  s.y_hi = y0 + (nye - 1) * hy;
  s.x_ext_lo = s.x_lo - opts.ext_cells * hx;
  s.x_ext_hi = s.x_hi + opts.ext_cells * hx;
  s.u_ext_lo = s.u_lo - opts.ext_cells * hu;
  s.u_ext_hi = s.u_hi + opts.ext_cells * hu;
  s.ext_slope_floor_sigma = opts.ext_slope_floor_sigma;
  s.ext_slope_floor_L = opts.ext_slope_floor_L;
  s.cs2_ext_cap = opts.cs2_ext_cap;
  s.max_iter = 50;
  s.seed = empty_seed_view();
  s.s_width_min = 0;
  s.use_pencil = 0;
  s.fingerprint = fingerprint;
  FreeEnergyEOSView v1 = s;
  v1.phi = phi_raw.view();

  const int refine = opts.refine;
  const int rx = (inx - 1 + 2 * opts.ext_cells) * refine + 1;
  const int ru = (inu - 1 + 2 * opts.ext_cells) * refine + 1;
  const int ry = (iny - 1) * refine + 1;
#ifdef _OPENMP
  const int nthreads = omp_get_max_threads();
#else
  const int nthreads = 1;
#endif
  std::vector<Minimum> parts(static_cast<std::size_t>(nthreads));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int ky = 0; ky < ry; ++ky) {
#ifdef _OPENMP
    Minimum &m = parts[static_cast<std::size_t>(omp_get_thread_num())];
#else
    Minimum &m = parts[0];
#endif
    const double y = y0 + ky * hy / refine;
    for (int ju = 0; ju < ru; ++ju) {
      const double u = v1.u_ext_lo + ju * hu / refine;
      for (int ix = 0; ix < rx; ++ix) {
        const double x = v1.x_ext_lo + ix * hx / refine;
        const detail::SolveFU Lf = v1.L_fu(x, u, y);
        const double eps = std::pow(10.0, Lf.f) * inv_c2 - shift_hat;
        if (eps < m.eps_min) m.eps_min = eps;
        if (v1.inside(x, u)) {
          m.sig.consider(x, u, y, v1.sigma_fu(x, u, y).fu);
          m.L.consider(x, u, y, Lf.fu);
        }
      }
    }
  }
  double eps_min = std::numeric_limits<double>::infinity();
  for (const Minimum &m : parts) eps_min = std::min(eps_min, m.eps_min);
  AdapterAudit audit;
  audit.sigma_u = finalize(parts, false);
  audit.L_u = finalize(parts, true);

  const double eps_floor =
      std::min(0.0, eps_min - (opts.kappa_margin_abs + opts.kappa_margin_rel * std::fabs(eps_min)));
  const double kappa = 1.0 + eps_floor;
  const double lk = std::log10(kappa);
  Bspline3 phi_final(inx, inu, iny, x0 + lk, hx, u0, hu, y0, hy, phi_raw.coeffs());
  s.kappa = kappa;
  s.x_lo += lk;
  s.x_hi += lk;
  s.x_ext_lo += lk;
  s.x_ext_hi += lk;

  FreeEnergyEOS eos(std::move(phi_final), s, kappa * opts.m_B_table_g, opts.m_B_table_g, audit);

  // --- 4. The 2.0.0 extras -------------------------------------------------------
  EntropyEOSExtras ex;
  ex.fingerprint = fingerprint;
  ex.use_pencil = false;
  eos.set_extras(ex);
  const FreeEnergyEOSView w0 = eos.view();
  ex.s_width_min = detail::window_width_bound(w0, w0.phi.hx, w0.phi.ny);
  eos.set_extras(ex);
  const FreeEnergyEOSView w1 = eos.view();
  if (opts.build_seed) detail::build_seed(w1, w1.phi.nx, w1.phi.nu, w1.phi.ny, ex);
  ex.use_pencil = opts.use_pencil;
  eos.set_extras(std::move(ex));
  return eos;
}

} // namespace eeos
