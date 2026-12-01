// entropy_eos/host/build_extras.hpp
//
// 2.0.0 (CODE.md "M5a"): the build-time additions shared by both table
// representations (EntropyEOS and FreeEnergyEOS), computed from a built
// view: the bound on the extended entropy window's width (s_width_bound)
// and the cold-start temperature seed (SeedView). Host-only; internal to
// host/adapter_build.cpp and host/free_energy_build.cpp.

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "entropy_eos/core/adapter_eval.hpp"
#include "entropy_eos/host/adapter_build.hpp"
#include "entropy_eos/host/bspline_fit.hpp"

namespace eeos {
namespace detail {

// 2-D not-a-knot fit of `data` (nx*ny, ix fastest): coefficients (nx+2)*(ny+2).
inline std::vector<double> fit_bspline_2d(const std::vector<double> &data, int nx, int ny) {
  std::vector<double> s1(static_cast<std::size_t>(nx + 2) * ny);
  std::vector<double> line(nx);
  for (int k = 0; k < ny; ++k) {
    for (int i = 0; i < nx; ++i) line[i] = data[i + nx * k];
    const std::vector<double> c = fit_bspline_1d(line);
    for (int i = 0; i < nx + 2; ++i) s1[i + (nx + 2) * k] = c[i];
  }
  std::vector<double> out(static_cast<std::size_t>(nx + 2) * (ny + 2));
  std::vector<double> col(ny);
  for (int i = 0; i < nx + 2; ++i) {
    for (int k = 0; k < ny; ++k) col[k] = s1[i + (nx + 2) * k];
    const std::vector<double> c = fit_bspline_1d(col);
    for (int k = 0; k < ny + 2; ++k) out[i + (nx + 2) * k] = c[k];
  }
  return out;
}

// Half the least width of the extended entropy window, sampled at three
// points per grid cell in x across the extended box and in Ye; 0 if any
// sample is not finite and positive (EntropyEOS.jl's window_width_bound).
template <class View> double window_width_bound(const View &v, double hx, int ny) {
  const int nx_ext = static_cast<int>(std::lround((v.x_ext_hi - v.x_ext_lo) / hx));
  const int mx = 3 * nx_ext + 1;
  const int my = 3 * (ny - 1) + 1;
  double m = std::numeric_limits<double>::infinity();
  bool bad = false;
#ifdef _OPENMP
#pragma omp parallel for reduction(min : m) reduction(|| : bad) schedule(static)
#endif
  for (int k = 0; k < my; ++k) {
    const double y = v.y_lo + (v.y_hi - v.y_lo) * k / static_cast<double>(my - 1);
    for (int i = 0; i < mx; ++i) {
      const double x = v.x_ext_lo + (v.x_ext_hi - v.x_ext_lo) * i / static_cast<double>(mx - 1);
      const SRange r = v.srange_extended(std::pow(10.0, x), y);
      const double width = r.s_max - r.s_min;
      if (!(width > 0.0)) {
        bad = true;
      } else if (width < m) {
        m = width;
      }
    }
  }
  return (bad || !std::isfinite(m)) ? 0.0 : m / 2;
}

// The temperature seed of a view built without one (EntropyEOS.jl's
// build_seed): about half the table's points per axis (at least 4), data =
// the seedless view's cold-solve u at eta's nodes, s0 = 0.01.
template <class View> void build_seed(const View &v, int nx, int nu, int ny, EntropyEOSExtras &ex) {
  auto half = [](int n) { return std::max(4, (n - 1 + 1) / 2 + 1); };
  const int mx = half(nx), me = half(nu), my = half(ny);
  const double hx = (v.x_hi - v.x_lo) / (mx - 1);
  const double he = 1.0 / (me - 1);
  const double hy = (v.y_hi - v.y_lo) / (my - 1);
  const double s0 = 0.01;
  std::vector<double> a(static_cast<std::size_t>(mx) * my), b(a.size());
  for (int k = 0; k < my; ++k) {
    for (int i = 0; i < mx; ++i) {
      const double x = v.x_lo + i * hx, y = v.y_lo + k * hy;
      const SRange sr = v.srange(std::pow(10.0, x), y);
      a[i + mx * k] = std::asinh(sr.s_min / s0);
      b[i + mx * k] = std::asinh(sr.s_max / s0);
    }
  }
  std::vector<double> data(static_cast<std::size_t>(mx) * me * my);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
  for (int k = 0; k < my; ++k) {
    for (int j = 0; j < me; ++j) {
      for (int i = 0; i < mx; ++i) {
        const double x = v.x_lo + i * hx, y = v.y_lo + k * hy;
        const double ai = a[i + mx * k], bi = b[i + mx * k];
        const double s = s0 * std::sinh(ai + (j * he) * (bi - ai));
        data[i + mx * (j + me * k)] =
            v.evaluate(std::pow(10.0, x), s, y, std::numeric_limits<double>::quiet_NaN()).u_solved;
      }
    }
  }
  const std::vector<double> ca = fit_bspline_2d(a, mx, my);
  const std::vector<double> cb = fit_bspline_2d(b, mx, my);
  ex.seed_ab.assign(static_cast<std::size_t>(mx + 2) * 2 * (my + 2), 0.0);
  for (int k = 0; k < my + 2; ++k) {
    for (int i = 0; i < mx + 2; ++i) {
      ex.seed_ab[i + (mx + 2) * (0 + 2 * k)] = ca[i + (mx + 2) * k];
      ex.seed_ab[i + (mx + 2) * (1 + 2 * k)] = cb[i + (mx + 2) * k];
    }
  }
  const Bspline3 u = fit_bspline_3d(mx, me, my, v.x_lo, hx, 0.0, he, v.y_lo, hy, data);
  ex.seed_u = u.coeffs();
  ex.seed_mx = mx;
  ex.seed_meta = me;
  ex.seed_my = my;
  ex.seed_x0 = v.x_lo;
  ex.seed_hx = hx;
  ex.seed_heta = he;
  ex.seed_y0 = v.y_lo;
  ex.seed_hy = hy;
  ex.seed_s0 = s0;
}


} // namespace detail
} // namespace eeos
