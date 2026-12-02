// entropy_eos/host/accuracy_audit.cpp -- see accuracy_audit.hpp.

#include "entropy_eos/host/accuracy_audit.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <ostream>
#include <random>

#include "entropy_eos/host/free_energy_build.hpp"

namespace eeos {

namespace {

double nan_d() { return std::numeric_limits<double>::quiet_NaN(); }

// A view relabelled to another kappa: the density origin of every grid and
// box moves by log10(kappa_new/kappa_old) (eos-adapter-F-to-U.md S5: kappa
// only relabels which x maps to which rho*).
template <class View> View relabel_kappa(View v, double kappa_new) {
  const double d = std::log10(kappa_new) - std::log10(v.kappa);
  v.kappa = kappa_new;
  v.x_lo += d;
  v.x_hi += d;
  v.x_ext_lo += d;
  v.x_ext_hi += d;
  v.seed.u.x0 += d;
  return v;
}
void shift_grids(EntropyEOSView &v, double d) {
  v.sigma.x0 += d;
  v.L.x0 += d;
}
void shift_grids(FreeEnergyEOSView &v, double d) { v.phi.x0 += d; }
template <class View> View relabel(View v, double kappa_new) {
  const double d = std::log10(kappa_new) - std::log10(v.kappa);
  shift_grids(v, d);
  return relabel_kappa(v, kappa_new);
}

double rel(double a, double b) {
  const double m = std::max(std::fabs(a), std::fabs(b));
  return m > 0 ? std::fabs(a - b) / m : (a == b ? 0.0 : nan_d());
}

double quant(std::vector<double> v, double q) {
  for (double &x : v)
    if (!(x == x)) x = std::numeric_limits<double>::infinity();
  std::sort(v.begin(), v.end());
  return v[static_cast<std::size_t>(std::floor(q * static_cast<double>(v.size() - 1)))];
}

struct Pt {
  double rho, s, ye;
};

template <class A, class B>
AccuracyLine line(const std::string &label, const A &test, const B &ref, const std::vector<Pt> &pts) {
  const std::size_t n = pts.size();
  std::vector<double> eU(n), ep(n), ecs(n), eS(n), eT(n);
  std::vector<char> us_bad(n, 0), cs_bad(n, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
  for (std::size_t i = 0; i < n; ++i) {
    const EOSPoint a = test.evaluate(pts[i].rho, pts[i].s, pts[i].ye, nan_d());
    const EOSPoint b = ref.evaluate(pts[i].rho, pts[i].s, pts[i].ye, nan_d());
    eU[i] = rel(a.U, b.U);
    ep[i] = rel(a.p, b.p);
    ecs[i] = std::fabs(a.cs2 - b.cs2);
    eS[i] = rel(a.U_s, b.U_s);
    eT[i] = rel(a.T_F_MeV, b.T_F_MeV);
    if (b.U_s > 0 && b.cs2 > 0 && b.cs2 < 1) {
      us_bad[i] = !(a.U_s > 0);
      cs_bad[i] = !(a.cs2 > 0 && a.cs2 < 1);
    }
  }
  AccuracyLine L;
  L.label = label;
  L.U50 = quant(eU, 0.5);
  L.U99 = quant(eU, 0.99);
  L.p50 = quant(ep, 0.5);
  L.p99 = quant(ep, 0.99);
  L.cs50 = quant(ecs, 0.5);
  L.cs99 = quant(ecs, 0.99);
  L.Us50 = quant(eS, 0.5);
  L.Us99 = quant(eS, 0.99);
  L.T50 = quant(eT, 0.5);
  L.T99 = quant(eT, 0.99);
  for (std::size_t i = 0; i < n; ++i) {
    L.Us_nonpositive += us_bad[i];
    L.cs2_out += cs_bad[i];
    L.p_off += !(ep[i] <= 0.1);
  }
  return L;
}

} // namespace

RawTable coarsen_table(const RawTable &t) {
  auto every_other = [](const std::vector<double> &a) {
    std::vector<double> o;
    for (std::size_t i = 0; i < a.size(); i += 2) o.push_back(a[i]);
    return o;
  };
  RawTable c;
  c.set_axes(every_other(t.logrho()), every_other(t.logtemp()), every_other(t.ye()));
  for (const std::string &name : t.field_names()) {
    const std::vector<double> &d = t.field(name);
    std::vector<double> o;
    o.reserve(c.nrho() * c.ntemp() * c.nye());
    for (std::size_t k = 0; k < t.nye(); k += 2)
      for (std::size_t j = 0; j < t.ntemp(); j += 2)
        for (std::size_t i = 0; i < t.nrho(); i += 2) o.push_back(d[t.index(i, j, k)]);
    c.add_field(name, std::move(o));
  }
  for (const std::string &name : t.attribute_names()) c.add_attribute(name, t.attribute(name));
  return c;
}

AccuracyReport check_accuracy(const RawTable &table, const AccuracyOptions &opts) {
  const RawTable coarse = coarsen_table(table);
  BuildOptions bo = opts.build;
  const EntropyEOS two_full = build_entropy_eos(table, bo);
  const FreeEnergyEOS fe_full = build_free_energy_eos(table, bo);
  const EntropyEOS two_half = build_entropy_eos(coarse, bo);
  const FreeEnergyEOS fe_half = build_free_energy_eos(coarse, bo);
  BuildOptions bo_nak = bo;
  bo_nak.phi_clamped_ends = false;
  const FreeEnergyEOS fe_full_nak = build_free_energy_eos(table, bo_nak);
  const FreeEnergyEOS fe_half_nak = build_free_energy_eos(coarse, bo_nak);

  const double kf = two_full.kappa();
  const EntropyEOSView vt = two_full.view();
  const EntropyEOSView vth = relabel(two_half.view(), kf);
  const FreeEnergyEOSView vf = relabel(fe_full.view(), kf);
  const FreeEnergyEOSView vfh = relabel(fe_half.view(), kf);
  const FreeEnergyEOSView vfn = relabel(fe_full_nak.view(), kf);
  const FreeEnergyEOSView vfnh = relabel(fe_half_nak.view(), kf);

  // Points uniform in the coarse table's physical box (full kappa).
  std::mt19937_64 rng(opts.seed);
  std::uniform_real_distribution<double> U(0, 1);
  std::vector<Pt> pts(opts.n_points);
  for (Pt &p : pts) {
    const double x = vth.x_lo + U(rng) * (vth.x_hi - vth.x_lo);
    const double u = vth.u_lo + U(rng) * (vth.u_hi - vth.u_lo);
    const double y = vth.y_lo + U(rng) * (vth.y_hi - vth.y_lo);
    p.rho = std::pow(10.0, x);
    p.ye = y;
    p.s = vt.sigma_extended(p.rho, u, y);
  }

  AccuracyReport r;
  r.n_points = pts.size();
  r.kappa_full = kf;
  r.lines.push_back(line("two-field, half vs full", vth, vt, pts));
  r.lines.push_back(line("free energy, half vs full", vfh, vf, pts));
  r.lines.push_back(line("free energy (not-a-knot ends), half vs full", vfnh, vfn, pts));
  r.lines.push_back(line("free energy vs two-field, full", vf, vt, pts));
  r.lines.push_back(line("free energy (not-a-knot) vs two-field, full", vfn, vt, pts));
  return r;
}

void AccuracyReport::print(std::ostream &os) const {
  const std::ios::fmtflags f = os.flags();
  const std::streamsize pr = os.precision();
  os << "accuracy protocol (HANDOFF section 7): " << n_points << " points, kappa(full)=" << std::setprecision(10)
     << kappa_full << "\n";
  os << "errors p50 / p99 (relative; cs2 absolute); counts among points where the reference is physical\n";
  os << std::scientific << std::setprecision(2);
  for (const AccuracyLine &L : lines) {
    os << "accuracy: " << L.label << ": U " << L.U50 << " / " << L.U99 << " | p " << L.p50 << " / " << L.p99
       << " | cs2 " << L.cs50 << " / " << L.cs99 << " | U_s " << L.Us50 << " / " << L.Us99 << " | T " << L.T50
       << " / " << L.T99 << " | U_s<=0 " << L.Us_nonpositive << " | cs2 not in (0,1) " << L.cs2_out
       << " | p off by > 0.1 " << L.p_off << "\n";
  }
  os.flags(f);
  os.precision(pr);
}

} // namespace eeos
