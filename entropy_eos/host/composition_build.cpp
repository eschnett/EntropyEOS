// entropy_eos/host/composition_build.cpp -- see composition_build.hpp.

#include "entropy_eos/host/composition_build.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

#include "entropy_eos/host/units.hpp"

namespace eeos {

namespace {

// The light clusters summed into X_l, by family: Hempel's, SRO's one.
const char *const kLightClusterFields[] = {"Xd", "Xt", "X3he", "X4li", "Xl"};

constexpr double kMunuOffsetTolMeV = 0.01;
constexpr double kIdealGasTlo = 2.0, kIdealGasThi = 10.0;
constexpr double kIdealGasLogrhoMax = 10.0;
constexpr double kIdealGasXmin = 0.05;
constexpr std::size_t kIdealGasMinNodes = 100;
constexpr double kIdealGasIqrMeV = 0.05;
constexpr double kIdealGasTolMeV = 0.1;

double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// The median of muhat - Q - T ln[(Xn/Xp)(m_p/m_n)^{3/2}] over the ideal-gas
// nodes; false where the test does not apply.
bool ideal_gas_muhat_residual(const RawTable &t, double &median) {
  if (!(t.has_field("muhat") && t.has_field("Xn") && t.has_field("Xp"))) return false;
  const std::vector<double> &muh = t.field("muhat"), &Xn = t.field("Xn"), &Xp = t.field("Xp");
  const double m_n = m_neutron_g * c_light_cm_s * c_light_cm_s / MeV_to_erg;
  const double lr = 1.5 * std::log1p(-q_np_MeV / m_n); // ln (m_p/m_n)^{3/2}
  std::vector<double> r;
  for (std::size_t k = 0; k < t.nye(); ++k) {
    for (std::size_t j = 0; j < t.ntemp(); ++j) {
      const double T = std::pow(10.0, t.logtemp()[j]);
      if (!(kIdealGasTlo <= T && T <= kIdealGasThi)) continue;
      for (std::size_t i = 0; i < t.nrho(); ++i) {
        if (!(t.logrho()[i] <= kIdealGasLogrhoMax)) continue;
        const std::size_t n = t.index(i, j, k);
        const double xn = Xn[n], xp = Xp[n];
        if (!(xn > kIdealGasXmin && xp > kIdealGasXmin)) continue;
        const double v = muh[n] - q_np_MeV - T * (std::log(xn / xp) + lr);
        if (std::isfinite(v)) r.push_back(v);
      }
    }
  }
  if (r.size() < kIdealGasMinNodes) return false;
  std::sort(r.begin(), r.end());
  auto q = [&](double f) {
    const long idx = std::lround(f * static_cast<double>(r.size() - 1));
    return r[static_cast<std::size_t>(std::min<long>(std::max<long>(idx, 0), static_cast<long>(r.size()) - 1))];
  };
  if (!(q(0.75) - q(0.25) <= kIdealGasIqrMeV)) return false;
  median = median_of(r);
  return true;
}

void require_field(const RawTable &t, const std::string &name) {
  if (!t.has_field(name)) throw std::runtime_error("build_composition: table has no '" + name + "' field");
  for (double x : t.field(name)) {
    if (!std::isfinite(x)) throw std::runtime_error("build_composition: field '" + name + "' has a non-finite value");
  }
}

void check_uniform(const std::vector<double> &a, const char *name) {
  if (a.size() < 2) throw std::runtime_error(std::string("build_composition: axis ") + name + " has fewer than 2 points");
  const double h = (a.back() - a.front()) / static_cast<double>(a.size() - 1);
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::fabs(a[i] - (a.front() + static_cast<double>(i) * h)) > 1e-8 * std::fabs(h)) {
      throw std::runtime_error(std::string("build_composition: axis ") + name + " is not uniform");
    }
  }
}

} // namespace

double muhat_offset(const RawTable &table, const std::string &who, double explicit_offset) {
  if (std::isfinite(explicit_offset)) return explicit_offset;
  double m = 0;
  if (ideal_gas_muhat_residual(table, m)) {
    if (std::fabs(m) <= kIdealGasTolMeV) return 0.0;
    if (std::fabs(m + q_np_MeV) <= kIdealGasTolMeV) return -q_np_MeV;
    std::ostringstream os;
    os << who << ": in the ideal-gas limit muhat differs from Q + T ln[(Xn/Xp)(m_p/m_n)^{3/2}] by " << m
       << " MeV, neither 0 nor -Q; pass munu_offset (MeV) explicitly";
    throw std::runtime_error(os.str());
  }
  if (!(table.has_field("munu") && table.has_field("mu_e") && table.has_field("muhat"))) {
    throw std::runtime_error(who + ": the table has no ideal-gas region to read muhat's convention from, and no "
                                   "'munu'; pass munu_offset (MeV)");
  }
  const std::vector<double> &mue = table.field("mu_e"), &muh = table.field("muhat"), &munu = table.field("munu");
  std::vector<double> d;
  for (std::size_t k = 0; k < table.nye(); ++k) {
    for (std::size_t i = 0; i < table.nrho(); ++i) {
      const std::size_t n = table.index(i, 0, k);
      const double v = munu[n] - (mue[n] - muh[n]);
      if (!std::isfinite(v)) throw std::runtime_error(who + ": non-finite mu_e, muhat or munu on the coldest row");
      d.push_back(v);
    }
  }
  const double c = median_of(d);
  if (!(std::fabs(c) <= kMunuOffsetTolMeV || std::fabs(c + q_np_MeV) <= kMunuOffsetTolMeV)) {
    std::ostringstream os;
    os << who << ": munu - (mu_e - muhat) has median " << c
       << " MeV on the coldest row, neither 0 nor -Q; pass munu_offset (MeV) explicitly";
    throw std::runtime_error(os.str());
  }
  return c;
}

CompositionView CompositionTable::view() const { return view_with(c_.data()); }

CompositionView CompositionTable::view_with(const real *c) const {
  return CompositionView{c, nx_, nu_, ny_, x0_, hx_, u0_, hu_, y0_, hy_, kappa_, q_np_MeV, fingerprint_};
}

CompositionTable build_composition(const RawTable &raw, const EntropyEOS &eos, double munu_offset) {
  const unsigned long long fp = table_fingerprint(raw);
  if (fp != eos.fingerprint()) {
    throw std::runtime_error("build_composition: the table is not the one the EOS was built from (fingerprint)");
  }
  check_uniform(raw.logrho(), "logrho");
  check_uniform(raw.logtemp(), "logtemp");
  check_uniform(raw.ye(), "ye");
  // The fingerprint ties the table to the EOS; this guards the box against a
  // coincidence of hashes, and allows the EOS's box to end below the table's
  // top T row (trim_t_hi_rows).
  const double lk = std::log10(eos.kappa());
  auto same = [](double a, double b) { return std::fabs(a - b) <= 1e-8 * std::max(1.0, std::fabs(b)); };
  if (!(same(raw.logrho().front() + lk, eos.x_lo()) && same(raw.logrho().back() + lk, eos.x_hi()) &&
        same(raw.ye().front(), eos.y_lo()) && same(raw.ye().back(), eos.y_hi()) &&
        same(raw.logtemp().front(), eos.u_lo()) && eos.u_hi() <= raw.logtemp().back() + 1e-8)) {
    throw std::runtime_error("build_composition: the table's axes do not match the EOS's box");
  }
  for (const char *f : {"mu_e", "muhat", "Xn", "Xp", "Xa", "Xh", "Abar", "Zbar"}) require_field(raw, f);
  CompositionTable ct;
  for (const char *f : kLightClusterFields) {
    if (raw.has_field(f)) {
      require_field(raw, f);
      ct.light_fields_.push_back(f);
    }
  }
  ct.munu_offset_ = muhat_offset(raw, "build_composition", munu_offset);

  const int nx = static_cast<int>(raw.nrho()), nu = static_cast<int>(raw.ntemp()), ny = static_cast<int>(raw.nye());
  const std::vector<double> &mue = raw.field("mu_e"), &muh = raw.field("muhat");
  const std::vector<double> &Xn = raw.field("Xn"), &Xp = raw.field("Xp"), &Xa = raw.field("Xa"),
                            &Xh = raw.field("Xh"), &Ab = raw.field("Abar"), &Zb = raw.field("Zbar");
  std::vector<const std::vector<double> *> lights;
  for (const std::string &f : ct.light_fields_) lights.push_back(&raw.field(f));
  auto unit = [](double x) { return std::min(std::max(x, 0.0), 1.0); };
  ct.c_.assign(static_cast<std::size_t>(kCompNFields) * nx * nu * ny, 0.0);
  for (int k = 0; k < ny; ++k) {
    for (int j = 0; j < nu; ++j) {
      for (int i = 0; i < nx; ++i) {
        const std::size_t n = raw.index(i, j, k);
        double *p = ct.c_.data() + static_cast<std::size_t>(kCompNFields) * n;
        const double xh = unit(Xh[n]);
        double xl = 0;
        for (const std::vector<double> *L : lights) xl += (*L)[n];
        p[kCompMuE] = mue[n];
        p[kCompMuHat] = muh[n] - ct.munu_offset_;
        p[kCompXn] = unit(Xn[n]);
        p[kCompXp] = unit(Xp[n]);
        p[kCompXalpha] = unit(Xa[n]);
        p[kCompXh] = xh;
        p[kCompXl] = unit(xl);
        p[kCompAbar] = xh > 0 ? std::max(Ab[n], 0.0) : 1.0;
        p[kCompZbar] = xh > 0 ? std::max(Zb[n], 0.0) : 0.0;
      }
    }
  }
  // The density origin is relabelled by log10 kappa exactly as the EOS build
  // does it, so that a node of the table is a node of the EOS's spline too.
  ct.nx_ = nx;
  ct.nu_ = nu;
  ct.ny_ = ny;
  ct.kappa_ = eos.kappa();
  ct.x0_ = raw.logrho().front() + lk;
  ct.hx_ = (raw.logrho().back() - raw.logrho().front()) / (nx - 1);
  ct.u0_ = raw.logtemp().front();
  ct.hu_ = (raw.logtemp().back() - raw.logtemp().front()) / (nu - 1);
  ct.y0_ = raw.ye().front();
  ct.hy_ = (raw.ye().back() - raw.ye().front()) / (ny - 1);
  ct.fingerprint_ = fp;
  return ct;
}

bool matches(const CompositionTable &ct, const EntropyEOS &eos) {
  return ct.fingerprint() != 0ull && ct.fingerprint() == eos.fingerprint();
}

} // namespace eeos
