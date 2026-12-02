// entropy_eos/host/beta_equilibrium.cpp -- see beta_equilibrium.hpp. A port
// of EntropyEOS.jl's src/host/beta_equilibrium.jl (CODE.md "beta-equilibrium"
// has the measurements behind each choice).

#include "entropy_eos/host/beta_equilibrium.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "entropy_eos/host/composition_build.hpp"
#include "entropy_eos/host/units.hpp"

namespace eeos {

namespace {

[[noreturn]] void fail(const std::string &msg) { throw std::runtime_error(msg); }

double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// (mu_e - muhat) - m_B d(eps)/dYe on the coldest row above 10^13.5 g/cc, with
// a Richardson-extrapolated difference quotient: its median, IQR and count.
void electron_offset(const RawTable &t, const std::vector<double> &d, double m_B_g, double &med, double &iqr,
                     std::size_t &n) {
  const std::vector<double> &le = t.field("logenergy");
  const double shift = t.energy_shift();
  const std::vector<double> &Y = t.ye();
  const std::size_t nr = t.nrho(), ny = t.nye();
  std::vector<double> vals;
  for (std::size_t i = 0; i < nr; ++i) {
    if (!(t.logrho()[i] >= 13.5)) continue;
    auto eps = [&](std::size_t k) { return std::pow(10.0, le[t.index(i, 0, k)]) - shift; };
    for (std::size_t k = 2; k + 2 < ny; ++k) {
      const double D1 = (eps(k + 1) - eps(k - 1)) / (Y[k + 1] - Y[k - 1]);
      const double D2 = (eps(k + 2) - eps(k - 2)) / (Y[k + 2] - Y[k - 2]);
      vals.push_back(d[i + nr * k] - (4 * D1 - D2) / 3 * m_B_g / MeV_to_erg);
    }
  }
  n = vals.size();
  if (vals.empty()) {
    med = iqr = std::numeric_limits<double>::quiet_NaN();
    return;
  }
  std::sort(vals.begin(), vals.end());
  auto q = [&](double f) {
    const long idx = std::lround(f * static_cast<double>(vals.size() - 1));
    return vals[static_cast<std::size_t>(std::min<long>(std::max<long>(idx, 0), static_cast<long>(vals.size()) - 1))];
  };
  med = median_of(vals);
  iqr = q(0.75) - q(0.25);
}

struct Candidate {
  double rho_star, y, s;
  EOSPoint pt;
  double g; // 1 + U - That*s + p/rho* + c_E*Ye
  bool clamped;
};

// What placing and following candidates needs.
struct Ctx {
  EntropyEOSView v;
  const std::vector<double> *logrho, *ye;
  const std::vector<double> *mu_nu;
  double lk; // log10 kappa
  double cF; // energy_offset in U units per unit Ye
};

std::size_t search_last(const std::vector<double> &a, double x) {
  // 0-based index of the last element <= x, clamped to [0, n-2].
  const std::size_t n = a.size();
  const std::size_t ub = static_cast<std::size_t>(std::upper_bound(a.begin(), a.end(), x) - a.begin());
  const std::size_t i = ub == 0 ? 0 : ub - 1;
  return std::min(i, n - 2);
}

// The candidates at raw log-density x: every upward zero crossing of mu_nu in
// Ye, linear in its cell, and an edge at which mu_nu points outward.
std::vector<std::pair<double, bool>> mu_roots(const Ctx &c, double x) {
  const std::vector<double> &lr = *c.logrho, &Y = *c.ye;
  x = std::min(std::max(x, lr.front()), lr.back());
  const std::size_t nr = lr.size(), n = Y.size();
  const std::size_t i = search_last(lr, x);
  const double w = (x - lr[i]) / (lr[i + 1] - lr[i]);
  auto gk = [&](std::size_t k) { return (1 - w) * (*c.mu_nu)[i + nr * k] + w * (*c.mu_nu)[i + 1 + nr * k]; };
  std::vector<std::pair<double, bool>> out;
  if (gk(0) > 0) out.emplace_back(Y[0], true);
  for (std::size_t k = 0; k + 1 < n; ++k) {
    const double g0 = gk(k), g1 = gk(k + 1);
    if (g0 <= 0 && 0 < g1) out.emplace_back(Y[k] + (Y[k + 1] - Y[k]) * (-g0 / (g1 - g0)), false);
  }
  if (gk(n - 1) <= 0) out.emplace_back(Y[n - 1], gk(n - 1) < 0);
  return out;
}

Candidate make_candidate(const Ctx &c, double xs, double y, bool clamped) {
  const double rs = std::pow(10.0, xs);
  const double s = c.v.srange(rs, y).s_min;
  const EOSPoint pt = c.v.evaluate(rs, s, y, c.v.u_lo);
  return Candidate{rs, y, s, pt, 1 + pt.U - pt.That * s + pt.p / rs + c.cF * y, clamped};
}

// The candidate at log rho* = xs on the branch whose Ye there is about y_guess.
Candidate candidate_near(const Ctx &c, double xs, double y_guess) {
  const std::vector<std::pair<double, bool>> r = mu_roots(c, xs - c.lk);
  if (r.empty()) fail("cold_beta_slice: no beta-equilibrium root along a branch");
  std::size_t best = 0;
  for (std::size_t k = 1; k < r.size(); ++k) {
    if (std::fabs(r[k].first - y_guess) < std::fabs(r[best].first - y_guess)) best = k;
  }
  return make_candidate(c, xs, r[best].first, r[best].second);
}

// Between two states on one branch, the state at log rho* = xs.
Candidate between(const Ctx &c, const Candidate &a, const Candidate &b, double xs) {
  const double xa = std::log10(a.rho_star), xb = std::log10(b.rho_star);
  const double w = (xs - xa) / (xb - xa);
  return candidate_near(c, xs, (1 - w) * a.y + w * b.y);
}

// A branch's stretch on which the pressure rises.
struct Piece {
  std::vector<Candidate> c;
  std::vector<double> p;
  bool lo_edge, hi_edge;
};

std::vector<Piece> stable_pieces(const std::vector<Candidate> &c, const std::vector<std::size_t> &first_of) {
  const std::size_t nc = c.size();
  std::vector<long> nxt(nc, -1), prv(nc, -1);
  for (std::size_t j = 0; j + 2 < first_of.size(); ++j) {
    const std::size_t A0 = first_of[j], A1 = first_of[j + 1], B0 = first_of[j + 1], B1 = first_of[j + 2];
    if (A0 == A1 || B0 == B1) continue;
    for (std::size_t a = A0; a < A1; ++a) {
      std::size_t b = B0;
      for (std::size_t k = B0 + 1; k < B1; ++k)
        if (std::fabs(c[k].y - c[a].y) < std::fabs(c[b].y - c[a].y)) b = k;
      std::size_t back = A0;
      for (std::size_t k = A0 + 1; k < A1; ++k)
        if (std::fabs(c[k].y - c[b].y) < std::fabs(c[back].y - c[b].y)) back = k;
      if (back == a) {
        nxt[a] = static_cast<long>(b);
        prv[b] = static_cast<long>(a);
      }
    }
  }
  const std::size_t nsamples = first_of.size() - 1;
  auto sample = [&](std::size_t k) {
    return static_cast<std::size_t>(std::upper_bound(first_of.begin(), first_of.end(), k) - first_of.begin()) - 1;
  };
  std::vector<Piece> pieces;
  auto keep = [&](const std::vector<std::size_t> &cur) {
    if (cur.size() < 2) return;
    Piece pc;
    for (std::size_t k : cur) {
      pc.c.push_back(c[k]);
      pc.p.push_back(c[k].pt.p);
    }
    pc.lo_edge = sample(cur.front()) == 0;
    pc.hi_edge = sample(cur.back()) == nsamples - 1;
    pieces.push_back(std::move(pc));
  };
  for (std::size_t a = 0; a < nc; ++a) {
    if (prv[a] != -1) continue;
    std::vector<std::size_t> cur{a};
    std::size_t k = a;
    while (nxt[k] != -1) {
      const std::size_t k2 = static_cast<std::size_t>(nxt[k]);
      if (c[k2].pt.p > c[k].pt.p) {
        cur.push_back(k2);
      } else {
        keep(cur);
        cur = {k2};
      }
      k = k2;
    }
    keep(cur);
  }
  return pieces;
}

std::size_t bracket(const Piece &pc, double p) { return search_last(pc.p, p); }

double piece_g(const Piece &pc, double p) {
  const std::size_t k = bracket(pc, p);
  const double w = (p - pc.p[k]) / (pc.p[k + 1] - pc.p[k]);
  return (1 - w) * pc.c[k].g + w * pc.c[k + 1].g;
}

// The state on a piece at pressure p, by bisection in log rho*.
Candidate piece_state(const Ctx &ctx, const Piece &pc, double p) {
  const std::size_t k = bracket(pc, p);
  const Candidate &a = pc.c[k], &b = pc.c[k + 1];
  if (p <= a.pt.p) return a;
  if (p >= b.pt.p) return b;
  Candidate lo = a, hi = b;
  for (int it = 0; it < 100; ++it) {
    const double mid = 0.5 * (std::log10(lo.rho_star) + std::log10(hi.rho_star));
    if (mid == std::log10(lo.rho_star) || mid == std::log10(hi.rho_star)) break;
    const Candidate st = between(ctx, a, b, mid);
    if (st.pt.p < p) {
      lo = st;
    } else {
      hi = st;
    }
  }
  return p - lo.pt.p <= hi.pt.p - p ? lo : hi;
}

// The least-g piece at each pressure, as runs joined at phase transitions.
void gibbs_envelope(const Ctx &ctx, const std::vector<Piece> &pieces, std::vector<Candidate> &verts,
                    std::vector<char> &jump_after, std::vector<ColdBetaJump> &jumps) {
  double lo_max = -INFINITY, hi_min = INFINITY, first_min = INFINITY, last_max = -INFINITY;
  bool any_lo = false, any_hi = false;
  for (const Piece &pc : pieces) {
    first_min = std::min(first_min, pc.p.front());
    last_max = std::max(last_max, pc.p.back());
    if (pc.lo_edge) {
      lo_max = std::max(lo_max, pc.p.front());
      any_lo = true;
    }
    if (pc.hi_edge) {
      hi_min = std::min(hi_min, pc.p.back());
      any_hi = true;
    }
  }
  const double p_min = any_lo ? lo_max : first_min;
  const double p_max = any_hi ? hi_min : last_max;
  if (!(p_min < p_max)) fail("cold_beta_slice: the branches cut off by the box share no pressure");
  std::vector<double> P{p_min, p_max};
  for (const Piece &pc : pieces)
    for (double p : pc.p)
      if (p_min <= p && p <= p_max) P.push_back(p);
  std::sort(P.begin(), P.end());
  P.erase(std::unique(P.begin(), P.end()), P.end());
  const long L = static_cast<long>(P.size());
  auto Pc = [&](long m) { return P[static_cast<std::size_t>(std::min(std::max(m, 0L), L - 1))]; };
  auto active = [&](double pl, double pr) {
    std::vector<long> a;
    for (std::size_t q = 0; q < pieces.size(); ++q)
      if (pieces[q].p.front() <= pl && pieces[q].p.back() >= pr) a.push_back(static_cast<long>(q));
    return a;
  };
  auto ginterp = [&](long q, double p) { return piece_g(pieces[static_cast<std::size_t>(q)], p); };

  std::vector<std::tuple<long, double, double>> runs;
  long cur = -1;
  double start = P[0];
  auto switch_to = [&](long nw, double ps) {
    runs.emplace_back(cur, start, ps);
    cur = nw;
    start = ps;
  };
  auto crossing = [&](long nw, long m) {
    const Piece &A = pieces[static_cast<std::size_t>(cur)], &B = pieces[static_cast<std::size_t>(nw)];
    auto Delta = [&](double p) { return piece_state(ctx, A, p).g - piece_state(ctx, B, p).g; };
    const double lim_lo = std::max(A.p.front(), B.p.front()), lim_hi = std::min(A.p.back(), B.p.back());
    for (long k = 0; k <= 8; ++k) {
      double lo = std::max(Pc(m - k), lim_lo), hi = std::min(Pc(m + 1 + k), lim_hi);
      if (!(lo < hi && Delta(lo) <= 0 && 0 <= Delta(hi))) continue;
      for (int it = 0; it < 100; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) break;
        if (Delta(mid) <= 0) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      return 0.5 * (lo + hi);
    }
    // No crossing: a branch born below the current one, or the current one
    // ending above the next. Switch there; g then jumps.
    if (Pc(m - 8) <= lim_lo && lim_lo <= Pc(m + 9) && Delta(lim_lo) > 0) return lim_lo;
    if (Pc(m - 8) <= lim_hi && lim_hi <= Pc(m + 9) && Delta(lim_hi) < 0) return lim_hi;
    const double pl = Pc(m), pr = Pc(m + 1);
    const double dl = ginterp(cur, pl) - ginterp(nw, pl), dr = ginterp(cur, pr) - ginterp(nw, pr);
    return dl < dr ? std::min(std::max(pl + (pr - pl) * (-dl / (dr - dl)), pl), pr) : pl;
  };
  for (long m = 0; m + 1 < L; ++m) {
    const double pl = P[static_cast<std::size_t>(m)], pr = P[static_cast<std::size_t>(m + 1)];
    const std::vector<long> act = active(pl, pr);
    if (act.empty()) {
      std::ostringstream os;
      os << "cold_beta_slice: no equilibrium branch covers p in [" << pl << ", " << pr << "]";
      fail(os.str());
    }
    long bl = act[0], br = act[0];
    for (long q : act) {
      if (ginterp(q, pl) < ginterp(bl, pl)) bl = q;
      if (ginterp(q, pr) < ginterp(br, pr)) br = q;
    }
    if (cur == -1) {
      cur = bl;
    } else if (bl != cur) {
      const bool in_act = std::find(act.begin(), act.end(), cur) != act.end();
      switch_to(bl, in_act ? crossing(bl, m - 1) : pl);
    }
    if (br != cur) switch_to(br, crossing(br, m));
  }
  runs.emplace_back(cur, start, P.back());

  auto add = [&](const Candidate &st, bool jump) {
    if (!verts.empty()) jump_after.push_back(jump ? 1 : 0);
    verts.push_back(st);
  };
  for (std::size_t r = 0; r < runs.size(); ++r) {
    const long q = std::get<0>(runs[r]);
    const double ps = std::get<1>(runs[r]), pe = std::get<2>(runs[r]);
    const Piece &pc = pieces[static_cast<std::size_t>(q)];
    if (r == 0) add(piece_state(ctx, pc, ps), false); // later runs start with the jump's high side
    for (const Candidate &st : pc.c)
      if (ps < st.pt.p && st.pt.p < pe && st.rho_star > verts.back().rho_star) add(st, false);
    const Candidate last = piece_state(ctx, pc, pe);
    if (last.rho_star > verts.back().rho_star) add(last, false);
    if (r + 1 < runs.size()) {
      const Candidate lo = verts.back();
      const Candidate hi = piece_state(ctx, pieces[static_cast<std::size_t>(std::get<0>(runs[r + 1]))], pe);
      add(hi, true);
      jumps.push_back(ColdBetaJump{pe, lo.g, hi.g - lo.g, lo.rho_star, hi.rho_star, lo.y, hi.y});
    }
  }
  // Rounding-level mismatches at a crossing count as none.
  for (ColdBetaJump &j : jumps)
    if (std::fabs(j.g_mismatch) <= 1e-12 * j.g) j.g_mismatch = 0;
}

Ctx slice_ctx(const ColdBetaSlice &sl) {
  return Ctx{sl.eos, &sl.logrho, &sl.ye_axis, &sl.mu_nu, std::log10(sl.eos.kappa),
             sl.eos.conv_t / sl.eos.kappa * sl.energy_offset};
}

Candidate slice_candidate(const ColdBetaSlice &sl, std::size_t i) {
  const EOSPoint pt = sl.eos.evaluate(sl.rho_star[i], sl.s[i], sl.ye[i], sl.eos.u_lo);
  return Candidate{sl.rho_star[i], sl.ye[i], sl.s[i], pt, sl.g[i], sl.clamped[i] != 0};
}

BetaEquilibrium result(const Candidate &c) {
  return BetaEquilibrium{c.rho_star, c.y, c.s, c.pt, c.g, c.pt.flags | (c.clamped ? flag_clamp_ye : 0u)};
}

enum class Key { rho, p, g };

BetaEquilibrium lookup(const ColdBetaSlice &sl, Key key, double val) {
  const std::vector<double> &arr = key == Key::rho ? sl.rho_star : (key == Key::p ? sl.p : sl.g);
  const char *name = key == Key::rho ? "rho*" : (key == Key::p ? "p" : "g");
  if (!(arr.front() <= val && val <= arr.back())) {
    std::ostringstream os;
    os << "beta_equilibrium: " << name << " = " << val << " is outside the slice's range [" << arr.front() << ", "
       << arr.back() << "]";
    fail(os.str());
  }
  const std::size_t i = search_last(arr, val);
  if (val == arr[i + 1]) return result(slice_candidate(sl, i + 1));
  if (val == arr[i]) return result(slice_candidate(sl, i));
  if (sl.jump_after[i]) {
    if (key == Key::rho) {
      std::ostringstream os;
      os << "beta_equilibrium: rho* = " << val << " lies in the density gap of a phase transition, between "
         << arr[i] << " and " << arr[i + 1];
      fail(os.str());
    }
    return result(slice_candidate(sl, i + 1));
  }
  const Ctx ctx = slice_ctx(sl);
  const Candidate a = slice_candidate(sl, i), b = slice_candidate(sl, i + 1);
  if (key == Key::rho) return result(between(ctx, a, b, std::log10(val)));
  auto f = [&](const Candidate &c) { return key == Key::p ? c.pt.p : c.g; };
  Candidate lo = a, hi = b;
  for (int it = 0; it < 100; ++it) {
    const double mid = 0.5 * (std::log10(lo.rho_star) + std::log10(hi.rho_star));
    if (mid == std::log10(lo.rho_star) || mid == std::log10(hi.rho_star)) break;
    const Candidate st = between(ctx, a, b, mid);
    if (f(st) < val) {
      lo = st;
    } else {
      hi = st;
    }
  }
  return result(val - f(lo) <= f(hi) - val ? lo : hi);
}

} // namespace

ColdBetaSlice cold_beta_slice(const RawTable &table, const EntropyEOS &eos, int refine, double munu_offset,
                              double energy_offset) {
  for (const char *f : {"mu_e", "muhat"}) {
    if (!table.has_field(f)) fail(std::string("cold_beta_slice: table has no '") + f + "' field");
  }
  if (table.nrho() < 2 || table.nye() < 2) fail("cold_beta_slice: table needs at least two rho and two Ye points");
  const double lk = std::log10(eos.kappa());
  auto same = [](double a, double b) { return std::fabs(a - b) <= 1e-8 * std::max(1.0, std::fabs(b)); };
  if (!(same(table.logrho().front() + lk, eos.x_lo()) && same(table.logrho().back() + lk, eos.x_hi()) &&
        same(table.ye().front(), eos.y_lo()) && same(table.ye().back(), eos.y_hi()) &&
        same(table.logtemp().front(), eos.u_lo()))) {
    fail("cold_beta_slice: the table's axes do not match the EOS's box; pass the table the EOS was built from");
  }
  if (refine < 1) fail("cold_beta_slice: refine must be >= 1");

  ColdBetaSlice sl;
  sl.eos = eos.view();
  sl.logrho = table.logrho();
  sl.ye_axis = table.ye();
  const std::size_t nr = table.nrho(), ny = table.nye();
  const std::vector<double> &mue = table.field("mu_e"), &muh = table.field("muhat");
  std::vector<double> d(nr * ny);
  for (std::size_t k = 0; k < ny; ++k) {
    for (std::size_t i = 0; i < nr; ++i) {
      d[i + nr * k] = mue[table.index(i, 0, k)] - muh[table.index(i, 0, k)];
      if (!std::isfinite(d[i + nr * k])) fail("cold_beta_slice: non-finite mu_e or muhat on the coldest row");
    }
  }
  // The criterion's offset, from muhat's own convention, not from munu.
  const double c_mu = muhat_offset(table, "cold_beta_slice", munu_offset);
  if (table.has_field("munu")) {
    const std::vector<double> &munu = table.field("munu");
    std::size_t cnt = 0;
    for (std::size_t k = 0; k < ny; ++k)
      for (std::size_t i = 0; i < nr; ++i)
        if (std::fabs(munu[table.index(i, 0, k)] - (d[i + nr * k] + c_mu)) > 1e-3) ++cnt;
    sl.munu_mismatch = static_cast<double>(cnt) / static_cast<double>(d.size());
  } else {
    sl.munu_mismatch = std::numeric_limits<double>::quiet_NaN();
  }
  double c_E;
  if (std::isfinite(energy_offset)) {
    c_E = energy_offset;
  } else {
    double med, iqr;
    std::size_t n;
    electron_offset(table, d, eos.m_B_table_g(), med, iqr, n);
    if (!(n >= 10 && std::fabs(med - m_electron_MeV) <= 0.02 && iqr <= 0.05)) {
      std::ostringstream os;
      os << "cold_beta_slice: above 10^13.5 g/cc, (mu_e - muhat) - m_B d(eps)/dYe has median " << med
         << " MeV and interquartile range " << iqr << " MeV over " << n << " nodes, not the electron's rest mass "
         << m_electron_MeV << " MeV; the table's energy and chemical potentials do not fit one convention. "
         << "Pass energy_offset (MeV) explicitly.";
      fail(os.str());
    }
    c_E = c_mu + m_electron_MeV;
  }
  sl.munu_offset = c_mu;
  sl.energy_offset = c_E;
  sl.mu_nu.resize(d.size());
  for (std::size_t n = 0; n < d.size(); ++n) sl.mu_nu[n] = d[n] + c_mu;
  const Ctx ctx = slice_ctx(sl);

  // Candidates at refined densities across the box, each on the fitted cold edge.
  std::vector<Candidate> cands;
  std::vector<std::size_t> first_of;
  std::vector<double> xs;
  for (std::size_t i = 0; i + 1 < nr; ++i)
    for (int r = 0; r < refine; ++r) xs.push_back(sl.logrho[i] + r * (sl.logrho[i + 1] - sl.logrho[i]) / refine);
  xs.push_back(sl.logrho.back());
  for (double x : xs) {
    first_of.push_back(cands.size());
    for (const auto &yc : mu_roots(ctx, x)) cands.push_back(make_candidate(ctx, x + ctx.lk, yc.first, yc.second));
  }
  first_of.push_back(cands.size());

  const std::vector<Piece> pieces = stable_pieces(cands, first_of);
  if (pieces.empty()) fail("cold_beta_slice: no branch of beta-equilibrium states found");
  std::vector<Candidate> verts;
  gibbs_envelope(ctx, pieces, verts, sl.jump_after, sl.jumps);

  for (const Candidate &c : verts) {
    sl.rho_star.push_back(c.rho_star);
    sl.ye.push_back(c.y);
    sl.s.push_back(c.s);
    sl.p.push_back(c.pt.p);
    sl.h.push_back(c.pt.h);
    sl.g.push_back(c.g);
    sl.clamped.push_back(c.clamped ? 1 : 0);
  }
  // The two sides of a jump agree in p only to rounding; they are one
  // pressure by construction. g is held at the low side's value where a
  // branch born below it would make it decrease.
  std::size_t ji = 0;
  for (std::size_t j = 0; j < sl.jump_after.size(); ++j) {
    if (!sl.jump_after[j]) continue;
    if (std::fabs(sl.p[j + 1] - sl.p[j]) <= 1e-9 * sl.p[j]) sl.p[j + 1] = sl.p[j];
    if (sl.jumps[ji].g_mismatch <= 0) sl.g[j + 1] = sl.g[j];
    sl.jumps[ji].p = sl.p[j];
    sl.jumps[ji].g = sl.g[j];
    ++ji;
  }
  if (!(std::is_sorted(sl.rho_star.begin(), sl.rho_star.end()) && std::is_sorted(sl.p.begin(), sl.p.end()) &&
        std::is_sorted(sl.g.begin(), sl.g.end()))) {
    fail("cold_beta_slice: the slice is not monotone in rho*, p and g");
  }
  return sl;
}

BetaEquilibrium beta_equilibrium_at_rho(const ColdBetaSlice &sl, double rho_star) {
  return lookup(sl, Key::rho, rho_star);
}
BetaEquilibrium beta_equilibrium_at_p(const ColdBetaSlice &sl, double p) { return lookup(sl, Key::p, p); }
BetaEquilibrium beta_equilibrium_at_g(const ColdBetaSlice &sl, double g) { return lookup(sl, Key::g, g); }

} // namespace eeos
