// tools/eos_repair.cpp — M1 repair harness (CODE.md "Repair harness").
//
// A thin main() over entropy_eos: reads a stellarcollapse-format table,
// checks it (check_table), repairs it in memory (repair_table), and either
// reports what would change (--check-only) or writes a repaired copy plus a
// repair-provenance group and an optional human-readable log. No physics
// or table logic lives here -- see entropy_eos/host/{check,repair}.hpp for
// that.
//
// Re-repairing an output of this tool is a supported, first-class operation
// (M3j): OUT.h5 inherits IN.h5's repair group through the writer's
// passthrough copy, so a second run appends "/repair_2" if it finds anything
// to change and appends nothing at all -- exit 0 -- if it does not. Running
//   eos_repair repaired.h5 out.h5
// is therefore the idempotence check for a repaired table.
//
//   eos_repair IN.h5 OUT.h5 [--min-slope-s X] [--min-slope-loge X]
//              [--no-seam-blend] [--no-spline-safe] [--no-spline-safe-3d]
//              [--no-causal-cap] [--cs2-cap X] [--causal-mono-slack X]
//              [--trim-t-hi N] [--free-energy-monotone]
//              [--no-first-law-refit | --first-law-concave] [--m-B GRAMS]
//              [--log FILE]
//   eos_repair --check-only IN.h5 [the same options, without --log]
//   eos_repair --version
//
// Exit codes: 0 = already clean (which includes re-repairing an
// already-repaired table), 1 = repaired (or would repair, under
// --check-only), 2 = fatal structural problem or other runtime error,
// 64 = usage error.

#include "entropy_eos/entropy_eos.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kExitOk = 0;
constexpr int kExitChanged = 1;
constexpr int kExitFatal = 2;
constexpr int kExitUsage = 64;

// Recorded in the "/repair" provenance group and the human-readable log.
// Derived from EEOS_VERSION_STRING rather than a literal of its own: the
// thing a reader of a repaired table wants to know is which entropy_eos
// produced it, and a per-tool number would have to be bumped separately
// (this one never was -- it still said 0.1 at 1.0.0).
const char *const kToolVersion = "entropy_eos eos_repair " EEOS_VERSION_STRING;

void print_usage(std::ostream &os) {
  os << "usage:\n"
        "  eos_repair IN.h5 OUT.h5 [--min-slope-s X] [--min-slope-loge X]\n"
        "             [--no-seam-blend] [--no-spline-safe] [--no-spline-safe-3d]\n"
        "             [--no-causal-cap] [--cs2-cap X] [--causal-mono-slack X]\n"
        "             [--trim-t-hi N] [--free-energy-monotone]\n"
        "             [--no-first-law-refit | --first-law-concave] [--m-B GRAMS]\n"
        "             [--log FILE]\n"
        "  eos_repair --check-only IN.h5 [the same options, without --log]\n"
        "  eos_repair --version\n"
        "\n"
        "First -- unless --no-seam-blend -- the seam-blend stage (1.2.0, CODE.md\n"
        "milestone M3k) finds rho-column stitching seams (a localized level step\n"
        "in \"logpress\" across a few rho cells, at the same cells for every Ye,\n"
        "fading out in T; the Hempel DD2/SFHo tables have one at rho ~ 1.4e7\n"
        "g/cc above ~70 MeV) and replaces a window around each with a smooth\n"
        "C^2 blend of the two sides, in \"entropy\", \"logenergy\" and\n"
        "\"logpress\" alike -- the only stage that edits \"logpress\". A seam\n"
        "that does not fade out within the rows where it can be followed is\n"
        "reported, not blended. Then it repairs the table so that \"entropy\" and\n"
        "\"logenergy\" are strictly monotone increasing in temperature at every\n"
        "(rho, Ye): L2 isotonic regression (PAVA) followed by a minimum-slope\n"
        "strictification pass (see CODE.md \"Repair harness\"), then -- unless\n"
        "--no-spline-safe -- a per-column audit-driven smoothing loop\n"
        "(M2c-prime, eos-adapter-F-to-U.md S4) that fits the same C^2\n"
        "not-a-knot cubic B-spline the adapter build uses to each (rho, Ye)\n"
        "column and nudges any cell where the fitted spline's derivative dips\n"
        "to <= 0 between nodes (a near-plateau immediately adjacent to a steep\n"
        "recovery can ring the spline non-monotone there even though the raw\n"
        "data is monotone), then re-runs PAVA + strictification and re-audits,\n"
        "up to a bounded number of rounds. Then -- unless --no-spline-safe-3d\n"
        "-- a tensor-product 3D audit-driven diffusion stage (M2d-1, CODE.md\n"
        "\"open decision 4\") that fits the *whole* field as one tensor-product\n"
        "spline and fixes cross-column violations (two neighboring columns\n"
        "individually monotone but blending non-monotone between them) that no\n"
        "per-column repair can see, let alone fix. Finally -- unless\n"
        "--no-causal-cap -- the causal-cap stage (M3f,\n"
        "eos-causality-repair.md), which enforces the other hard requirement\n"
        "of eos-adapter-F-to-U.md S8: causality, 0 < c_s^2 < 1, of the\n"
        "potential U the adapter builds from those same two splines. It audits\n"
        "c_s^2 on a refined grid through the analytic chain rule and, wherever\n"
        "it finds a violation run reaching the rho_max edge, projects\n"
        "\"logenergy\" (only) onto the causal Lipschitz envelope along adiabats\n"
        "-- a logged physics edit to a region that is already unphysical by the\n"
        "table's own stored cs2 column, exactly like the monotonicity repair.\n"
        "Interior violation spikes (the sigma_T pockets) and c_s^2 <= 0 samples\n"
        "are reported, never edited. Structural problems (bad axes, non-finite\n"
        "values, missing required fields or attributes) are fatal and are never\n"
        "repaired -- they indicate a broken file, not physics noise.\n"
        "\n"
        "positional arguments:\n"
        "  IN.h5               input table (stellarcollapse.org / O'Connor-Ott\n"
        "                      HDF5 layout); never modified\n"
        "  OUT.h5              repaired output table; must differ from IN.h5.\n"
        "                      Written as a faithful copy of IN.h5 with the\n"
        "                      repaired fields replaced. A run that changed\n"
        "                      something appends a repair-provenance group,\n"
        "                      named \"/repair\" or -- when IN.h5 already carried\n"
        "                      one, i.e. when re-repairing -- \"/repair_2\",\n"
        "                      \"/repair_3\", ..., so the chain stays auditable\n"
        "                      through each group's own input checksum. A run\n"
        "                      that changed nothing appends no group: OUT.h5 is\n"
        "                      then a byte-faithful copy carrying IN.h5's own\n"
        "                      provenance, and the exit code is 0.\n"
        "\n"
        "options:\n"
        "  --check-only        report what would be repaired; write nothing\n"
        "  --min-slope-s X     minimum entropy slope per T grid step (absolute,\n"
        "                      kB/baryon; default: RepairOptions::min_slope_entropy)\n"
        "  --min-slope-loge X  minimum logenergy slope per T grid step (absolute,\n"
        "                      log10(erg/g); default: RepairOptions::min_slope_logenergy)\n"
        "  --no-seam-blend     skip the seam-blend stage\n"
        "                      (RepairOptions::seam_blend = false); stitching\n"
        "                      seams then pass through unchanged. On by default.\n"
        "  --no-spline-safe    skip the per-column spline-safe smoothing loop\n"
        "                      (RepairOptions::spline_safe = false); repair is\n"
        "                      then plain PAVA + strictification, as before\n"
        "                      M2c-prime. On by default.\n"
        "  --no-spline-safe-3d skip the tensor-product 3D spline-safe stage\n"
        "                      (RepairOptions::spline_safe_3d = false). On by\n"
        "                      default.\n"
        "  --no-causal-cap     skip the causal-cap stage\n"
        "                      (RepairOptions::causal_cap = false); the table's\n"
        "                      acausal high-density corner then passes through\n"
        "                      unchanged. On by default.\n"
        "  --free-energy-monotone  2.0.0, opt-in: make the free energy\n"
        "                      Phi = eps - T s non-increasing in T per column by\n"
        "                      editing logenergy; columns where eps would stop\n"
        "                      increasing are skipped and counted\n"
        "                      (RepairOptions::free_energy_monotone)\n"
        "  --no-first-law-refit  skip the first-law refit, which is ON by default\n"
        "                      since 2.0.0: in columns that violate the first-law\n"
        "                      bracket the entropy steps are moved into it (energy\n"
        "                      kept); columns with negative entropy or where s would\n"
        "                      stop increasing are skipped, and a guard keeps only\n"
        "                      edits the other stages would leave alone and that\n"
        "                      grow no (4,4,4) or c_s^2 audit count\n"
        "                      (RepairOptions::first_law_refit = false pins the 1.x\n"
        "                      repair). --first-law-refit turns it back on; the\n"
        "                      later of the two wins.\n"
        "  --first-law-concave the refit's other form: a concave non-increasing Phi,\n"
        "                      editing entropy and logenergy\n"
        "                      (RepairOptions::first_law_entropy_only = false);\n"
        "                      a usage error together with --no-first-law-refit\n"
        "  --m-B GRAMS         the table's baryon mass, used by the first-law refit\n"
        "                      and --free-energy-monotone (default the amu; SRO and\n"
        "                      APR tables use 1.67492749804e-24)\n"
        "  --cs2-cap X         target slope of the causality projection, in\n"
        "                      units of c^2 (RepairOptions::cs2_cap; default\n"
        "                      0.95 -- deliberately below the audit threshold\n"
        "                      cs2_max = 1.0, so the gap absorbs refit ringing\n"
        "                      and leaves the con2prim Newton some 1 - c_s^2\n"
        "                      conditioning headroom; 0.99 reproduces releases\n"
        "                      before 1.3.0)\n"
        "  --causal-mono-slack X\n"
        "                      the causality projection's tolerance on the\n"
        "                      logenergy monotonicity count, as a fraction of\n"
        "                      the count before the stage\n"
        "                      (RepairOptions::causal_mono_slack; default\n"
        "                      0.001). A projection that removes acausal\n"
        "                      samples is kept if it adds at most that many\n"
        "                      monotonicity violation samples; otherwise the\n"
        "                      whole stage is reverted. 0 is the strict rule\n"
        "                      of releases before 1.3.0. Recorded in the\n"
        "                      provenance group.\n"
        "  --trim-t-hi N       how many of the hottest T rows to drop from the\n"
        "                      table before repairing it (RepairOptions::\n"
        "                      trim_t_hi_rows, default 1): OUT.h5's T axis is\n"
        "                      that many rows shorter, so every row in it is a\n"
        "                      repaired row. The count already dropped is stored\n"
        "                      in OUT.h5 (\"eeos_t_hi_rows_dropped\"), so\n"
        "                      re-repairing it drops nothing more. 0 keeps every\n"
        "                      row, as before 1.2.0. Recorded in the provenance\n"
        "                      group.\n"
        "  --log FILE          write a human-readable repair log to FILE (not\n"
        "                      valid together with --check-only)\n"
        "  -h, --help          print this message\n"
        "\n"
        "exit codes:\n"
        "  0   table already satisfied the requirements (no changes needed/made) --\n"
        "      including the re-repair case, where IN.h5 is itself an eos_repair\n"
        "      output and this run found nothing left to do\n"
        "  1   one or more values were repaired (or would be, under --check-only)\n"
        "  2   fatal structural problem in IN.h5, or another runtime error (see stderr)\n"
        "  64  usage error\n";
}

struct ParsedArgs {
  bool check_only = false;
  bool have_min_slope_s = false;
  double min_slope_s = 0.0;
  bool have_min_slope_loge = false;
  double min_slope_loge = 0.0;
  bool no_seam_blend = false;
  bool no_spline_safe = false;
  bool no_spline_safe_3d = false;
  bool no_causal_cap = false;
  bool free_energy_monotone = false;
  bool first_law_refit = true;
  bool first_law_concave = false;
  bool have_m_B = false;
  double m_B = 0.0;
  bool have_cs2_cap = false;
  double cs2_cap = 0.0;
  bool have_causal_mono_slack = false;
  double causal_mono_slack = 0.0;
  bool have_trim_t_hi = false;
  long long trim_t_hi = 0;
  bool have_log = false;
  std::string log_path;
  std::vector<std::string> positionals;
};

// Parses argv into `out`. On success returns true; on -h/--help or any
// argument error, prints usage to stderr and returns false (main() maps that
// to exit 64, uniformly for both cases per CODE.md/the tool spec).
bool parse_args(const std::vector<std::string> &args, ParsedArgs &out) {
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string &a = args[i];

    if (a == "-h" || a == "--help") {
      print_usage(std::cerr);
      return false;
    } else if (a == "--check-only") {
      out.check_only = true;
    } else if (a == "--min-slope-s") {
      if (i + 1 >= args.size()) {
        std::cerr << "eos_repair: option '--min-slope-s' requires a value\n\n";
        print_usage(std::cerr);
        return false;
      }
      try {
        out.min_slope_s = std::stod(args[++i]);
      } catch (const std::exception &) {
        std::cerr << "eos_repair: invalid number for --min-slope-s: '" << args[i] << "'\n\n";
        print_usage(std::cerr);
        return false;
      }
      out.have_min_slope_s = true;
    } else if (a == "--min-slope-loge") {
      if (i + 1 >= args.size()) {
        std::cerr << "eos_repair: option '--min-slope-loge' requires a value\n\n";
        print_usage(std::cerr);
        return false;
      }
      try {
        out.min_slope_loge = std::stod(args[++i]);
      } catch (const std::exception &) {
        std::cerr << "eos_repair: invalid number for --min-slope-loge: '" << args[i] << "'\n\n";
        print_usage(std::cerr);
        return false;
      }
      out.have_min_slope_loge = true;
    } else if (a == "--no-seam-blend") {
      out.no_seam_blend = true;
    } else if (a == "--no-spline-safe") {
      out.no_spline_safe = true;
    } else if (a == "--no-spline-safe-3d") {
      out.no_spline_safe_3d = true;
    } else if (a == "--no-causal-cap") {
      out.no_causal_cap = true;
    } else if (a == "--free-energy-monotone") {
      out.free_energy_monotone = true;
    } else if (a == "--first-law-refit") {
      out.first_law_refit = true;
    } else if (a == "--no-first-law-refit") {
      out.first_law_refit = false;
    } else if (a == "--first-law-concave") {
      out.first_law_concave = true;
    } else if (a == "--m-B") {
      if (i + 1 >= args.size()) {
        std::cerr << "eos_repair: option '--m-B' requires a value\n\n";
        print_usage(std::cerr);
        return false;
      }
      try {
        out.m_B = std::stod(args[++i]);
      } catch (const std::exception &) {
        out.m_B = 0.0;
      }
      if (!(out.m_B > 0.0)) {
        std::cerr << "eos_repair: --m-B must be a positive number of grams\n\n";
        print_usage(std::cerr);
        return false;
      }
      out.have_m_B = true;
    } else if (a == "--cs2-cap") {
      if (i + 1 >= args.size()) {
        std::cerr << "eos_repair: option '--cs2-cap' requires a value\n\n";
        print_usage(std::cerr);
        return false;
      }
      try {
        out.cs2_cap = std::stod(args[++i]);
      } catch (const std::exception &) {
        std::cerr << "eos_repair: invalid number for --cs2-cap: '" << args[i] << "'\n\n";
        print_usage(std::cerr);
        return false;
      }
      if (!(out.cs2_cap > 0.0) || !(out.cs2_cap < 1.0)) {
        std::cerr << "eos_repair: --cs2-cap must lie strictly between 0 and 1, got '" << args[i]
                  << "'\n\n";
        print_usage(std::cerr);
        return false;
      }
      out.have_cs2_cap = true;
    } else if (a == "--causal-mono-slack") {
      if (i + 1 >= args.size()) {
        std::cerr << "eos_repair: option '--causal-mono-slack' requires a value\n\n";
        print_usage(std::cerr);
        return false;
      }
      try {
        out.causal_mono_slack = std::stod(args[++i]);
      } catch (const std::exception &) {
        std::cerr << "eos_repair: invalid number for --causal-mono-slack: '" << args[i] << "'\n\n";
        print_usage(std::cerr);
        return false;
      }
      if (!(out.causal_mono_slack >= 0.0) || !std::isfinite(out.causal_mono_slack)) {
        std::cerr << "eos_repair: --causal-mono-slack must be finite and >= 0, got '" << args[i]
                  << "'\n\n";
        print_usage(std::cerr);
        return false;
      }
      out.have_causal_mono_slack = true;
    } else if (a == "--trim-t-hi") {
      if (i + 1 >= args.size()) {
        std::cerr << "eos_repair: option '--trim-t-hi' requires a value\n\n";
        print_usage(std::cerr);
        return false;
      }
      try {
        out.trim_t_hi = std::stoll(args[++i]);
      } catch (const std::exception &) {
        std::cerr << "eos_repair: invalid number for --trim-t-hi: '" << args[i] << "'\n\n";
        print_usage(std::cerr);
        return false;
      }
      if (out.trim_t_hi < 0) {
        std::cerr << "eos_repair: --trim-t-hi must be >= 0\n\n";
        print_usage(std::cerr);
        return false;
      }
      out.have_trim_t_hi = true;
    } else if (a == "--log") {
      if (i + 1 >= args.size()) {
        std::cerr << "eos_repair: option '--log' requires a value\n\n";
        print_usage(std::cerr);
        return false;
      }
      out.log_path = args[++i];
      out.have_log = true;
    } else if (!a.empty() && a[0] == '-') {
      std::cerr << "eos_repair: unknown option '" << a << "'\n\n";
      print_usage(std::cerr);
      return false;
    } else {
      out.positionals.push_back(a);
    }
  }

  if (out.first_law_concave && !out.first_law_refit) {
    std::cerr << "eos_repair: --first-law-concave selects the refit's form and is not valid together with "
                 "--no-first-law-refit\n\n";
    print_usage(std::cerr);
    return false;
  }

  if (out.check_only) {
    if (out.have_log) {
      std::cerr << "eos_repair: --log is not valid together with --check-only\n\n";
      print_usage(std::cerr);
      return false;
    }
    if (out.positionals.size() != 1) {
      std::cerr << "eos_repair: --check-only takes exactly one positional argument (IN.h5)\n\n";
      print_usage(std::cerr);
      return false;
    }
  } else {
    if (out.positionals.size() != 2) {
      std::cerr << "eos_repair: expected exactly two positional arguments (IN.h5 OUT.h5)\n\n";
      print_usage(std::cerr);
      return false;
    }
  }

  return true;
}

// Human-readable log per CODE.md "Repair harness": header (tool version,
// input path, fnv1a in hex, options, timestamp), the RepairResult summary,
// then one line per RepairEntry.
void write_log(const std::string &log_path, const std::string &in_path, const std::string &out_path,
               unsigned long long input_fnv1a, const eeos::RepairOptions &options,
               const eeos::RepairResult &result) {
  std::ofstream log(log_path);
  if (!log) {
    throw std::runtime_error("could not open log file '" + log_path + "' for writing");
  }

  const std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
  const std::time_t now_time = std::chrono::system_clock::to_time_t(now);
  std::tm now_tm{};
#if defined(_WIN32)
  gmtime_s(&now_tm, &now_time);
#else
  gmtime_r(&now_time, &now_tm);
#endif

  log << "eos_repair log\n";
  log << "tool_version:        " << kToolVersion << "\n";
  log << "input:               " << in_path << "\n";
  log << "output:              " << out_path << "\n";
  log << "input_fnv1a:         0x" << std::hex << std::setw(16) << std::setfill('0') << input_fnv1a
      << std::dec << std::setfill(' ') << "\n";
  log << "min_slope_entropy:   " << options.min_slope_entropy << "\n";
  log << "min_slope_logenergy: " << options.min_slope_logenergy << "\n";
  log << "seam_blend:          " << (options.seam_blend ? "on" : "off") << "\n";
  log << "seam_tol:            " << options.seam_tol << "\n";
  log << "seam_halfwidth:      " << options.seam_halfwidth << "\n";
  log << "seam_fit_cells:      " << options.seam_fit_cells << "\n";
  log << "spline_safe:         " << (options.spline_safe ? "on" : "off") << "\n";
  log << "spline_safe_3d:      " << (options.spline_safe_3d ? "on" : "off") << "\n";
  log << "causal_cap:          " << (options.causal_cap ? "on" : "off") << "\n";
  log << "cs2_max:             " << options.cs2_max << "\n";
  log << "cs2_cap:             " << options.cs2_cap << "\n";
  log << "causal_rounds_max:   " << options.causal_rounds_max << "\n";
  log << "trace_depth_max:     " << options.trace_depth_max << "\n";
  log << "anchor_pad:          " << options.anchor_pad << "\n";
  log << "causal_mono_slack:   " << options.causal_mono_slack << "\n";
  log << "trim_t_hi_rows:      " << options.trim_t_hi_rows << "\n";
  log << "free_energy_monotone: " << (options.free_energy_monotone ? "on" : "off") << "\n";
  log << "first_law_refit:     " << (options.first_law_refit ? "on" : "off") << "\n";
  log << "first_law_form:      " << (options.first_law_entropy_only ? "entropy-only" : "concave") << "\n";
  log << "m_B_g:               " << std::setprecision(12) << options.m_B_g << std::setprecision(6) << "\n";
  log << "timestamp:           " << std::put_time(&now_tm, "%Y-%m-%dT%H:%M:%SZ") << "\n";
  log << "\n";

  result.print(log);

  if (!result.entries.empty()) {
    log << "\nentries (field (irho,jT,kYe) old -> new):\n";
    log << std::setprecision(10);
    for (const eeos::RepairEntry &e : result.entries) {
      log << e.field << " (" << e.irho << "," << e.jT << "," << e.kYe << ") " << e.old_value << " -> "
          << e.new_value << "\n";
    }
  }
}

// Per-round progress lines for the M2d-1 tensor-product 3D spline-safe
// stage (repair.hpp: "the library itself stays quiet ... tools/eos_repair
// prints these"): one line per field that ran the stage (non-empty
// rounds3d_violation_history), listing every recorded audit's violation
// *sample* count in order (main-loop rounds, then the final (4,4,4)
// verification's own audits -- see RepairResult::FieldSummary's doc
// comment for exactly what each entry means).
void print_rounds3d_progress(std::ostream &os, const eeos::RepairResult &result) {
  for (const eeos::RepairResult::FieldSummary &s : result.summaries) {
    if (s.rounds3d_violation_history.empty()) {
      continue;
    }
    os << "spline-safe-3d " << s.field << ":";
    for (size_t r = 0; r < s.rounds3d_violation_history.size(); ++r) {
      os << " round" << (r + 1) << "_violations=" << s.rounds3d_violation_history[r];
    }
    os << "\n";
  }
}

// The same per-round progress line for the M3f causal-cap stage (repair.hpp:
// the library stays quiet, the tool prints): every main-loop round's c_s^2
// violation *sample* count in order, then the final (4,4,4) verification's
// own count as the last entry.
void print_causal_cap_progress(std::ostream &os, const eeos::RepairResult &result) {
  const eeos::RepairResult::CausalCapSummary &c = result.causal_cap;
  if (c.rounds_violation_history.empty()) {
    return;
  }
  os << "causal-cap:";
  for (size_t r = 0; r + 1 < c.rounds_violation_history.size(); ++r) {
    os << " round" << (r + 1) << "_violations=" << c.rounds_violation_history[r];
  }
  os << " verify444_violations=" << c.rounds_violation_history.back() << "\n";
}

} // namespace

int main(int argc, char **argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);

  // Answered before argument validation (GNU convention): asking which
  // entropy_eos a binary came from should not require valid arguments.
  if (std::find(args.begin(), args.end(), "--version") != args.end()) {
    std::cout << "eos_repair (entropy_eos) " EEOS_VERSION_STRING "\n";
    return kExitOk;
  }

  ParsedArgs pa;
  if (!parse_args(args, pa)) {
    return kExitUsage;
  }

  const std::string in_path = pa.positionals[0];
  const std::string out_path = pa.check_only ? std::string() : pa.positionals[1];

  if (!pa.check_only && out_path == in_path) {
    std::cerr << "eos_repair: OUT.h5 must differ from IN.h5 -- refusing to modify the input\n\n";
    print_usage(std::cerr);
    return kExitUsage;
  }

  try {
    eeos::RawTable table = eeos::read_stellarcollapse(in_path);

    // Structural problems are fatal, never repaired (CODE.md "Repair
    // harness"): check first, and bail before touching anything.
    const eeos::CheckReport report = eeos::check_table(table);
    if (report.status == eeos::Status::fatal) {
      report.print(std::cerr);
      return kExitFatal;
    }

    eeos::RepairOptions repair_opts;
    if (pa.have_min_slope_s) {
      repair_opts.min_slope_entropy = pa.min_slope_s;
    }
    if (pa.have_min_slope_loge) {
      repair_opts.min_slope_logenergy = pa.min_slope_loge;
    }
    if (pa.no_seam_blend) {
      repair_opts.seam_blend = false;
    }
    if (pa.no_spline_safe) {
      repair_opts.spline_safe = false;
    }
    if (pa.no_spline_safe_3d) {
      repair_opts.spline_safe_3d = false;
    }
    if (pa.no_causal_cap) {
      repair_opts.causal_cap = false;
    }
    repair_opts.free_energy_monotone = pa.free_energy_monotone;
    repair_opts.first_law_refit = pa.first_law_refit;
    repair_opts.first_law_entropy_only = !pa.first_law_concave;
    if (pa.have_m_B) {
      repair_opts.m_B_g = pa.m_B;
    }
    if (pa.have_cs2_cap) {
      repair_opts.cs2_cap = pa.cs2_cap;
    }
    if (pa.have_causal_mono_slack) {
      repair_opts.causal_mono_slack = pa.causal_mono_slack;
    }
    if (pa.have_trim_t_hi) {
      repair_opts.trim_t_hi_rows = static_cast<int>(pa.trim_t_hi);
    }

    eeos::RepairResult result = eeos::repair_table(table, repair_opts);
    print_rounds3d_progress(std::cout, result);
    print_causal_cap_progress(std::cout, result);
    // 1.2.0: dropping T rows (RepairOptions::trim_t_hi_rows) is a change
    // too, even when no remaining value moved.
    const bool changed = result.status != eeos::Status::ok;

    if (pa.check_only) {
      std::cout << "eos_repair --check-only: "
                << (!changed ? std::string("no repair stage would change the table (0 changes)")
                             : "would repair " + std::to_string(result.entries.size()) +
                                   " value(s) and drop " + std::to_string(result.t_hi_rows_dropped) +
                                   " T row(s)")
                << "\n";
      result.print(std::cout);
      return changed ? kExitChanged : kExitOk;
    }

    eeos::write_stellarcollapse(out_path, table, in_path);
    const unsigned long long input_fnv1a = eeos::fnv1a_file(in_path);

    // A run that changed nothing records nothing (M3j). OUT.h5 is already a
    // faithful copy of IN.h5 -- including whatever repair group IN.h5 itself
    // carried, which write_stellarcollapse() passes straight through -- and
    // an empty group would add a provenance entry saying only "somebody ran
    // eos_repair and it did nothing". Skipping it is what makes
    //   eos_repair repaired.h5 out.h5
    // the natural idempotence check: exit 0, output byte-faithful, the
    // original /repair group still the only one in the file. A run that DID
    // change something appends its own group, numbered ("/repair_2",
    // "/repair_3", ...) when the input already carried one, so a chain of
    // repairs stays auditable through each group's own input_fnv1a.
    if (!changed) {
      std::cout << "eos_repair: wrote '" << out_path << "' (no changes; no new provenance group)\n";
    } else {
      const std::string group_name = eeos::append_repair_group(out_path, result, repair_opts,
                                                                in_path, input_fnv1a, kToolVersion);
      std::cout << "eos_repair: wrote '" << out_path << "' (provenance group '/" << group_name
                << "')\n";
    }
    result.print(std::cout);

    if (pa.have_log) {
      write_log(pa.log_path, in_path, out_path, input_fnv1a, repair_opts, result);
    }

    return changed ? kExitChanged : kExitOk;
  } catch (const std::exception &e) {
    std::cerr << "eos_repair: " << e.what() << "\n";
    return kExitFatal;
  }
}
