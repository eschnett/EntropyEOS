# Code design

Draft v0.2, August 24, 2026. Iterated from v0.1; updated for 2.0.0 on December 1, 2026.
Companion to `con2prim-entropy-rapidity.md` (physics; §11 the state policy),
`eos-adapter-F-to-U.md` (adapter design; its §10 audit list and §11 API are implemented
here) and `eos-free-energy.md` (the opt-in one-field view, M5d). Items marked
**[decide]** are open.

Much of 2.0.0 (M5a–M5e) is ported from EntropyEOS.jl (`~/src/jl/EntropyEOS`), the Julia
translation of this library, which had moved ahead of it between 1.1.0 and 1.3.0. Where
this document quotes numbers measured in Julia, it says so; the design notes there
("State policy", "β-equilibrium", "Composition", "Discipline in `core/`", "Deliberate
deviations from the C++") describe the same designs at greater length. Their
"deviations" are, since 2.0.0, features of the C++ as well.

## Environment

- C++17, multi-core CPU. Parallelism via OpenMP pragmas, used liberally wherever loops
  are independent (guarded by `_OPENMP`; the code still compiles and runs serially
  without it). No `std::thread` machinery.
- C++17 rather than C: `core/` already follows a C-like discipline (POD views, no
  exceptions, no allocation), so the C++ benefit concentrates where it is cheapest to
  keep — RAII around HDF5 handles and memory in the host code, containers for the
  generic table, small templates in the spline/solver kernels, and CUDA (which is C++)
  for M4. If a C or Fortran consumer appears, the plan is a thin `extern "C"` shim over
  the library API, not a rewrite.
- Future: CUDA C++. The library is split along the host/device boundary from day one
  (see layout rules below) so the port is a compiler switch, not a rewrite.
- Code is a library; the standalone executables are thin `main()`s on top of it.
- Naming: library `entropy_eos`, namespace `eeos`.
- Two supported consumption modes, both first-class: (a) **copying the source** — one
  directory to copy, a small fixed set of `.cpp` files added to the consumer's build,
  one umbrella header; (b) **conventional library** — the Makefile builds
  `libentropy_eos.a`, and `make install PREFIX=…` installs it with the headers.
  Consumers write `#include <entropy_eos/…>` in both modes. No
  cmake/configure/autodetection either way. The documented manual compile line must
  always work:
  `c++ -O2 -std=c++17 -fopenmp -I. entropy_eos/host/*.cpp tools/eos_repair.cpp -lhdf5 -o eos_repair`
- **HDF5 is the only external dependency**, confined to the `io_*` translation units.
  Consumers that don't do table I/O themselves (e.g. a GRMHD code embedding only the
  adapter + con2prim) need no HDF5.
- Precision: `double` throughout (`eeos::real` typedef in `defs.hpp`). A `float` variant
  was considered for the GPU port and is not planned (decided for 2.0.0, "Open
  decisions" 7): EntropyEOS.jl measured that single precision cannot resolve the thermal
  energy in cold, dense matter (the coefficients of log₁₀(ε + shift) hold it as a 10⁻⁹
  variation), so a float path would need a different representation first.
- Error handling: host-side build/repair/I-O code may throw; `core/` never throws,
  never allocates — errors are status flags in return structs (device-compatible).

## Versioning

Semantic versioning, recorded in the source; the `main` branch carries the history (no
git tags). **1.0.0** was the first release: M1–M4 complete and measured (see
"Milestones"), the API below stable under the contract in this section. **2.0.0** is the
first MAJOR bump (milestone M5; the list of breaking changes is under M5c). The current
version is **2.0.0**.

### Mechanism

The three numbers live in exactly one place, `core/version.hpp`, and everything else is
derived from them:

- `EEOS_VERSION_MAJOR` / `_MINOR` / `_PATCH` — the numbers themselves; a release bump
  edits this block and nothing else.
- `EEOS_VERSION` — encoded as `major*10000 + minor*100 + patch` via
  `EEOS_VERSION_ENCODE(maj, min, pat)`, so a consumer can guard a feature with
  `#if EEOS_VERSION >= EEOS_VERSION_ENCODE(1, 1, 0)`. This is the piece a plain
  `#define EEOS_VERSION "1.0.0"` cannot give: string literals do not compare.
- `EEOS_VERSION_STRING` — e.g. `"1.1.0"`, *stringified from the numbers*, not spelled out
  again, so it cannot drift out of sync.
- `eeos::version{,_major,_minor,_patch,_string}` — the same values as `constexpr`, for
  `static_assert`, templates, and device code that would rather not use the
  preprocessor.

`core/version.hpp` is in `core/` and header-only precisely so that all of the above is
available to a consumer who embeds only `core/` — no HDF5, no `.cpp` files, nvcc. It is
pulled in by the umbrella header, so `#include <entropy_eos/entropy_eos.hpp>` is enough.

Two things sit on top of it:

- `host/version.hpp` — `library_version()`, `library_version_string()`, and
  `version_matches()`: the version the *compiled* `libentropy_eos.a` was built from,
  against the macros as seen by the *caller's* compilation. This is for consumption mode
  (b) (`make install PREFIX=…`, see "Environment"), where headers and the archive are two
  separately installed artifacts and a stale archive under an updated include tree links
  silently. Mode (a) (copied source) cannot drift and pays nothing for the check. The
  archive also carries an `@(#)entropy_eos-2.0.0` ident string, so
  `strings libentropy_eos.a | grep entropy_eos-` identifies a binary whose provenance is
  otherwise lost.
- `--version` on every tool (`eos_repair`, `eos_test`, `eos_crop`), answered before
  argument validation so a provenance check never has to supply valid arguments, and
  `eos_repair`'s `kToolVersion` — written into the `"/repair"` group's `tool_version`
  attribute — derived from `EEOS_VERSION_STRING` rather than a literal of its own. (The
  per-tool literal it replaced is the argument for deriving: it still read `0.1` at
  1.0.0.)

Deliberately *not* done, consistent with "no cmake/configure/autodetection": nothing is
generated at build time from git, and no `version.hpp.in` is templated by a configure
step. The header is the truth — which also keeps mode (a) honest, since a copied source
tree has no git history of ours to interrogate.

### What a bump means

The public API is the headers under `entropy_eos/`: function signatures, struct layouts,
the `flag_*` bit values, the `Status`/enum values, and the `"/repair"` group's layout.

- **MAJOR** — a change that breaks a consumer at compile time or silently changes what
  existing code means: removed or renamed entities, changed signatures, a struct field
  removed or reordered, the numeric value or meaning of an existing `flag_*` bit
  changed, an incompatible change to the `"/repair"` layout.
- **MINOR** — additions that leave existing code compiling and meaning the same thing:
  new functions, new fields appended to option/result structs, new `flag_*` bits in the
  reserved positions, new options whose defaults preserve behavior, new `"/repair"`
  attributes.
- **PATCH** — fixes with no API surface change at all.

The case peculiar to a numerics library is a change that touches no API but moves the
numbers a consumer gets — a new repair stage, a new extension tail, a different default
`cs2_cap`. The rule here: **computed results are not covered by the version contract**,
because they are measured rather than specified, and because bumping MAJOR for every
improvement (M3f through M3i would each have qualified) would make the number
meaningless. Instead:

- A change to a **default** that moves results beyond round-off requires at least a
  MINOR bump and an explicit "Milestones" entry with measured before/after — as M3f–M3i
  have. The option always stays settable, so a consumer can pin the old behavior.
- Bit-for-bit reproducibility of a *table* is served by provenance, not by the version
  number: the `"/repair"` group records `tool_version`, `input_path`, `input_fnv1a`, and
  every option used, which pins a result far more precisely than a release number can.

### Releasing

1. Edit the three numbers in `core/version.hpp`. No *code* anywhere else names a
   version — `tests/test_version.cpp` included: it checks relations between the
   mechanism's outputs plus a `>= 1.0.0` floor, never the current version, so a bump
   does not touch it either.
2. Update the three places prose names the release: this section's opening line, the
   `Milestones` entry (with what the release contains), and README's
   "Status and testing".
3. `make test && make integration` (the latter with the real tables present locally).
   (The Makefile tracks header dependencies coarsely — every binary depends on every
   header — so the version bump itself forces the rebuild; no `make clean` needed.)
4. Commit on `main`. No git tags — the branch history and `core/version.hpp` are the
   record.

## Layout

```
EntropyEOS/
  CODE.md  con2prim-entropy-rapidity.md  eos-adapter-F-to-U.md  eos-free-energy.md  …
  Makefile                     # trivial: HDF5_DIR variable; tools, tests, lib, install
  entropy_eos/
    entropy_eos.hpp            # umbrella header
    core/                      # header-only, device-ready (the CUDA boundary)
      defs.hpp                 #   real, EEOS_HOST_DEVICE macro, flag bits, nan_real(), kFaceSlack
      version.hpp              #   EEOS_VERSION* macros, eeos::version* (see "Versioning")
      bspline_eval.hpp         #   tensor-product cubic B-spline evaluation, derivs ≤ 2nd
                               #   (bspline_eval3_d3: ≤ 3rd, for the free-energy seams, M5d)
      adapter_eval.hpp         #   EntropyEOSView, EOSPoint, evaluate(), srange(); the
                               #   generic T-solve solve_u(), WP1 pencil, SeedView (M5a),
                               #   two_field_point() (the chain rule, shared with M5d)
      free_energy_eval.hpp     #   FreeEnergyEOSView: one fitted Φ (M5d, opt-in)
      analytic_eos.hpp         #   IdealGasEOS, HybridEOS; lists the EOS interface (M5b)
      composition_eval.hpp     #   CompositionView, composition(): trilinear μ, X, Ā, Z̄ (M5e)
      prim2con.hpp             #   rapidity-form prim2con, templated on the EOS  (M3, M5b)
      con2prim.hpp             #   2×2 Newton + nested 1D fallback; con2prim_start/_finish (M3, M5a)
      faces.hpp                #   the projection's face solves (M5c)
      state_policy.hpp         #   con2prim_safe (level 1), apply_policy (level 2)    (M5c)
    device/                    # opt-in vendor RAII mirrors (M4); header-only, never
                               # included by the umbrella header or compiled into the lib
      mirror_cuda.hpp          #   CudaEntropyEOS (tested on H200); 2.0.0: CudaFreeEnergyEOS,
                               #   CudaComposition, all on one move-only CudaBuffer
      mirror_hip.hpp           #   Hip* = mechanical cuda→hip rename, CI-checked
      mirror_sycl.hpp          #   Sycl* (queue-carrying ctor; core/ needs no
                               #   SYCL support at all -- eos-device-interface.md §3)
    host/                      # host-only: owns memory, may use STL/exceptions
      table.hpp/.cpp           #   RawTable: axes + generic named 3D fields + attributes
      units.hpp/.cpp           #   constants, unit conversions, m_B conventions, κ
      version.hpp/.cpp         #   compiled-library version, header/binary mismatch check
      synthetic.hpp/.cpp       #   manufactured analytic EOS → RawTable (ground truth)
      check.hpp/.cpp           #   table-level diagnostics, library-first (see test harness)
      repair.hpp/.cpp          #   seam-blend + isotonic + spline-safe + causal-cap repair, change log;
                               #   opt-in free-energy stages (M5f)
      bspline_fit.hpp/.cpp     #   B-spline coefficient fitting (banded solves)  (M2)
      adapter_build.hpp/.cpp   #   RawTable → EntropyEOS (fit, extend, κ, audits) (M2);
                               #   BuildOptions; table_fingerprint() (M5e)
      build_extras.hpp         #   window-width bound and seed fit, shared by both builds (M5a)
      free_energy_build.hpp/.cpp   # RawTable → FreeEnergyEOS (M5d)
      analytic_eos.hpp/.cpp    #   validating constructors make_ideal_gas_eos/make_hybrid_eos (M5b)
      composition_build.hpp/.cpp   # RawTable → CompositionTable; muhat_offset() (M5e)
      beta_equilibrium.hpp/.cpp    # cold_beta_slice(), beta_equilibrium_at_* (M5e)
      adapter_audit.hpp/.cpp   #   check_adapter() (M2c; templated over both views, M5d)
      con2prim_audit.hpp/.cpp  #   check_con2prim() (M3b; policy section ported, M5c)
      accuracy_audit.hpp/.cpp  #   check_accuracy(), coarsen_table(): the half-resolution protocol (M5d)
      io_stellarcollapse.hpp/.cpp  # the only files including hdf5.h
      io_compose.hpp/.cpp      #   CompOSE/MUSES backend (planned only; same interface)
  tools/
    eos_repair.cpp             # M1
    repair_tables.sh           # how each known table is repaired (make repair-tables)
    eos_test.cpp               # M1 (staged; grows with M2/M3)
  tests/
    doctest.h                  # vendored single-header framework (committed; nothing to install)
    test_*.cpp
    test_device_cuda.cu        # M4 GPU harness (opt-in build; never part of `make test`)
    check_mirror_parallel.sh   # M4 hip==rename(cuda) text check (runs in CI)
```

Rules that keep the CUDA port honest:

- `core/` is header-only: no STL containers, no exceptions, no virtual functions, no
  I/O, no allocation. Every function is marked `EEOS_HOST_DEVICE` (expands to
  `__host__ __device__` under `__CUDACC__` or `__HIPCC__`; deliberately empty for SYCL
  and plain host builds — see `eos-device-interface.md` §3). It operates on POD *view*
  structs — raw pointers + extents into coefficient arrays — so the same evaluation code
  runs on host or device once the arrays are mirrored. Fast-math is forbidden for any
  target: `core/`'s hand-rolled NaN/finite probes (`v != v`, `(v - v) == 0`) are
  constant-folded to the wrong answer under it.
- `host/` owns all memory (owning `EntropyEOS` holds `std::vector`s and hands out an
  `EntropyEOSView`), does all fitting/repair/I-O, and is never needed on the device.

Two prior-art points for this split, both reached independently: `singularity-eos`/`spiner`
(performance-portable tabulated EOS behind one interface, host and device), and
`primitive-solver`, which rebuilt the Kastaun inversion around compile-time `EOSPolicy` /
`ErrorPolicy` template parameters specifically because virtual dispatch is costly in GPU
kernels — the same reason `core/` forbids it. See [`RELATED.md`](RELATED.md).
- Warm-start state (`u_solved` = ln T) is threaded explicitly through arguments and
  return values; no hidden mutable state anywhere. `evaluate()` is pure and re-entrant.

## Data model

- `RawTable` is the file's content **verbatim**: axes and fields exactly as stored
  (log10 ρ, log10 T, Ye linear; `logenergy`, `entropy`, … in file units), every dataset
  carried (not just the ones we interpret), attributes included. Verbatim matters: any
  convert-at-read/convert-back-at-write round trip would perturb untouched datasets in
  the last bit and silently break the repair tool's byte-faithful-copy guarantee. Typed
  accessors convert on demand (physical ρ, T, ε + shift, …); wholesale unit conversion
  happens once, at the adapter-build boundary (M2).
- Typed accessors exist for the fields the library interprets: `logenergy`
  (+ `energy_shift`) and `entropy` are load-bearing; `logpress` (and `cs2`, `munu`, …
  if present) are consumed by audits only, per the adapter design.
- Storage order: normalized to `field[kYe][jT][iRho]` (ρ fastest, matching the
  stellarcollapse layout) with `at(i,j,k)` helpers. Table sizes (~10⁶ points) make M1
  performance a non-issue; the spline-*coefficient* layout for the M2 hot loop is a
  separate choice (T fastest, so the inner T-solve walks contiguously).
- `units.hpp` holds the physical constants, unit conversions, and the per-format m_B
  convention. **[decide]** m_B source per table family: read from the file where an
  attribute exists, else a documented per-format constant passed explicitly to the
  reader (a silent mismatch is a classic percent-level bug).

## Table formats

- **All four local tables — LS220, SRO, DD2 and SFHo — ship in the
  stellarcollapse.org (O'Connor–Ott) HDF5 layout** (SRO = Schneider–Roberts–Ott 2017,
  DD2/SFHo = the Hempel–Schaffner-Bielich tabulations; all of these codes emit this
  format), so `io_stellarcollapse` is the first and only M1 backend: log10-stored axes and
  energy/pressure, linear entropy, `energy_shift` attribute. Use the HDF5 C API (more
  portable than the C++ API, which many installs don't build).
- **The two Hempel–Schaffner-Bielich tables (added 2026-08-28)** —
  `Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817.h5` (grid 234 × 180 × 60)
  and `Hempel_SFHoEOS_rho222_temp180_ye60_version_1.1_20120817.h5` (222 × 180 × 60) —
  are that same layout with no reader changes at all: same axis names and ordering,
  same `energy_shift` attribute, same auxiliary columns. Their **baryon mass is amu,
  i.e. the library default** (measured through the δ_T discriminator; see the findings
  block below), unlike SRO's m_n, so nothing needs a `--m-B` override. Axes: T from
  0.01 to 158 MeV (10^2.2 — *lower* T_max than the LS220 family's 251 MeV, which is
  what makes their hot seam matter- rather than radiation-dominated), ρ from
  1.7 × 10² to 1.7 × 10¹⁶ (DD2) / 3.2 × 10¹⁵ (SFHo) g/cc, Ye from 0.01 to 0.60 — a
  lower ρ floor and a wider Ye range than LS220's. `tables/README.md` has the download
  commands and citations.
- CompOSE/MUSES (named in v0.1) differ in layout, units, and normalization
  (per-baryon quantities, different energy zero). They sit behind the same
  `RawTable read_table(path, Format)` entry point and can be added without touching
  anything downstream. **Planned only** — no committed milestone.

## Repair harness — `tools/eos_repair` (M1)

```
eos_repair in.h5 out.h5 [--check-only] [--min-slope-s X] [--min-slope-loge X]
           [--no-seam-blend] [--no-spline-safe] [--no-spline-safe-3d] [--no-causal-cap]
           [--cs2-cap X] [--causal-mono-slack X] [--trim-t-hi N] [--log FILE]
           [--no-first-law-refit] [--first-law-concave] [--free-energy-monotone]
           [--m-B GRAMS]                                                  # 2.0.0 (M5f)
```

Purpose: make a table satisfy the hard requirements of `eos-adapter-F-to-U.md` §8 —
above all strict monotonicity in T of entropy and energy at every (ρ, Ye), and (M3f)
causality `0 < c_s² < 1` of the constructed potential — and leave an auditable trail.
Design points:

- **T-row trim (1.2.0, M3k)**: before any stage, the repair drops the table's hottest T
  row(s) from the T axis and every field (`--trim-t-hi N`, `RepairOptions::
  trim_t_hi_rows`, default 1, 0 keeps them), so every row of a repaired table — and of
  the written file, whose T axis is that much shorter, with `pointstemp` rewritten to
  match — is a repaired row. The running count is stored in the table
  (`eeos_t_hi_rows_dropped`, a scalar dataset the reader surfaces as an attribute) and
  only the difference is ever dropped, so a re-repair drops nothing more. A first
  version trimmed only the *fit* (build and causal audit) and left the row in the file,
  unrepaired; a consumer fitting the whole file then did worse just below it than with
  a 1.1.0 file (see "M3k empirical findings"), which is why the row now leaves the file.
- **Seam blend (1.2.0, M3k)**: a first stage, on by default (`--no-seam-blend` opts
  out), finds ρ-column *stitching seams* — a localized level step in `logpress` across
  a few ρ cells (opposite-sign second differences along ρ on quiet ground), at the same
  cells for every Ye — and replaces ±5 cells around each with a C² smoothstep blend of
  quadratic least-squares fits to the two sides, in `entropy`, `logenergy` *and*
  `logpress` (the one stage that edits `logpress`, so the written table stays
  self-consistent). A seam that does not fade out at both ends of the T range where its
  shape can be followed is reported and left alone, since blending part of it would
  leave an edit edge the size of the step. DD2 and SFHo each have one (irho 81–83,
  ρ ≈ 1.4e7 g/cc, T ≳ 70 MeV) and it is blended; LS220-2009 has one (irho 89–90,
  ρ ≈ 1e8 g/cc, cold) that is reported, not blended; SRO has none.
- **Repairs act on the stored variables** (`entropy`, `logenergy`) directly:
  monotonicity of `logenergy` in T is equivalent to monotonicity of ε (log is monotone,
  the shift constant), so no unit round-trip is needed and the output stays in-format.
- **Free-energy consistency (2.0.0, M5f)**: a last stage, after the causal cap, run under
  a guard (`first_law_stage()`): `RepairOptions::first_law_refit` (**on by default**;
  default form `first_law_entropy_only`: keep the energy and set each violating
  interval's entropy step so that θ lies in [0.01, 0.99]; the concave-Φ prototype,
  which also edits `logenergy`, is `--first-law-concave`) and the opt-in
  `free_energy_monotone` (Φ projected onto non-increasing in T; edits `logenergy`). The
  guard keeps a column's edit only if the earlier stages (`mono_causal_stages()`, re-run
  on a copy) would leave it alone and no (4,4,4) monotonicity or c_s² count grows; rounds
  repeat until one accepts nothing, which makes the whole repair a one-run fixed point.
  `RepairOptions::m_B_g` is the baryon mass they need, so `eos_repair` is no longer
  m_B-independent. They address `check_table()`'s two WP2 classes (below). Design and
  measurements: `eos-free-energy.md` §8.
- Algorithm, per (iRho, kYe) column along T (columns are independent → OpenMP):
  L2 isotonic regression (pool-adjacent-violators) on `entropy` and `logenergy`
  separately, then a strictification pass imposing the minimum slopes (PAVA leaves flat
  runs; the adapter needs strictly positive σ_T, e_T). Min-slope defaults are still open:
  tune on real LS220 violations first.
- **Causality (M3f, `eos-causality-repair.md`)**: a final stage, on by default
  (`--no-causal-cap` opts out), audits `c_s²` of the *fitted* entropy/logenergy splines
  on the refined grid via the analytic chain rule (κ-free, m_B-free — only `c²` and
  `energy_shift` enter, so auditing the raw-variable fit *is* auditing the adapter's
  interior) and, for violation runs that reach the ρ_max edge, projects `logenergy`
  (only) onto the causal Lipschitz envelope along adiabats: trace each node's adiabat
  down to a causal anchor, cap `∂ln h/∂x|_s` at `cs2_cap` (0.95 since 1.3.0, was
  0.99), integrate the
  energy-consistency ODE back up, write only where ε drops. Interior violation runs (the
  σ_T pockets) and `c_s² ≤ 0` samples are reported, never edited. The stage carries the
  M2d-1 harness verbatim (audit-driven rounds, per-column re-repair of touched columns,
  best-state tracking) plus a *lexicographic* backstop: the kept state's (4,4,4)
  monotonicity counts must not regress, else the whole stage reverts — since 1.3.0 up
  to a tolerance of 0.1% of the pre-stage count (`--causal-mono-slack`), granted only
  to a state with fewer `c_s²` violations (milestone M3l).
- **The stage runs while it improves (M3j)**, not for a fixed number of rounds: it stops
  after two consecutive rounds that fail to beat the best state seen, and
  `causal_rounds_max` (default 64, was 8) is a runaway backstop rather than a working
  budget. This is what makes *one* run a fixed point — the stopping rule is a property
  of the data, so a second run replays the same non-improving tail and reverts to the
  same state, where a round budget stops on how much work this call has already done and
  a fresh call resets it. Measured need: ≤ 10 rounds (LS220/SRO/DD2), 30 (SFHo, which
  used to need four chained runs).
- Structural problems are *fatal*, not repaired — they indicate a broken file, not
  physics noise. Fatal means: non-monotone/non-finite axes, missing `energy_shift`, or
  a missing or non-finite **interpreted** field (`logenergy`, `entropy`). Non-finite
  values in fields the pipeline never reads (the shipped LS220 table carries Inf points
  in `cs2`/`gamma`) are a reported `nonfinite_<field>` violation class instead: they
  pass through the writer byte-identically and must not block repairing the fields we
  do interpret.
- Guarantees: input never modified; deterministic; **idempotent** (a second run reports
  zero changes — enforced by tests, on all four real tables since M3j). Output = faithful
  copy of every untouched dataset, the repaired fields (`entropy`, `logenergy`, and
  `logpress` where a seam was blended), plus a repair-provenance
  group (per-field indices / old / new values, parameters, tool version, input checksum)
  and a human-readable log.
- **Re-repairing an output is a first-class operation (M3j).** `OUT.h5` inherits
  `IN.h5`'s repair group through the writer's passthrough copy, so:
  a run that **changes nothing** appends no group at all and exits 0 — which makes
  `eos_repair repaired.h5 out.h5` the idempotence check; a run that **does change
  something** appends `/repair_2`, `/repair_3`, … (first free index, identical schema)
  beside the inherited one, so the chain stays auditable through each group's own
  `input_fnv1a`. Before M3j the second run died with exit 2 ("already has a `/repair`
  group") *after* writing the output, reporting a perfectly clean table as a fatal
  structural problem.
- Exit codes: 0 = already clean — **including the re-repair case**, where the input is
  itself an `eos_repair` output and this run found nothing left to do;
  1 = repaired (or would repair, under `--check-only`); 2 = fatal structural problem.
- **How each known table is repaired: `tools/repair_tables.sh`** (`make
  repair-tables`). One registry of the tables this package has been measured on —
  LS220, SRO, DD2, SFHo, APR-LDP — with each one's file name, source and baryon mass.
  It repairs every table present under `tables/` (or `--dir`) with `eos_repair`'s
  defaults into `<file>_repaired.h5` plus `<NAME>_repair.log`, checks that each output
  is a one-run fixed point, and with `--test` runs `eos_test`'s table, adapter and
  con2prim levels with the right baryon mass (the only per-table fact the checks need;
  the repair itself is m_B-independent). Since 1.3.0 no table needs its own repair
  options (milestone M3l); one that ever does gets them in its registry entry, so the
  record of how each table was made stays in one file.

## Test harness — `tools/eos_test` (staged; M1 ships the first stage)

The table-level checks are a **library function first**:
`CheckReport check_table(const RawTable&, const CheckOptions&)` in `host/check` — pure
(no I/O side effects), cheap enough to run at startup, with a printable/queryable
report — so an HPC consumer can validate a table in-process right after loading it.
The tools are thin wrappers over it.

`eos_test` is one binary that accretes stages as milestones land ("check F" from v0.1
lives here, plus in `eos_repair --check-only`):

- `--level table` (M1, read-only): axes strictly monotone and finite; all fields
  finite; ε + Δ > 0; s ≥ 0; finite-difference monotonicity maps (σ_T > 0, e_T > 0) with
  violation counts and locations (run on raw and repaired tables to quantify the
  repair); finite-difference Maxwell/consistency metrics δ_T, δ_p against the
  `logpress` column; p > 0; stored `cs2` (if present) vs. FD-derived. Output is
  human-readable: text summary on stdout, optional CSV files for the maps (no HDF5
  report). 2.0.0 (M5d, HANDOFF WP2) adds two first-law classes, each with its
  `n_evaluated` and a breakdown: `first_law_bracket` (adjacent T points whose secant
  Δε/Δs lies outside the tabulated slopes [T_j, T_{j+1}]·MeV/m_B; by T decade) and
  `free_energy_rising` (columns where ε − T s rises with T above its coldest value; by
  density). They need m_B (`--m-B`). Numbers in "M5 empirical findings".
- `--level adapter` (M2): build the adapter in memory and run the audit suite of
  `eos-adapter-F-to-U.md` §10 — spline monotonicity on a refined grid, ε_floor/κ
  report, FD-vs-analytic checks of all five U-derivatives, the U_ρs symmetry identity,
  round trips at nodes and random points, c_s² ∈ (0,1) / p > 0 / T̂ > 0 maps,
  extension-seam continuity, and a random soak over (ρ, s, Ye) including out-of-bounds
  probes, with flag statistics, warm/cold iteration histograms, and timings.
- `--level con2prim` (M3): random-state prim2con → con2prim round trips per the parent
  document's deliverable 2 (table samples × w ∈ [0,6] × magnetization ×
  arbitrary ∠(S,B)), accuracy/iteration/timing statistics against tolerances, and the
  policy section (since 2.0.0 the two levels of `con2prim-entropy-rapidity.md` §11;
  `--rho-min` replaces 1.x's `--rho-atm`).
- `--representation two-field|free-energy` (2.0.0) runs the adapter and con2prim levels
  on either view; two-field is the default.
- `--level accuracy` (2.0.0, M5d; `host/accuracy_audit`): the half-resolution protocol
  of the EntropyEOSTables.jl studies (HANDOFF section 7), so that the C++ and Julia
  numbers can be compared: coarsen to every other point per axis, build each scheme from
  the coarse and the full table (both at the full build's κ), evaluate cold at
  `--points` (default 20,000) random points inside the coarse box, report p50/p99 errors
  of U, p, cs², U_s, T and the counts of unphysical points; the two-field view, the
  free-energy view with both end conditions, and the free-energy view against the
  two-field one.

**Synthetic ground truth:** `host/synthetic` generates an analytic ideal-gas
(optionally + e± + photon) table as a `RawTable` at any resolution. Unit tests use it
for exactness and grid-convergence checks; `eos_test --synthetic` runs the whole suite
against it (a clean synthetic table must report zero violations; deliberately seeded
violations must be found and repaired). This makes M1 fully testable without any real
table and without con2prim. A deterministic **dirty preset**
(`eos_test --synthetic-dirty`) additionally fabricates the pathology patterns observed
in the real tables — clustered non-monotone entropy across a T-window (LS220's nuclear
transition), flat logenergy plateaus (SRO), a negative-entropy cold corner (SRO), a
smooth `ρ²` energy excess making the constructed `U` superluminal over the top two ρ
layers at every (T, Ye) (the M3f acausal corner), a ρ-column stitching seam across
irho 13–15 in the top four T rows (the DD2/SFHo seam, 1.2.0), and planted Inf/NaN in
auxiliary fields (LS220's cs2/gamma) — so the full detect → repair → residual-classes-persist
narrative runs in CI. Since 2.0.0 the dirty preset also plants a `LowEntropyDefect`
(a tiny positive entropy doubling per T row, irho 22–24, kYe 6–7, jT 0–2), where the
free energy rises with T at positive entropy as in DD2's cold matter, for the WP2 checks
and the WP5 stages (M5d, M5f). `SyntheticOptions::with_composition` adds the
composition datasets `build_composition()` reads, each multilinear in the table's
coordinates so that trilinear interpolation reproduces it exactly (M5e).

**Real tables are local-only.** CI never downloads or stores the
LS220/SRO/DD2/SFHo files (~1.9 GB; Git LFS quotas and stellarcollapse.org bandwidth
both rule it out);
`tests/integration.sh` runs them when present under `tables/` (see
`tables/README.md`) and skips them gracefully otherwise. Future options if per-PR
real-data coverage is ever wanted: committed ~10 MB crops of the pathological regions
(via an `eos_crop` tool with provenance attributes), and/or a scheduled weekly workflow
restoring the full tables from the Actions cache.

**Unit tests and CI:** doctest, as a single vendored header committed to `tests/` —
nothing to install, fast to compile, and since `tests/` is not copied into downstream
projects the tests carry no weight for consumers and may grow arbitrarily heavy. CI is
a minimal GitHub Actions workflow: `apt-get install libhdf5-dev`, `make test` (serial
and OpenMP builds).

## M2 design notes

- **Uniform knots.** The B-spline layer requires uniformly spaced axes (in log10 ρ,
  log10 T, linear Ye) — true for stellarcollapse tables and the synthetic generator,
  asserted at adapter build. Uniformity makes evaluation branch-light and GPU-friendly
  (cell index by one multiply, fixed basis polynomials); non-uniform axes (CompOSE?)
  would need a general de Boor layer later.
- **Fitted quantities are the stored ones**: `logenergy` (log10(ε+Δ)) and `entropy`,
  bit-verbatim, with the log10 factors handled analytically in the chain rule — no
  conversion noise enters the fit.
- **Unit contract of the adapter** (where percent-level bugs live, so fixed here):
  ρ in g/cm³ *rescaled by κ* (§ energy zero point of the adapter doc), U = ε/c²
  (dimensionless), p reported as p/c² in g/cm³ (so h = 1 + U + p/ρ is dimensionless),
  s in k_B/baryon, T̂ = U_s = k_B T/(m_B\* c²) dimensionless; the solved table
  temperature T_F is reported alongside in MeV. m_B\* = κ·m_B with m_B the table
  convention (default amu; see open decision) — note that the δ_T audit effectively
  *measures* the table's true m_B, and its value is reported.
- **Banded solver in-tree, not LAPACK.** The spline-fit solves are build-time only
  (milliseconds even for SRO; the hot loop does no linear algebra), the collocation
  matrix is benign (diagonally dominant 1-4-1 rows, fixed bandwidth 4, O(1) condition),
  and LAPACK would break the HDF5-only-dependency and copy-in rules for real platform
  friction (provider variance, Fortran mangling, LAPACKE availability). ~150 tested
  lines instead; the solve sits behind one signature, so swapping LAPACK in later is
  cheap if ever warranted.
- **Staged delivery**: (a) B-spline fit/eval with exactness+convergence tests;
  (b) adapter core — κ re-zeroing, warm-started monotone T-solve, chain rule, EOSPoint,
  srange, flags — with out-of-range s/ρ *clamped and flagged* as a stopgap;
  (c) `eos_test --level adapter` audit suite (the adapter doc §10 list), validated
  against the closed-form U(ρ,s,Ye) of the synthetic gas; (c′) spline-safe repair —
  the §4 audit-driven diffusion loop, per T-column; (d) the smooth C¹/C²
  domain extensions of adapter doc §7 replacing the clamps, re-audited.

**M2 empirical findings (LS220-2009 and SRO-LS220):**

- **m_B convention measured**: with m_B = amu, SRO's δ_T fidelity quantiles sit *flat*
  at ~8.7e-3 = m_n/m_u − 1; rebuilding with the neutron mass collapses them to
  p50 = 1.6e-5, p90 = 1.3e-3 — **SRO's baryon mass is m_n** (`units.hpp
  m_neutron_g`; pass `--m-B` / `BuildOptions::m_B_table_g`). LS220-2009's convention is
  indeterminate: its intrinsic inconsistency floor (δ_T p50 ≈ 0.5–0.9% either way,
  p90 ≈ 40%) buries the signal.
- **Fidelity verdict (the quintic free-energy question)**: SRO is thermodynamically
  consistent at the 1e-5–1e-3 level in the bulk (δ_p p50 = 3e-5) — the two-cubic-spline
  design stands, no quintic refit warranted. LS220-2009 carries genuine percent-level
  inconsistency with heavy tails; a refit would *redefine* its p/T rather than fix
  anything — prefer SRO-family tables for production, LS220-2009 for benchmarks.
- **Residual spline pathologies after spline-safe repair** (per-column loop is 100%
  clean; these are cross-column ρ/Ye tensor-blending artifacts a per-column repair
  cannot reach): LS220 275 σ_u / 20650 L_u refined-sample violations, SRO 6201/221537;
  cold-start round trips land on wrong roots at 11 (LS220) / 711 (SRO) of ~4M nodes;
  soak physicality: T̂≤0 and cs²≤0 at ≤1 random point per 50k, cs²≥1 at ~4% of
  uniform-in-log samples (concentrated at the extreme-ρ corner — map before M3).
- **M2d-1 outcome — local diffusion has a safe limit.** A 3D audit-driven diffusion
  stage was built and *empirically bounded*: in wide near-flat regions (logenergy at
  low T, where ε ≪ energy_shift makes the margin razor-thin) a diffusion step aimed at
  one violation tips barely-positive neighbors negative and the counts run away
  10–100×. The stage therefore tracks the best state seen, reverts after 4
  non-improving rounds, and is backstopped to never leave a field worse than skipping
  it. Net effect on real tables: SRO σ_u 6201→3844 (multi-root nodes 711→610),
  everything else safely reverted to baseline; idempotence holds on both real tables
  (second run: zero changes). The adversarial synthetic wiggle defect does not reach a
  single-run fixed point and is documented as such in integration.sh.

**DD2 / SFHo empirical findings** (the two Hempel–Schaffner-Bielich tabulations added
2026-08-28; grids 234 × 180 × 60 and 222 × 180 × 60, `tables/README.md`). Same reader,
same repair, same adapter, no code changes needed to ingest them — what they add is a
third and fourth *independent* data point on which of the M2/M3 claims are about the
construction and which are about a particular table's data:

- **m_B convention measured: amu, i.e. the default** — opposite to SRO. The δ_T
  discriminator that identified SRO's neutron mass works in reverse here: at amu the
  quantiles sit at p50 = 4.4e-4 (DD2) / 4.0e-4 (SFHo), and forcing
  `--m-B 1.67492749804e-24` pushes them *up* onto the same flat p50 = 8.67e-3 =
  m_n/m_u − 1 plateau that condemned amu for SRO. So `eos_test`/`build_entropy_eos`
  defaults are right for these two, and `tests/integration.sh` passes them no
  `--m-B`.
- **Raw structural health is better than LS220's.** DD2 is the first real table to
  come back *clean* from `eos_test` (exit 0): zero non-monotone-T entropy or
  logenergy, zero negative entropies, zero non-finite cs2/gamma (LS220 carries 62 +
  444 + 3 + 3). SFHo has 28 non-monotone-T logenergy points (max 1.1e-4) and nothing
  else.
- **But their hot low-density corner is genuinely broken, and much worse than
  LS220's.** After the full in-memory repair (causal cap included), `check_adapter`
  reports in-box `cs2_acausal` 2193 with **max 4.88** (DD2) and 785 / max 4.10 (SFHo)
  against LS220's 132 / max 2.3e-2, plus in-box `cs2_nonpositive` 5359 / 1547
  (LS220: 4) and `p_nonpositive` 335 / 270 (LS220: 0). The defect localizes to
  ρ ≈ 1.2–1.6e7 g/cc at T ≳ 130 MeV, is *identical at every Ye*, and shows up
  independently in `check_table` as δ_p ≈ 20 at ρ = 1.4e7 — i.e. a ρ-column artifact
  of the shared tabulation, not of one EOS's physics. It is inherited, not created,
  by the adapter: c_s² is already −2.98 (SFHo) at the box's own hot seam there.
- **That band is interior in ρ, so the causal cap declines it — correctly.** Grouped
  into runs along ρ, none of its violating samples reaches the ρ_max edge (the band
  sits at ρ ~ 10⁷–10¹², T ≳ 120 MeV, with in-box c_s² up to ~5), so the M3f scoping
  rule counts it as `interior_untouched` and never edits it. On **DD2 that is the
  whole violation set**: cs2_violations 131,736 → 131,736 with
  `interior_untouched = 131,736`, rounds = 0, nodes capped = 0 — the first local table
  with *no* edge-anchored ρ_max acausal corner at all, i.e. the structure that
  motivated M3f is simply absent. **SFHo has both**: the same interior band plus a
  genuine ρ_max corner, and its 21,516 capped nodes are that corner. Leaving the band
  alone is the right call on the measured evidence, not just the scoped one: it is what
  con2prim actually meets there, and con2prim barely notices — see the 40,000-state
  numbers below, where the handful of failures land inside this exact band and the
  invalid-state policy absorbs them. The band later turned out to be two data defects —
  a ρ-column stitching seam and the T_max row — rather than stiffness, which closes the
  question of extending the cap to `u_hi`-edge-anchored runs (open decision 6).
- **The interior `c_s²` spikes are enormous, and they are a σ_T artifact, not
  stiffness.** The causal-cap audit's largest finite in-box sample is **2.94e8 (DD2)**
  and **1.32e11 (SFHo)**, against 1.9e4 (LS220) and 1.8e9 (SRO). They sit in the
  T ≈ 0.02–0.08 MeV, ρ ~ 10⁷–10⁹ pockets where σ_T is nearly flat — a corner these
  tables tabulate (their T axis reaches down to 0.01 MeV) but far below where NSE is a
  valid description of matter, so the tabulated numbers there carry no physics to
  preserve. `c_s²` built from a fit whose σ_u is that small is dominated by fit noise,
  and capping ε cannot repair a defect that lives in σ's flatness — the stage reports
  and never edits them, exactly as scoped. The δ_T fidelity quantiles show the same
  bulk/tail split from the other side: p50 = 4.4e-4 / 4.0e-4 (excellent, and the
  measurement that fixed m_B above) against **p90 ≈ 0.9** — one audited sample in ten
  carries an order-unity thermodynamic inconsistency.
- **con2prim round trips are clean on both, with one DD2 outlier.** Over 8000 states:
  zero failures on either table (DD2 7970 Newton / 30 fallback, SFHo 7981 / 19, against
  LS220's 7985 / 15), policy battery PASS and zero false positives on both. The one
  metric where DD2 is worse than LS220 is the τ round-trip tail: p99 = 9.2e-13 as
  everywhere, but max = 7.3e-5 (LS220: 1.0e-12) — a single state in the documented
  residual multi-root pocket set, absorbed by one policy intervention.
- **At 40,000 states the picture holds, and the failures localize to the hot-edge
  band.** DD2: warm 39,873 Newton / 125 fallback / **2 failed**, cold **3 failed**;
  SFHo: warm 39,890 / 107 / **3 failed**, cold **2 failed**; `c2p_roundtrip` count 3 on
  each, over largely the same states as the failures rather than a separate class
  (SFHo: the same three; DD2: two of three);
  `rt_tau` p999 ≈ 1.0e-12 on both, policy `n_valid_touched = 0` and battery PASS on
  both. Every offending state the audit names sits at ρ = 1.0–1.6e7 with
  T = 127–156 MeV — inside the interior band of the bullet above, which is the measured
  basis for accept-and-guard there. The adapter's
  ε-floor rescale is κ = 0.99859136 on both tables (LS220: 0.99014838).
- **Repair reaches a fixed point in ONE run on all four tables (M3j).** Measured by
  repeated in-memory `repair_table()` on the same table until a pass changes nothing:
  LS220 (68,394 values changed, then 0), SRO (245,387, then 0), DD2 (9,250, then 0) and
  — since M3j — SFHo (22,468, then 0). Before M3j, SFHo alone needed **four** passes
  (22,468 → 2,212 → 619 → 492 → 0) for a single reason: its causal-cap loop was
  descending monotonically (refined violations 333,862 → 22,157 over rounds 1–8) when
  the fixed 8-round budget expired, and the discarded remainder was exactly what the
  next run picked up. The other three tables were unaffected because their loops
  plateau within 8 rounds (LS220 settles at 1,956 refined violations after 7 kept
  rounds, SRO at 6,050, DD2's exits at round 1 with nothing in scope). **M3j** made
  the loop run while it improves — stop after two consecutive non-improving rounds,
  with `causal_rounds_max` demoted to a runaway backstop (default 8 → 64) — and one
  SFHo run now keeps 27 rounds (30 main-loop audits, the last three of them a flat
  plateau at 11,446) to reach (4,4,4) violations **1,186,275 → 36,866**. That is
  *exactly* the state the old four-run chain converged to, checked bit for bit: both
  end with `entropy` fingerprint `c01ca1ad…` and `logenergy` `6a8f615b…`. LS220, SRO and DD2 are unchanged value for
  value and counter for counter; they only pay the two extra plateau-confirming rounds.
  Cost on SFHo: `repair_table()` 33.7 s → 55.2 s serial (Apple clang, one thread; the
  causal stage's own share is ~3.7× its old cost, 30 rounds against 8), against
  4 × 33.7 s plus four read/write cycles of a 442 MB file for the chain it replaces.
  LS220 pays 22.5 s → 23.8 s: two extra rounds to confirm a plateau it used to walk off
  the end of. Nothing else moved: SFHo's `entropy` entries (666), `logenergy`
  entries (21,802), (4,4,4) σ_u 8,355 / L_u 10,296, κ, and its 40,000-state con2prim
  numbers are the same before and after, except `cs2_acausal` 828 → **785** and one
  state shifting from fallback to Newton.
  - The **patience is 2** here where the M2d-1 diffusion stage uses 4, and that is
    measured, not assumed: every causal-loop trajectory falls monotonically and then
    flattens (LS220 1035875, 2452, 2176, …, 1956, plateau; SFHo 333862, 113887, …,
    11446, plateau; SRO wobbles by one sample, 6050 → 6051, inside its plateau), where
    the diffusion stage's genuinely turns back up mid-descent (SRO `entropy`: 1537,
    1273, 1177, 1010, 976, 976, 995, 1039, 997) and so wants the longer patience.
    Patience 2 and patience 4 produce **bit-identical output on all four real tables
    and both synthetic presets**; 4 only spends two more full fit/audit/project rounds
    confirming the plateau.
  - **Why a budget broke idempotence and an improvement rule does not**: the new
    stopping condition is a property of the data, so a second run starts at the state
    the first one kept, deterministically replays the same non-improving rounds, and
    reverts to it again. A round budget stops on how much work *this call* has already
    done, which a fresh call resets. `tests/test_causal_cap.cpp` pins the mechanism at
    unit scale (a ceiling of 1 makes the stage discard its own single round and report
    no change at all).
- **`eos_repair` can now re-repair its own output (M3j).** The output inherits the
  input's `/repair` group through the writer's passthrough copy, which used to make the
  second run die with exit 2 ("already has a `/repair` group") *after* writing the
  file — reporting a clean table as a fatal structural problem, and making the four-pass
  SFHo chain above impossible to run through the tool at all. Now a run that changes
  nothing appends no group (exit 0, byte-faithful copy — the idempotence check
  `tests/integration.sh` uses on all four real tables), and a run that does change
  something appends `/repair_2`, `/repair_3`, … beside the inherited group, each
  carrying its own `input_fnv1a`. The CI-safe exercise of the numbered path is the
  synthetic dirty preset, whose adversarial `entropy` wiggle is still deliberately
  *not* a one-run fixed point (pass 2 changes 265 entropy values, pass 3 none).
- **The M3i x-low tail is table-independent; the M3g u-high tail is not.** The far
  x-low tail hits the radiation asymptote on all four tables to three digits
  (DD2 [0.3286, 0.3343], SFHo [0.3286, 0.3343], vs LS220 [0.3268, 0.3360]). The far
  u-high tail does not: besides inheriting (a) above, DD2 at ρ = 8.9e14 has a hot seam
  that is *not* radiation-dominated — α = 4.56 against the radiation 3·ln10 = 6.91,
  because these tables stop at T_max = 158 MeV, still matter-dominated at supra-nuclear
  density — and there c_s² slides 0.518 (seam) → 0.379 → 0.133 → −0.033 across the
  extension band, with p turning negative just past `u_ext_hi`. The tail's own
  asymptote (b/α − 1 = 0.394) is causal and sane; it is the *approach* to it that
  dips. Class E counts the same thing at scale: `ext_u_high_cs2_nonpositive` 22848 and
  `ext_u_high_p_nonpositive` 13804 on DD2, against LS220's 6883/226.
  `tests/test_adapter_tail.cpp` therefore splits that test's claim into a tier-1
  construction invariant (clamp and monotonicity floor dormant, α > 0, finite —
  asserted on all four tables) and a tier-2 radiation *window* (asserted on LS220/SRO,
  measured and reported on DD2/SFHo, with the premise failure documented at the
  assertion). ~~**Open item:** whether M3g should detect a non-radiation hot seam and
  fall back~~ — resolved by **M3k** (1.2.0): the dip is a depth-linear drift,
  `(L_xu − r·g_xu)·d`, wherever the slope ratio r varies with ρ; the u-high tail now
  locks the ratio wherever the locked tail's own asymptote is causal, and keeps this
  M3g tail (soft drift) where it is not — which is exactly this ρ ≈ 1e15 hot seam, so
  the dip described here remains there. See `eos-causal-tail.md` §9 and "M3k empirical
  findings".

**M5 empirical findings — 2.0.0** (measured 2026-12-01 on this machine, `make
CXX=g++-mp-15 OPENMP=-fopenmp`; the real tables are the `eos_repair` outputs read with
`--no-repair`, SRO with `--m-B 1.67492749804e-24`; adapter classes from `eos_test
--level adapter`, con2prim from `--level con2prim` at its defaults, 20,000 warm and 2,000
cold states; "1.3.0" is the `main` tools at db2189c on the same files with the same
options. Throughputs ran with OpenMP on a machine whose load was not controlled and are
indicative only):

- **M5a, the adapter.** Every class count of `--level adapter` is identical to 1.3.0's on
  all six inputs (synthetic, dirty synthetic, LS220, SRO, DD2, SFHo), with two
  exceptions. The node round trip, whose failures are cold solves landing on another
  root: `roundtrip_T` LS220 11 → **0**, SRO 3,002 → **0**, DD2 14 → 3, SFHo 12 → 3
  (worst 1.6–1.8 → 0.33), unchanged at 0 on the synthetic tables; and the dirty preset's
  soak `maxiter` 1 → 2. The cold T-solve, in the 200,000-point physicality soak (mean
  iterations): LS220 9.69 → **2.74**, SRO 9.40 → 2.68, DD2 9.34 → 2.74, SFHo 9.35 →
  2.74, dirty 3.86 → 2.99, synthetic 2.00 → 2.00 (its cold secant is already nearly
  exact; `tests/test_solve_ports.cpp` "the temperature seed": 218 iterations seeded or
  not). Soak throughput 1.2–1.7 → 3.3–9.1 M evaluations/s on the real tables. The seed
  is the cause of all three; EntropyEOS.jl measured the same seed at 8.9–9.2 → 3.2–3.3
  iterations on uniform-in-box points (its CODE.md, "Deliberate deviations", the
  fourth). The pencil (WP1) was not timed separately in C++; in Julia it took a warm
  `evaluate` from 562–600 to 387–392 ns with the root unchanged to 10⁻¹⁴ in u (HANDOFF
  WP1).
- **M5a, con2prim.** Fallbacks (warm / cold) and failures, 1.3.0 → 2.0.0:

  | | synthetic | dirty | LS220 | SRO | DD2 | SFHo |
  |---|---|---|---|---|---|---|
  | fallbacks, warm | 28 → 0 | 135 → 4 | 37 → 5 | 40 → 7 | 49 → 4 | 44 → 6 |
  | fallbacks, cold | 19 → 0 | 26 → 0 | 11 → 1 | 10 → 1 | 24 → 13 | 6 → 0 |
  | failed, warm / cold | 0/0 → 0/0 | 0/0 → 0/0 | 0/0 → 0/0 | 0/0 → 0/0 | 1/0 → 1/0 | 0/0 → 0/0 |
  | `rt_tau` p99 | 8.6 → 8.5e-13 | 9.1 → 8.5e-13 | 9.1 → 7.9e-13 | 9.0 → 7.8e-13 | 9.0 → 8.0e-13 | 8.9 → 8.0e-13 |
  | solves/s warm, M | 1.09 → 1.86 | 0.80 → 1.94 | 0.74 → 1.94 | 0.51 → 2.60 | 1.02 → 1.55 | 0.83 → 1.42 |
  | solves/s cold, M | 0.20 → 0.50 | 0.11 → 0.73 | 0.10 → 0.58 | 0.06 → 0.40 | 0.10 → 0.41 | 0.12 → 0.49 |

  The fallback is now a rare event on every table. The changes are not disentangled in
  C++: the final Newton step and the two bracket-scan fixes (which together make cold
  solves on the entropy window's edges converge, where 1.x failed 17 of 120 such states
  at rest on the synthetic table by EntropyEOS.jl's count; `tests/test_solve_ports.cpp`
  "cold states on the edges of the entropy window" requires all 72 of its cases to
  converge), the confined search, and the cold seed's passes through
  `entropy_from_energy()`. EntropyEOS.jl's per-change measurements are in its CODE.md
  ("Deliberate deviations from the C++"). The policy battery passes on every input.
- **M5c, the state policy.** `tests/test_state_policy.cpp` is the port of
  EntropyEOS.jl's tests, including its `policy_violations` contract check (every face
  flag means its face was active and the state lies on it; `policy_flags == 0` returns
  the input bit for bit; every output is a fixed point under a warm re-solve;
  `check_con_state` never reports a face `con2prim_safe` does not set). On 1,000 random
  invalid states per real table, pushed off valid ones by up to four decades in D, τ and
  S: 0 violations on LS220 and DD2 (the guarded case). The measurements behind the
  design — uniqueness of the face roots, cold-start failures by region, the re-solve
  excess that set `kFaceSlack = 10⁻⁷` — were made in Julia on the same five tables and
  are in its CODE.md, "State policy".
- **M5d, the first-law checks (WP2).** `first_law_bracket`, share of adjacent-T intervals
  with θ outside [0, 1], full tables: LS220 16.34%, SRO 0.10%, DD2 19.74%, DD2 repaired
  19.81%, SFHo 19.23% (the EntropyEOSTables.jl study: 16.3 / 0.10 / 19.7 / 19.7 / 19.2).
  `free_energy_rising`, columns: DD2 28.2% (3,955 of 14,040), SRO 3.3% (852, its
  negative-entropy corner), LS220 20.8%, SFHo 24.0%; the study counted only the
  half-resolution tables. Clean synthetic 0 / 0; the dirty preset 1,264 intervals and 12
  columns before its 2.0.0 `LowEntropyDefect` patch (the 12 being its negative-entropy
  corner's, where the free energy rises legitimately); the counts with the patch are
  part of the WP5 measurements (M5f).
- **M5d, the free-energy view and the accuracy protocol.** `eos-free-energy.md` §6 has
  the tables. In brief: the C++ protocol reproduces the Julia study's medians to a few
  percent (SRO two fields p 6.8e-4 / 0.038 against 7.0e-4 / 0.040; DD2 repaired 7.2e-4 /
  0.18 against 7.3e-4 / 0.20); with its default clamped ends the free-energy view is as
  accurate as the two-field view at half resolution on the real tables and has no
  U_s ≤ 0 point (two-field: 53 on SRO, 4 on DD2), its temperature is 12–18 times less
  accurate at the median, and the two views differ by more than 10% in pressure at 627
  of 20,000 DD2 points and 9 SRO points. Its extension bands are far worse than the
  two-field view's on every real table, and con2prim fails on 1–16 more of 22,000
  states per real table (DD2 the most: 5 warm and 12 cold against 1 and 0).
- **M5e, composition and β-equilibrium.** Cold β-equilibrium Yₑ at log₁₀ ρ = 8 / 10 / 12:
  DD2 0.453 / 0.401 / 0.169, SFHo 0.453 / 0.401 / 0.167, SRO 0.449 / 0.395 / 0.194 —
  EntropyEOS.jl's values to the three digits it reports. Slices of 1,865 (DD2), 1,769
  (SFHo) and 2,986 (SRO) vertices; 0, 0 and 4 phase transitions (Julia: SRO's four
  between log ρ = 13.04 and 13.82, none on the Hempel tables). The conventions that
  `muhat_offset()` resolves, and why μ̃ is not used for μ_ν, were measured in Julia
  (its CODE.md, "Composition" and "β-equilibrium"); the C++ uses the same tests and
  thresholds.
- **GPU validation of the 2.0.0 code** (H200, nvcc 13.2; run at commit b6269a2 and
  again on the final sources with the regenerated repaired tables): `core/` and the
  mirrors compile unchanged and every gate of `tests/test_device_cuda.cu` passes on
  synthetic, LS220 repaired and DD2 repaired for both views (failure-rate parity, round
  trips, no non-finite `con2prim_safe` outputs); the composition kernel matches the host
  to 3.3e-12. Final two-field throughput (M states/s) LS220 evaluate 1056 (M4c 381), warm
  882 (529), cold 2.1 (0.6); synthetic cold 73.0 (2.8). The harness now takes ~1 h to
  compile. Full table and findings: `eos-device-interface.md` §9.
- **Large host runs on Symmetry** (EPYC 7532, 64 threads, gcc 11.4; at b6269a2):
  `make test` 19 of 20 binaries (the twentieth was the unfinished WP5 test) and `make
  integration` pass; on the final sources (EPYC 7543) all 20 binaries and `make
  integration` pass. DD2 repaired, 200,000 con2prim states: two-field 0 failures (warm
  7.15 M/s, cold 0.97 M/s, `rt_tau` max 1.3e-12); free-energy view warm 70 and cold 133
  failures, all at T ≈ 110–142 MeV, absorbed by the policy with 0 false positives.
  Accuracy protocol at 200,000 points on DD2 repaired: p p50/p99 two-field 7.28e-4 /
  0.194, free energy 6.21e-4 / 0.162 (points off by more than 0.1: 4,216 / 3,473),
  matching the 20,000-point numbers. On 2²⁰ cold states the free-energy view fails 1.2 %
  (LS220) and 2.8 % (DD2), the two-field view 10 and 0 states.
- **Cross-check against EntropyEOS.jl** (its `test/test_cpp_crosscheck.jl` with
  `ENTROPYEOS_EOS_TEST` pointing at this `eos_test`, plus a point-by-point
  `evaluate`/`con2prim` comparison, against EntropyEOS.jl 2.6.0): the two agree at
  rounding level. The cross-check passes 196/196 (its `test/Manifest.toml` was stale,
  so it ran in a minimal environment without the JLL). Its summary parser skips the
  two WP2 classes (their lines end in `evaluated= fraction=`, and Julia has no such
  classes), so those are not compared. Fitted σ and L coefficients are bitwise
  identical on the synthetic table and DD2 repaired. `evaluate` (1000 cold and 1000
  warm points per table): flags and iteration counts match; seedless with the pencil
  off, 98 % of points are bitwise identical and the rest differ by ≤ 2e-13 (libm
  `log10`/`exp10`); the default build differs by ~1e-12 (the seed's node placement and
  `pow` vs `exp10`, plus the pencil, which Julia lacks). `con2prim` (1000 states per
  table): outcome codes and EOS flags match; recovered primitives agree to a median of
  1e-14…1e-13 and at worst |Δs|/max(s,1) = 8e-8, within each side's own error against
  the true state. `con2prim_safe` + `apply_policy` (500 perturbed states per table, 12
  kinds of invalid state): policy flags, `solved`, `result` and `policy_decides`
  match with no exceptions; only EOS-point `ext_s_*` flags differ, on states projected
  exactly onto an entropy face (the solved u lands one ulp either side of the box
  edge). Composition at 2000 DD2 points is bitwise identical; the cold β-equilibrium
  slice has the same 1865 vertices and Ye to every printed digit (0.452961, 0.400608,
  0.168701, 0.027601 at log ρ★ = 8, 10, 12, 14). Fingerprints differ (FNV-1a vs
  `Base.hash`); each is documented as an identity within one process only. The
  comparison also exposed a pre-existing u-high seam defect present in both
  implementations (synthetic table: cs² jumps from +0.09 to −0.20 across u_hi); see
  M5g.

**M3l empirical findings — `cs2_cap = 0.95` and the backstop tolerance** (1.3.0,
measured 2026-10-26 on the four local tables plus APR-LDP, the `APRLDP_3335` table of
stellarcollapse.org's APR page, whose baryon mass is m_n like SRO's;
"1.2.0" is this code with `--cs2-cap 0.99 --causal-mono-slack 0`, i.e. 1.2.0's
defaults on top of the two post-1.2.0 repair fixes, which is why DD2's con2prim reads
1/0 rather than M3k's 0/0; adapter classes from `eos_test --level adapter --no-repair
--node-stride 4` and con2prim from `--states 40000`, both on the `eos_repair` output):

  | class | table | 1.2.0 | 1.3.0 |
  |---|---|---|---|
  | (4,4,4) residual `c_s² ≥ 1` samples after the cap | LS220 / SRO | 4,054 / 15,507 | 209 / 5,118 |
  | | DD2 / SFHo / APR-LDP | 461 / 7,873 / 3,104,911 | 461 / 520 / 187,110 |
  | in-box `cs2_acausal` | LS220 / SRO | 49 / 70 | **0 / 0** |
  | | DD2 / SFHo / APR-LDP | 0 / 17 / 3,165 | 0 / **0** / 257 |
  | u-high `cs2_acausal` | LS220 / SRO | 135 / 147 | 1 / **0** |
  | | DD2 / SFHo / APR-LDP | 0 / 28 / 6,888 | 0 / 1 / 1,524 |
  | u-low `cs2_acausal` | APR-LDP (others unchanged) | 49,222 | 4,390 |
  | u-high `cs2_nonpositive` | LS220 / SRO / APR-LDP | 5,448 / 13,300 / 14,498 | 5,491 / 13,346 / 16,641 |
  | con2prim failed, warm/cold | LS220 / SRO / DD2 / SFHo | 1/0, 0/0, 1/0, 1/0 | unchanged |
  | | APR-LDP | 0/8 | 0/4 |
  | largest / rms `logenergy` edit (dex) | LS220 / SRO | 0.081 / 0.036, 0.085 / 0.032 | 0.097 / 0.045, 0.104 / 0.041 |
  | | SFHo / APR-LDP | 0.006 / 0.003, 0.518 / 0.230 | 0.008 / 0.004, 0.548 / 0.247 |

- **Why the 1% gap was too narrow.** The projection sets ε at nodes; `c_s²` is a second
  derivative of the refit, which rings around the cap. Where the data are rough the
  ringing exceeds 1%, and the capped corner keeps samples above 1 that the loop cannot
  reach, because they no longer form runs to the ρ_max edge (step 6's scope rule). The
  extreme case is APR-LDP: its MERGE step interpolated a 50-per-decade SNA table onto
  the 30-per-decade output grid (SRO used 60 → 30), leaving a period-3 sawtooth in the
  fitted `c_s²` along ρ (±0.1–0.2 at `c_s²` ≈ 2 before the cap, ±0.02–0.04 around 0.99
  after it). Its loop stops after one round with 813k in-scope-looking samples that
  are all interior; re-projecting them anyway (a "sticky scope" prototype) made the
  count *rise*, 813k → 988k → 1.02M, so the gap, not the scope rule, is the lever.
- **A single cap, not per-table caps.** Sweep at 0.99 / 0.97 / 0.95 / 0.93 (residual
  refined samples, under the strict pre-1.3.0 backstop): LS220 4,054 / revert / 209 /
  revert; SRO 15,507 / 5,211 / 5,118 / 46,078; SFHo 7,873 / 515 / 520 / 503; APR-LDP
  3.1M / 542k / 187k / 69k (0.90: 73k, a floor); DD2 461 at every cap. 0.95 is the best or tied-best value everywhere except
  APR-LDP, where 0.93 halves the residual but raises the worst in-box excess (0.098 →
  0.148) and SRO degrades at 0.93. No table gains an edit larger than 10⁻³ dex on a node
  its own stored `cs2` (relativistic where `have_rel_cs2`, else divided by h) calls
  causal, at any cap: those counts are identical across the sweep (LS220 508, SRO
  3,321, DD2 1,320, SFHo 1,200, APR-LDP 9, all from the monotonicity stages). The price
  of 0.95 is only the deeper edit of nodes that were acausal anyway (table above).
- **The tolerance.** LS220 was reverted wholesale at caps 0.98, 0.97, 0.945, 0.94 and
  0.93, by `L_u` regressions of +3, +2, +2, +14 and +51 out of 20,650, and kept at 0.99,
  0.96, 0.955 and 0.95 — a coin toss per cap value. With 0.1% (20 samples) the outcome
  is continuous: 4,054 / 1,093 / 396 / 241 / 217 / 209 / 210 / 197 residual samples at
  0.99 / 0.98 / 0.97 / 0.96 / 0.955 / 0.95 / 0.945 / 0.94, and 0.93 is still reverted.
  The extra samples all sit in the ρ_max cell's cold end (jT 8–9) inside the capped
  corner, with `|L_u| ≤ 1.5×10⁻¹¹` — the degenerate corner's `logenergy` made T-flat to
  round-off — and leave the adapter's worst `L_u` (3.7×10⁻²), `roundtrip_T` (0) and
  con2prim unchanged (LS220 at 0.97 and 0.94 measured). At the new default the
  tolerance is not used on any of the five tables (every `L_u` count is unchanged or
  lower), so the 1.3.0 column above is the cap change alone.
- **Unchanged on purpose.** `cs2_ext_cap` (the adapter's extension-tail cap, set in
  M3g to "match `cs2_cap`") stays 0.99: a separate mechanism whose change was not
  measured. Every table remains a one-run repair fixed point.

**M3k empirical findings — seam blend, T_max trim, ratio lock** (1.2.0, measured
2026-10-25 on all four tables; adapter classes from `eos_test --level adapter
--node-stride 4`, con2prim from `--level con2prim --states 40000`, both after the
in-memory default repair; "1.1.0" is the `main` build, "seam only" is 1.2.0 with
`--trim-t-hi 0`):

  | class | table | 1.1.0 | seam only | 1.2.0 |
  |---|---|---|---|---|
  | in-box `cs2_acausal` | LS220 / SRO | 132 / 135 | 132 / 135 | 49 / 70 |
  | | DD2 / SFHo | 2,193 / 785 | 1,344 / 23 | **0** / 17 |
  | in-box `p_nonpositive` | DD2 / SFHo | 335 / 270 | 0 / 0 | **0 / 0** |
  | in-box `cs2_nonpositive` | DD2 / SFHo | 5,359 / 1,547 | 4,273 / 191 | 1,915 / 437 |
  | u-high `cs2_acausal` | LS220 / SRO | 237 / 262 | 237 / 262 | 135 / 147 |
  | | DD2 / SFHo | 22,633 / 19,259 | 1,777 / 100 | **0** / 28 |
  | u-high `p_nonpositive` | LS220 / SRO | 226 / 933 | 226 / 933 | 59 / 387 |
  | | DD2 / SFHo | 13,804 / 13,090 | 0 / 0 | **0 / 0** |
  | u-high `cs2_nonpositive` | LS220 / SRO | 6,883 / 16,573 | 6,883 / 16,537 | 5,448 / 13,300 |
  | | DD2 / SFHo | 22,848 / 21,539 | 2,380 / 0 | 1,891 / **0** |
  | con2prim failed, warm/cold | LS220 / SRO | 1/0 / 0/1 | 1/0 / 0/1 | 1/0 / 0/0 |
  | | DD2 / SFHo | 2/3 / 3/2 | 0/0 / 0/0 | **0/0** / 1/0 |

- **The seam stage fires where it should and nowhere else.** DD2 and SFHo: one seam at
  irho 81–83, detected at the full `seam_tol` from jT 173 (T ≈ 109 MeV) and blended over
  jT 164–178 (≈ 70 MeV up to the trimmed table's T_max), 900 (T, Ye) rows, `logpress`
  max |Δ| 0.0059 / 0.0055 dex, step at the seam centre 0.016 / 0.015 dex (0.021 / 0.020
  at the dropped T_max row). SRO: none. LS220: one seam at irho
  89–90 (ρ ≈ 1e8 g/cc) — a genuine stitching step of 0.03 in log p and a few percent in
  entropy, present at every Ye from T_min to ~1 MeV with a Ye-dependent sign — is
  detected only in jT 8–17 (elsewhere one Ye or the quiet-ground test fails) and does
  not fade at either end, so it is **reported and left alone**. With the trim off,
  LS220's and SRO's repair logs list the same entries as 1.1.0's, index for index and
  value for value (to the log's 10 digits; 68,394 / 245,387 values), and their adapter
  classes are 1.1.0's except where the lock acts (SRO u-high `c_s² ≤ 0` 16,573 →
  16,537; con2prim within a fallback or two). The blend leaves the
  window smooth but not thermodynamically consistent — `entropy` and `logenergy` are
  blended separately — so the in-box `cs2_nonpositive` that remains on DD2 (1,915, max
  |c_s²| 0.18) sits mostly in the blend window at the box's hot edge; `check_table`'s
  δ_p is essentially unchanged (DD2 117,739 → 118,099 above tolerance, max 22.66 both),
  because its worst points are the *cold* end of the same seam column (irho 83,
  T = 0.01 MeV, Ye ≈ 0.31), where the step exists at some Ye but not all and the stage
  correctly does not fire.
- **The T_max trim is the in-box fix; it needed the lock.** Dropping the hottest row
  (in the repair, before every stage, so it also leaves the written file) takes DD2's
  residual in-box `c_s² ≥ 1` (1,344 after the blend) to 0 and SFHo's 23 → 17,
  and the hot tail's `c_s² ≥ 1` 1,777 → 0 / 100 → 28; on LS220/SRO it halves every
  `c_s² ≥ 1` and `p ≤ 0` class (the go/no-go gate measured before anything was built:
  causal residual 7,622 → 4,054 / 21,283 → 15,507, con2prim unchanged). But launched
  from 152 MeV the DD2 hot tail first got *worse* below zero — u-high `p ≤ 0` 0 → 6,307,
  `c_s² ≤ 0` 2,380 → 43,299, SFHo 0 → 30,940 — all of it the depth-linear drift
  `eos-causal-tail.md` §9 derives, concentrated in the seam-blend window (whose slope
  ratio varies by ±0.1 across it) and at the matter-dominated ρ ~ 1e15 seam.
- **The row has to leave the file, not just the fit.** The first version of this change
  trimmed only the fit (a `BuildOptions` default plus the causal audit) and wrote the
  row back unrepaired. A consumer that reads the repaired file and fits every row — an
  older release, the Julia port, any other interpolator, or this build with the trim off
  — then did *worse* just below it than with a 1.1.0 file. Measured with 20,000
  con2prim states (warm/cold, failures/wrong roots, i.e. round trip > 1e-8) in LS220's
  corner, ρ = 10^15.3–10^15.95, top 4 T cells of a whole-file fit: 1.1.0 file 30/0 and
  316/13; fit-only-trim file 94/16 and 141/37; the shipped file, row dropped, **14/0 and
  141/1** — identical under the 1.1.0 and 1.2.0 adapters, so it is the file, not the
  code. The adapter and con2prim numbers in the table above are the same either way
  (the fitted box is the same); only what a whole-file consumer sees changes.
- **The gated lock removes the drift where it is safe.** With it: DD2 u-high `p ≤ 0`
  6,307 → **0** and `c_s² ≤ 0` 43,299 → 1,891 (max |c_s²| 0.054); SFHo 30,940 → **0**.
  The ungated lock was measured first and rejected: at the ρ ~ 1e15 hot seams of DD2 and
  LS220 the locked tail's asymptote is 1.2–1.6 (predicted by the §9 formula, confirmed by
  64-cell-deep evaluations), and no cap on the slope ratio can fix that because it comes
  from the seam's own x-structure — c_inf at r = 0 is already > 1. The gate leaves the
  M3g tail there, so those corners keep 1.1.0's soft drift (c_s² ≤ 0 by ~8 cells).
- **Residuals.** DD2: 461 refined in-box `c_s² ≥ 1` samples (all σ_T pockets below
  0.1 MeV, `interior_untouched`, max 2.9e8), the cold seam end above, the u-low tail
  (286 / 6,656, unchanged). SFHo: the causal cap now leaves 7,873 refined samples
  (36,866 in 1.1.0; 1,468 interior), 17 in-box / 28 hot-tail `c_s² ≥ 1` samples with
  max 1.013 / 1.006, and one warm con2prim failure in 40,000 (three in 1.1.0).
  Callers see every such point through `flag_cs2_out_of_range`.
- **Repair cost and footprint.** Besides the dropped row: DD2 12,363 `entropy` / 20,287
  `logenergy` / 11,700 `logpress` values changed (1.1.0: 663 / 8,587 / 0); SFHo 12,366 /
  33,416 / 11,700 (causal cap 24 rounds, 21,430 nodes); LS220 516 / 67,496; SRO 15,085 /
  229,434. The second `eos_repair` run exits 0 on all four tables (it finds the trim
  record and drops nothing more), and the dirty preset keeps its documented two-pass
  shape (pass 2 changes 265 entropy values, pass 3 none).

**M3f empirical findings — causal-cap outcome** (`eos-causality-repair.md`, measured
2026-08-27 on the two local tables; "nodes" are the fitted `c_s²` evaluated at table
nodes, "samples" are the stage's own (4,4,4) refined audit):

- **The systematic acausal corner is gone.** LS220-2009: acausal nodes
  **67,107 (4.2%) → 206 (0.013%)**, and the structure that motivated the stage — 6,792
  (T, Ye) columns whose acausal set is a contiguous suffix reaching ρ_max — goes to
  **0 columns**. SRO-LS220: **182,269 (4.3%) → 575 (0.014%)**. Refined samples:
  4,076,091 → 7,622 (LS220), 11,188,863 → 21,283 (SRO). Cost: 24 s (LS220) / 76 s (SRO)
  for the whole `eos_repair` run, serial; 11 s for LS220 on 8 OpenMP threads.
- **What the residual is.** 98.8% (LS220) / 99.5% (SRO) of the remaining refined
  violations sit in *interior* runs — the σ_T-pocket spikes the stage reports and never
  edits, exactly as scoped. Of the residual nodes, LS220's 9 and SRO's 194 (172 of them
  the known full-T sliver at irho 311–312, Ye = 0.645) are those documented pockets; the
  rest (197 LS220 / 381 SRO) are a small new residue at the *joint* ρ_max/T_max corner
  (LS220 irho 226–233 × jT 132–135, i.e. T ≳ 200 MeV; SRO irho 377–390 × jT 159–162),
  where after capping the violating run no longer reaches the ρ_max edge sample and so
  falls outside the edge-anchored scoping rule. `c_s² ≤ 0` counts are untouched
  (LS220 12,022 → 12,022; SRO 6,197 → 6,197 for the in-box fit), i.e. the stage creates
  no new defect of that class.
- **Nothing was traded for it.** Only `logenergy` is edited (66,419 / 182,210 nodes;
  max |Δ log₁₀(ε+Δ)| = 0.081 / 0.085, rms 0.036 / 0.032); `entropy` gains no entry.
  (4,4,4) `L_u` monotonicity: LS220 20,650 → 20,650 (unchanged), SRO 221,537 → 219,886
  (improved); `σ_u` untouched by construction. Both tables stay **idempotent** (a second
  `eos_repair --check-only` reports 0 changes, exit 0), and the output is bit-identical
  across 1/4/8 OpenMP threads.
- **Independent confirmation, via the adapter audit.** `eos_test --level adapter` class C
  `cs2_acausal`: LS220 **7,364 → 132** (worst excess over 1 falls 0.328 → 0.023), SRO
  **7,639 → 135** (0.333 → 0.016). The plain in-box fit and the adapter's own extended
  build agree node for node, so the residual is real data, not an extension artifact.
- **`cs2_cap` sits on a knife edge (open item).** At the approved default 0.99 the stage
  is kept. At **0.95** it does much better — LS220 residual nodes 206 → **16** (the 9
  pockets + 7 at irho 233), refined 7,622 → 248 — and is still kept. At **0.97 or 0.90
  the lexicographic backstop reverts the entire stage**: those projected states would
  have had 840 / 13,461 refined violations (far better than 0.99's 7,622) but `L_u`
  monotonicity counts of 20,652 / 20,683 against the 20,650 baseline. A *2-sample*
  monotonicity regression out of 20,650 therefore discards a ~5,000× causality
  improvement. That is the design's rule working as written (never trade the T-solve's
  hard requirement for causality), but it makes the outcome discontinuous in `cs2_cap` —
  worth revisiting together with the 0.99-vs-0.95 choice. *Resolved by M3l (1.3.0):*
  default 0.95 plus a 0.1% tolerance in the backstop; see "M3l empirical findings".
- **The M3 acceptance metric did *not* move.** `eos_test --level con2prim` at 40,000
  states, before → after: LS220 warm failures 87 → 86, cold 18 → 16; SRO warm 162 → 163,
  cold 32 → 30; `rt_tau` p999/max unchanged on both. So the ~0.2–0.8% failure tail of M3
  open item (i) is **not** caused by in-box `c_s² ≥ 1`: it survives a 55× reduction of
  the adapter's causality violations. The stage's value is therefore the conditioning
  argument (`z_w = z(1−c_s²)tanh w` positive in-box, which is what a GPU
  fixed-iteration path needs) and table validity — not a measured failure-rate win.
  (The tail's actual root cause was found the same day — see the next findings block.)

**M3 failure-tail root cause (post-M3f investigation, 2026-08-27).** The residual
con2prim failure tail (LS220 86 warm + 16 cold, SRO 163 + 30, per 40k warm / 4k cold
states) was dissected state by state: the audit's sampling replicated exactly, every
failing state probed along its trial path `ρ = D/cosh w`, w ∈ [0, 6.5], at fixed trial
s, plus retry ladders. Two disjoint classes, neither of them in-box table physics —
which is why the M3f cap could not move the tail:

- **Class A (~95% of failures; plus 18/40k LS220 and 25/40k SRO *silent wrong-root
  convergences*): the u-high (hot-entropy) extension is acausal, and that breaks the
  fallback's correctness proof.** Every truth state is healthy (c_s² ≈ 0.33, no
  flags), but 86/102 (LS220) / 174/193 (SRO) sit in the top ~5% of the log-T axis. A
  trial w below truth raises ρ_trial = D/cosh(w); s_max(ρ) falls with ρ, so the fixed
  trial s exceeds s_max(ρ_trial) and the T-solve enters the u-high tail — where
  measured c_s² = 0.45 / 0.78 / **1.55** at 1.02× / 1.1× / 1.3× s_max: it crosses 1
  about one grid cell past the seam and saturates ≈ 3.8, numerically identical on
  both tables, so it is the *tail construction*, not the data (the curvature-ramp
  tail guards σ_u/L_u monotonicity but nothing guards causality). With c_s² > 1,
  `z_w < 0` and f1(w; s) is measurably non-monotone (2–6 slope sign flips per path in
  97/102 resp. 185/193 failures) — the §9 inner-solve monotonicity proof does not
  hold on the extended domain, the inner w-solve lands on wrong branches, the outer
  g(s) becomes effectively garbage, and the outcomes are `no_bracket`, `max_iter`,
  and fallback "convergences" onto spurious roots (s off by orders of magnitude,
  round-trip errors ≈ 1; all but one carry `flag_ext_s_high`/`flag_ext_rho_low` on
  the output, so a flag-honoring caller catches them). Fix designed in
  `eos-causal-tail.md` (approval pending).
- **Class B (~5%; LS220 5, SRO ~8 per 40k): radiation-dominated bracket coarseness
  plus an f2 precision floor.** These never touch an extension (paths fully causal,
  z_w > 0): ρ ~ 10⁴–10⁷ g/cc, T ≈ 100–135 MeV, where srange spans 13–14.5 decades. A
  dense scan shows g(s) has ~4 roots there and the true root's sign window is
  10⁻⁷–10⁻³ of the bracket — unresolvable by the 17-point scan, whose local half is
  sized to the local srange; g's s-sensitivity itself is healthy (s·∂g/∂s ≈ 1.3).
  Newton's f2 floor sits between 1e-12 and 1e-10 at these states. Retries with
  tol = 1e-10, a 65-point scan, or 200 Newton iterations recover essentially all of
  class B (and the retry ladders recover 94–97/102 resp. 188–192/193 overall).
  Solver-side follow-ups (out of `eos-causal-tail.md`'s scope): a relative-width
  local scan window, and the same precision-floor acceptance for the Newton path's
  f2 that the outer bisection's polish already has.
- **Grid resolution is the stage's real limit.** The projection controls ε at *nodes*
  while `c_s²` is a second derivative of the fitted spline, so on a grid where a capped
  profile advances `cs2_cap·Δx` per cell the cubic's second-derivative error is
  ~(cs2_cap·Δx)²/12 relative. Real tables (Δlog₁₀ρ ≈ 0.056) sit at ~0.1%, comfortably
  inside the 1% `cs2_max`/`cs2_cap` hysteresis; the synthetic dirty preset's 0.256 dex
  axis sits at ~3% and provably cannot converge, which is why
  `tests/test_causal_cap.cpp` plants the same defect on a ρ-resolved grid (where the
  identical stage reaches exactly zero) while `integration.sh` asserts only detection
  plus reduction on the coarse preset. (M3l: at 1.3.0's 5% gap the preset's corner
  converges too — 12,425 → 329 residual samples, all interior. On real tables the
  binding limit turned out to be the data's own roughness rather than the grid, e.g.
  APR-LDP's interpolation sawtooth; see "M3l empirical findings".)

**M3g empirical findings — causal extension tails** (`eos-causal-tail.md`, measured
2026-08-27 on the two local tables; "before" is the same binary built at the pre-M3g
commit, same seeds, same states, so every pair below is apples to apples):

- **The u-high extension is causal now.** Public-API scan of the whole u-HIGH band
  (120 ρ columns × 24 Ye × 32 samples across the 8-cell extension = 92,160 points):
  LS220 `c_s² ≥ 1` **88.4% → 0.007%** (max `c_s²` **3.814 → 1.012**), SRO
  **88.0% → 0.009%** (max **3.857 → 1.009**). Before, the crossing began in the first
  blend cell (45% of it) and saturated ≈ 3.8 everywhere beyond; after, cells 1–8 past the
  seam are *exactly* clean and every survivor sits in the blend cell above the known
  residual ρ_max/T_max acausal corner — i.e. the tail now inherits the data's own residue
  (in-box `cs2_acausal` max excess 0.023 / 0.016, unchanged by M3g) instead of
  manufacturing a defect of its own. Deep in the tail `c_s²` measures **0.339 / 0.340**:
  the fitted slopes are b = 4·ln10 and α ≈ 3·ln10 per decade of T, so the far-tail value
  is b/α − 1 = 1/3 — the design's claim, and the physically correct hot-gas asymptote,
  not merely a bound.
- **What the u-high band trades for it: a little `c_s² ≤ 0`, in place of a lot of
  `c_s² ≥ 1`.** Same 92,160-point scan, before → after: `c_s² ≤ 0` **0 → 424 (0.46%)**
  on LS220 and **0 → 459 (0.50%)** on SRO, `p ≤ 0` **0 → 15 (0.016%)** and
  **0 → 26 (0.028%)**, both deep in the tail where the log-σ tail's fixed-s slope turns
  the pressure gradient over. This is a *good* trade, not a hidden cost: the con2prim §9
  inner-solve proof needs `z_w = z(1 − c_s²)tanh w > 0`, i.e. only `c_s² < 1` — a negative
  `c_s²` makes `z_w` more positive, while `c_s² > 1` flipped its sign, which is what broke
  the proof in the first place. Physicality in the extensions is explicitly not guaranteed
  (`eos-adapter-F-to-U.md` §7), the whole band is flagged, and the measured con2prim
  outcome below is the arbiter. It is nonetheless the one thing this change makes *worse*,
  so class E carries a report-only `ext_<band>_cs2_nonpositive` per band (one metric more
  than `eos-causal-tail.md` §5 asked for) to keep it visible.
- **The causal slope clamp never fires on a real table — and always fires on the
  synthetic one.** Seam scan over (ρ*, Ye) at 46,233 (LS220) / 102,311 (SRO) points:
  clamp active **0**, monotonicity-floor conflicts **0**. Both hot seams have
  b/α − 1 ≈ 1/3, a factor 3 below `cs2_ext_cap = 0.99`. The synthetic ideal gas is the
  opposite case — its entropy is *linear* in u, so α = σ_u/σ is small and the raw
  b/α − 1 ≈ 21 — and trips the clamp at 100% of its seam points, which is what keeps the
  clamp arithmetic covered in CI. What it costs there, and only there: class D
  `extension_seam_jump` **4.60e-7 → 1.36e-6** (the clamp is C1, not C2 — it lowers L's
  tail *curvature* and leaves the seam value and slope alone, so U and U_s stay continuous
  and only their derivatives jump), and 456/20,000 `soak_extended` samples acquire
  `c_s² ≤ 0` (worst −0.25) inside that one blend cell, where the strongly negative L_uu
  lives. Both are flagged territory only; `c_s² ≤ 0` does not endanger the §9 inner-solve
  proof, which needs `c_s² < 1`. On the real tables `extension_seam_jump` is
  **bit-identical** before and after (2.301928 / 94.58427).
  *(Correction, 2.0.0 — M5g: the synthetic gas tripping the clamp was not the ideal gas
  "needing" it but a wrong trigger. b/α − 1 is the tail's asymptotic c_s² only at a
  radiation seam; the ideal gas's true asymptote is 2/3. The clamp is now gated on the
  general asymptote, and the synthetic band's `c_s² ≤ 0` samples and the larger seam
  jump described here are gone.)*
- **The failure tail — the acceptance metric — at 40,000 states**
  (`eos_test --level con2prim`, before → after):

  | metric | LS220 | SRO |
  |---|---|---|
  | warm failures (no_bracket + max_iter) | 86 → **31** | 163 → **82** |
  | cold failures (of 4,000) | 16 → **8** | 30 → **15** |
  | silent wrong-root convergences | 18 → **0** | 25 → **0** |
  | `c2p_roundtrip` count | 94 → **14** | 164 → **23** |
  | `rt_tau` p999 | 4.61e-3 → **9.63e-13** | 9.46e-1 → **9.88e-13** |
  | `rt_tau` max | 1.000 → 0.968 | 2.118 → 0.481 |
  | `rt_S` p999 | 1.47e-12 → 1.23e-12 | 9.58e-1 → **1.21e-12** |
  | M3e policy interventions | 103 → 31 | 183 → 82 |
  | warm throughput (solves/s) | 1.97e5 → 1.87e5 | 1.58e5 → 1.69e5 |

  (The throughput row is run-to-run noise on a loaded laptop, in both directions; the
  controlled measurement is the micro-benchmark in the "Nothing inside the box moved"
  bullet below.)

  The wrong-root class is gone outright, and `rt_tau`'s p999 collapses by ~5×10⁹ (LS220)
  and ~10¹² (SRO) into the 1e-13 bulk — the design's sharpest prediction, confirmed. The
  policy layer's `ceiling` interventions (the τ-runaway signature of a wrong root) go
  **44 → 0** and **73 → 0**, and its battery's cold-re-solve misses **2 → 0** / **1 → 0**.
- **What the residual is: class B, as scoped.** Path probes at fixed truth s over
  w ∈ [0, 6.5] (scratch `c2p_tail`): failing paths that go acausal anywhere
  **97/102 → 4/39** (LS220) and **185/193 → 5/97** (SRO); paths with `z_w ≤ 0` anywhere
  **97 → 4** and **185 → 5**. Every remaining failure carries residuals at the f2
  precision floor (|f1| ~ 1e-12, |f2| ~ 1e-14) at high rapidity, and **35/39** resp.
  **95/97** converge on a retry with a larger iteration budget — the class-B signature of
  the previous findings block, whose fix is solver-side and out of this design's scope.
  The 4 (LS220) resp. 5 (SRO) still-acausal paths reach an **x**-tail, never the u-high
  one: all 4 LS220 and 4 of the 5 SRO carry `flag_ext_rho_low` (the **x-low** band —
  `eos-causal-tail.md` §5's follow-up, and the same three sampled states k = 20628, 21010,
  24201 on *both* tables, which is the signature of a tail construction rather than of
  table data), the fifth `flag_oob_rho_high` (the hard-invalid x-high band). (The probe's
  `f1_slope_flips` counter stays nonzero on many paths, but it is a finite-difference sign
  test applied to an f1 that is itself ~1e-12 there — noise, not non-monotonicity.
  `z_w > 0` is the meaningful statement, and it now holds on 35/39 resp. 92/97.)
- **The new extension-band map (check_adapter class E) is what makes the rest visible.**
  Deterministic (4-per-cell along the band, 2-per-cell along the other two axes) scan of
  all four bands. M3g changed only the u-HIGH band's construction, so for the other three
  this is a *first measurement*, not a before/after:

  | LS220 band | samples | `c_s² ≥ 1` | `c_s² ≤ 0` | `p ≤ 0` | `σ_u ≤ 0` |
  |---|---|---|---|---|---|
  | u_low  | 1,479,456 | 23 | 11,992 | 2,440 | 0 |
  | u_high | 1,479,456 | 237 | 6,883 | 226 | 0 |
  | x_low  | 858,528 | 500,561 | 79,634 | 0 | 0 |
  | x_high | 858,528 | 846,501 | 0 | 0 | 0 |

  | SRO band | samples | `c_s² ≥ 1` | `c_s² ≤ 0` | `p ≤ 0` | `σ_u ≤ 0` |
  |---|---|---|---|---|---|
  | u_low  | 3,273,952 | 46 | 6,932 | 0 | 0 |
  | u_high | 3,273,952 | 262 | 16,573 | 933 | 0 |
  | x_low  | 1,362,400 | 688,076 | 107,006 | 0 | 0 |
  | x_high | 1,362,400 | 1,353,891 | 0 | 0 | 0 |

  (`c_s² ≤ 0` is the report-only fourth metric; in the u_low and both x bands, which M3g
  does not touch, it is pre-existing.) u_high's `c_s² ≥ 1` residue is the ρ_max/T_max data
  corner (max excess over 1: 0.040 / 0.015).
  **x_low is the real news**: ~50–58% of that band is acausal (max excess 0.79 / 0.84),
  confirming §5's suspicion from a single failing path — that band is a genuine follow-up,
  and it is exactly where the surviving acausal failure paths live. x_high is 98–99%
  acausal but is *report-only* by design: `flag_oob_rho_high` already makes any converged
  state there invalid outright (`eos-adapter-F-to-U.md` §7), so its tail exists only to
  keep an iterate finite until the caller discards it; the other three bands are places a
  converged, flagged, legitimately-used state can live, so they count as violations.
  `σ_u ≤ 0` is zero in every band on both tables — the monotonicity guard holds, in log
  space as it did in linear space.
- **Nothing inside the box moved.** `aeval_extended()` is *bit-identical* to a plain
  `bspline_eval3()` at every in-box point (asserted bit-for-bit, both fields, all 7 spline
  outputs, in `tests/test_adapter_tail.cpp`), and every in-box **warm** `evaluate()` is
  bit-identical across the change at 6,000 random points (4,000 synthetic + 2,000 LS220,
  all 12 `EOSPoint` members compared as raw bits). In-box **cold** solves do move, in
  their last digits only, because the secant seed is built from the extended bracket's
  endpoints and `srange_extended().s_max` legitimately grew: LS220 mean cold iterations
  9.23 → 9.28, 11 of 2,000 points differing in `u_solved` by more than 1e-12 relative
  (all inside the T-solve's own 1e-12 convergence tolerance). Adapter class B
  `roundtrip_T` LS220 **10 → 8**, SRO **3000 → 3001**; `cs2_acausal` 132 → 132 and
  135 → 135; `cs2_nonpositive` 5 → 4 and 4 → 4. `evaluate()` throughput is unchanged
  (micro-benchmark on LS220: cold 0.59 → 0.59 Meval/s, warm 1.34 → 1.52 Meval/s).
- **`srange_extended().s_max` grows, as designed.** LS220 ratio to the physical `s_max`
  is **2.3–3.0× → 3.3–6.0×** (the design's ~10^0.8 ≈ 6 at the top of the range); on
  the synthetic ideal gas it barely moves (1.06–1.11×), because the growth factor is
  `exp(α·(u_ext_hi − u_hi))` and α is small there. Nothing downstream is sized to it;
  `tests/test_adapter_tail.cpp` pins both numbers deliberately.
- **Two 1-in-10⁵ leftovers, both benign and both flagged.** The LS220 physicality soak
  picks up one `flag_maxiter` per 200k–400k samples where it had none: (a) in-box, a cold
  Newton oscillation inside one of the documented σ_u pockets at ρ ≈ 1e14 (10 of 11 warm
  starts at the same state converge; the whole solve is in-box, so the tails cannot be the
  cause — only the seed changed); (b) in the extended soak, a point in the *hard-invalid*
  ρ > ρ_max corner that converged to |σ_ext − s| = 2.5e-12 against a 1.7e-12 threshold,
  i.e. a sub-2× tolerance miss at the corner's roundoff floor. Both are reported, flagged,
  and unrelated to causality.

**M3h empirical findings — class-B solver hardening** (`entropy_eos/core/con2prim.hpp`,
measured 2026-08-27 on the two local tables; "before" is the same binary built at the
M3g commit, same seeds, same states, so every pair below is apples to apples).
Three changes, all comparisons-only or exit-state bookkeeping: **(a)** the convergence
tests on the momentum residual are taken on the *normalized* `f1/cosh(w) = tanh w − V`;
**(b)** the S9 bracket scan's LOCAL half is a geometric ladder of *relative* offsets from
its anchor; **(c)** the Newton loop hands its *best* iterate, not its last, to the S9
fallback.

- **The residual tail is essentially gone, and (a) is what does it.** `eos_test --level
  con2prim --states 40000` (40,000 warm + 4,000 cold), before → after:

  | metric | LS220 | SRO |
  |---|---|---|
  | warm failures (no_bracket + max_iter) | 31 (12+19) → **1 (0+1)** | 82 (23+59) → **0** |
  | cold failures (of 4,000) | 8 (4+4) → **0** | 15 (5+10) → **1 (1+0)** |
  | `c2p_roundtrip` count | 14 → **1** | 23 → **0** |
  | silent wrong-root convergences | 0 → **0** | 0 → **0** |
  | M3e policy interventions | 31 → **1** | 82 → **0** |
  | warm states needing ≥ 5 iterations | 9,953 → **536** | 10,941 → **554** |
  | warm throughput (solves/s) | 2.15e5 → **4.64e5** | 1.76e5 → **4.61e5** |

  `policy_n_valid_touched` stays 0 and the policy battery still PASSes on both. The
  wrong-root row is the scratch `c2p_tail` criterion (a converged warm state whose
  recovered s or w is more than 10% from the truth it was built from) — M3g had already
  taken it to 0, and M3h keeps it there. The throughput row is not noise this time: it is
  the iteration row, one line up (the mis-scaled test was buying ~1 extra Newton
  iteration on most warm solves and a full 60-iteration inner-solve budget on the ones
  that reached the scan).
- **The diagnosis, restated as the fix.** `f1 = sinh w − cosh w·V` is a difference of two
  O(cosh w) terms, so `|f1| ≤ tol` demanded `cosh w` times more accuracy at w = 6 than at
  w = 0 — and *more than double precision can deliver*: V comes from the EOS, so `|f1|`
  has a floor of order `ε·cosh w` times the chain's own amplification. Measured on the
  M3g failure set: the returned states carried `|f2| = 1e-14…1e-15` (converged) against
  `|f1| = 1.2…4.2e-12` at w = 5.5…6.0 where cosh w ≈ 180–200, i.e. `|tanh w − V| ≈ 1e-14`.
  Those states were converged and were being rejected by the scaling alone. At trial
  w ≳ 9, which the inner solve's bisection half reaches routinely, `ε·cosh w` exceeds
  tol = 1e-12 outright, so those inner solves could never terminate and burned their full
  60-iteration budget at every one of the 17 scan points (invisible in the iteration
  histogram, which counts only Newton + *outer* iterations — it shows up in the
  throughput). A directed check on the synthetic gas: of 150 states at w ∈ [8, 11.5],
  **86 fail before, 0 after** (`tests/test_con2prim.cpp` test 9).
- **`tol` now means what it says, and the bulk residuals rise to meet it — the one thing
  this change makes worse.** The old test was, in the bulk, an accidental demand for
  `tol/cosh w`, which bought roughly one extra Newton iteration per solve and with it
  ~100× more accuracy than was asked for. With it gone the Newton stops at the requested
  tolerance: LS220 `rt_tau` p50 1.07e-14 → 2.63e-14, p90 7.36e-14 → 4.00e-13, p99
  5.98e-13 → 9.06e-13 (SRO p90 8.12e-14 → 4.01e-13), and the *prim*-space quantiles move
  with them (LS220 `prim_rho` p99 3.4e-11 → 2.3e-9, `prim_w` p99 5.2e-12 → 3.7e-10) — the
  coupled solve's condition number is ~1e3, so recovered primitives track ~1e3·tol either
  way. Everything stays inside the contract (`rt_tau` p999 9.63e-13 → 9.95e-13, still
  ≈ 1e-12, and the audit's own 1e-8 round-trip threshold is met by all but one state),
  and the tails — which is what a failure metric sees — improve by orders of magnitude:
  `rt_tau` max 9.68e-1 → 1.30e-4 (LS220) and 4.81e-1 → **1.30e-12** (SRO), `rt_S` max
  9.72e-1 → 5.51e-6 and 2.28e-12 → 2.04e-12.
- **The bulk and the tail trade against each other through `tol`, and 1e-12 is the right
  side of it.** Measured on LS220 at 40k warm + 4k cold, varying only
  `Con2PrimOptions::tol`: at **1e-13** the bulk comes back *better than the M3g baseline*
  (`rt_tau` p90 5.57e-14, p99 9.80e-14; `prim_rho` p99 7.2e-11; `prim_w` p99 1.2e-11) but
  **44 warm + 2 cold** states fail; at **1e-14**, **1,115 + 89**. That is the same
  double-precision floor seen from the other side: past ~1e-13 the request outruns what
  the EOS-derived residuals can deliver, and states start failing again. So the recovered
  primitives' ~1e-9 (p99) accuracy at the default is not a bug to be tuned away — it is
  the price of an empty failure tail, and a caller who needs the tighter bulk can buy it
  at 1e-13 with 46 failures per 44,000 states, eyes open.
- **(b) is measurement-neutral on today's tables, and kept on its merits.** With (a) and
  (c) in place, *no* state on either table depends on the scan any more: the pre-M3h
  linear window, the new ladder, and ladders with δ_min ∈ {1e-5, 1e-4, 1e-3} all produce
  **identical** failure, fallback and round-trip counts at 40k states, and a
  forced-fallback stress (`max_iter_newton = 0`, so every state goes through the scan;
  8,000 states) gives 2 / 0 `no_bracket` on LS220 / SRO for all four. Where it does show
  is the geometry that motivated it — an anchor sitting at 1e-5…1e-4 of its own physical
  srange span, which is the real tables' radiation band (s ≈ 1e9 inside a span of 5e13).
  On a synthetic table reproducing that (span/s ≈ 41), with the root 1e-4 away from the
  anchor, the ladder returns a bracket **2.4e-3 of s** while the span-sized window cannot
  get below its own point spacing of **1.19 of s** — a factor 500 (`test_con2prim` test
  10). One measured trap along the way: a *one-sided* ladder with alternating signs (the
  first thing tried) halves each side's REACH, and SRO audit state k = 17457, whose root
  sits at +0.157 of the anchor, then fails where the pre-M3h window succeeded. Emitting
  the ladder in ± PAIRS, so both sides span the full [1e-5, 0.6], recovers it. Coverage
  beats resolution here: the outer Illinois solve resolves a wide bracket cheaply, while
  a missed root is a `failed_no_bracket` outright.
- **(c) is bookkeeping, and its value is visible on the exhaustion path.** With
  `max_iter_newton = 3` on 200 synthetic states, **74 trajectories end more than 2×
  worse than their best** (worst 3,960×) — the unconditional-clamped-step design cutting
  off mid-excursion — and on every one of them the state a deliberately crippled solve
  reports is now the best iterate rather than that stale position (`test_con2prim` test
  11). It also makes the two remaining real-table failures report far better states:
  LS220 k = 29472 returns `f2 = −1.3e-4` where M3g returned 2.7e-3.
- **What the two survivors are — exactly the two classes scoped as out of reach.**
  (i) LS220 k = 29472 (warm, `max_iter`): a fully causal path (`c_s²` max 0.361,
  `z_w > 0` everywhere), healthy truth state, and **no** retry recovers it — 200 Newton
  iterations, a 65-point scan and tol = 1e-10 all fail, exactly as they did before M3h.
  This is the "pathological" residue of the M3g findings block. (ii) SRO k = 14800 (cold,
  `no_bracket`): ρ = 2.3e15 at the top of the ρ axis, path `c_s²` max 1.083 with
  `z_w min = −2.4e18` and `flag_oob_rho_high` — the **x-tail** class, and it converges on
  any of the three retries. Both were failures before M3h too; M3h introduces no new
  failure on either table.
- **Bit-identity, censused rather than argued.** The residuals, the Jacobian and the step
  are untouched, and the relative test is strictly weaker than the absolute one, so a
  solve changes only if its trajectory reaches an iterate satisfying
  `|f2| ≤ tol < |f1| ≤ tol·cosh w` before it would have converged — or if it enters the
  S9 fallback, whose inner-solve stopping test, local scan window and anchor all moved.
  Comparing the recovered (s, w, T) **bit for bit** between the M3g binary and this one
  over the same 40,000 warm + 4,000 cold states: **27,232 / 40,000 warm and 2,620 / 4,000
  cold are bit-identical on LS220** (26,348 and 2,541 on SRO), i.e. ~2/3. Of the states
  that do move, essentially all move because they converged one Newton iteration earlier
  (12,679 of the 12,768 differing LS220 warm states changed their iteration count), by
  `|Δs|/s` p50 6.0e-12, p99 3.5e-9, max 4.0e-8 and `|Δw|` p50 1.1e-11, max 4.7e-8 across
  every state that converged in both builds — the same root, one step less deep. The
  result *enum* changes for 395 (LS220) / 466 (SRO) warm states, almost all of them
  fallback → Newton.

**M3i empirical findings — the x-low causal tails** (`eos-causal-tail.md` §5, measured
2026-08-28 on the two local tables; "before" is the same source built against the M3h
commit's library, same seeds, same states, so every pair below is apples to apples).
This is the follow-up M3g's class E map identified — the x-LOW extension band was
~50–58% acausal — and it turns out to be the same *family* error M3g fixed on the u
axis, one axis over.

- **The diagnosis, and why it is arithmetic rather than data.** At the seam densities of
  both tables radiation dominates for T ≳ 0.05 MeV, so ε ∝ T⁴/ρ and s ∝ T³/ρ: `ln ε` and
  `ln σ` are *linear in x = log₁₀ρ*, i.e. the values are exponential in x. Measured at the
  x_lo seam, over the whole extended u range: `dlnσ/dx` → **−2.302 = −ln10** and `L_x` →
  **−1.0000** for T ≳ 1 MeV on both tables, both to four digits. With
  `q = ∂lnW/∂x|_s = b_x + b_u·(−a_x/a_u)` and `c_s² = (q + q² + q′)/(1 + q)` (≤ 1 exactly
  when `q² + q′ ≤ 1`, the `eos-causal-tail.md` §2 condition), the correct radiation value
  is `q = −1 + 4/3 = 1/3` ⇒ `c_s² = 1/3`. L's **slope-to-zero override** forced `b_x = 0`,
  giving `q = 4/3` ⇒ `c_s² = 4/3` — the measured **1.35**, flat across the band, at every
  depth past the blend cell and on both tables. The same override also *reaches* its
  target by overriding the curvature to `L_xx_eff = 2·L_x/h_x ≈ −36` at a radiation seam,
  which is the band's entire `c_s² ≤ 0` population: 75% of the first blend cell, ~0% of
  every cell past it.
- **The extension-band map (class E), before → after.** Sample counts per band unchanged.

  | LS220 band | samples | `c_s² ≥ 1` | `c_s² ≤ 0` | `p ≤ 0` | `σ_u ≤ 0` |
  |---|---|---|---|---|---|
  | u_low  | 1,479,456 | 23 → 23 | 11,992 → 11,992 | 2,440 → 2,440 | 0 → 0 |
  | u_high | 1,479,456 | 237 → 237 | 6,883 → 6,883 | 226 → 226 | 0 → 0 |
  | x_low  | 858,528 | 500,561 → **0** | 79,634 → **683** | 0 → 0 | 0 → 0 |
  | x_high | 858,528 | 846,501 → 846,501 | 0 → 0 | 0 → 0 | 0 → 0 |

  | SRO band | samples | `c_s² ≥ 1` | `c_s² ≤ 0` | `p ≤ 0` | `σ_u ≤ 0` |
  |---|---|---|---|---|---|
  | u_low  | 3,273,952 | 46 → 46 | 6,932 → 6,932 | 0 → 0 | 0 → 0 |
  | u_high | 3,273,952 | 262 → 262 | 16,573 → 16,573 | 933 → 933 | 0 → 0 |
  | x_low  | 1,362,400 | 688,076 → **0** | 107,006 → **25,681** | 0 → 0 | 0 → 0 |
  | x_high | 1,362,400 | 1,353,891 → 1,353,891 | 0 → 0 | 0 → 0 | 0 → 0 |

  The three bands M3i does not touch come back **identical count for count** — and on
  LS220 their max/rms values print identically too; SRO's move in the 6th significant
  digit at worst (u_low `c_s² ≥ 1` max 3.178942 → 3.178933), which is the κ relabeling
  below. The x_low
  `c_s² ≤ 0` survivors are not the old population moved around: their worst excess falls
  from **5.69 → 3.2e-4** (LS220) and **10.14 → 1.5e-3** (SRO) — i.e. from "`c_s²` is −5"
  to "`c_s²` is −0.0003", in the cold/matter third of the band where `c_s²` is
  legitimately ~0 and the sign is set by roundoff-scale curvature. That class is
  report-only in every band by design (see `host/adapter_audit.hpp`), and `c_s² ≤ 0` is
  harmless where `c_s² ≥ 1` was fatal: the con2prim §9 inner-solve proof needs
  `z_w = z(1 − c_s²)tanh w > 0`, i.e. only `c_s² < 1`.
- **The band's far tail is the 1/3 asymptote, not merely a bound.** Public-API scan of the
  whole x-low band (32 depths × 120 u × 12 Ye = 46,080 points, scratch `xlow_map`), before
  → after: LS220 `c_s² ≥ 1` **26,751 → 0**, `c_s² ≤ 0` 4,327 → 33, `c_s²` range
  **[−8.06, 1.759] → [−0.0003, 0.3476]**; SRO **22,476 → 0**, 3,928 → 856, range
  **[−13.93, 1.816] → [−0.0013, 0.3431]**. The depth × u-decile acausal matrix is all
  zeros on both tables (it was 1.00 in every cell of u-deciles 3–9 past the first blend
  cell before). Mid-band probes at T = 1.6 and 91 MeV: LS220 **1.3477 / 1.3504 → 0.3283 /
  0.3300**, SRO **1.4840 / 1.5336 → 0.3156 / 0.3335**. At the deepest edge
  (`x = x_ext_lo`, T ≥ 1 MeV) `tests/test_adapter_tail.cpp` measures 0.3268–0.3360 (LS220)
  and 0.3271–0.3310 (SRO) — the same `b/α − 1 = 1/3` the u-high tail reaches from the
  other side, now approached from the ρ direction.
- **The DOUBLE corners, which class E never scans, resolve too.** Class E crosses each
  band with the other axes' *physical* ranges, so the regions outside the box in x **and**
  u — where M3g's log-u tail and M3i's log-x tail compose — are covered by neither band.
  Scanned separately (33 depths × 33 × 16 Ye = 17,424 points per corner, scratch
  `corners`), before → after: LS220's x-low × u-**HIGH** corner `c_s² ≥ 1`
  **15,840 (91%) → 0** and `c_s² ≤ 0` **1,584 → 0**, with the range collapsing from
  **[−5.76, 1.754]** to **[0.3382, 0.3637]** — the same 1/3 asymptote, reached with both
  log tails composed; SRO is the same story, **15,840 → 0** and **1,584 → 0**, range
  **[−10.26, 1.818] → [0.3396, 0.3608]**. The x-low × u-**LOW** corner (the one the guard
  exists for) was already causal and stays so, its `c_s² ≤ 0` count going **275 → 0**
  (LS220) and **269 → 0** (SRO) and its range from [−1.3e-5, 3.3e-5] to [2.6e-6, 1.4e-5]
  resp. [−2.7e-6, 5.4e-6] to [1.6e-7, 1.5e-6]. Nothing is non-finite in either corner,
  before or after, on either table.
- **No causal slope clamp on this side, deliberately.** The mirror of M3g's
  `u_high_b_cap` was designed and then not built: with both families corrected the
  measured asymptote is 1/3 — a factor 3 below `cs2_ext_cap = 0.99` — on both real tables
  *and* on the synthetic ideal gas (whose x-low band measures `c_s² ∈ [1.0e-4, 0.121]`,
  `tests/test_adapter_tail.cpp` test 12). What keeps M3g's u-high clamp in the tree is
  that the synthetic gas trips it at 100% of its seam points, so CI exercises the
  arithmetic; an x-low clamp would be dead code on every table available, i.e. untested
  machinery in a device-portable hot path guarding a bound nothing approaches. If a table
  ever shows an acausal x-low band, class E reports it and the clamp toolbox is unchanged.
- **The u-LOW × x-low corner guard, and why it never fires.** σ at the x_lo seam is *not*
  positive by construction the way it is at the u_hi seam: σ's u-low tail runs linearly
  toward −∞ by design (the escape hatch that maps every `s < s_min` to a finite T), so a
  deep-cold column can hand the x-tail a σ_b ≤ 0 — `ln` undefined — or a σ_b so small that
  `g_x = σ_x/σ_b` explodes and `e^{g_x d}` overflows across the band.
  `aeval_xlow_log_ok()` admits the log branch only when σ_b > 0 *and* the log track's seam
  and phase-2 slopes keep the band's total log excursion under 40 (`e⁴⁰ ≈ 2.4e17`, ~270
  decades of headroom over any physical seam entropy); otherwise the plain linear x-tail
  is used, bit-for-bit as before M3i. Bounding the excursion over the *band* rather than
  per cell is what makes the guard grid-resolution independent. Measured: it never fires.
  Minimum σ at the x_lo seam over the whole extended u range is **1.64** (LS220), **0.80**
  (SRO), **37.2** (synthetic), and the largest band excursion is **1.03** against the
  bound of 40 — a factor 39 of margin. Both branches are therefore provoked deliberately
  in `tests/test_adapter_tail.cpp` test 10, which also asserts the fallback reproduces the
  pre-M3i linear tail bit-for-bit. The switch is continuous *at the seam* (both
  constructions reproduce the boundary sample exactly at d = 0) and differs only at
  O(d²) into the band, so it is a curvature-level, not a value-level, discontinuity, in
  flagged territory that is explicitly not a claim of physical validity (§7).
- **What moved in the box: κ, and nothing else.** M3i changes L's x-low tail, and the
  build's extended ε-floor scan (`scan_extended_eps_floor()`) walks exactly that band —
  so κ legitimately moves: LS220 **0.9901486386911024 → 0.9901483794852888**
  (−2.6e-7 relative), SRO **0.9900060922126621 → 0.9900060414568034** (−5.1e-8), synthetic
  **bit-identical**. That is a global relabeling, and the census shows it is the *whole*
  difference. Re-running the identical census with κ pinned to its pre-M3i value (scratch
  `gold --kappa`, which redoes the build's step-3 relabeling arithmetic verbatim): all
  **6,000 in-box `evaluate()` points** (3,000 cold + 3,000 warm, every `EOSPoint` member
  compared as raw bits, plus `iters` and `flags`) and all **40,000 warm + 4,000 cold
  con2prim solves** are **bit-identical**, on both tables. Without the pin, the drift at
  those same in-box points is exactly the κ power counting and nothing else: `U`, `U_s`,
  `That`, `h`, `mu_tilde` by `Δκ/κ = 2.618e-7`, `U_rho`/`U_rhos` by `2Δκ/κ`, `U_rhorho` by
  `3Δκ/κ`, `T_F_MeV` **bit-identical at all 3,000 points**, and the κ-invariant `p` and
  `cs2` differing only at 1.7e-15 / 4.0e-15 — roundoff. `iters` and `flags` are identical
  at every point either way.
- **No audit state's solve reaches the x-low band at all.** Censused rather than assumed:
  each of the 44,000 con2prim solves was re-run against a view with `x_ext_lo` pinned to
  `x_lo` (so any x < x_lo is hard-clamped at the seam instead of tailed); **0 of 40,000
  warm and 0 of 4,000 cold** differ, i.e. no audit solve ever evaluates below ρ_min. The
  detector is not vacuous: raising the pinned seam by 3 decades flags 824/4,000 warm and
  89/400 cold. This is why the con2prim numbers below move only through κ — the sampler
  draws truth 5% inside the ρ box and, since M3h, the solver no longer wanders.
- **`eos_test --level con2prim --states 40000`, before → after.** LS220 warm failures
  **1 → 1** (0 no_bracket + 1 max_iter — the same pathological state, ρ = 7.54e6,
  T = 210 MeV, Ye = 0.206, w = 4.485), cold **0 → 0**, `c2p_roundtrip` **1 → 1**
  (max 1.299e-4), `rt_tau` p999 9.947e-13 → 9.944e-13, policy `n_valid_touched` 0, battery
  PASS. SRO warm **0 → 0**, cold **1 → 1** `no_bracket` — state k = 14800, ρ = 2.3e15,
  `flag_oob_rho_high`: that is the **x-HIGH** band, which M3i does not touch and which
  `eos-adapter-F-to-U.md` §7 makes hard-invalid anyway, so it stays, exactly as the M3h
  findings block predicted. Fallback counts drift within noise (LS220 warm 88 → 91, cold
  12 → 7; SRO warm 82 → 89, cold 13 → 13). One diagnostic regression, reported not hidden:
  SRO's policy battery `n_cold_missed` **0 → 1** (a COLD re-solve of one repaired broken
  state misses; the WARM re-solve is the contract, `n_invalid`/`n_no_flag` stay 0 and the
  battery still PASSes).
- **Nothing else in the audit moved.** Classes A–D, before → after: LS220 every class
  **bit-identical**, including `extension_seam_jump` max 2.301928 and `cs2_acausal`
  132/max 2.2946e-2; SRO likewise except `extension_seam_jump` max
  **94.58427 → 94.58386** (−4.3e-6 relative) and `That_nonpositive` max in its last digit.
  Class D is the interesting one: removing the slope-to-zero override *restores* C² at the
  x_lo seam (the override was C1), and the measurement says the seam jump is unchanged to
  6+ digits — that seam was never what those maxima were made of. On the synthetic gas
  `extension_seam_jump` is bit-identical (1.356138e-06). The u_hi causal-clamp seam scan is
  unchanged: 0 active, 0 floor-wins at 46,233 / 102,311 seam points.
- **U ≥ 0 still holds on the extended box, and the ε floor is set exactly where M3i
  works.** Deterministic 4-per-cell scan of the whole extended box through `eval_at()`
  (LS220 997×605×197 = 119M points, SRO 1625×713×261 = 302M): `min U` **9.9503763e-09 →
  9.9506405e-09** (LS220) and **1.0095794e-08 → 1.0095846e-08** (SRO), `U < 0` count
  **0 → 0** on both, and the minimum sits at (`x_ext_lo`, `u_ext_lo`) — the x-low × u-low
  corner — which is precisely why κ moved at all. Synthetic `min U` bit-identical
  (7.7535089e-11).
- **The extended physicality soak improves too, and every point it loses is an x-low
  one.** `check_adapter()` with `soak_extended` (200,000 cold solves uniform over the
  *whole* extended box, so all four bands at once), before → after: LS220 `cs2_acausal`
  **9,279 → 3,507** and `cs2_nonpositive` **1,472 → 881** (worst 11.16 → 0.927); SRO
  **5,454 → 1,965** and **1,291 → 853** (worst 19.05 → 0.363, worst acausal excess
  **0.835 → 0.112**). `maxiter_count` stays 0 (SRO) / 2 (LS220, the documented in-box σ_u
  pocket plus the ρ > ρ_max corner tolerance miss of the M3g block); `That_nonpositive`
  and `p_nonpositive` are unchanged. Classifying LS220's acausal samples by their output
  flags (scratch `soakcls`) shows the difference is *exactly* the x-low population and
  nothing else — 9,279 before = 927 `x_low` + 4,845 `x_low|u_high` + 3,148 `x_high` + 287
  `x_high|u_high` + 59 in-box + 13 `u_high`, and 3,507 after = the same 3,148 + 287 + 59 +
  13 with **both x_low rows at 0**. The `c_s² ≤ 0` split is the same story (591 x-low
  points removed, 1,472 − 591 = 881 left, none of them x-low). What remains is therefore
  the hard-invalid x-HIGH band (98%), the known in-box ρ_max/T_max data corner, and M3g's
  u-high residue — none of it in M3i's scope. On the synthetic gas the same soak keeps
  `maxiter_count` 0 and `cs2_acausal` 0, with `cs2_nonpositive` 4,385 → 4,385 (worst
  0.247 → 0.290, all of it in M3g's u-high clamp blend cell).

## Milestones

- **2.0.0** — December 1, 2026: the first MAJOR release (milestone M5). It brings the
  C++ level with EntropyEOS.jl 2.6, which had moved ahead of it, and adds the opt-in
  free-energy representation studied in EntropyEOSTables.jl (HANDOFF WP1–WP3, WP5 and
  its section 7; WP4 is not part of it). Contents: a faster, seeded temperature solve and
  a confined, two-stage con2prim (M5a); closed-form analytic EOSs and an EOS interface
  that every solver and policy function is templated on (M5b); the state policy
  redesigned in two levels (M5c); the free-energy view `FreeEnergyEOSView`, the
  half-resolution accuracy protocol and two first-law table checks (M5d); the table's
  composition and the cold β-equilibrium slice (M5e); and two opt-in repair stages for
  free-energy consistency (M5f). MAJOR because flag bits, struct layouts and function
  signatures change and the policy's semantics change (the list is under M5c). Results
  move beyond round-off: cold solves start elsewhere and fall back far less often, and
  con2prim no longer evaluates the EOS above the density box (for D ≤ ρ_max·cosh w_max).
  What can be pinned:
  `BuildOptions::build_seed = false` and `use_pencil = false` restore the 1.x T-solve
  path (up to the final Newton step and the lazy bracket ends), and
  `Con2PrimOptions::seed_passes = 3` the 1.x pass count; the confined search and the
  policy cannot be switched back. Defaults stay on the two-field adapter, and on the 1.3.0
  repair (the free-energy stages are off). Numbers in "M5 empirical findings".
- **1.3.0** — October 26, 2026: the causal cap leaves no in-box `c_s² ≥ 1` on LS220,
  SRO or SFHo (M3l). Two changes, each with an option to restore the 1.2.0 behaviour:
  (1) the default **`cs2_cap` is 0.95** (was 0.99; `--cs2-cap 0.99`), because the 1% gap
  between cap and audit threshold was narrower than the refit's own ringing; (2) the
  stage's lexicographic backstop gets a **tolerance**: a projection that strictly
  reduces the `c_s²` violation count is kept even if the (4,4,4) `logenergy`
  monotonicity count grew, by at most `floor(causal_mono_slack · before)` samples
  (`RepairOptions::causal_mono_slack = 1e-3`, `--causal-mono-slack`, 0 = the strict
  rule). Without it the outcome was discontinuous in the cap: on LS220 a 2-sample
  regression out of 20,650 reverted the whole stage at 0.97. New:
  `CausalCapSummary::mono_slack`, `causal_backstop_keeps()`, the `causal_mono_slack`
  provenance attribute, and a `(slack N)` suffix on the log's monotonicity line.
  Adapter in-box `c_s² ≥ 1`: LS220 49 → **0**, SRO 70 → **0**, SFHo 17 → **0**; DD2
  unchanged (its cap never acts); con2prim failures unchanged. MINOR: a new option,
  field, function and attribute, and results moved beyond round-off on LS220, SRO and
  SFHo with the old behaviour still selectable. Numbers in "M3l empirical findings".
- **1.2.0** — October 25, 2026: the in-box and hot-tail `c_s² ≥ 1` that DD2 and SFHo
  still handed callers after repair are gone, and callers can now see the rest (M3k).
  Four changes, each with an option to restore the 1.1.0 behaviour:
  (1) a default-on **seam-blend repair stage** (`RepairOptions::seam_blend`,
  `--no-seam-blend`) that blends the Hempel tables' ρ-column stitching seam at
  ρ ≈ 1.4e7 g/cc in `entropy`, `logenergy` and `logpress` — the first stage ever to edit
  `logpress`; (2) the repair **drops the hottest T row** from the table and the file it
  writes (`RepairOptions::trim_t_hi_rows = 1`, `--trim-t-hi`, 0 keeps it; recorded as
  `eeos_t_hi_rows_dropped` so a re-repair drops nothing more) — a repaired table's T axis
  is one row shorter, and `BuildOptions::trim_t_hi_rows` (default 0) does the same for
  unrepaired tables; (3) the **u-high tail's ratio lock**
  (`core/adapter_eval.hpp`), which stops the hot tail drifting through p ≤ 0 at seams
  whose slope ratio varies with ρ, gated off where the locked tail would not be causal;
  (4) two **point flags**, `flag_cs2_acausal` (bit 17) and `flag_cs2_nonpositive` (bit 18;
  bits 18 and 19 since 2.0.0, M5c),
  plus the mask `flag_cs2_out_of_range`, set by every evaluation whose returned `cs2` lies
  outside (0, 1), and `signal_cs2()`, the clamped value for characteristic speeds only.
  MINOR: new bits in previously unused positions, new options and fields, results moved
  beyond round-off on all four tables with the old behaviour still selectable. Numbers in
  "M3k empirical findings"; `cs2` itself is still never clamped.
- **1.1.0** — October 21, 2026: the s-floor branch of `con2prim_safe()` reports its
  own clamps. It clamped w into [0, w_cap] and rho into [rho_atm, rho_ceiling] without a
  flag, because the projection that follows finds the clamped state in range; a caller
  saw only `flag_pol_s_floored`. Found in TreeGRRMHD, which must put a point at rest
  whenever a repair adds rest mass. The density flag is split as the entropy flag
  already was: bit 13, which only the ceiling ever set, is now `flag_pol_rho_ceiled`;
  the new `flag_pol_rho_floored` is bit 16 (8–15 were full, 6–7 stay reserved for solver
  flags) and means rho·cosh(w) > D, i.e. rest mass and momentum were added; and
  `flag_pol_rho_clamped` is now the mask of both, which is what its comment always said
  it meant. `flag_pol_any` grows from 0xff00 to 0x1ff00; the branch also sets
  `flag_pol_w_capped`. MINOR rather than MAJOR because bit 13's value and meaning are
  unchanged and `flags & flag_pol_rho_clamped` keeps its documented meaning; code that
  compares a flag word with `==` against `flag_pol_rho_clamped` must switch to
  `flag_pol_rho_ceiled`. No numbers move: returned states are bitwise unchanged
  (measured on 800 states through this branch in the Julia port, which received the
  same change); only the flags differ. On those states 115/400 thin ones had rho raised,
  79 had w capped, and 209/400 dense ones under a low ceiling had rho lowered. The
  `eos_test` con2prim report's per-flag counts gain `rho_floored` (and print
  `rho_ceiled` for bit 13). Putting such a point at rest is left to the caller.
- **1.0.0** — the first release, with M4, August 29, 2026: M1–M4 complete and
  measured, the API stable under the contract in "Versioning".
- **M1 (initial deliverable):** `defs`, `table`, `units`, `synthetic`,
  `io_stellarcollapse`, `check`, `repair`; tools `eos_repair` and
  `eos_test --level table`; unit tests. Acceptance: clean runs and repair reports on
  LS220 and SRO tables; idempotence; synthetic clean/seeded-violation tests pass.
- **M2:** ✅ complete (stages a–d landed: B-splines, adapter core, audit harness,
  spline-safe repair with its measured limits, designed domain extensions). The
  adapter presents U(ρ,s,Ye) on an extended domain (ext_cells=8 per side) with C²
  monotone tails, flags judged on the solved state, and U ≥ 0 over the whole extended
  box; synthetic seam jumps ~5e-7, real-table seam maxima confined to the documented
  residual pockets (accept-and-guard, open decision 4).
- **M3:** ✅ core complete (a: prim2con + 2×2 Newton + nested fallback; b: `eos_test
  --level con2prim`; c: fallback hardening). Measured state: warm starts 98.8% Newton
  with conservative-space round trips at p99 ≈ 1e-12 and ~2×10⁵ solves/s; the
  guaranteed-fallback bracket uses a global+local multi-point scan at full precision
  (endpoints-only sign checks provably miss roots — g(s) is non-monotone near extension
  seams and the extended s-bracket can span 10+ decades). Cold starts (M3d): a
  pressure-lagged exact seed — the energy relation solved exactly for z (bracketed
  cubic in q = z+B², exact physical bounds, hydro limit recovered rather than
  special-cased), rapidity exact from the momentum projections, ε from the
  τ-identity, s from the guaranteed-monotone U-bisection; only p is lagged
  (sensitivity dw = tanh w·dp/(ρh) < 1/4·dp/p-ish, bounded). Measured: cold failures
  143→0 (LS220) / 131→4 (SRO) per 4000 states; at 40k statistics cold is within 2×
  of warm, sharing only the acausal-corner tail; warm path bit-identical; cold
  throughput ×9; no tuned constants (seed_passes = 3; s-bisection cap 16, 8 suffices
  for a GPU fixed-trip count). Known open items: (i) ~~the shared ~0.2–0.8% failure
  tail~~ — **root-caused 2026-08-27** (see "M3 failure-tail root cause" above) and now
  **closed**: ~95% was the acausal u-high extension breaking the inner solve's
  monotonicity proof (fixed by **M3g** below — that class is gone, the wrong-root class
  with it), the remaining ~5% was a mis-scaled momentum-residual tolerance plus
  bracket-scan coarseness (fixed by **M3h** below). What remains is **2 states in 88,000**
  across both tables, and neither is class B: one pathological LS220 state that no retry
  ladder recovers, and one SRO state on the **x-HIGH** tail (`flag_oob_rho_high`, i.e.
  hard-invalid by §7 whatever its `c_s²` does). The x-LOW half of open item (ii) is
  **closed by M3i** below; what is left of (ii) is the report-only x-high band. So the
  standing items are (ii′) that 1-per-44,000 pathological LS220 state plus the
  report-only x-high band, (iii) the RePrimAnd benchmark (external library build — decide
  separately), and open decision 5's `cs2_cap = 0.95` / lexicographic-backstop question.
- **M3f:** ✅ complete — the causal-cap repair stage of `eos-causality-repair.md`
  (`RepairOptions::causal_cap`, on by default; `eos_repair --no-causal-cap` / `--cs2-cap
  X`), which makes the *data* causal before the fit rather than clamping `c_s²` at run
  time (a clamped `cs2` would correspond to no single potential `U` and would silently
  break the Newton's identities). Measured outcome above.
- **M3g:** ✅ complete — the causal extension tails of `eos-causal-tail.md`, the run-time
  counterpart of M3f: the u-HIGH σ tail is built in **log space** (`g = lnσ` run through
  the same curvature-ramp machinery, mapped back), which makes the far tail's fixed-s
  slope constant and equal to the radiation asymptote `b/α − 1 = 1/3` instead of crossing
  `c_s² = 1` one grid cell past every hot seam; and L's u-high tail carries a **causal
  slope clamp** (`b_eff ≤ (1 + cs2_ext_cap)·α_eff`, `BuildOptions::cs2_ext_cap = 0.99`,
  the monotonicity floor winning any conflict). `check_adapter()` grew the class E
  **extension-band map** over all four bands. `eos-adapter-F-to-U.md` §7's guiding
  principle gained the word *causal*. Measured outcome above; the x-low band's acausality
  and the class-B solver work are the tracked follow-ups (`eos-causal-tail.md` §7).
- **M3h:** ✅ complete — the class-B solver work of `eos-causal-tail.md` §7, entirely
  inside `core/con2prim.hpp` and entirely in the *comparisons*: the convergence tests on
  the momentum residual are taken on the normalized `f1/cosh(w) = tanh w − V` (so
  `Con2PrimOptions::tol` means the same thing at every rapidity, instead of demanding
  `cosh w` times more accuracy than double precision can supply above w ≈ 9); the S9
  bracket scan's LOCAL half is a geometric ladder of *relative* offsets from its anchor
  rather than a linear window sized to a physical srange span that can be 5×10⁴ times the
  anchor; and the Newton loop hands its *best* iterate, not its last, to the fallback as
  scan anchor and warm start, with every failure exit reporting a state no worse than it.
  No new tunables, no budget changes, no change to the residuals, the Jacobian, the step,
  or the M3d seed. Measured outcome above: warm+cold failures 39 → 1 (LS220) and 97 → 1
  (SRO) per 44,000 states, `c2p_roundtrip` 14 → 1 and 23 → 0, warm throughput ×2.1–2.6,
  and the two survivors are the pathological and x-tail states scoped as out of reach.
  The cost, documented in the findings block: bulk round-trip residuals rise to the
  requested `tol` (`rt_tau` p90 7e-14 → 4e-13) because the old test was over-strict by
  `cosh w`; the `tol` sweep there shows that buying the old bulk back (1e-13) costs 46
  failures per 44,000 states, so the default stays 1e-12.
- **M3i:** ✅ complete — the x-LOW half of `eos-causal-tail.md` §5/§7, the last extension
  band a converged, flagged, legitimately-used state can live in. Same family argument as
  M3g, one axis over: σ's x-low tail is built in **log space** (`g = lnσ` through the same
  curvature-ramp machinery, mapped back), and L's **slope-to-zero override is removed** so
  its plain linear-in-L tail continues ε as the power law in ρ that the seam actually has
  (`L_x = −1` at a radiation seam, `0` at a matter seam — the old "ε becomes
  ρ-independent" target now *emerges* where it was physical instead of being imposed
  everywhere). Together they take the band's fixed-s slope from `q = 4/3` to `q = 1/3`,
  i.e. `c_s²` from a flat 1.35 to the 1/3 radiation asymptote. σ's log branch carries a
  u-LOW corner guard (`aeval_xlow_log_ok()`: the u-low tail can drive σ to or through
  zero, where `lnσ` has no meaning) that falls back to the pre-M3i linear tail; it never
  fires on any table available, so both branches are provoked deliberately in
  `tests/test_adapter_tail.cpp`. **No** x-low causal slope clamp was added — the mirror of
  M3g's `u_high_b_cap` would be dead code on every table (measured asymptote 1/3 against a
  cap of 0.99), where M3g's is kept alive by the synthetic gas tripping it. Measured
  outcome above: class E x_low `c_s² ≥ 1` **500,561 → 0** (LS220) and **688,076 → 0**
  (SRO), the blend cell's `c_s² ≤ 0` artifact down 117× / 4.2× with its worst excess down
  from 5.7 / 10.1 to 3e-4 / 1e-3, the other three bands unchanged count for count, and
  con2prim at 40,000 states not worse anywhere. The only in-box change is a −2.6e-7 /
  −5.1e-8 relative shift in κ (the extended ε-floor scan legitimately sees the new tail);
  pin κ and all 6,000 in-box `evaluate()` points and all 44,000 con2prim solves are
  bit-identical.
- **M3j:** ✅ complete — one `eos_repair` run is a fixed point on every real table, and
  re-repairing an output is a supported operation. Two changes, both in the harness, no
  physics touched. (1) The **causal-cap loop runs while it improves**: best-state
  tracking as before, but it stops after two consecutive non-improving rounds and
  `RepairOptions::causal_rounds_max` becomes a runaway backstop (8 → 64) instead of a
  working budget. The old budget was cutting SFHo's still-descending loop off
  mid-round-8, which is what made that table need four chained runs; one run now uses 27
  kept rounds and lands on the chain's own converged state, bit for bit
  (cs² 1,186,275 → **36,866** at (4,4,4)), while LS220/SRO/DD2 are unchanged value for
  value. The stopping rule is a property of the data, which is what makes idempotence
  provable rather than incidental. (2) The **`/repair` provenance collision** is gone:
  a run that changes nothing appends no group and exits 0 (so `eos_repair repaired.h5
  out.h5` *is* the idempotence check — it used to exit 2, "already has a `/repair`
  group", after writing the file), and a run that changes something appends
  `/repair_2`, `/repair_3`, … beside the group its input carried, each with its own
  `input_fnv1a`. Measured outcome, patience justification and the DD2/SFHo defect map
  are in the "DD2 / SFHo empirical findings" block above.
- **M3k:** ✅ complete (1.2.0) — closes open decision 6 and the M3g non-radiation-seam
  open item: the seam-blend repair stage, the default T_max trim of the fit, the gated
  u-high ratio lock, and the caller-facing `c_s²` flags with `signal_cs2()`. On DD2 the
  in-box and hot-tail `c_s² ≥ 1` and `p ≤ 0` counts all go to **0** and con2prim's
  40,000-state failures 2/3 → **0/0**; SFHo, LS220 and SRO improve or hold on every
  class. Every table is still a one-run repair fixed point. Design: `eos-causal-tail.md`
  §9 for the lock, `repair.hpp` for the seam stage; numbers and the remaining residuals
  in "M3k empirical findings".
- **M3l:** ✅ complete (1.3.0) — closes the last sub-questions of open decision 5:
  default `cs2_cap = 0.95` and a proportional tolerance (`causal_mono_slack = 1e-3`) in
  the causal cap's monotonicity backstop, chosen from a four-cap sweep over LS220, SRO,
  DD2, SFHo and the APR-LDP SROEOS table. 0.95 is the best value to apply to all of
  them, and per-table caps are not worth having; the tolerance makes the outcome continuous in
  the cap. Design: `eos-causality-repair.md` §11; numbers in "M3l empirical findings".
- **M4 (device interface — CUDA, AMD/HIP, Intel/SYCL):** design in
  `eos-device-interface.md`. Scope amended 2026-08-28: (i) the target set grew from
  CUDA-only to nvcc + hipcc + icpx `-fsycl` (one source, no forks; only CUDA hardware
  is testable — the untested backends are made trustworthy structurally, see the design
  doc §5), and (ii) the fixed-iteration evaluate/con2prim variants are **deferred to a
  later stage**: they need GPU profiling data to size, and the in-code seams are already
  marked (the seed loops' "drop the two breaks" notes, `seed_s_iters` 8-vs-16).
  - **M4a:** ✅ `EEOS_HOST_DEVICE` generalized (`__CUDACC__ || __HIPCC__`; SYCL
    deliberately empty — header-inline core/ needs no annotation there); `core/`
    compiled under nvcc 13.2 (V13.2.51, gcc 11.4 host) **unchanged on the first try** —
    no std-math shims, the only flag beyond `-std=c++17 -arch=sm_90` being
    `--expt-relaxed-constexpr` for `p2c_nan()`'s constexpr `quiet_NaN()`. H200 (sm_90):
    a 1-state end-to-end evaluate/prim2con/con2prim/con2prim_safe run matches the CPU
    to ≤ 2.3e-14 relative (most fields bit-identical, identical solver result and
    iteration counts). Harness compile time 6m47s (the whole solver device-inlines into
    4 kernels). CPU suite bit-identical (the host macro expansion is unchanged).
  - **M4b:** ✅ the mirroring interface:
    `EntropyEOS::sigma_coeffs()`/`L_coeffs()`/`view_with()` — the vendor-neutral
    two-blob contract (design doc §4a: upload the two vectors with any allocator,
    rebind, pass the view by value) — plus the opt-in RAII mirror
    `entropy_eos/device/mirror_cuda.hpp` (`CudaEntropyEOS`, runtime-API-only: a plain
    host compiler with `-lcudart` builds it). `tests/test_device_api.cpp` (runs in CI)
    asserts that a view rebound onto host-side *copies* of the blobs is bit-identical
    in use — 6,956/6,956 assertions over evaluate fields and cold con2prim
    results/iterates/flags on the synthetic gas.
  - **M4c:** ✅ GPU validation + throughput (`tests/test_device_cuda.cu`, plain and
    `-DEEOS_GPU_TEST_HDF5` builds; H200, 2²⁰ states per pass, real-table-scale synthetic
    gas AND repaired LS220). The gates are *statistical*: the device claim is
    "indistinguishable from the host solver", so the GPU is held to the CPU's own
    failure rate (+5% + 10) and round-trip distribution (10× per metric) — never to
    bitwise equality (device libm differs from glibc by ULPs) and never to absolute
    solver quality (that is M3's ledger; this harness deliberately samples harder than
    the M3 audits — w uniform in [0,6), B²/p up to 10 — so the CPU itself fails 0.34%
    cold on LS220 here). Measured (LS220 / synthetic): **warm con2prim 529 / 261
    M solves/s** (≈660× one EPYC core), evaluate 381 / 509 M/s, **cold con2prim 0.6 /
    2.8 M/s** (27× / 90× — the warp-divergent fallback ladder; this split is the number
    that motivates the deferred fixed-trip stage), `con2prim_safe` ≈ cold. Warm: zero
    convergence losses on either table, round trips at machine precision (max 4.4e-16).
    Cold: failure totals GPU 3608 vs CPU 3591 (LS220) and 9 vs 15 (synthetic), the
    one-sided flips confined to the documented hard class at w ≈ 4–5.5; round-trip
    distributions match to ~10% at p99 (LS220 2.97e-9 vs 2.70e-9) including the
    converged-but-far extreme-sampling tail (max ≈ 1.3e1 on BOTH sides — same states,
    same class); flags agree 100% (synthetic) / 99.95% (LS220), result codes 99.9% /
    99.8%. Kernels: evaluate 168 registers; the con2prim kernels sit at the 255-register
    cap with 2.5–4.4 KB stack/thread (the solver's locals + the two 33-slot scan
    arrays) — occupancy is the consumer's `__launch_bounds__` knob; recorded, not tuned.
  - **M4d:** ✅ the untested-backend pair (design doc §5): `device/mirror_hip.hpp` — the
    mechanical `s/cuda/hip/` rename of the H200-tested CUDA mirror, enforced by
    `tests/check_mirror_parallel.sh` in CI (pure text: comments stripped, include path
    mapped, rename applied, diff must be empty) — and `device/mirror_sycl.hpp`
    (queue-carrying constructor; the *whole* SYCL backend, since header-inline `core/`
    needs no annotations under SYCL). Both marked compile-untested in README until a
    first user report. M4 complete; the fixed-iteration variants stay deferred with
    their seams documented (design doc §8), now with the M4c cold/warm split as the
    motivating measurement.
- **M5 (2.0.0):** the EntropyEOS.jl 2.x ports and the EntropyEOSTables.jl work packages
  (HANDOFF-EntropyEOS-cpp.md in that repository, cited as "HANDOFF"). Numbers in "M5
  empirical findings".
  - **M5a — the temperature solve and con2prim (HANDOFF WP1; EntropyEOS.jl 2.0–2.6):** ✅.
    One generic safeguarded T-solve, `detail::solve_u()` in `core/adapter_eval.hpp`,
    serves every field the library inverts (σ in `evaluate()`, L in
    `entropy_from_energy()`, the free-energy view's σ_Φ). From a warm start it samples
    its bracket's ends only when an iterate heads for one (*lazy ends*), and when the
    residual test passes it still takes the Newton step the residual implies (the
    *final Newton step*), so a warm start within the tolerance no longer leaks into U.
    Inside the box a warm or seeded solve first runs on a **1-D pencil**: σ's
    coefficients contracted over x and y once, six numbers covering three u-cells, an
    iterate costing four coefficients instead of 64 (`detail::pencil_make`,
    `pencil_solve`; `BuildOptions::use_pencil`, default on); an iterate leaving the
    cells or meeting a non-positive slope falls back to `solve_u()`. A cold solve starts
    from a **seed table**, `SeedView`: log₁₀ T on (x, η, Yₑ) with η the entropy's place in
    its column's window, cubic B-splines at about half the table's resolution fitted at
    build from the view's own cold solve (`host/build_extras.hpp`,
    `BuildOptions::build_seed`, default on; ~7% of the coefficient memory).
    `EntropyEOSView::entropy_from_energy()` recovers s from an energy by one T-solve on
    L, which con2prim's cold seed now uses once per pass instead of a Newton in s with a
    full `evaluate()` per step; with it the default `seed_passes` is 5 (was 3).
    `s_width_bound()` (half the least width of the extended entropy window) lets
    con2prim's Newton skip sampling the window for short steps. con2prim keeps every
    iterate at w ≥ `w_floor` = acosh(D/ρ_max), so it **never evaluates the EOS above
    the density box** (for D ≤ ρ_max·cosh w_max, about 8·10⁴ ρ_max; `con2prim_safe`
    handles larger D before solving), whose extension is acausal and supplied extra roots; it runs in
    two stages, `con2prim_start()` (cold seed and Newton) and `con2prim_finish()` (the
    fallback), so that a GPU caller can compact the rare states that need the second
    (EntropyEOS.jl measured 1.8–2.7× on an H200); `con2prim()` is the two in sequence,
    bit for bit; and the bracket scan skips pairs of equal entropy and accepts an
    endpoint within tolerance as a bracket. `EntropyEOSView` gained `seed`,
    `s_width_min`, `use_pencil` and `fingerprint`; `view_with()` takes the two seed
    blobs as well (four pointers). Tests: `tests/test_solve_ports.cpp`.
  - **M5b — analytic EOSs and the EOS interface (EntropyEOS.jl 2.x):** ✅.
    `core/analytic_eos.hpp`: `IdealGasEOS` (Γ-law) and `HybridEOS` (a generalized
    piecewise polytrope, O'Boyle et al. 2020, up to `kHybridMaxPieces` = 12 pieces, plus
    a thermal ideal-gas part), closed-form potentials U(ρ, s) with no inner solve, for
    the standard relativistic tests (shock tubes at Γ = 2, TOV stars) that no nuclear
    table can host. Validating constructors in `host/analytic_eos.hpp` throw on
    invalid or acausal parameters, so the kernels never check. `prim2con`, `con2prim`,
    the state policy and the audits are templates over the EOS type; the interface
    they call (`evaluate`, `srange`, `srange_extended`, `entropy_from_energy`,
    `s_width_bound`, `logrho_lo/hi`, `ye_lo/hi`, `kappa_value`) is listed in
    `core/analytic_eos.hpp`'s header. `prim2con_at()` is prim2con at an already
    evaluated point. Tests: `tests/test_analytic_eos.cpp`.
  - **M5c — the state policy in two levels (EntropyEOS.jl 2.0 and 2.5):** ✅. Design in
    `con2prim-entropy-rapidity.md` §11; code in `core/state_policy.hpp` and
    `core/faces.hpp`; tests in `tests/test_state_policy.cpp` (rewritten, a port of
    Julia's, with its contract checker). Level 1, `con2prim_safe()`, returns the valid
    state closest to the input by one rule per face of the valid range
    (`ProjectionOptions`) and flags each active face; level 2, `apply_policy()`, decides
    what a state should become (the reference replaces it by the atmosphere) and is
    meant to be replaced by an application with its own rules. `policy_decides()` and
    `policy_atmosphere()` give level 2's atmosphere without level 1's solve where that
    solve would be discarded; `inside_window()` is the validity test for states an
    application makes itself. `con2prim_safe_start/_finish` are the two stages.
    **Breaking changes** (what a 1.x caller must change):
    - `PolicyOptions` is split. The valid range is `ProjectionOptions{rho_min, rho_max,
      w_cap}` (from `default_projection(eos, rho_min)`, which replaces
      `default_policy(eos, rho_atm)`); `PolicyOptions` keeps only level 2's physics
      (`s_atm`, `ye_atm`, `atm_trigger`, `collapse_to_atmosphere`). `rho_atm`,
      `rho_ceiling`, `D_max`, `tau_max` and `policy_derive_bounds()` are gone: the
      collapse ceilings on D and τ no longer exist, and a state above the density box is
      projected onto the ρ_max face instead.
    - `con2prim_safe(eos, in, opts, proj, …)` takes `ProjectionOptions` and never writes
      the atmosphere; the 1.x behaviour is `apply_policy(eos, in, con2prim_safe(eos, in,
      opts, proj), proj, pol)`.
    - `project_prim_state(eos, ps, proj, flags_out)` returns the projected state and
      writes the flags (1.x: in place, returning the flags); `check_prim_state` and
      `check_con_state` take `ProjectionOptions`.
    - The policy bits are renumbered, 8–17 contiguous, with new meanings: 8
      `flag_pol_atmosphere` (now: level 2 replaced the state), 9 `flag_pol_nonfinite`
      (was 15), 10 `flag_pol_not_converged` (new), 11 `flag_pol_rho_floored` (was 16),
      12 `flag_pol_rho_ceiled` (was 13), 13/14 `flag_pol_ye_floored`/`_ceiled` (1.x had
      one bit 14, `flag_pol_ye_clamped`, now the mask of both), 15
      `flag_pol_s_floored` (was 10), 16 `flag_pol_s_ceiled` (was 11), 17
      `flag_pol_w_ceiled` (was `flag_pol_w_capped`, 12). `flag_pol_ceiling` (9) is gone.
      `flag_pol_any` is 0x3ff00 (was 0x1ff00). Code that tests the named constants
      recompiles unchanged where the name survives; stored or hard-coded flag words do
      not.
    - `flag_cs2_acausal` and `flag_cs2_nonpositive` move from bits 17/18 to **18/19**,
      above the policy group; `flag_cs2_out_of_range` follows.
    - `EntropyEOSView` gained four members and `view_with()` two parameters (M5a);
      `Con2PrimOptions::seed_passes` defaults to 5 (M5a); prim2con, con2prim and the
      policy are templates (M5b), so explicit instantiations or function pointers to
      them need a template argument.
    - `eos_test --rho-atm` is `--rho-min`, and the con2prim report's policy section
      prints the new flags.
  - **M5d — the free-energy view, the accuracy protocol, the first-law checks (HANDOFF
    WP3, section 7, WP2):** ✅. Design in `eos-free-energy.md`. `FreeEnergyEOSView`
    (`core/free_energy_eval.hpp`) fits one field, Φ = ε̂ − T̂σ, and derives U and its
    derivatives from it with only second derivatives of Φ (correcting
    `eos-adapter-F-to-U.md` §9.4's "quintic" claim); u-ends clamped to the table's
    entropy by default (`BuildOptions::phi_clamped_ends`); domain extensions derived
    from one seam sample of Φ through the two-field tails, continuous by construction.
    `build_free_energy_eos()` (`host/free_energy_build`), `check_adapter`/
    `check_con2prim` overloads, `eos_test --representation free-energy`, device mirrors
    (`eos-device-interface.md` §4c). Opt-in; the two-field view stays the default
    (Erik's decision, "Open decisions" 7). `check_accuracy()` (`host/accuracy_audit`,
    `eos_test --level accuracy`) reproduces the studies' half-resolution protocol.
    `check_table()` gained `first_law_bracket` and `free_energy_rising`, with
    `n_evaluated` and per-bin breakdowns in `CheckClassResult`. Tests:
    `tests/test_free_energy.cpp`, `tests/test_check.cpp`.
  - **M5e — composition and β-equilibrium (EntropyEOS.jl 2.3–2.4):** ✅.
    `CompositionView` (`core/composition_eval.hpp`) returns μ_e, μ̂, μ_ν, X_n, X_p, X_α,
    X_h, X_l, Ā, Z̄ at (ρ*, T, Yₑ), interpolated trilinearly on the raw table's grid (so
    mass fractions stay in [0, 1] across phase boundaries), with the tables' differing
    conventions resolved once at build (`build_composition()`, `muhat_offset()`: μ̂
    always includes Q = m_n − m_p, so μ_ν = μ_e − μ̂ exactly; light clusters summed into
    X_l; Ā, Z̄ weighted by X_h). Opt-in and separate (nine fields per node, 180 MB on
    DD2). `table_fingerprint()` pairs a composition with the EOS built from the same
    file (`matches()`; `build_composition()` refuses another table's EOS).
    `cold_beta_slice()` and `beta_equilibrium_at_rho/_p/_g()`
    (`host/beta_equilibrium`) give cold, neutrinoless β-equilibrium for initial data,
    selected by least Gibbs energy at fixed pressure, in the fitted EOS's own p and g,
    with phase transitions as explicit density jumps; host-only. Tests:
    `tests/test_composition.cpp`.
  - **M5f — repair for free-energy consistency (HANDOFF WP5):** ✅. The first-law refit
    (treatment 2) is **on by default**; treatment 1 (`free_energy_monotone`) is opt-in.
    Both are measured in `eos-free-energy.md` §8; the decision is Open decision 7.3.
    *Stage by stage first.* Rounding is bounded per row, not per column (the hottest
    rows' bound hid the cold rows' rises). Run alone after the 1.x repair on DD2
    repaired, treatment 1 takes `free_energy_rising` 3,955 → 792 and the concave-Φ
    refit takes `first_law_bracket` 494,978 → 39,651. That refit, however, wrecks the
    spline-level audits the 1.x repair guarantees: DD2's (4,4,4) entropy/logenergy
    fu-violations 8,258 / 8,794 → 1,302,560 / 1,360,568 and c_s² ≥ 1 samples 461 →
    100,121 (LS220, SFHo, SRO and APR alike), and no table stays a fixed point.
    Per-column first-law consistency is incompatible with spline-level causality and
    monotonicity on the four tables whose cold matter violates the first law; moving
    the refit earlier does not help, since the later stages break the first law again.
    *The default, therefore:* the refit runs last under a guard (`first_law_stage()`)
    that keeps a column's edit only if the 1.x stages (`mono_causal_stages()`, re-run on
    a copy) would leave it alone and no audited (4,4,4) total grows; rounds repeat until
    one accepts nothing, so the repair stays a one-run fixed point. The default refit
    form edits only the entropy (`first_law_entropy_only`; the concave form is
    `--first-law-concave`), because it leaves `logenergy` alone and survives the guard
    where the concave form does not (DD2: 99 columns against 45). It still moves the
    causal audit, which follows adiabats, so the guard does real work on it too (LS220:
    5,657 columns rejected, one stage re-run). Measured
    with `tools/repair_tables.sh --test` on all five tables (`first_law_bracket` before
    → after; columns refit): LS220 299,796 → 260,951 (−13 %; 2,025), SRO 209,058 →
    195,485 (−6.5 %; 2,758), DD2 494,978 → 494,694 (−0.06 %; 99), SFHo 464,141 →
    439,112 (−5.4 %; 706), APRLDP 182,894 → 182,339 (−0.3 %; 240); every table a fixed
    point; every (4,4,4) and causal count equal to 1.3.0 or better (SRO entropy 3,844 →
    3,726, c_s² ≥ 1 5,118 → 5,109); `roundtrip_T`, con2prim failures and the accuracy
    protocol unchanged (DD2 two-field p99 0.182 → 0.182). The surviving edits sit at the
    cold edge (DD2: 378 nodes, all below 10⁵ g/cm³ and 0.07 MeV; LS220: 2.5 % of nodes,
    all below 0.07 MeV). Repair is ~9× slower: the guard's 3–31 checks each re-run the 1.x stages and the (4,4,4) audit (LS220 on 10 threads of the development Mac: 214 s against 24 s with `--no-first-law-refit`). Tests and integration steps that repair a real table in memory pay this too (Symmetry: `make integration` 199 → 663 s, `test_adapter` 49 → 169 s). Options keep
    the old behaviour: `--no-first-law-refit` reproduces the 1.3.0 repair. The dirty
    preset gained a planted `LowEntropyDefect` (Φ rising at positive entropy). Tests:
    `tests/test_free_energy_repair.cpp`; stage-isolating tests in `test_repair`,
    `test_causal_cap` and `integration.sh` step 11b pin the refit off.
  - **M5g — the M3g causal cap gated on the general tail asymptote (bug fix):** ✅.
    Found by the EntropyEOS.jl comparison (present in both implementations since M3g):
    on the clean synthetic table `c_s²` jumped from +0.09 to −0.20 across u_hi at every
    density. Cause: M3g's trigger b/α − 1 > `cs2_ext_cap` is the u-high tail's
    asymptotic `c_s²` only at a radiation seam (σ ∝ 1/ρ, ε ∝ 1/ρ); at the synthetic
    ideal-gas seam it reads 15–31 against a true asymptote of 2/3, so the cap fired at
    every seam point and rewrote L's tail curvature (L_uu +0.037 → −17.8 at the seam).
    Fix (`core/adapter_eval.hpp`): the cap is weighted by μ = S((c_inf − (cap − 0.1))/0.1),
    c_inf = M3k's general asymptote k0 + j0/(ln10 (1 + k0)) of the *uncapped* tail
    (`aeval_tail_c_inf()`, `aeval_cap_weight()`, `aeval_u_high_effective()`): full cap
    where the tail would reach the cap, none 0.1 below it, smooth in between, full cap
    for a NaN c_inf. The same gate feeds `entropy_from_energy()`'s L sampler, the build's
    κ scan and both views' `u_high_tail_info()` (shared `aeval_u_high_tail_info()`).
    Measured: synthetic seam points with the cap active 1,501 → 0,
    `ext_u_high_cs2_nonpositive` 4,503 → 0, `extension_seam_jump` 1.36e-6 → 4.60e-7 (its
    pre-M3g value); the u-high band's `c_s²` [−0.24, 0.013] → [0.087, 0.39], within 2.6 %
    of exact; seam jump in `c_s²` 0.29 → 5e-10 (two-field and free-energy views alike).
    Real tables: the cap binds at no seam point of LS220, SRO, DD2 or SFHo, and with
    `-ffp-contract=off` every `eos_test --level adapter|con2prim` output on them is
    identical before and after. With the default flags (g++ contracts to FMA) the
    restructured tail arithmetic rounds differently, temperature solves that sample the
    extended ends take paths differing at round-off, and DD2's `roundtrip_T` count moves
    3 → 4 (one point on a flat stretch of σ, landing 2.8 % away). Tests
    (`tests/test_adapter_tail.cpp`): the u-high band test now asserts `c_s²` > 0, error
    against `synthetic_cs2` < 5 % and the cap inactive (it used to require the cap to
    fire); new tests for C² across u_hi, the gate's weights, and `aeval_u_high_effective()`
    reproducing M3g's cap exactly on a radiation seam. `tests/test_free_energy.cpp`'s
    seam check is now absolute. EntropyEOS.jl 2.6.0 has the same defect.
  - **M5h — fixes from the independent review of 2.0.0:** ✅. A separate session reviewed
    `main..150895d` (three reviewers, each finding checked by rerunning it). Fixed:
    - *Free-energy view, x-bands* (`core/free_energy_eval.hpp`): c_s², U_ρρ and U_ρs
      jumped at every interior u knot inside the x-low and x-high bands, because the
      derived seam sample's σ_uu and ε_uu carry Φ_uuu (piecewise constant in u) and the
      x-tail breaks the cancellation that removes it at the seam. The x-bands now take a
      continuous Φ_uuu (`detail::fe_fuuu_continuous()`, `eos-free-energy.md` §4.1).
      Worst c_s² jump across the knots: synthetic 5.5e-2 → 6e-10 (two-field 4e-10); DD2
      repaired x-low 3.96 → ≤ 8e-6, x-high 0.996 → 3e-8. The bands' FD derivative error
      on the synthetic table 0.068 → 0.043 (two-field 0.046).
    - *Projection limits* (`core/state_policy.hpp`): `ProjectionOptions::rho_max` is
      clamped to the box top and `w_cap` to the default `Con2PrimOptions::w_max`, since
      con2prim searches neither beyond. Re-solve failures on 2,000 random invalid states:
      `rho_max` = 10× the box top 280 → 0, `w_cap` = 14 928 → 0.
    - *Negative S_perp* is read as |S_perp| everywhere, as the residuals already did
      (36 non-converged states → 0); *non-finite guesses* count as missing (an infinite
      `s_guess` sent every state to the fallback).
    - *Edge roots* (`con2prim_safe`): only a converged edge root is accepted, as in
      `check_con_state()`.
    - *Repair summary*: `columns_refit`/`columns_monotone` count each column once across
      guard rounds; a bad column the entropy-only rule leaves alone counts as skipped;
      `repair_table()` rejects a non-positive or NaN `m_B_g` when a free-energy stage
      is on. Table data are unchanged, and so are the five tables' column counts.
    - *Regenerated tables:* rebuilt with these sources, the five repaired tables are
      fixed points with the same counts; against the copies measured for M5f they
      differ by rounding only (`logenergy` ≤ 1 ulp, entropy ≤ 1e-14 relative except at
      cold-edge values near 0, at most 5e-9 absolute). The cause is FMA contraction,
      not a source change in the repair: with `-ffp-contract=off` the code before and
      after the `bspline_cell` fix gives bit-identical tables, and today's default
      build reproduces the new ones exactly; the M5f copies came from an earlier
      build. SRO's `first_law_bracket` moves by one interval (209,059 → 209,058).
    - *Tools and docs*: `tests/integration.sh` repairs SRO at m_n (it used the amu);
      `eos_repair`'s synopsis, help, log and `--check-only` message cover the 2.0.0
      options (`--first-law-concave` with `--no-first-law-refit` is a usage error);
      `eos_test` rejects `--representation`/`--points` at levels where they do nothing
      and documents `--level accuracy`; README's status, `eos-device-interface.md`'s
      header and several stale comments; the claim that con2prim never evaluates above
      the box holds for D ≤ ρ_max·cosh w_max.
    Recorded, not changed: the cap gate keeps the full cap where c_inf is NaN (a jump
    only where 1 + k0 crosses 0 with j0 < 0, never on a table seam;
    `aeval_cap_weight()`); the fallback's `outer_converged` path does not re-test f2
    (pre-existing since 1.x); `composition()` has no path for `FreeEnergyEOSView`; the
    guard compares table-wide totals, not per-column counts.

## Open decisions

1. ~~Repair min-slope defaults~~ — superseded: the spline-safe audit-driven loop (M2c′)
   adapts to local jump sizes, which no fixed min-slope could; the strict-slope floors
   remain as cheap placeholders beneath it.
2. ~~m_B convention~~ — resolved empirically for SRO (neutron mass; see M2 findings);
   LS220-2009 indeterminate below its own inconsistency floor. Default stays amu;
   per-table override via `BuildOptions::m_B_table_g` / `eos_test --m-B`.
3. Whether/when an `extern "C"` shim for C/Fortran consumers is warranted (not before a
   concrete consumer asks).
4. ~~Residual cross-column spline violations and multi-root pockets~~ — resolved:
   **accept and guard**. Data-side local diffusion has hit its safe limit (M2d-1
   outcome above); the residual pockets are mapped by the audits, harm random states
   at the ≤1-per-50k level, and the safeguarded T-solve never fails on them — so
   con2prim (M3) guards against them (flags, fallback), and shape-constrained
   monotone tensor fitting is deferred unless M3 testing shows actual recovery
   failures.
5. ~~Whether the acausal high-density corner is repairable in the data~~ — resolved by
   M3f (see the causal-cap outcome above): yes, as a logged physics edit to `logenergy`,
   with the residual and the `cs2_cap` sensitivity measured. ~~Whether the default
   `cs2_cap = 0.99` should move to 0.95, and whether the lexicographic backstop's "no
   monotonicity regression at all" rule wants a tolerance~~ — resolved by **M3l**
   (1.3.0): both, `cs2_cap = 0.95` and `causal_mono_slack = 1e-3`.
   ~~Whether the causal-cap round budget should be raised so one run suffices on tables
   like SFHo~~ — resolved by **M3j**: the loop runs while it improves and the budget is
   now a runaway backstop, so one run is a fixed point on all four tables.
6. ~~Whether the causal cap should also treat `u_hi`-edge-anchored runs~~ — resolved
   **by the seam and T_max fixes** (diagnosed 2026-10-25). The DD2/SFHo hot-edge band
   (in-box c_s² up to ~5) is not stiffness but two data defects, and a cap is the wrong
   tool for both. (a) A ρ-column **stitching seam** at irho 81–83 (ρ ≈ 1.2–1.6e7 g/cc),
   the same cells on both tables and at every Ye: on either side `logpress` is
   ρ-independent (radiation-dominated), with a level step between the two sides that is
   absent below T ≈ 30 MeV and grows to Δlog₁₀ p = 0.012 at 142 MeV and 0.021 at T_max,
   plus matching kinks in `logenergy` and `entropy` — the δ_p ≈ 20 of `check_table`, and
   the site of every DD2 con2prim failure in the findings above. (b) The **T_max row**
   (158 MeV), whose own stored `cs2` is garbage (relativistic value 0 at low ρ, ~30 at
   ρ_max, against ~0.94 one row below), and on which the fit's last T cell turns the
   row's noise into c_s² ≥ 1. Measured on DD2 with a scratch prototype — a C² quintic
   blend between quadratic fits to the two smooth branches over ±5 cells around the
   seam (applied for log₁₀ T ≥ 1.2; edits ≤ 0.043 in ln s and ≤ 0.0033 in log₁₀ ε,
   ~1e-5 where the seam starts), plus dropping the T_max row: refined (4,4,4)
   c_s² ≥ 1 samples at T ≥ 0.1 MeV 131,275 → 98,095 (seam blend alone) / 20,619 (row
   dropped alone) → **0** (both; max 0.950); `check_adapter` (`--node-stride 4`)
   in-box `cs2_acausal` 2,193 → **0**, `p_nonpositive` 335 → 0, `cs2_nonpositive`
   5,359 → 1,915 (max |c_s²| 0.18), `ext_u_high_cs2_acausal` 22,633 → 0 (while
   `ext_u_high_cs2_nonpositive` goes 22,848 → 43,299 at max |c_s²| 136 → 0.40, which
   bears on the M3g non-radiation-seam open item); con2prim at 40,000 states, warm/cold
   failures 2/3 → **0/0** and `c2p_roundtrip` 3 → 0 (over a box whose T_max is 152
   rather than 158 MeV). Why the T-anchored cap would have been the wrong tool: it only
   lowers ε, so it cannot touch the seam's c_s² ≤ 0 / p ≤ 0 half; `project_node()`
   anchors at the first causal stretch below a node, so on an interior run it would
   leave the nodes above the band unchanged and create a new ε step at the band's top
   (the deficit would have to be carried along each adiabat to its exit through u_hi);
   and lowering ε more at hotter nodes erodes L_u, which the §4 step 6 backstop guards
   with zero tolerance. The two fixes landed as **M3k** (1.2.0; numbers above are the
   scratch prototype's, the shipped ones are in "M3k empirical findings"), together with
   the u-high ratio lock that the trim turned out to need; a hot-edge cap remains an
   idea only for a table with genuine smooth stiffness near T_max, which none of the
   four local tables shows. Measured alongside: cropping T < 0.1 MeV does remove the
   in-box σ_T-pocket samples (461 refined, max 2.9e8), but the u_low tail relaunched
   from 0.1 MeV is far worse (`ext_u_low_cs2_acausal` 286 → 8,863,
   `ext_u_low_p_nonpositive` 6,656 → 228,088), so the pockets stay accept-and-guard
   (decision 4).
7. **The free-energy work (2.0.0)** — the owner's questions of HANDOFF section 6, with
   Erik's answers of 2026-12-01:
   1. *Which potential is right where a table violates the first law* (the two views
      differ by more than 10% in pressure at 3% of DD2's points, M5d) — **open**. The
      SRO code (`~/src/sroeos`) computes the free energy and could decide it for its own
      tables.
   2. *Build option, second view type, or in time the default* — **a second view type**,
      `FreeEnergyEOSView`, opt-in; **the two-field adapter stays the default**.
   3. *Whether the repair may edit the entropy to restore the first law* (WP5 treatment
      2) — **yes, by default** (Erik, after the measurements: "first-law consistency wins
      for all tables"). Where it conflicts with the spline-level monotonicity and
      causality audits, those win (they protect the solver), so the refit runs under a
      guard and keeps little on the cold-matter-inconsistent tables (M5f). Treatment 1
      stays opt-in.
      Cropping the negative-entropy corner by default: **not done**; `eos_crop` remains
      the tool for it, and `check_table()`'s `entropy_negative` reports it.
   4. *Whether the temperature's larger median error under the free-energy view matters*
      to consumers of `T_F_MeV` (neutrino rates, the composition lookup) — **open**;
      moot while the view is opt-in.
   5. *Single precision and the device path* — **single precision dropped** (`eeos::real`
      stays `double`; "Environment"); **device mirrors provided** for every new
      device-side object (`eos-device-interface.md` §4c).
   6. *Versioning* — **one MAJOR release, 2.0.0**, for everything together.

   In scope for 2.0.0: WP1, WP2, WP3, WP5 (treatment 2 on by default under a guard,
   treatment 1 opt-in) and the section 7
   protocol. **Not in scope: WP4**, the logarithmic thermal form (`eos-free-energy.md`
   §9). Also adopted from the handoff's "optional packages": the seed table (M5a).
