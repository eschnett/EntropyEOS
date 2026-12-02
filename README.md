# EntropyEOS: Entropy-based equation-of-state functions

[![CI](https://github.com/eschnett/EntropyEOS/actions/workflows/ci.yml/badge.svg)](https://github.com/eschnett/EntropyEOS/actions/workflows/ci.yml)

This package `EntropyEOS` provides reliable and efficient functions to
handle tabulated equations of state (EOS), meant for
general-relativistic hydrodynamics calculations running on
high-performance computing systems.

It contains three things that build on each other: tools to check a tabulated EOS and
repair it where it violates the assumptions a hydrodynamics code needs; an adapter that
turns the usual $F(\rho, T, Y_e)$ table into the single thermodynamic potential
$U(\rho, s, Y_e)$ with all the derivatives a solver wants; and a `prim2con`/`con2prim`
pair built on that potential, which uses entropy and rapidity as its iteration variables
and offers a safe path that never fails. The run-time half of the library is
header-only, allocation-free and exception-free, so it compiles for a GPU as well as a
CPU. Alongside these it offers, opt-in, a second representation of the potential built
from one fitted free energy, closed-form ideal-gas and polytropic EOSs behind the same
interface, the table's composition for neutrino rates, and cold β-equilibrium for
neutron-star initial data.

The design is written up in companion documents:
[`con2prim-entropy-rapidity.md`](con2prim-entropy-rapidity.md) for the physics of the
inversion and the state policy, [`eos-adapter-F-to-U.md`](eos-adapter-F-to-U.md) for the
$F \to U$ adapter, [`eos-free-energy.md`](eos-free-energy.md) for the free-energy
representation, and [`CODE.md`](CODE.md) for the code design, milestones, and measured
results.
[`RELATED.md`](RELATED.md) surveys the related software and publications, and says where
this work sits among them.

## Background

### Relativistic Magneto-Hydrodynamics

A GRMHD code evolves *conserved* variables but needs *primitive* variables at every
point of every timestep — to compute fluxes, to call the EOS, to output anything
physical. The conversion between them sits in the innermost loop of the whole
simulation, so it has to be both fast and unconditionally robust. Working with the
undensitized, Valencia-type conserved state measured by the normal observer,

$$(D,\; S_i,\; \tau,\; B^i,\; D_Y), \qquad
D = \rho W, \quad D_Y = \rho Y_e W, \quad \tau = E - D,$$

and writing $z \equiv \rho h W^2$ for the total enthalpy density, the momentum and
energy are

$$S_i = (z + B^2)\, v_i - (B^j v_j)\, B_i, \qquad
E = z - p + \tfrac12 B^2 (1 + v^2) - \tfrac12 (B^i v_i)^2 .$$

The formulation used here consumes the EOS as a *single thermodynamic potential*, the
specific internal energy in its natural variables,

$$\epsilon = U(\rho, s, Y_e), \qquad
p = \rho^2 U_\rho, \quad \hat T = U_s, \quad \tilde\mu = U_{Y_e},
\quad h = 1 + U + \rho U_\rho,$$

and iterates on entropy $s$ (per baryon, in $k_B$) together with the **rapidity** $w$,
where $W = \cosh w$, $v = \tanh w$. Both choices remove constraints from the iterate
space. Any $(s, w)$ in the table domain is a physical state, since $v < 1$ and
$\rho > 0$ are built into the parametrization; $w$ stays well conditioned in both the $v \to 0$ and
$v \to 1$ limits, where velocity- or $W$-based schemes go stiff; and entropy is the
natural coordinate of the table's physics as well as a slowly varying quantity along
smooth flow, which makes the previous timestep an excellent initial guess.

In this form `prim2con` is simple and always works: every conserved variable is an
explicit formula in the primitives, with no iteration and no failure mode. The one
subtlety is arithmetic rather than algebra. Naively forming $\tau = E - D$ subtracts two
large numbers to leave a small one, and in cold slow flow, where $\tau \ll D$, the
result is mostly rounding error. Using $\rho \cosh w = D$ and
$\cosh w - 1 = 2\sinh^2(w/2)$ gives an equivalent expression,

$$\tau = 2D\sinh^2(w/2) + \rho\,\epsilon \cosh^2 w + p \sinh^2 w
+ \tfrac12 B^2 (1 + \tanh^2 w) - \tfrac12 B^2 v_\parallel^2 ,$$

in which every term is individually small and (for $\epsilon, p \ge 0$) nonnegative, so
there is no cancellation.

`con2prim` is the direction that requires numerical inversion. Composition drops out
exactly, $Y_e = D_Y/D$, and $\rho = D/\cosh w$ eliminates the density, leaving two
unknowns $(s, w)$ implicitly defined by two residuals: a momentum residual
$f_1 = \sinh w - \cosh w\, V$ — deliberately not squared, so the $S \to 0$ root stays
simple rather than double — and a relative energy residual $f_2$ built on the $\tau$
form above.

The advantage of this particular formulation is that it guarantees existence and uniqueness
of the solution rather than hoping for it. At fixed $s$,

$$\frac{\partial f_1}{\partial w} \;\ge\; \cosh w\,(1 - V \tanh w) \;>\; 0,
\qquad f_1(0) = -V \le 0, \qquad f_1 \to +\infty \ \text{as}\ w \to \infty,$$

so there is exactly one $w_\star(s)$, bracketed and safe for a bisection-guarded Newton algorithm.
That reduces the outer problem to one dimension in $s$ on $[s_{\min}, s_{\max}]$, where
a sign change can be found by scanning. The production path is still the coupled
$2\times2$ Newton with an analytic Jacobian, for its quadratic convergence and single
EOS call per iteration. The nested scheme is a fallback that is guaranteed to work,
used only when the Newton algorithm fails.

These guarantees are inherited from the EOS, and they hold
*only* if it has the right thermodynamic properties.

| property | why the solver needs it |
|---|---|
| $\sigma_T = \partial s/\partial T > 0$ (i.e. $c_v > 0$) | $T(\rho,s,Y_e)$ exists and is unique, so the inner inversion is well posed |
| $e_T = \partial\epsilon/\partial T > 0$ | $\hat T = U_s > 0$ |
| $p > 0$ | positivity of the $\tau$ form |
| $0 < c_s^2 < 1$ | causality — and conditioning, since the Jacobian's diagonal is $z_w = z(1 - c_s^2)\tanh w$ and the monotonicity argument above rests on $V < 1$ |

Thermodynamic consistency is the one requirement that does not appear in that list,
because the single-potential interface makes it structural: $p$ and $\hat T$ are
derivatives of one function, so they cannot disagree with $\epsilon$ no matter what the
table does. (A table that violates its own Maxwell relations in its stored pressure and
sound-speed columns has an internal inconsistency, but it does not break the solver because these
columns are never used.)

### EOS tables

What is actually available in practice is not a function providing the internal energy $U(\rho, s, Y_e)$,
but a table of thermodynamic functions $F(\rho, T, Y_e)$ on a rectangular grid,
typically log-spaced in $\rho$ and $T$ and linear in $Y_e$, storing
$\log_{10}(\epsilon + \Delta)$ with a constant `energy_shift` $\Delta > 0$ (so the
argument stays positive where $\epsilon$ itself is not), entropy per baryon, pressure,
and a zoo of further columns — chemical potentials, $c_s^2$, $\Gamma$, mass fractions.
Here $F$ names that whole bundle of columns, *not* a Helmholtz free energy. The distinction
matters: a table that did store a free energy would already be a thermodynamic potential,
and consistency would come for free by differentiating it (Swesty 1996). These tables are
precisely not that, which is why consistency has to be re-established by construction
below rather than inherited from the file.
Behind those numbers is a significant amount of nuclear physics: nuclear statistical
equilibrium and its composition, nuclear dissociation, the transition to uniform
matter, possible first-order phase transitions, and the $e^\pm$ and photon
contributions on top.

Two properties of how such tables are made matter more than any of that detail. They
are created **pointwise** — each grid point is an independent solve of the nuclear
model, with nothing in the construction relating one point to the next — and they are
**approximate**, so the stored $p$ and $c_s^2$ need not agree with the stored $\epsilon$
and $s$ to better than the percent level. Smoothness across neighbouring points is a
hope, not a property of the file.

A large domain is also wanted, and that pulls in the opposite direction. The table has
to cover everything the evolution can reach: LS220 spans $\rho$ from $10^3$ to
$10^{16}\,$g cm⁻³, $T$ from $10^{-2}$ to $250\,$MeV, and $Y_e$ from $0.035$ to $0.55$,
which necessarily extends well past where the underlying model is trustworthy. Tables
therefore have unphysical corners *by design*. The high-density corner of both tables
tested here is genuinely acausal — $c_s^2 \ge 1$ at 4.2% of nodes (LS220-2009) and 4.3%
(SRO), as a contiguous suffix in $\rho$ at nearly every $(T, Y_e)$, and confirmed by
those tables' own stored `cs2` columns. This is what the
physics model says out there, it is not tabulation noise.

Nothing makes strong guarantees about gradients and second derivatives either. Pathologies
measured in shipped tables include non-monotone entropy and energy through the nuclear
transition just below saturation density, near-flat `logenergy` plateaus, negative
entropy in a cold high-density corner (6,826 nodes in SRO, none in LS220), and Inf/NaN
values in auxiliary columns. Node-to-node monotonicity
is not even sufficient, because the adapter differentiates a *fitted* $C^2$ spline
rather than the raw data: a long near-plateau followed by a steep recovery makes that
spline oscillate non-monotonically *between* nodes at which every secant slope is positive.

Finally, the table has to be converted from $F$ to $U$. Given smooth interpolants $e$
and $\sigma$ of the energy and entropy columns, we define $T(\rho, s, Y_e)$ implicitly by
$\sigma(\rho, T, Y_e) = s$ — which exists and is unique exactly when $\sigma_T > 0$ —
and set

$$U(\rho, s, Y_e) = e\big(\rho,\, T(\rho, s, Y_e),\, Y_e\big).$$

This definition has two consequences. Consistency becomes structural (i.e. always true), since $U$ is a
genuine single function of $(\rho, s, Y_e)$ whether or not $F$ satisfies its own Maxwell
relations. And only $e$ and $\sigma$ are used: we ignore the stored pressure column,
because consuming it would reintroduce exactly the second,
potentially disagreeing source of $p$ that the single-potential interface
eliminates.

The energy zero point needs one more step. Real tables have $\epsilon_F < 0$ in cold
regions, since energy is measured relative to a free-nucleon or amu baseline, while the
cancellation-free $\tau$ form wants $\epsilon \ge 0$ — and simply shifting $\epsilon$ by
a constant is not free, because it changes $\rho(1+\epsilon)$ and hence the physics. The
invariant fix is to rescale the baryon mass. With $m_B^\ast = \kappa\, m_B$ and
$\kappa = 1 + \epsilon_{\rm floor}$,

$$\rho^\ast = \kappa\rho, \qquad U = \frac{1 + \epsilon_F}{\kappa} - 1 \;\ge\; 0 ,$$

which is exact rather than approximate: per baryon $m_B^\ast(1 + U) = m_B(1+\epsilon_F)$,
so $p$, $T$, $s$, $Y_e$, $c_s^2$, $\rho h$ and the total energy density are all
unchanged and only rest-mass bookkeeping moves ($D^\ast = \kappa D$). Since $\kappa$
becomes part of the EOS identity — a table swap that changes it changes $D$, and hence
checkpoint compatibility — the adapter exports it, so the evolution code and the initial
data can adopt the same convention.

Tables in the stellarcollapse.org (O'Connor–Ott) HDF5 layout can be read directly; LS220,
SRO, DD2 and SFHo are all exercised by the test suite (see
[`tables/README.md`](tables/README.md) for where to download them). CompOSE/MUSES tables
use the same entry point and could be added without touching anything else.

### Numerical inversion

The two obvious algorithms each fall short on their own. Newton's method is fast — quadratic
convergence, with only one EOS evaluation per iteration — but has no global convergence guarantee: it can
overshoot out of the table, converge into the wrong basin, or stall where the residual
surface is not convex. Bisection is unconditionally safe but needs a monotone
function of a single variable and a bracket containing the root, and a
two-dimensional residual pair provides neither. Hence we chose the nested structure described above, with a provably monotone and
bracketed inner $w$-solve under a one-dimensional outer solve in $s$. Even there,
checking only the endpoint signs of the outer function is not enough — it is
non-monotone near domain-extension seams, and the extended $s$-bracket can span ten
decades — so we use a multi-point scan as bracket search: a global sweep plus a local
geometric ladder of relative offsets around the best iterate the Newton reached.

Whether an initial guess is available changes the picture completely. Along smooth flow
entropy and rapidity barely move, so the previous timestep's $(s, w)$ is an excellent
warm start, and 98.8% of warm solves converge in the Newton alone, typically in one or
two steps. A cold start has to manufacture a seed instead, and does so exactly rather
than by tuning: the energy relation is solved exactly for $z$ as a bracketed cubic with
exact physical bounds (so the seed is aware of $B^2$, which a hydro-limit seed is not),
$w$ follows from the momentum projections, $\epsilon$ from the $\tau$ identity, and $s$
from a guaranteed-monotone bisection on $U$. $p$ is calculated last.

Floating-point error influences the residuals significantly. The
$\tau \ll D$ cancellation is what forces the $\tau$ form given above. Less obviously, the
raw momentum residual is $O(\cosh w)$, so an absolute bound on it silently demands
$\cosh w$ times more accuracy at high rapidity — more than double precision can supply
at all past $w \approx 9$. The convergence test is therefore taken on the normalized
$f_1/\cosh w = \tanh w - V$, so that a requested tolerance means the same thing at every
rapidity.

## This package

### Core functionality

Everything rests on the notion of a **valid state**: one the library can accept,
evaluate and return without failing. Validity is a set of bounds on the primitive
variables,

$$\rho \in [\rho_{\min},\, \rho_{\max}], \qquad
Y_e \in [Y_{\min}, Y_{\max}], \qquad
w \in [0, w_{\rm cap}], \qquad
s \in [\,s_{\min}(\rho, Y_e),\, s_{\max}(\rho, Y_e)\,],$$

of which the last is the odd one out. The first three are constants, but the entropy
window is not: $s_{\min}$ and $s_{\max}$ are the images of the table's $T_{\min}$ and
$T_{\max}$ under $\sigma$ at that particular $(\rho, Y_e)$, and $s_{\max}$ at
$\rho_{\max}$ lies far below $s_{\max}$ at $\rho_{\min}$. The valid set is therefore a
rectangular box in $(\rho, T, Y_e, w)$ — the variables the *table* is written in — but
is not a box in $(\rho, s, Y_e, w)$, the variables the solver actually
iterates on. So the adapter exports the pointwise window `srange(rho, Ye)` as a cheap
pair of spline evaluations, and any clamp of $s$ is taken at the already-clamped
$(\rho, Y_e)$ rather than against a global range.

Those edges are the physics a caller actually cares about. The **EOS table range** sets
the temperature limits and, by default, the top of the density range; the **atmosphere**
density $\rho_{\min}$ sets the bottom, below which there is no fluid worth evolving; and
the **rapidity cap** keeps the Lorentz factor finite (by default $W \le 100$). Inside a
forming horizon $D$ and $\tau$ grow without bound; such a state lands on the
$\rho_{\max}$ face, and whether to replace it by atmosphere — a kind of hydro excision —
is the caller's decision.

The contract of a function processing a hydrodynamic state (not just
in this library, but in the whole evolution code) should then be:

1. every function must accept any valid state as input;
2. every function must only produce valid states as output, and cannot fail.

Detecting invalid states is cheap and explicit. `check_prim_state()` diagnoses a
primitive state with no mutation and no solves, and `check_con_state()` diagnoses a
*conservative* state using pure arithmetic by default — no EOS evaluation, no solve — so
it can run on every point of every timestep. Beyond that, every `EOSPoint` and
`Con2PrimOut` carries flags recording which domain-extension band, if any, the answer
came from, and whether the returned $c_s^2$ lies outside $(0, 1)$ (`flag_cs2_acausal`,
`flag_cs2_nonpositive`, or both via `flag_cs2_out_of_range`). The returned `cs2` itself
is never clamped — the Newton consumes it — so a caller computing characteristic speeds
uses `signal_cs2(pt.cs2)`, which clamps into $[0, 1]$ and maps NaN to 1, for that
purpose only. Mapping invalid states back to valid ones is the job of the state policy,
which since 2.0.0 has two levels. `ProjectionOptions` describes the valid range, and
`default_projection(view, rho_min)` derives all of it but $\rho_{\min}$ from the built
EOS; `project_prim_state()` returns the closest valid primitive state and reports which
bounds it hit. Projection is idempotent, so projecting an already-valid state is a no-op
that reports nothing. `inside_window()` is the validity test for states a caller makes
itself, by reconstruction for instance: every state the library returns passes it.

For valid states `prim2con` is then straightforward, it has a closed form and cannot fail.
`con2prim` is where the contract has a cost. In the good case it is
simply the inverse: it converges, the recovered primitives are valid, and `prim2con` of
them reproduces the conserved input. But it *cannot* decide in advance whether a
conserved state is valid at all. Cheap sufficient conditions exist — non-finite input,
$D \le 0$, $D < \rho_{\min}$, $D > \rho_{\max}\cosh w_{\rm cap}$, $Y_e$ out of range —
yet the real question, whether some $(s, w)$ in the box maps to these conservatives, is
answered only by attempting the solve. So either `con2prim_safe()` succeeds, producing a
valid state that reproduces its input, or it projects: it returns the valid state
*closest* to the input, by one rule per bound. Each bound fixes one primitive and frees
one conserved variable, moving it one way: on the entropy floor $\tau$ is raised, on the
entropy ceiling $\tau$ is lowered, on the rapidity cap $S$ is lowered, on the density
ceiling $D$ is lowered, on the density floor $S$ is lowered (and $D$ raised only if it lay
below $\rho_{\min}$), and everything else is kept. Every active bound reports itself in
`policy_flags` (`flag_pol_s_floored`, `flag_pol_w_ceiled`, …). That is level 1, and it
is mechanics: it never decides that a state is atmosphere. Level 2,
`apply_policy()`, is physics: the reference implementation replaces a state by the
atmosphere where it went below the density floor, failed to solve, or (optionally)
collapsed, and sets `flag_pol_atmosphere`; an evolution code with its own rules replaces
that function rather than configuring it. `policy_decides()` and `policy_atmosphere()`
skip the solve for states the reference policy would send to the atmosphere anyway.

What makes the projection usable is that it returns *both* the new primitives and the
conserved state that `prim2con` generates from them. The caller adopts those
conservatives. Because every repair goes through
primitives, the identity
`con2prim(returned cons) == returned prims` holds by construction,
and it is verified as a property in the self-tests, together with the rest of the
contract: a set flag means the state lies on that bound, no flag means the input came
back bit for bit, and every output is a fixed point. `con2prim_safe()`
never fails for any input whatsoever, including non-finite garbage. Physics fidelity is
explicitly *not* a goal in the excision regime; the point is to keep the evolution going
with a state that is valid and exactly solvable, however bad the physics has become.

Both functions come in two stages (`con2prim_start()`/`con2prim_finish()`, and the same
for `con2prim_safe`): the first does the cheap common case, a seeded Newton solve, and
the second the rare expensive fallback, so that a GPU code can run the second only on
the few states that need it. The solver never evaluates the EOS above the table's
density range, where the table's extension is acausal and would offer spurious roots.

Two practical notes for consumers. Everything the run-time path needs lives in
`entropy_eos/core/`: header-only, no STL containers, no exceptions, no allocation, no
I/O, every function marked `EEOS_HOST_DEVICE` and operating on POD view structs, so the
same evaluation and inversion code compiles for a GPU once the coefficient arrays are
mirrored. Warm-start state is threaded explicitly through arguments and return values —
`evaluate()` is pure and re-entrant, with no hidden mutable state anywhere — so calls
are safely parallel across grid points. And the solver-facing units are uniform:
$\rho$ means $\rho^\ast$ in $\kappa$-rescaled g cm⁻³, $s$ is in $k_B$ per baryon, $w$ is
the rapidity, and $D$, $\tau$, $S_\parallel$, $S_\perp$, $B^2$ are all g cm⁻³. Unit
conversion happens once, at the adapter-build boundary; the run-time path is unit-free.
HDF5 is the only external dependency and is confined to the table-I/O translation units,
so a code embedding just the adapter and the solver needs no HDF5 at all.

### Producing valid tables

Since real tables have all the problems catalogued above, the library checks and repairs
them. Both are library functions first, with the command-line tools as thin wrappers.
`check_table()` is pure — no I/O side effects, cheap enough to run at startup right
after loading a table — and reports structural problems (axes, finiteness, required
fields), range and positivity, monotonicity in $T$ of entropy and energy with violation
counts and locations, Maxwell-consistency diagnostics against the stored pressure, and
the stored $c_s^2$ against a finite-difference estimate. Since 2.0.0 it also tests the
first law directly: whether the energy's change between adjacent temperatures lies
between $T\,\Delta s$ at the two ends (violated at 16–20% of intervals on LS220, DD2 and
SFHo, nearly all below 0.1 MeV, and at 0.1% on SRO's LS220), and whether the free energy
$\epsilon - Ts$ ever rises with temperature, which the first law forbids (in 21–28% of
the columns of LS220, DD2 and SFHo). The two-field adapter does not need either to hold;
a free-energy representation does. `check_adapter()` and `check_con2prim()` extend the
same pattern to the built adapter and to the solver, so a table can be audited at every
level it will actually be used at, and `eos_test --level accuracy` measures how much
accuracy each representation keeps when the table's resolution is halved.

`repair_table()`, and the `eos_repair` tool over it, then makes a table satisfy the hard
requirements. The intent is that this happens **once, before a simulation campaign**:
repair is a build-time activity on the data, and the run-time path contains no repair
logic at all. The tool never modifies its input; it writes a faithful copy of every
untouched dataset alongside the repaired fields, a `/repair` provenance group recording
per-field indices, old and new values, parameters, tool version and an input checksum,
and a human-readable log. Only `entropy` and `logenergy` are ever edited, plus `logpress`
by the seam blend below, the one stage that keeps it consistent with them. Since 1.2.0 the
repair also drops the table's hottest temperature row before anything else
(`RepairOptions::trim_t_hi_rows = 1`, `--trim-t-hi 0` keeps it): on DD2 and SFHo that row
is unreliable — its own stored sound speed is garbage, its temperature derivatives are
noisy — and the fit's last cell turns it into in-box $c_s^2 \ge 1$ and a superluminal hot
tail, while on LS220 and SRO dropping it is measured to be neutral or better. Dropping it
from the *file*, rather than only from the fit, is deliberate: every row of a repaired
table is a repaired row, so any code that reads the file and fits all of it — this
library's build, an older release, another interpolator — sees the same data. The
output records the trim (`eeos_t_hi_rows_dropped`), so re-repairing it drops nothing
more. A missing or
non-finite value in one of *those* is fatal — a broken file, not physics noise, and the
run throws before touching anything — whereas non-finite values in columns the pipeline
never interprets are reported and passed through byte-identically, which is what lets
LS220 be repaired at all despite carrying three Inf/NaN points in `cs2` and `gamma`.

Four stages then run in order, each aimed at one failure mode.

**The seam blend** comes first, for a defect none of the others can see. The Hempel
tables (DD2, SFHo) are stitched together from two tabulations at $\rho \approx 1.4
\times 10^7$ g cm⁻³: above about 70 MeV both pieces are smooth, but they meet with a
level step in pressure, energy and entropy across three density cells, identical at
every $Y_e$ and reaching 5% in $p$ at $T_{\max}$. The fit turns that step into
$c_s^2$ up to ~5 and into $c_s^2 \le 0$ and $p \le 0$ in-box, and it is where every
con2prim failure on DD2 sat. The stage finds such seams from `logpress` alone — a pair
of opposite-sign second differences along $\rho$ on otherwise quiet ground, at the same
cells for every $Y_e$ — and replaces a window of five cells either side with a $C^2$
blend of quadratic fits to the two smooth sides, in all three fields. A seam must fade
out at both ends of the temperature range where its shape can be followed, or blending
only part of it would leave an edge as large as the step itself; LS220 has one that does
not (at $\rho \approx 10^8$ g cm⁻³, from $T_{\min}$ to ~1 MeV), and it is reported and
left alone.

**Isotonic repair**, per $(\rho, Y_e)$ column along $T$, applies an $L^2$ isotonic
regression (pool-adjacent-violators, Barlow et al. 1972) to `entropy` and `logenergy`
separately, followed by
a strictification pass imposing a minimum slope — PAVA only makes a column
non-decreasing, while the adapter needs it strictly increasing. Repairs act on the
*stored* variables directly, since monotonicity of `logenergy` in $T$ is equivalent to
monotonicity of $\epsilon$, so no unit round trip is needed and the output stays
in-format. Columns are independent, which makes this stage embarrassingly parallel. On
the real tables the violations it targets are few and sharply localized: 62 entropy and
444 `logenergy` adjacent-pair violations in LS220, 23 and 68 in SRO — and on both
tables **100% of them lie above $\rho = 10^{13}$ g cm⁻³**, clustered in the nuclear
transition just below saturation density and spread across a wide range of temperature.
(The untouched Inf/NaN auxiliary points sit in the low-density, low-temperature corner, at $\rho \approx 10^7$ g cm⁻³ and
$T \approx 0.03$ MeV.)

**Spline-safe smoothing** follows, because monotone *data* is not what the adapter
actually needs — it differentiates the fitted spline. The per-column half of this stage
fits each repaired column, audits the fitted slope on a refined grid, and wherever a
sample violates, nudges the data with one small local Jacobi diffusion step before
re-repairing and re-auditing, up to a round cap. That handles the real cases: on LS220 it
smooths 38 entropy and 41 `logenergy` columns and leaves none violating. A second,
field-wide half does the same against the full tensor-product fit, which sees
cross-column violations — two individually monotone neighbours whose smooth blend becomes
non-monotone at an off-node position. That 3D loop is *not* monotonically improving, so it tracks the best state
it has seen, gives up once four consecutive rounds fail to beat it, and is finally
guarded by a backstop that re-audits the state from before the stage ran and reverts
wholesale unless the stage improved on it. On LS220 that backstop fires for both fields:
the diffusion makes the authoritative violation count worse at every round, so the stage
is discarded in full and its residual — 275 entropy and 20,650 `logenergy` samples — is
reported.

[what happens with these failures? are they bad at run time?]

**The causal cap** finally addresses $c_s^2 \ge 1$. It audits $c_s^2$ of the fitted
splines along adiabats through the analytic chain rule, groups violating samples into
runs along $\rho$, and treats only those runs reaching the $\rho_{\max}$ edge. For each
node in a treated run it traces the adiabat downward to a still-causal point, then marches
back up imposing a one-sided Lipschitz envelope on $\ln h$ and integrating the
energy-consistency ODE, writing only where the envelope actually bounds and $\epsilon$
drops. Only `logenergy` is touched, so the adiabat labels
are stable from round to round. Interior violation runs are counted and deliberately
never edited, since their defect lives in $\sigma_T$'s flatness rather than in
$\epsilon$'s stiffness, and so are samples with $c_s^2 \le 0$. The envelope's slope is $c_s^2 = 0.95$, not 1: the
projection controls $\epsilon$ at nodes while $c_s^2$ is a second derivative of the
refit, and the gap absorbs the refit's ringing. On LS220 the stage runs three rounds and
caps 67,057 nodes, covering the top 18% of the density axis at *every* temperature, and
takes the violation count from 4,052,900 to 209 — of which 197 are exactly those
untouched interior runs. A lexicographic backstop then requires that the $c_s^2$ count
has not risen and that the monotonicity count has not regressed by more than 0.1% —
a tolerance granted only to a projection that removed acausal samples — reverting the
entire stage otherwise: causality is never bought with more than a sliver of the
$T$-solve's hard requirement.

The interior runs it leaves alone are almost all the $\sigma_T$ pockets below
$T \approx 0.1$ MeV, where the tables reach far below the validity of nuclear statistical
equilibrium and $\sigma_T$ is nearly flat. They are rare — a few hundred refined samples
in a hundred million, which a random soak does not hit — but enormous ($c_s^2$ up to
$10^8$–$10^{11}$). Cropping the table at 0.1 MeV removes them but makes things worse
overall: the low-temperature extension launched from the new edge then carries
thousands of acausal and hundreds of thousands of $p \le 0$ samples on DD2. They are
therefore accepted and guarded: the run-time flags above mark any point where they show
up.

Repairing the *data* this way, rather than clamping $c_s^2$ at run time, is deliberate: a
clamped $c_s^2$ corresponds to no single potential $U$, and would silently break the
identities the Newton algorithm is built on.

Since 2.0.0 a last stage restores the **first law** where it can: in each column whose
energy and entropy steps contradict $d\epsilon = T\,ds$ between neighbouring
temperatures, it changes the entropy steps until they agree. It runs under a guard that
keeps an edit only if no earlier stage would undo it and no monotonicity or causality
count gets worse, because on most tables a fully first-law-consistent entropy is not
spline-safe or causal. What survives is modest: first-law violations fall by 13 % on
LS220, 6.5 % on SRO, 5.4 % on SFHo and well under 1 % on DD2 and APR, all near the cold
end of the table; the adapter and con2prim results are unchanged. It is on by default
(`--no-first-law-refit` turns it off) and needs the table's baryon mass (`--m-B`). A
second free-energy stage, which edits only the energy (`--free-energy-monotone`), stays
off by default. Details: [`eos-free-energy.md`](eos-free-energy.md) §8.

Two properties tie the stages together. The result is **deterministic** — every stage's
outcome is independent of thread count and scheduling, so one input always yields the
same bytes. And repair is **idempotent** in the case that matters: a second run over a
repaired table reports zero changes and exits clean, which holds on the real tables as
well as in the unit tests. That guarantee is conditional, because a
stage that leaves residual violations may explore further from wherever the data are now.
Re-running the tool on its own output is the way to check it — `eos_repair repaired.h5
out.h5` exits 0 and writes a byte-faithful copy when there is nothing left to do, and
otherwise records itself in a numbered `/repair_2`, `/repair_3`, … group beside the one
its input already carried, so a chain of repairs stays auditable.

With a valid table in hand, `build_entropy_eos()` performs the $F \to U$ conversion once:
convert units, fit $C^2$ tensor-product cubic B-splines to entropy and
$\log(\epsilon + \Delta)$, choose $\kappa$ from a fine scan of the *fitted* splines
(which can undershoot the data minimum, so scanning the raw data would not be enough),
and extend both fields beyond the physical box — eight grid cells per side in $\log\rho$
and $\log T$ — with $C^2$, monotone, *causal* tails. (States above a repaired table's
new, one-row-lower $T_{\max}$ are served by the causal hot tail, as states above
$T_{\max}$ always were; `BuildOptions::trim_t_hi_rows` can also leave rows out of the fit
of a table that was not repaired.) Out of bounds is handled by smooth
extension plus a flag, not by a hard clamp, since a clamp zeroes
derivatives and stalls or misleads Newton. Validity is judged only at the end, on the converged
state, by the policies above. The tails are also built to approach the right asymptotics
rather than merely to stay finite, since an *acausal* extension breaks the inner solve's
monotonicity argument just as surely as acausal table data would. In the density
direction that means continuing $\ln\sigma$ and $\ln\epsilon$ affinely in $\log\rho$, so
both become power laws in $\rho$ with the seam's own exponents: the radiation limit
$c_s^2 \to 1/3$ at a hot seam, degenerating to the ideal-gas behaviour at a cold one. In
the temperature direction the hot tail is built in $\ln\sigma$ for the same reason, with
an explicit causal clamp on the energy tail's slope and a lock on the ratio of the two
tails' slopes: where that ratio varies with density (a matter-dominated hot seam, or the
seam-blend window), an unlocked tail drifts linearly with depth until $p$ turns
negative. The lock is applied only where the locked tail's own asymptote stays causal. $Y_e$ is the exception to all of this: it is
exact and never iterated, so it is simply clamped and flagged.

The build also fits a small **seed table**, the temperature as a function of density,
entropy and $Y_e$ at half the table's resolution, from which an evaluation without a
warm start begins its temperature search: on the real tables a cold evaluation takes
about 2.7 iterations instead of 9.4. Inside the table a warm or seeded search first runs
on a one-dimensional slice of the entropy fit, four coefficients per iteration instead
of 64. Neither changes what an evaluation returns beyond the search's own tolerance.

### Beyond the default adapter

Version 2.0.0 adds four things alongside the two-field adapter, each opt-in.

**A free-energy view.** `build_free_energy_eos()` fits one field, the free energy
$\Phi = \epsilon - Ts$ per unit mass, instead of the entropy and the energy, and
`FreeEnergyEOSView` evaluates the same $U(\rho, s, Y_e)$ from it. Temperature and
pressure are then derivatives of a single fitted potential, as in Swesty's construction:
the temperature cannot be negative, the coefficient memory halves, and only second
derivatives of $\Phi$ are needed, so cubic splines suffice. The price is a temperature
10–20 times less accurate at the median (the entropy is now a derivative of the fit),
an entropy that is not guaranteed to increase with temperature, and domain extensions
of lower quality. Where a table violates the first law the two views are *different
potentials*: on DD2 their pressures differ by more than 10% at 3% of points. The
two-field adapter remains the default and the recommendation;
[`eos-free-energy.md`](eos-free-energy.md) has the design and the measurements.

**Analytic EOSs.** `IdealGasEOS` (a $\Gamma$-law gas) and `HybridEOS` (a generalized
piecewise polytrope, O'Boyle et al. 2020, with a thermal ideal-gas part) are
closed-form potentials behind the same interface, so `prim2con`, `con2prim` and the
state policy run unchanged on the standard relativistic tests — shock tubes, TOV stars —
that no nuclear table can host. Every solver function is a template over the EOS type.

**The composition.** `build_composition()` and `composition(view, rho, T, ye)` give the
electron, nucleon and neutrino chemical potentials, the mass fractions of free neutrons
and protons, $\alpha$ particles, heavy nuclei and light clusters, and the mean heavy
nucleus, for neutrino leakage rates. They are interpolated trilinearly on the table's
own grid, which keeps mass fractions in $[0, 1]$ across phase boundaries, and the
tables' differing conventions (whether $\hat\mu$ includes the neutron–proton mass
difference, which light clusters exist) are resolved once at build, so every table
looks the same to a kernel. A fingerprint of the table ties a composition to the EOS
built from the same file.

**Cold β-equilibrium.** `cold_beta_slice()` builds the cold, neutrinoless equilibrium
states of a table once, and `beta_equilibrium_at_p()` (or `_at_rho`, `_at_g`) returns
one, for neutron-star initial data. The composition is chosen by least Gibbs energy at
fixed pressure, as in a star, where gravity stacks phases instead of mixing them, so a
phase transition appears as an explicit density jump at constant pressure. SRO's LS220
has four; DD2 and SFHo have none.

## Example

Check and repair a table, then audit the result end to end:

```bash
make tools
T=tables/LS220_234r_136t_50y_analmu_20091212_SVNr26.h5
./tools/eos_repair --check-only $T          # exit 0 = clean, 1 = needs repair
./tools/eos_repair $T tables/LS220_repaired.h5 --log repair.log
./tools/eos_test --level con2prim tables/LS220_repaired.h5
```

`tools/repair_tables.sh` (`make repair-tables`) does this for every table the package has
been measured on that is present under `tables/` — LS220, SRO, DD2, SFHo and APR-LDP — and
records each one's source and baryon mass; `--test` adds the `eos_test` checks.

`eos_test` also runs at `--level table` and `--level adapter`, on either representation
(`--representation two-field|free-energy`, for `adapter` and `con2prim`), at `--level
accuracy` (the half-resolution protocol, which measures both representations), and
against a built-in
synthetic table (`--synthetic`, `--synthetic-dirty`) when no real table is at hand;
[`tables/README.md`](tables/README.md) says where to download the real ones, which are
not committed.

The same operations from C++ — check validity, convert primitives to conservatives and
back, and fall through to the never-fails path:

```c++
#include <cmath>
#include <limits>
#include <cstdio>

#include <entropy_eos/entropy_eos.hpp>

static const double kNaN = std::numeric_limits<double>::quiet_NaN();

int main() {
  // --- 1. Load, check and repair a table (once, at startup) ----------------
  eeos::RawTable table = eeos::make_synthetic_table();  // or read_stellarcollapse("LS220.h5")

  const eeos::CheckReport report = eeos::check_table(table);
  if (report.status == eeos::Status::fatal) return 1;   // broken file, not physics noise
  eeos::repair_table(table);                            // no-op on an already-clean table

  // --- 2. Build the adapter: F(rho,T,Ye) -> U(rho*,s,Ye) -------------------
  const eeos::EntropyEOS eos = eeos::build_entropy_eos(table);
  const eeos::EntropyEOSView view = eos.view();         // POD, device-ready
  const eeos::ProjectionOptions proj =                  // the valid range (level 1)
      eeos::default_projection(view, /*rho_min=*/1e3 * eos.kappa());
  const eeos::PolicyOptions pol;                        // the atmosphere (level 2)

  // --- 3. A valid primitive state ------------------------------------------
  const double ye = 0.4;
  const double rho = std::pow(10.0, 0.5 * (view.x_lo + view.x_hi));  // rho* = kappa*rho
  const eeos::SRange sr = view.srange(rho, ye);
  eeos::PrimState ps{rho, 0.5 * (sr.s_min + sr.s_max), ye, /*w=*/0.8};

  unsigned pflags = 0;
  ps = eeos::project_prim_state(view, ps, proj, pflags);  // clamp into validity (no-op here)

  const eeos::EOSPoint pt = view.evaluate(ps.rho, ps.s, ps.ye, /*u_guess=*/kNaN);
  std::printf("p = %.6e   T = %.4f MeV   cs2 = %.4f\n", pt.p, pt.T_F_MeV, pt.cs2);
  if (pt.flags & eeos::flag_cs2_out_of_range)            // a residual table defect here
    std::printf("cs2 outside (0,1); wave speeds use %.4f\n", eeos::signal_cs2(pt.cs2));

  // --- 4. prim2con: always succeeds ----------------------------------------
  const double B2 = 0.1 * ps.rho, cos_vB = 0.3;
  const eeos::Prim2ConOut c =
      eeos::prim2con(view, ps.rho, ps.s, ps.ye, ps.w, B2, cos_vB, pt.u_solved);

  // --- 5. con2prim: recovers the primitives --------------------------------
  const eeos::Con2PrimIn in{c.D, c.tau, c.D_Y, c.S_par, c.S_perp, c.B2};
  const eeos::Con2PrimOptions opts;                     // tol 1e-12
  const eeos::Con2PrimOut rec =
      eeos::con2prim(view, in, opts, ps.s, ps.w, pt.u_solved);   // warm start
  std::printf("rho %.3e -> %.3e   s %.6f -> %.6f   w %.6f -> %.6f\n",
              ps.rho, rec.rho, ps.s, rec.s, ps.w, rec.w);

  // --- 6. The never-fails path: projection, then the caller's physics -------
  const eeos::Con2PrimIn garbage{c.D, -1e30, c.D_Y, 1e30, 0.0, c.B2};
  eeos::Con2PrimSafeOut safe = eeos::con2prim_safe(view, garbage, opts, proj);
  safe = eeos::apply_policy(view, garbage, safe, proj, pol);   // or your own rules
  if (safe.policy_flags & eeos::flag_pol_any)
    std::printf("state repaired (flags 0x%x); adopt safe.cons as the new conserved state\n",
                safe.policy_flags);
  return 0;
}
```

Build and run it against the static library:

```bash
make lib
c++ -O2 -std=c++17 -I. example.cpp libentropy_eos.a -lhdf5 -o example && ./example
```

which prints

```
p = 2.109562e+07   T = 1.4036 MeV   cs2 = 0.0035
rho 9.999e+09 -> 9.999e+09   s 43.144749 -> 43.144749   w 0.800000 -> 0.800000
state repaired (flags 0x28000); adopt safe.cons as the new conserved state
```

The garbage state demands a negative energy and an enormous momentum; level 1 puts it on
the entropy floor ($\tau$ raised, `flag_pol_s_floored`, bit 15) and on the rapidity cap
($S$ lowered, `flag_pol_w_ceiled`, bit 17), and the reference level 2 leaves it there.

To use the free-energy view instead, build it with `eeos::build_free_energy_eos(table)`
and pass its `view()` wherever `view` appears above: every function is a template over
the EOS type.

Both usage modes are supported: either link `libentropy_eos.a` as above, with
`make install PREFIX=…` to install the headers alongside it, or copy the `entropy_eos/`
directory into your own tree and add its `host/*.cpp` files to your build. Users
write `#include <entropy_eos/entropy_eos.hpp>` either way. The build is deliberately
plain C++17 with no cmake or configure step. OpenMP is opt-in (`make OPENMP=-fopenmp`)
and the code compiles and runs serially without it.

## GPUs: CUDA, AMD (HIP), and Intel (SYCL)

`entropy_eos/core/` compiles unchanged under `nvcc`, `hipcc`, and `icpx -fsycl` — it is
header-only with no STL containers, exceptions, allocation, or virtual functions, and
every function is host/device-annotated. The same `evaluate()` / `prim2con()` /
`con2prim()` / `con2prim_safe()` calls shown above run inside a GPU kernel; the design
and its measured validation live in [`eos-device-interface.md`](eos-device-interface.md).

Everything the device needs is one `EntropyEOSView` — four coefficient arrays (the two
fitted fields and, since 2.0.0, the two halves of the temperature seed) plus scalars.
Mirror it with **any** framework's allocator (Kokkos, RAJA, AMReX, raw runtime):

```c++
double *sigma_d   = my_device_upload(eos.sigma_coeffs());  // caller-owned device copies
double *L_d       = my_device_upload(eos.L_coeffs());
double *seed_u_d  = my_device_upload(eos.seed_u_coeffs());
double *seed_ab_d = my_device_upload(eos.seed_ab_coeffs());
const eeos::EntropyEOSView dview = eos.view_with(sigma_d, L_d, seed_u_d, seed_ab_d);
// pass dview BY VALUE into kernels; call core/ functions on it as on the host
```

The free-energy view (`FreeEnergyEOS::view_with(phi, seed_u, seed_ab)`) and the
composition (`CompositionTable::view_with(c)`) mirror the same way.

or use the opt-in RAII mirrors in `entropy_eos/device/` (header-only, never required):

```c++
#include <entropy_eos/device/mirror_cuda.hpp>   // or mirror_hip.hpp / mirror_sycl.hpp

__global__ void solve(eeos::EntropyEOSView eos, const eeos::Con2PrimIn *in,
                      eeos::Con2PrimOptions opts, eeos::Con2PrimOut *out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = eeos::con2prim(eos, in[i], opts);
}

const eeos::CudaEntropyEOS mirror(eos);          // uploads the four arrays (~30–70 MB)
solve<<<grid, block>>>(mirror.view(), in_d, opts, out_d, n);
```

`CudaFreeEnergyEOS` and `CudaComposition` (and their `Hip`/`Sycl` counterparts) do the
same for the free-energy view and the composition. For cold starts, run
`con2prim_start()` over all states, compact the few that are not `is_done()`, and run
`con2prim_finish()` over those: the fallback that a few states need then no longer
holds up whole warps.

Build example (the `--expt-relaxed-constexpr` flag is required; **fast-math is
forbidden** — `core/`'s NaN/finiteness probes are constant-folded to the wrong answer
under `--use_fast_math`/`-ffast-math`):

```bash
make tests/test_device_cuda NVCC=/usr/local/cuda/bin/nvcc GPU_ARCH=sm_90
./tests/test_device_cuda      # on a GPU node; --table LS220.h5 with the _hdf5 variant
```

Measured on an NVIDIA H200 (2²⁰ states, repaired LS220 / real-table-scale synthetic
gas; details in `CODE.md` under M4c): warm-started `con2prim` at **529 / 261 M
solves/s** (≈660× one CPU core), `evaluate` at 381 / 509 M/s, cold-start `con2prim` at
0.6 / 2.8 M/s (the divergent fallback ladder — batch cold starts are for initial data,
not per-step use), with warm round trips at machine precision and the cold failure rate
statistically identical to the CPU's. CUDA is the tested backend; the HIP mirror is a
CI-enforced mechanical rename of the CUDA one and the SYCL backend adds no device code
at all (header-inline `core/` needs no annotations under SYCL), but neither has run on
vendor hardware yet — reports welcome. These are the 1.0.0 (M4c) measurements. The
2.0.0 device code (the seeded and confined solver, both views' mirrors, the composition
kernel) passes the same gates on an H200, with warm `con2prim` at 882 M solves/s and
`evaluate` at 1,056 M/s on repaired LS220 and cold `con2prim` 3.5–26× faster than in
1.0.0 (`eos-device-interface.md` §9).

## Status and testing

This is version **2.0.0**, the first major release since 1.0.0: it changes flag bits,
the state-policy API and the device-mirroring signature, so 1.x callers need edits
(listed in [`CODE.md`](CODE.md) under milestone M5c). Much of it is ported from
EntropyEOS.jl, the Julia translation of this library, which had moved ahead of it. The
version is available to consumers as
`EEOS_VERSION_MAJOR/_MINOR/_PATCH`, as an encoded integer `EEOS_VERSION` for
`#if EEOS_VERSION >= EEOS_VERSION_ENCODE(1, 1, 0)` feature guards, as
`EEOS_VERSION_STRING`, and as `constexpr eeos::version*` values, all from
[`entropy_eos/core/version.hpp`](entropy_eos/core/version.hpp) (header-only and
device-safe, so a consumer embedding only `core/` still has it). When the library is
consumed as an installed `libentropy_eos.a`, `eeos::version_matches()` checks the
archive against the headers it is being compiled against, and every tool answers
`--version`. What a major/minor/patch bump does and does not promise — in particular
what it means for computed numbers, which are pinned by table provenance rather than by
the release number — is written up in [`CODE.md`](CODE.md) under "Versioning".

The table layer, the adapter, the solver with its two-level state policy, and the
device interface (M4: CUDA validated on an H200; HIP and SYCL provided,
compile-untested until a first user report) are complete and measured. In 2.0.0 the
free-energy view, the analytic EOSs, the composition and the β-equilibrium slice are
complete and measured, on the host and (for the device code) on an H200; the repair's
first-law refit is on by default; and a cross-check against EntropyEOS.jl 2.6.0 agrees to
rounding (CODE.md, "Cross-check against EntropyEOS.jl"). The deferred device follow-ups — fixed-iteration solver
variants, NQT logarithms — are listed with their seams in `eos-device-interface.md` §8;
`float` evaluation is no longer planned. Correctness rests on three
independent legs: unit tests against a manufactured analytic EOS with known closed-form
answers, a deterministic "dirty" synthetic preset that reproduces the pathologies found
in the real tables so the whole detect-repair-audit narrative runs in CI, and
integration runs over the four real tables when they are present locally. `make test`
runs the unit tests, `make integration` the end-to-end suite; CI runs both, serially and
with OpenMP, and skips the real-table half gracefully.

## References

- E. O'Connor & C. D. Ott, *Class. Quantum Grav.* **27**, 114103 (2010) — the HDF5 table
  format read here.
- F. D. Swesty, *J. Comput. Phys.* **127**, 118 (1996); F. X. Timmes & F. D. Swesty,
  *Astrophys. J. Suppl.* **126**, 501 (2000) — thermodynamically consistent interpolation
  by differentiating a single potential, in the free-energy form $F(\rho, T)$.
- A. S. Schneider, L. F. Roberts & C. D. Ott, *Phys. Rev. C* **96**, 065802 (2017) — the
  SRO framework, and the high-density causality behaviour of Skyrme-type EOS that the
  acausal corner reported above reflects.
- S. C. Noble et al., *Astrophys. J.* **641**, 626 (2006) — the standard 1D/2D con2prim
  schemes.
- W. I. Newman & N. D. Hamlin, *SIAM J. Sci. Comput.* **36**, B661 (2014); D. M. Siegel
  et al., *Astrophys. J.* **859**, 71 (2018) — the tabulated-EOS con2prim landscape.
- W. Kastaun, J. V. Kalinani & R. Ciolfi, *Phys. Rev. D* **103**, 023018 (2021) — the
  guaranteed-convergence master function behind RePrimAnd, the closest relative of the
  scheme used here. It solves a one-dimensional master function for $\mu = 1/(Wh)$ on the
  bounded interval $0 < \mu \le 1/h_0$.
- L. R. Werneck et al., [arXiv:2208.14487](https://arxiv.org/abs/2208.14487) (2023) —
  tabulated EOS in IllinoisGRMHD, and the evolved-entropy backup solvers referred to below.
- R. E. Barlow, D. J. Bartholomew, J. M. Bremner & H. D. Brunk, *Statistical Inference
  Under Order Restrictions* (Wiley, 1972) — the pool-adjacent-violators algorithm used by
  the isotonic repair stage.
- M. F. O'Boyle, C. Markakis, N. Stergioulas & J. S. Read, *Phys. Rev. D* **102**, 083027
  (2020) — the generalized piecewise polytrope behind `HybridEOS`.

Entropy has usually appeared in these codes as an evolved *fallback* tracer: passively
advected alongside the other variables, and unreliable precisely at shocks, where it is
not conserved. The approach here differs in making it the primary thermal recovery
variable, obtained from the conserved state rather than carried separately; and in
pairing it with rapidity, which is unbounded, so that the iterate space has no kinematic
boundary at all rather than a relocated one.

The remaining ingredient is older than this work and worth attributing plainly. That
pressure and temperature should be *derivatives of one potential* rather than independent
interpolated tables is Swesty's idea, realized in the free energy $F(\rho, T)$ and standard
practice since. What is new here is the choice of variables: taking the potential as
$U(\rho, s, Y_e)$, the variables con2prim actually iterates on, and obtaining it by
composition through a temperature inversion from a table that is not itself a potential
table — which is also what makes the table's own thermodynamic defects, and hence the
repair stage, unavoidable rather than incidental.

A fuller survey of related software and publications — consistency by construction,
con2prim libraries, table repair, causality, and performance portability — is in
[`RELATED.md`](RELATED.md). Table citations for LS220, SRO, DD2 and SFHo are in
[`tables/README.md`](tables/README.md).
