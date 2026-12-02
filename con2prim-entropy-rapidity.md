# Con2Prim via Entropy and Rapidity — Design Task

Draft v0.1, August 24, 2026; §9.1–9.3 and §11 updated for 2.0.0 on December 1, 2026.
Working document; everything is up for iteration.

## 1. Scope

Design a pointwise conservative-to-primitive inversion for ideal GRMHD with a tabulated,
composition-dependent EOS. Input is the undensitized conserved state (all $\sqrt{\gamma}$
factors removed; the spatial metric $\gamma_{ij}$ is available to form scalars)

$$(D,\; S_i,\; \tau,\; B^i,\; D_Y),$$

output is the primitive state

$$(\rho,\; v^i,\; p,\; \epsilon,\; B^i,\; Y_e,\; T,\; s).$$

Conventions: Valencia-type conservatives measured by the normal observer; $\tau$ excludes
rest mass and we write $E \equiv \tau + D$ for total energy density; $S_i$ covariant,
$v^i, B^i$ contravariant; $B^i$ is the normal-observer field and passes through unchanged.
Units $c = G = 1$; $s$ is entropy per baryon in $k_B$; $\rho = m_B n_B$ is rest-mass density.
Scalars used below: $B^2 = \gamma_{ij}B^iB^j$, $S^2 = \gamma^{ij}S_iS_j$,
$S_{\parallel} = (S_iB^i)/|B|$ (signed), $S_{\perp} = \sqrt{S^2 - S_{\parallel}^2}$.

**Notation changes relative to the brainstorm.** The brainstorm used $P$ for momentum and
$T$ for total energy; both clash fatally with pressure and temperature in an EOS-heavy
context, so: momentum magnitude $\to |S|$ (projections $S_\parallel, S_\perp$), total
energy $\to E$, and $D_e = N_e\cosh w \to D_Y = \rho Y_e \cosh w$ (i.e. the intensive
composition variable is $Y_e$, not a number density; see open question 1).

## 2. Central idea

Iterate on a primitive state whose components are thermodynamically natural for a table and
kinematically unconstrained:

- **Thermal variables $(\rho, s, Y_e)$** — entropy instead of $\epsilon$ or $T$.
- **Rapidity $w$** instead of velocity: $W = \cosh w$, $Wv = \sinh w$, $v = \tanh w$,
  with $w \in [0,\infty)$ and all directional information carried algebraically by
  $S_i$ and $B^i$.

Every iterate $(s, w)$ in the table domain corresponds to a physical state: $v < 1$ and
$\rho > 0$ are built into the parametrization, so Newton never has to be fenced away from a
manifold boundary. The rapidity is well conditioned in both limits: $w \simeq v$ as
$v \to 0$ and $w \simeq \log(2W)$ as $v \to 1$, where velocity- or $W$-based schemes become
stiff.

The closest published scheme, Kastaun et al. (2021), also removes the velocity constraint,
but by solving for $\mu = 1/(Wh)$ on the *bounded* interval $0 < \mu \le 1/h_0$; the
rapidity is unbounded instead. Note also that entropy here is recovered from the conserved
state, unlike the evolved-entropy backup solvers of IllinoisGRMHD and HARM, which advect
$s$ separately and are therefore unreliable at shocks. See [`RELATED.md`](RELATED.md).

## 3. EOS interface

The EOS is supplied as a single function

$$\epsilon = U(\rho, s, Y_e),$$

the specific internal energy **in its natural variables** — i.e. a complete thermodynamic
potential. The first law per unit rest mass,
$d\epsilon = T\,ds - p\,d(1/\rho) + \tilde\mu\,dY_e$, gives everything else as derivatives:

$$p = \rho^2\, U_\rho, \qquad T = U_s, \qquad \tilde\mu = U_{Y_e},$$

with $h = 1 + U + \rho U_\rho$ and the useful identities

$$\left.\frac{\partial p}{\partial\rho}\right|_{s,Y_e} = 2\rho U_\rho + \rho^2 U_{\rho\rho} = h c_s^2,
\qquad
\left.\frac{\partial h}{\partial\rho}\right|_{s} = \frac{h c_s^2}{\rho},
\qquad
\left.\frac{\partial h}{\partial s}\right|_{\rho} = T + \rho U_{\rho s},
\qquad
\left.\frac{\partial p}{\partial s}\right|_{\rho} = \rho^2 U_{\rho s}.$$

Thermodynamic consistency is exact by construction — there is no separate $p$ table to
disagree with $\epsilon$. The solver needs $U, U_\rho, U_s$ per evaluation and
$U_{\rho\rho}, U_{\rho s}$ for the Jacobian, so the table representation must be $C^2$
(tensor-product splines in, say, $(\log\rho, s, Y_e)$). Causality/convexity checks
($0 < c_s^2 < 1$, $c_v > 0$) become spline-quality checks. Converting a standard
$(\rho, T, Y_e)$ table to this form — including monotonicity repair where $c_v \le 0$ —
is a prerequisite subproject (deliverable 1).

## 4. Prim2con in rapidity form (pure hydro)

The ansatz, in the corrected notation:

$$D = \rho\cosh w$$
$$D_Y = \rho Y_e \cosh w$$
$$|S| = (\rho + \rho\epsilon + p)\sinh w\cosh w = \rho h W^2 v$$
$$E = (\rho + \rho\epsilon)\cosh^2 w + p\sinh^2 w = \rho h W^2 - p$$

Two exact consequences worth noting. First, composition decouples completely:

$$Y_e = D_Y / D \quad\text{(exact, no iteration).}$$

Second, the hydro system has a clean exponential structure,

$$h\, e^{\pm w} = \frac{E + p \pm |S|}{D},
\qquad \tanh w = \frac{|S|}{E+p},
\qquad (E+p)^2 - |S|^2 = (Dh)^2,$$

which is useful for initial guesses and for analysis (these hold only at $B = 0$; MHD
modifies them through §5).

## 5. Magnetic terms

With $z \equiv \rho h W^2 = D\,h\cosh w$, the ideal-MHD momentum and energy are

$$S_i = (z + B^2)\,v_i - (B^jv_j)\,B_i,
\qquad
E = z - p + \tfrac12 B^2(1+v^2) - \tfrac12 (B^iv_i)^2.$$

Projecting the momentum along $\hat b = B/|B|$, the magnetic terms cancel in the parallel
direction and add inertia in the perpendicular one:

$$S_\parallel = z\, v_\parallel, \qquad S_\perp = (z + B^2)\, v_\perp,$$

so given a scalar $z$ the velocity is fully determined,

$$v^i = \frac{S^i + (S_jB^j)\,B^i/z}{z + B^2},
\qquad (B^iv_i)^2 = B^2 v_\parallel^2 .$$

$S_\parallel$ is signed; $S_\perp \ge 0$ is a magnitude, and the code reads a negative
input as $|S_\perp|$ throughout (the residuals use $S_\perp^2$).

## 6. Reduction to two unknowns

$Y_e = D_Y/D$ (exact); $\rho = D/\cosh w$ (eliminates $\rho$); $B^i$ pass through. The
remaining unknowns are $(s, w)$. Given a trial $(s, w)$:

1. $\rho = D/\cosh w$, $Y_e = D_Y/D$; EOS gives $\epsilon, p, h, T$ and derivatives.
2. $z = D\,h\cosh w$; then $v_\parallel = S_\parallel/z$, $v_\perp = S_\perp/(z+B^2)$,
   $V \equiv \sqrt{v_\parallel^2 + v_\perp^2}$.

## 7. Residuals

**Momentum** (kinematic consistency, deliberately *not* squared so that the $S \to 0$,
$w \to 0$ root stays simple rather than double):

$$f_1(s,w) = \sinh w - \cosh w\; V(s,w).$$

**Energy, in cancellation-free $\tau$ form.** Naively matching $E = \tau + D$ loses
precision in cold, slow flows where $\tau \ll D$. Using $\rho\cosh w = D$ and
$\cosh w - 1 = 2\sinh^2(w/2)$,

$$\tau_{\rm model} = 2D\sinh^2(w/2) \;+\; \rho\,\epsilon\cosh^2 w \;+\; p\sinh^2 w
\;+\; \tfrac12 B^2(1+\tanh^2 w) - \tfrac12 B^2 v_\parallel^2,$$

in which every term is individually small in the cold slow limit and (for
$\epsilon, p \ge 0$) manifestly nonnegative, including the magnetic part, which is bounded
below by $B^2/2$. Then

$$f_2(s,w) = \frac{\tau_{\rm model} - \tau}{\max(\tau,\, \delta D)}$$

with the normalization to be settled (the point is that the convergence tolerance must be
relative to $\tau$, not to $D$). Caveat: some tables have $\epsilon < 0$ at low $T$
depending on the energy zero point (`energy_shift`); see open question 3.

## 8. Jacobian

All entries are compact. With $\rho_w = -\rho\tanh w$ and the EOS identities of §3:

$$z_w = z\,(1 - c_s^2)\tanh w, \qquad z_s = D\cosh w\,(T + \rho U_{\rho s}),$$
$$p_w = -\rho h c_s^2 \tanh w, \qquad p_s = \rho^2 U_{\rho s},$$
$$\partial_\bullet v_\parallel = -\frac{v_\parallel}{z} z_\bullet, \qquad
\partial_\bullet v_\perp = -\frac{v_\perp}{z + B^2} z_\bullet,$$

and $f_1, f_2$ assemble by the chain rule. Note $z_w > 0$ for any causal EOS
($c_s^2 < 1$) and $w > 0$ — the factor $(1 - c_s^2)$ appearing naturally is a good sign
for conditioning.

## 9. Structure of the root: a provable inner solve

At fixed $s$, $f_1$ is **strictly monotone in $w$**:

$$\frac{\partial f_1}{\partial w}
= \cosh w - \sinh w\, V - \cosh w\, \frac{\partial V}{\partial w},
\qquad
\frac{\partial V}{\partial w}
= -\frac{z_w}{V}\left(\frac{v_\parallel^2}{z} + \frac{v_\perp^2}{z+B^2}\right) \le 0,$$

so $\partial f_1/\partial w \ge \cosh w\,(1 - V\tanh w) > 0$ since $V < 1$. Moreover
$f_1(0) = -V \le 0$ and $f_1 \to +\infty$ as $w \to \infty$ (because $z \to \infty$
drives $V \to 0$). Hence for every $s$ in the table range there is a **unique**
$w_\star(s) \in [0, w_{\max}]$, bracketed and safe for bisection-guarded Newton. The outer
problem is then one-dimensional: find $s$ with $f_2(s, w_\star(s)) = 0$, bracketed on
$[s_{\min}, s_{\max}]$ by sign change. Whether the outer function is also monotone (it
should be, since $\partial f_2/\partial s$ contains $\rho T\cosh^2 w > 0$ plus terms with
the sign of the Grüneisen-like $U_{\rho s}$, and $dw_\star/ds \le 0$) is to be established;
even without a proof, the nested scheme with outer bisection fallback is globally
convergent in practice. The production path is still the coupled $2\times2$ Newton of
§§7–8 (quadratic convergence, one EOS call per iteration); the nested scheme is the
guaranteed fallback, in the spirit of Kastaun et al.'s master function but with entropy as
the thermal variable.

### 9.1 The search stays inside the density box (2.0.0)

The bracket $w \in [0, w_{\max}]$ above sweeps $\rho = D/\cosh w$ up to $\rho = D$, for a
fast state near the top of the table far above the box. The table is extended there only
so that an evaluation stays finite; that extension is acausal ($c_s^2 \approx 1.1$ just
above $\rho_{\max}$ even after a causal repair), and the monotonicity argument above
needs $c_s^2\tanh^2 w < 1$: at fixed $s$, $\partial\phi/\partial w\,\cosh^2 w \ge
1 - c_s^2\tanh^2 w$ for $\phi = \tanh w - V$, so every crossing rises, and the root is
unique, wherever $c_s^2v^2 < 1$. Above the box the inner solve found extra roots, and the
fallback failed on states whose solution inside the box was unique. Since 2.0.0 (ported
from EntropyEOS.jl 2.2) every iterate keeps $w \ge w_{\rm floor} =
\operatorname{acosh}(D/\rho_{\max})$ — the cold seed's passes, the Newton, the inner
solve and the bracket scan alike — so the EOS is never evaluated above the box, as long as
$D \le \rho_{\max}\cosh w_{\max}$ (about $8\cdot10^4\,\rho_{\max}$ at the default
$w_{\max} = 12$; beyond that $w_{\rm floor}$ stops at $w_{\max}$, plain `con2prim`
evaluates above the box and reports `failed_no_bracket`, and `con2prim_safe` handles
such a $D$ before solving) (`detail::c2p_w_floor()`, with $\rho_{\max}$ widened by `kFaceSlack` so a state the
policy writes onto that face solves again; `c2p_above_floor()` is an acosh-free
sufficient test for the hot path). Where the inner solve would bisect towards the face
with the root below its iterate, it tests the face once and stops there if the root lies
beyond; the scan solves its least entropy first and stops unbracketed if that root lies
beyond the face, since on the face $\phi$ rises with $s$. A state whose solution lies
above the box is then not solved: `con2prim` reports `failed_no_bracket` and
`con2prim_safe` projects it onto the $\rho_{\max}$ face (§11). The low-density side stays
open: that extension is causal by design, and converged states legitimately live there.
The adapter design's rule of extension plus flag, never a clamp (`eos-adapter-F-to-U.md`
§7), is about an EOS evaluated at a clamped point, whose zero derivatives stall Newton;
it does not forbid a search that evaluates the EOS only inside the box. EntropyEOS.jl
measured the effect on 32,768 states per table (its `CODE.md`, "Deliberate deviations
from the C++"): failures on states with $D > \rho_{\max}$ 178 → 0 on a hybrid polytrope
and 84 → 0 on causally repaired LS220, and cold solves 18–32% cheaper.

### 9.2 Two stages (2.0.0)

A warp runs as long as its slowest state, and about 2% of cold states on a real table need
the fallback, at many times a Newton solve's cost. So `con2prim` is a first stage,
`con2prim_start()` (the cold seed and the Newton), and a second, `con2prim_finish()` (the
fallback); likewise `con2prim_safe_start()`/`_finish()` (§11). A GPU caller runs the first
over every state, compacts the indices of those not `is_done()`, and runs the second
over only those; `con2prim()` is the two in sequence, bit for bit. The hand-off is not
the iterate but `Con2PrimStage{s, w, u, iters_newton, converged}`, the $(s, w)$ and the
warm start that reproduce it exactly, since the residual evaluation is pure: one extra
EOS evaluation per pending state. On an H200 this made cold `con2prim` 1.8–2.7 times
faster on the real tables in EntropyEOS.jl; the C++ GPU measurement is pending (CODE.md
"M5 empirical findings").

### 9.3 The cold seed recovers $s$ by one T-solve (2.0.0)

The M3d cold seed (CODE.md "M3") iterates exact relations with only the pressure lagged,
and each pass recovers $s$ from the internal energy $\epsilon$ that the $\tau$-identity
gives. 1.x did that by a safeguarded Newton in $s$, each step a full `evaluate()` with a
temperature solve of its own, which made the seed most of a cold solve's cost. Since
2.0.0 a tabulated EOS solves its energy field $L(u) = \log_{10}(\epsilon + \text{shift})$
for $u$ at the pass's $(\rho, Y_e)$ and samples the entropy there, one temperature solve
per pass (`EntropyEOSView::entropy_from_energy()`; the free-energy view has its own,
`eos-free-energy.md` §2.3); the analytic EOSs, whose `evaluate()` is closed-form, keep
the nested solve (`detail::entropy_from_energy_generic`, capped by `seed_s_iters`). The
seed lands elsewhere than 1.x's, and with three passes it sent more states to the
fallback, so `Con2PrimOptions::seed_passes` defaults to 5 (was 3). With the T-solve's own
seed table (CODE.md "M5a"), cold con2prim fallbacks on the real tables went from 6–24 to
0–13 per 2,000 states and cold throughput rose 4–7 times (CODE.md "M5 empirical
findings").

## 10. Why this should work well

Rapidity makes the iterate space free of kinematic constraints and well conditioned at both
$v \to 0$ and $v \to 1$; the $2\sinh^2(w/2)$ identity gives the cancellation-free energy
residual essentially for free. Entropy makes the EOS surface smooth (adiabats are the
natural coordinates of the table's physics), gives $p$ and $T$ as derivatives of one $C^2$
potential with exact thermodynamic consistency, and is slowly varying along smooth flow —
the previous timestep's $(s, w)$ is an excellent initial guess, so the common case should
converge in 1–2 Newton steps. $Y_e$ is exact and outside the iteration. The kernel is a
fixed-size $2\times2$ Newton with analytic Jacobian and bracketed fallback: branch-light
and fixed-iteration-friendly, i.e. GPU-suitable.

## 11. Failure modes and the state policy

Invalid conserved states from evolution error need detection and a repair policy. 1.x
had one policy layer in `con2prim_safe()` that both projected a state into range and
replaced it by the atmosphere, with collapse ceilings on $D$ and $\tau$. Mixing the two
cost: the flags reported facts for some repairs and decisions for others, an energy above
the hottest state was treated as a collapse even in a hot near-vacuum cell (which blew up
TreeGRRMHD's magnetized atmosphere tubes), and an atmosphere reset discarded the clamps
that preceded it. Since **2.0.0** the never-fails path has two levels, ported from
EntropyEOS.jl 2.0 and 2.5, whose `CODE.md` "State policy" has the measurements behind
the design (code: `core/state_policy.hpp`, `core/faces.hpp`; the 1.x API changes are
listed in CODE.md "M5c"):

```cpp
out = con2prim_safe(eos, in, opts, proj);       // level 1: projection (mechanics)
out = apply_policy(eos, in, out, proj, pol);    // level 2: physics, replaceable
```

The $B \to 0$ and $S \to 0$ limits are smooth in the formulas above and are implemented
branch-free ($S_\parallel$ via $S_iB^i$ with a guarded $|B|$, $S_\perp^2$ clamped at 0).

### 11.1 The valid range

`ProjectionOptions` describes it: $\rho \in [\rho_{\min}, \rho_{\max}]$,
$Y_e \in [y_{lo}, y_{hi}]$ (the table's range), $s \in [s_{\min}(\rho, Y_e),
s_{\max}(\rho, Y_e)]$ (the physical window, `srange()`), $w \le w_{\rm cap}$. Unset fields
default to the EOS's density box and $W \le 100$ (`default_projection(eos, rho_min)`).
$\rho_{\max}$ is clamped to the top of the density box and $w_{\rm cap}$ to the solver's
default $w_{\max} = 12$: con2prim searches neither beyond, so a state projected past them
would not solve again (a caller who lowers `Con2PrimOptions::w_max` keeps it at or above
$w_{\rm cap}$).
$w \ge 0$ is not a face: $w$ is a magnitude. Each face is tested with the slack
`kFaceSlack` $= 10^{-7}$ (relative to the window's width for $s$, to the value for $\rho$
and $w$; one ulp for $Y_e$), so that a state written exactly onto a face is a fixed
point: a re-solve returns it only to the solver's conditioning.
`inside_window(eos, rho, s, ye)` is the $Y_e$ and $s$ part of the test, for states an
application makes itself (reconstruction): every state `con2prim_safe()` returns passes
it.

### 11.2 Level 1: projection

`con2prim_safe()` returns the valid state closest to the input and flags each face that
was active; it never writes the atmosphere and has no notion of collapse. "Closest" has
no metric ($D$, $S$, $\tau$ have different units), so each face fixes one primitive and
frees one conservative, and moves it one way — change as little as possible, and prefer
removing over adding:

| bit | flag | face | what gives way |
|---|---|---|---|
| 11 | `flag_pol_rho_floored` | $\rho_{\min}$ | $S$ lowered to $w = \operatorname{acosh}(D'/\rho_{\min})$, $D$ raised to $D' = \max(D, \rho_{\min})$ |
| 12 | `flag_pol_rho_ceiled` | $\rho_{\max}$ | $D$ lowered |
| 13, 14 | `flag_pol_ye_floored`, `_ceiled` | $y_{lo}$, $y_{hi}$ | $D_Y = Y_e D$ with $Y_e$ clamped |
| 15 | `flag_pol_s_floored` | $s_{\min}$ | $\tau$ raised |
| 16 | `flag_pol_s_ceiled` | $s_{\max}$ | $\tau$ lowered |
| 17 | `flag_pol_w_ceiled` | $w_{\rm cap}$ | $S$ lowered |

Everything a row does not name is kept to the solver's tolerance; where $S$ is lowered it
is scaled, not turned. Two outcomes are not projections: `flag_pol_nonfinite` (bit 9: a
non-finite input, $D \le 0$ or $B^2 < 0$) and `flag_pol_not_converged` (bit 10: the solve
failed, but the diagnosis finds a valid state inside the range). Both return a fixed
valid state ($\rho_{\min}$, at rest, $s_{\min}$) only so that a kernel never propagates
NaN; level 2 is expected to replace it.

Which faces are active is decided by one rule: the active set is the one in which every
active face moves its freed conservative the way the table says. Only a state inside
every face is taken from `con2prim`; anything else goes to a diagnosis, so that a
converged and a failed solve of neighbouring states project alike:

1. non-finite input; then the $Y_e$ faces, which decouple;
2. faces decided by $D$ alone: $D < \rho_{\min}$ (at rest at $\rho_{\min}$, $\tau$ kept);
   $D > \rho_{\max}\cosh w_{\rm cap}$ (the $\rho_{\max}$ face);
3. the solve; converged inside every face, the input comes back bit for bit;
4. the diagnosis, on the rapidities $[w_{lo}, w_{hi}]$ at which keeping $D$ leaves $\rho$
   and $w$ in range, from the sign of $\phi = \tanh w - V$ on the two entropy edges at
   both ends: every state keeping $D$ and $S$ too cold or dense ($\rho_{\max}$ face), too
   hot or fast ($w_{hi}$ face), too cold at the cold end (the $s_{\min}$ edge's root, else
   the $w_{hi}$ face), too hot at the hot end (the $s_{\max}$ edge's root, else the
   $\rho_{\max}$ face); otherwise a face state that solves the input to tolerance, or
   `flag_pol_not_converged`.

The face solves (`core/faces.hpp`) are three one-dimensional problems: along an entropy
edge, the $w$ that keeps $S$ (Illinois on $\phi$, which is what `c2p_f1_converged` tests,
rather than on $f_1$, which is not monotone where $V > 1$); at fixed $\rho$ and $w$, the
$s$ that keeps $\tau$; at fixed $\rho$ with $w$ following $S$, the same. Each is a
bracketed find whose bracket lies inside the valid range, so whatever iterate it stops at
is a valid state on its face. On a GPU every solver has one call site
(EntropyEOS.jl's Metal kernel crashed its shader compiler when written with a solver call
per branch).

The contract, where the inner root is unique: a set face flag means that face was
active and the state lies on it; `policy_flags == 0` means `cons` is the input bit for
bit; every output is a fixed point under a warm re-solve; `check_con_state()` never
reports a face `con2prim_safe()` does not set (its default mode is arithmetic only).
Every output goes through primitives — the conservatives come out of `prim2con` — so
`con2prim(returned cons)` reproduces the returned primitives by construction.
`tests/test_state_policy.cpp` checks all of it (`policy_violations`, ported from Julia):
0 violations in 1,000 random invalid states each on LS220 and DD2. Where the root is not
unique — the acausal top of LS220 and SFHo, DD2's and SFHo's hottest edge near
$10^7$ g cm⁻³, DD2's and SFHo's cold edge at $10^9$–$10^{11}$ — level 1 promises only
validity and the fixed point; EntropyEOS.jl measured those regions and showed the 1.2.0
repair removes the first two.

`project_prim_state()` is the same projection on primitives, every face a plain clamp
with the same slack; `check_prim_state()` reports what it would change.

### 11.3 Level 2: physics

`apply_policy(eos, in, out, proj, pol)` takes the input, level 1's output and both
levels' options, and may replace the state by another valid one; it keeps level 1's bits
and adds `flag_pol_atmosphere` (bit 8) when it does. The reference implementation writes
the atmosphere — at rest, at $\rho_{\min}$, with `PolicyOptions::s_atm` (default the
window's minimum) and `ye_atm` (default the input's) — on `flag_pol_rho_floored`, for
$D <$ `atm_trigger`$\cdot\rho_{\min}$ (default 1.01), on `flag_pol_nonfinite` and
`flag_pol_not_converged`, and on `flag_pol_rho_ceiled` if `collapse_to_atmosphere`. An
application with other rules (TreeGRRMHD puts any state with added rest mass at rest)
replaces the function rather than configuring it.

For an input just above $\rho_{\min}$, level 1 solves and level 2 then writes the
atmosphere regardless; on a table those are most of a run's atmosphere and among its
dearest recoveries (TreeGRRMHD measured 32–41 µs on DD2, against about 1 µs for the
atmosphere's own evaluation). `policy_decides(eos, in, proj, pol)` says whether an input
is one of them, and `policy_atmosphere()` then gives `apply_policy`'s output without
the solve, bit for bit in state, conservatives and `EOSPoint`.

### 11.4 Flags

The policy bits are 8–17, contiguous (`flag_pol_any`); bits 6–7 stay reserved for solver
flags. Level 2's bit comes first, then the two outcomes that are not projections, then
the faces in the order $\rho$, $Y_e$, $s$, $w$, FLOORED for a lower and CEILED for an upper
bound. `flag_cs2_acausal` and `flag_cs2_nonpositive` (what the evaluation returned, like
bits 0–5) are bits 18 and 19. The numbering and the names are EntropyEOS.jl's, so a
flag word means the same in both implementations.

## 12. Deliverables and test plan

1. **EOS layer (Julia):** $C^2$ tensor-product spline $U(\log\rho, s, Y_e)$ built from a
   $(\rho, T, Y_e)$ table, with $c_v > 0$ monotonicity repair, derivative evaluation up to
   second order, and causality/convexity audits over the whole domain.
2. **Reference prim2con** in rapidity form, plus property tests: round trip
   con2prim∘prim2con = id to near machine precision over table samples ×
   $w \in [0, 6]$ × magnetization $B^2/(\rho h) \in [0, 10^4]$ × arbitrary
   $\angle(S, B)$.
3. **Production solver:** coupled $2\times2$ Newton with analytic Jacobian, safeguards
   (clamps, damping), warm starts from the previous step.
4. **Guaranteed fallback:** nested 1D scheme of §9 with bisection guards; invalid-state
   policies of §11.
5. **Benchmarks:** accuracy/iteration-count/runtime against RePrimAnd on the same states;
   then a GPU port (fixed iteration count, branch-free formulation).

## 13. Open questions

1. EOS signature: $Y_e$ (intensive, bounded) vs. electron number density $N_e$ as in the
   brainstorm — I propose $Y_e$ and absorbing $m_B$ conventions into the EOS layer.
2. Entropy variable: per-baryon $s$ in $k_B$, iterated linearly — agreed? Any reason to
   prefer entropy density or a log variable?
3. Energy zero point: can we shift $U$ so $\epsilon \ge 0$ everywhere (preserving the
   cancellation-free $\tau$ form), or do we handle signed $\epsilon$?
4. Do the evolution code's conservatives match §1 exactly ($\tau$ without rest mass,
   covariant $S_i$, undensitized at con2prim entry)?
5. Unknowns: eliminate $\rho$ (2×2 in $(s,w)$, as here) vs. keep $(ρ, s, w)$ with a
   $D$-residual for a simpler Jacobian?
6. Fallback philosophy: nested scheme of §9, or additionally an evolved auxiliary entropy
   for guesses/rescue, or adapt RePrimAnd's master function to $U(\rho,s,Y_e)$ calls?
7. Atmosphere/floors and sub-$\rho_{\min}$ table extension: whose responsibility —
   con2prim or the caller? *Answered in 2.0.0 (§11):* the library projects onto the
   floors (level 1) and offers a reference atmosphere (level 2), which the caller
   replaces with its own rules; the table extension below $\rho_{\min}$ is the
   adapter's (`eos-adapter-F-to-U.md` §7).
8. Target order: CPU Julia prototype first, then CUDA port for the GPU GRMHD code?
9. Policy values: $W_{\max}$, tolerances (relative to $\tau$), maximum iteration counts
   for fixed-cost GPU execution.

## 14. Relation to prior work

Noble et al. (2006) established the standard 1D/2D schemes; Newman & Hamlin (2014) and
Siegel et al. (2018) cover the tabulated-EOS landscape; Kastaun, Kalinani & Ciolfi (2021)
give the guaranteed-convergence 1D master function behind RePrimAnd. Entropy has mostly
appeared as an evolved *fallback* tracer in existing codes. The proposal here differs in
using entropy as the *primary* thermal recovery variable, pairing it with rapidity so the
iterate space has no kinematic boundary, and consuming the EOS through a single potential
$U(\rho, s, Y_e)$ so that pressure and temperature are derivatives rather than independent
tables.
