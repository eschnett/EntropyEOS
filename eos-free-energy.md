# The free-energy view: one fitted field for $U(\rho, s, Y_e)$ (M5d)

Draft v0.1, December 1, 2026. Companion to `eos-adapter-F-to-U.md` (the two-field
adapter: §3 chain rule, §5 energy zero, §7 extensions, §9.4 the consistent refit this
realizes), `eos-causal-tail.md` (the extension tails reused here unchanged), and CODE.md
milestones M5d (this view, the accuracy protocol, the WP2 checks) and M5f (the repair
stages of §8; the guarded first-law refit is on by default). The design comes from the studies in EntropyEOSTables.jl
(`~/src/jl/EntropyEOSTables.jl`, `HISTORY.md` and `study/*.jl`), summarized for this
library in that repository's `HANDOFF-EntropyEOS-cpp.md` (cited below as "the
handoff"), work package WP3. The studies were Julia measurements without domain
extensions, GPU or con2prim; everything in §4 and the con2prim and extension-band numbers
in §6 are new here.

**Design in one paragraph.** The default adapter fits two fields, the entropy
$\sigma(x, u, y)$ and $L = \log_{10}(\epsilon + \Delta)$, and composes them into $U$ by the
chain rule of `eos-adapter-F-to-U.md` §3.1. This view fits one, the free energy
$\Phi = \hat\epsilon - \hat T\sigma$ per unit rest mass, and takes everything from it: the
entropy is $-\Phi_{\hat T}$, the energy $\Phi - \hat T\Phi_{\hat T}$, and $U$ and its
derivatives need only second derivatives of $\Phi$, so a cubic B-spline suffices (§3).
Inside the table's box the T-solve inverts the fit's own entropy and the outputs are
closed-form in $\Phi$'s derivatives (§2). Outside it, the view samples $\Phi$ once at the
seam with third derivatives, derives from that sample the seam samples of $\sigma$ and
$L$, and runs the two-field adapter's tails and chain rule unchanged (§4); since that
chain rule fed $\sigma = -\Phi_T$ and $\epsilon = \Phi - T\Phi_T$ reproduces the in-box
formulas identically, $U$ is continuous across every seam. The view is opt-in, a second
type `FreeEnergyEOSView` with the same EOS interface as `EntropyEOSView`; the two-field
adapter stays the default.

## 1. Goal, scope and the owner's decisions

What one field buys, measured or derived in the handoff and confirmed here (§6):

- half the coefficient memory and half the coefficients read per evaluation;
- $\hat T = U_s$ is the temperature of the fit, positive by construction: no
  $U_s \le 0$ point anywhere in the box (two-field: 53 on SRO LS220 and 4 on repaired DD2
  in the accuracy protocol of §6.2);
- the pressure is one derivative of one field, $p = \rho^{*2}\Phi_\rho/\kappa$, where the
  two-field adapter forms $\epsilon_\rho - \epsilon_T\sigma_\rho/\sigma_T$ across two;
- $\tilde\mu = U_{Y_e} = \Phi_y/\kappa$ with no division by $\sigma_T$;
- the "two temperatures" of `eos-adapter-F-to-U.md` §3.2 ($\hat T = U_s$ against the
  table's $T_F$) coincide.

What it costs is in §7. Erik's decisions for 2.0.0 (handoff §6; CODE.md "Open
decisions"): $\Phi$ is a **second view type**, not a build option of `EntropyEOS` and
not the default; the two-field adapter stays the default; the logarithmic thermal form
(WP4) is not part of 2.0.0; single precision is not planned; the device mirrors are
provided (`eos-device-interface.md` §4c).

Code: `core/free_energy_eval.hpp` (the view), `host/free_energy_build.{hpp,cpp}`
(`build_free_energy_eos()`, class `FreeEnergyEOS`), `core/bspline_eval.hpp`
(`bspline_eval3_d3`, the sample with third derivatives), tests in
`tests/test_free_energy.cpp`, the protocol in `host/accuracy_audit.{hpp,cpp}`.

## 2. Inside the box

Notation as in `core/adapter_eval.hpp`: $x = \log_{10}\rho^*$, $u = \log_{10}(T/\mathrm{MeV})$,
$y = Y_e$, $\lambda = \ln 10$, $\hat T = $ `conv_t`$\cdot 10^u = k_BT/(m_Bc^2)$,
$\hat\epsilon = \epsilon/c^2$, $\hat\Delta$ = `shift_hat` (the table's `energy_shift` over
$c^2$), and $\kappa$ the energy re-zeroing of `eos-adapter-F-to-U.md` §5.

### 2.1 The fitted field

At every node, from the table's own stored fields (`free_energy_build.cpp`,
`build_free_energy_eos()` step 1):

$$\Phi_{ijk} = 10^{L_{ijk}}/c^2 - \hat\Delta - \hat T_j\,s_{ijk}.$$

$\Phi$ is fitted as a tensor cubic B-spline on the table's own knots, like $\sigma$ and
$L$. Along $x$ and $y$ the ends are not-a-knot, as for the two-field fits. Along $u$ the
ends are **clamped** by default (`BuildOptions::phi_clamped_ends = true`): the slope at
$u_{lo}$ and $u_{hi}$ is set to the table's own entropy, $\Phi_u = -\lambda\hat T s$, and
the spline is the "complete" cubic through the values with those end slopes
(`clamped_factored()`, `fit_phi()`). `phi_clamped_ends = false` gives the handoff study's
plain not-a-knot fit, kept selectable for comparison.

**Why the ends are clamped.** The fit's entropy and its slope along $u$ are

$$\sigma_\Phi = -\frac{\Phi_u}{\lambda\hat T}, \qquad
  \frac{d\sigma_\Phi}{du} = -\frac{\Phi_{uu} - \lambda\Phi_u}{\lambda\hat T}
  = -\frac{\Phi_{uu}}{\lambda\hat T} - \lambda\sigma_\Phi .$$

The T-solve needs $d\sigma_\Phi/du > 0$, and it is a small difference of two large terms
wherever the entropy changes slowly with temperature: $-\Phi_{uu}/(\lambda\hat T) =
\sigma_u + \lambda\sigma$. A relative error $\delta$ in $\Phi_{uu}$ therefore becomes a
relative error $\delta\,(1 + \lambda\sigma/\sigma_u)$ in $d\sigma_\Phi/du$, about 20 times
$\delta$ on the synthetic gas and far more in cold, degenerate matter. A not-a-knot end
determines the end cell's $\Phi_{uu}$ by extrapolation from the interior, and on the
synthetic gas that error turned $d\sigma_\Phi/du$ negative in the first and last
temperature cell. Clamping supplies the one piece of information the end lacks, from the
table's entropy, which is exactly the quantity $\Phi_u$ represents. Measured effect in
§6.1–6.2: on the synthetic gas at half resolution the pressure's p99 error drops from
0.93 to 0.026 and the points off by more than 0.1 from 2,795 to 0; on the real tables the
two variants are close (SRO LS220 p99 0.026 clamped against 0.031; repaired DD2 0.157
against 0.168).

### 2.2 Evaluation

The T-solve finds $u$ with $\sigma_\Phi(x, u, y) = s$: the same safeguarded
`detail::solve_u()` as the two-field view, with lazy bracket ends, the final Newton step,
the WP1 pencil (here on $\Phi$'s coefficients, mapped to $\sigma_\Phi$ by
`detail::PencilPhiSigma`), and the cold-start seed (CODE.md "M5a"). At the root, with
$i_\rho = 1/(\lambda\rho^*)$ and $i_T = 1/(\lambda\hat T)$
(`FreeEnergyEOSView::eval_at()`):

$$\Phi_\rho = \Phi_x i_\rho,\quad
  \Phi_{\rho\rho} = (\Phi_{xx} - \lambda\Phi_x)\,i_\rho^2,\quad
  \Phi_{TT} = (\Phi_{uu} - \lambda\Phi_u)\,i_T^2,\quad
  \Phi_{\rho T} = \Phi_{xu}\,i_\rho i_T,$$

$$U = \frac{1 + \Phi + \hat T s}{\kappa} - 1 = \frac{1 + \Phi - \Phi_u/\lambda}{\kappa} - 1,
  \qquad U_s = \frac{\hat T}{\kappa},\qquad U_\rho = \frac{\Phi_\rho}{\kappa},$$

$$U_{\rho\rho} = \frac{\Phi_{\rho\rho} - \Phi_{\rho T}^2/\Phi_{TT}}{\kappa},\qquad
  U_{\rho s} = -\frac{\Phi_{\rho T}}{\kappa\,\Phi_{TT}},\qquad
  \tilde\mu = \frac{\Phi_y}{\kappa},$$

and $p$, $h$, $c_s^2$, the flags (including `flag_cs2_acausal` and
`flag_cs2_nonpositive`) exactly as for the two-field view. $U$ is stationary in $u$ at
the root, $\partial_u(\Phi + \hat Ts) = 0$, so an error in the root enters $U$ at second
order and $\hat T$, $p$ at first order.

### 2.3 $\kappa$ and the energy

The energy of the fit is $\hat\epsilon = \Phi - \Phi_u/\lambda$ (the first law holds for
the fit exactly: $d\hat\epsilon/du = \hat T\,d\sigma_\Phi/du$). $\kappa$ is chosen as in
`eos-adapter-F-to-U.md` §5 from the least $\hat\epsilon$ over the refined physical box
*and* the extended box through the derived extensions of §4
(`build_free_energy_eos()` step 2), so $U \ge 0$ holds over the whole extended domain.
It differs from the two-field adapter's $\kappa$ by 5·10⁻⁹ on SRO LS220 (0.9900060415
against 0.9900060463) and 5·10⁻⁶ on DD2 (0.9985913561 against 0.9985864662), so
$\rho^*$ is not quite the same coordinate in the two views; the accuracy protocol
(§6.2) relabels every build to one $\kappa$ before comparing.

`entropy_from_energy()`, which con2prim's cold seed calls once per pass, solves
$L(u) = \log_{10}(\epsilon + \text{shift})$ for $u$ with the same `solve_u()`, $L$ taken
from $\hat\epsilon$ inside the box (`L_fu()`) and from the derived $L$ tail outside, and
returns $\sigma_\Phi$ there.

## 3. Only second derivatives of $\Phi$ appear

`eos-adapter-F-to-U.md` §9.4 (caveat ii, before 2.0.0) said that a free-energy refit
needs quintic splines, because $U_{\rho\rho}$ and $U_{\rho s}$ would need third
derivatives of $f$. That holds only if $\sigma := -f_T$ and $e := f - Tf_T$ are formed
first and then fed into the two-field chain rule, whose $U_{\rho\rho}$ contains
$\sigma_{TT} = -f_{TTT}$. Evaluated directly, the third derivatives cancel. Let
$T^*(\rho, s)$ solve $\Phi_T(\rho, T^*) = -s$. Then

$$U = \Phi + T^*s,\qquad U_s = \Phi_T\,T^*_s + T^* + s\,T^*_s = T^*,\qquad
  U_\rho = \Phi_\rho + (\Phi_T + s)\,T^*_\rho = \Phi_\rho,$$

and differentiating the defining relation, $\Phi_{TT}T^*_s = -1$ and
$\Phi_{\rho T} + \Phi_{TT}T^*_\rho = 0$, so

$$U_{ss} = -\frac{1}{\Phi_{TT}},\qquad U_{\rho s} = -\frac{\Phi_{\rho T}}{\Phi_{TT}},\qquad
  U_{\rho\rho} = \Phi_{\rho\rho} + \Phi_{\rho T}T^*_\rho
  = \Phi_{\rho\rho} - \frac{\Phi_{\rho T}^2}{\Phi_{TT}}.$$

(Per unit rest mass and before the $\kappa$ relabelling, which §2.2 applies.) Only
second derivatives of $\Phi$ appear, so $U$ is $C^2$ wherever $\Phi$ is, and the cubic
fit is enough. The same algebra is why the two-field chain rule reproduces these formulas
when fed $\sigma = -\Phi_T$, $\epsilon = \Phi - T\Phi_T$ (§4.3): there the third
derivatives appear in individual terms and cancel in the sum.

## 4. Outside the box: extensions derived from $\Phi$

The handoff left the domain extensions open ("a design task of its own"). The two-field
tails (`eos-adapter-F-to-U.md` §7, `eos-causal-tail.md`) carry guarantees that took
M2d-2, M3g, M3i and M3k to establish: $\sigma$ increasing in $u$ on the extended
bracket, the causal cap and ratio lock on the hot tail, the log-space $\sigma$ tails at
x-low and u-high. Rather than design a second family for $\Phi$, the view derives the two
fields' seam samples from $\Phi$ and reuses that machinery as it is.

### 4.1 The seam sample

At a point $(x, u, y)$ outside the physical box, the seam point is $(x_s, u_s) =$
$(x, u)$ clamped to the box. The view takes **one** sample of $\Phi$ there with every
derivative the derived fields need, including the third derivatives $\Phi_{xxu}$,
$\Phi_{xuu}$, $\Phi_{uuu}$ and $\Phi_{yu}$ (`bspline_eval3_d3`; `FreeEnergyEOSView::ext_samples()`).
At a corner, and in a u-band where $u_s$ is a box end, the sample is one-sided from inside
the box.

In an x-band the seam point slides along $u$ inside the box and crosses the cubic's
$u$ knots, where $\Phi_{uuu}$ (constant on each cell) jumps. In $U_{\rho\rho}$ and
$U_{\rho s}$ the coefficient of $\Phi_{uuu}$ is
$-1/\lambda - \hat\epsilon_u A/\sigma_u$, which is zero at the seam but not off it:
the x-tail extends $\hat\epsilon_u$ and $\sigma_u$ and freezes $\sigma_{uu}$ and
$L_{uu}$. Left alone, every knot put a jump into $c_s^2$ that grew with depth into the
band (synthetic: 5.5·10⁻² at the band's far edge; DD2 repaired: 4.0 in x-low, 1.0 in
x-high; found by the 2.0.0 review). The x-bands therefore take a continuous
$\Phi_{uuu}$ (`detail::fe_fuuu_continuous()`): linear between knot values that are the
mean of the two cells' $\Phi_{uuu}$ at an interior knot and the end cell's own value at
$u_{lo}$ and $u_{hi}$, which is what the corners use. At the seam its coefficient is
zero, so this changes nothing there; across the knots the jump falls to rounding
(synthetic 6·10⁻¹⁰, as the two-field view's 4·10⁻¹⁰; DD2 repaired ≤ 8·10⁻⁶ at the
band's far edge and ≤ 1.5·10⁻⁹ elsewhere, the two-field view 1.5·10⁻⁹).

### 4.2 The derived samples

With $A = -1/(\lambda\hat T)$ at the seam (`detail::fe_derive_seam()`):

$$\sigma = A\Phi_u,\quad \sigma_x = A\Phi_{xu},\quad \sigma_y = A\Phi_{yu},\quad
  \sigma_u = A(\Phi_{uu} - \lambda\Phi_u),$$
$$\sigma_{xx} = A\Phi_{xxu},\quad \sigma_{xu} = A(\Phi_{xuu} - \lambda\Phi_{xu}),\quad
  \sigma_{uu} = A(\Phi_{uuu} - 2\lambda\Phi_{uu} + \lambda^2\Phi_u),$$

using $dA/du = -\lambda A$. The energy $\hat\epsilon = \Phi - \Phi_u/\lambda$ and its
derivatives follow the same way ($\hat\epsilon_x = \Phi_x - \Phi_{xu}/\lambda$, …,
$\hat\epsilon_{uu} = \Phi_{uu} - \Phi_{uuu}/\lambda$), and with
$E = \hat\epsilon + \hat\Delta$:

$$L = \log_{10}(E c^2),\quad L_\bullet = \frac{\hat\epsilon_\bullet}{\lambda E},\quad
  L_{\bullet\circ} = \frac{\hat\epsilon_{\bullet\circ}}{\lambda E} - \lambda L_\bullet L_\circ .$$

These two `BsplineEval3` samples go into `detail::aeval_extend_from_seam()` with the
two-field view's `ExtSpec`s: the log-$\sigma$ u-high and x-low tails, the slope floors,
and on L the M3g causal cap measured against $\sigma$'s log-tail growth at the same seam
and the M3k ratio lock (`ext_samples()`). The extended samples then go through the
two-field chain rule, `detail::two_field_point()` — since 2.0.0 a free function in
`core/adapter_eval.hpp` shared by both views.

### 4.3 Why $U$ is continuous across every seam

Each tail reproduces its seam sample's value and first two derivatives at the seam
($C^2$ curvature ramp, `eos-adapter-F-to-U.md` §7). At the seam, then, the two-field
chain rule is evaluated on $\sigma = -\Phi_T$, $\epsilon = \Phi - T\Phi_T$ and their
derivatives up to second order, and by §3 that gives exactly $U$, $U_\rho$, $U_s$,
$U_{\rho\rho}$, $U_{\rho s}$ of the in-box formulas. For example
$U_\rho = \epsilon_\rho - \epsilon_T\sigma_\rho/\sigma_T$ with
$\epsilon_\rho = \Phi_\rho - T\Phi_{T\rho}$, $\epsilon_T = -T\Phi_{TT}$,
$\sigma_\rho = -\Phi_{T\rho}$, $\sigma_T = -\Phi_{TT}$ gives
$\Phi_\rho - T\Phi_{T\rho} + T\Phi_{T\rho} = \Phi_\rho$. So the outputs are continuous
across the seam to rounding. Measured on the synthetic gas (`tests/test_free_energy.cpp`,
"continuous across every seam"): largest relative jump in $U$ 2.1·10⁻⁹, in $p$
2.3·10⁻⁹, and absolute jump in $c_s^2$ 4.8·10⁻¹⁰ (two-field view 2.9·10⁻¹⁰). An earlier
measurement, 0.27 against 0.36 for the two-field view, was not a property of either
view but M3g's causal cap firing at the synthetic gas's u_hi seam, where its radiation
trigger misjudges the ideal-gas tail; the 2.0.0 gate on that cap removed it (CODE.md,
"M5g"). The same holds only where no guard rewrites a tail's curvature: on the real
tables the derived seam sample can have $\sigma_u \le 0$ or a large one-sided
$\sigma_{uu}$ at u_lo and u_hi (DD2: 99 of 205 u_hi and 148 of 205 u_lo sample points),
the monotonicity floor then rewrites the tail, and $c_s^2$ jumps there (§7).

### 4.4 What carries over, and what does not

Every guarantee the two-field tails make about the fields they extend carries over,
because they are the same tails acting on the same kind of seam sample: $\sigma$
increasing in $u$ on the extended bracket (slope floor), the causal cap of the u-high L
tail against $\sigma$'s asymptote, the ratio lock. What does not carry over is the
quality of the seam sample. In the two-field view it is a sample of a fitted field and
its derivatives up to second order; here its second derivatives are third derivatives of
a cubic spline, piecewise constant along the differentiated axis and discontinuous at the
knots (the x-bands smooth $\Phi_{uuu}$ along $u$ for that reason, §4.1), and the derived $\sigma_u$ at a seam inherits $\Phi_{uu}$'s end-cell error
magnified as in §2.1. Where the table violates the first law, $\sigma_\Phi$ is not
increasing near the seam either. The extension-band audits of §6.4 show what that costs.

## 5. Audits

`build_free_energy_eos()` step 3 records, on the refined physical box,
$d\sigma_\Phi/du$ and $dL/du$ as the same `AdapterAudit{sigma_u, L_u}` the two-field build
records. Nothing enforces $d\sigma_\Phi/du > 0$: the fit passes through $\Phi$, not
through the entropy. Since the fit obeys the first law exactly, $dL/du$ and
$d\sigma_\Phi/du$ have the same sign, and the two counts agree to rounding (identical on
SRO LS220, DD2 and SFHo; 27 samples apart on LS220's 1.25 million).

`check_adapter()` and `check_con2prim()` (`host/adapter_audit`, `host/con2prim_audit`)
are templates over the view since 2.0.0 and have `FreeEnergyEOS` overloads, so
`eos_test --level adapter|con2prim --representation free-energy` runs the whole audit
suite on this view. The suite's node round trip (`roundtrip_T`) is not meaningful here
in the two-field sense: it evaluates at the *table's* entropy, which the fit reproduces
only to its own accuracy, so it reports the temperature error of §6.2 at every node
rather than wrong roots.

## 6. Measured results

All 2026-12-01, on this machine; SRO LS220 with the neutron mass (`--m-B
1.67492749804e-24`), the others with amu; the real tables are the `eos_repair` outputs
(`*_repaired.h5`, read with `--no-repair`); the synthetic gas is the default table with
`eos_test`'s in-memory repair (which drops its top T row).

### 6.1 Synthetic gas

`tests/test_free_energy.cpp` (9 cases, all pass):

- FD against analytic derivatives of all five $U$ derivatives: worst relative error
  4.4·10⁻⁷ inside the box; 0.043 in the extension bands, against 0.046 for the
  two-field view (§7). Before the x-band fix of §4.1 the free-energy view's band figure
  was 0.068.
- $\Phi$ against the two-field view on the full table: pressure and temperature differ
  by 1.7·10⁻³ at p50 and 3.4·10⁻³ at p99. The synthetic gas obeys the first law, so this
  is the two fits' interpolation error, not a different potential.
- Seam continuity as in §4.3.

The half-resolution protocol (`eos_test --level accuracy --synthetic`; p50 / p99,
relative, $c_s^2$ absolute; counts among the 20,000 points where the reference is
physical):

| scheme, half vs full | U | p | cs² | T | cs² ∉ (0,1) | p off by > 0.1 |
|---|---|---|---|---|---|---|
| two fields | 7.6e-6 / 5.2e-4 | 6.7e-5 / 5.9e-3 | 9.8e-7 / 1.1e-4 | 5.6e-15 / 2.6e-14 | 0 | 0 |
| Φ, clamped ends (default) | 1.4e-3 / 4.2e-3 | 0.014 / 0.026 | 1.3e-4 / 9.9e-3 | 0.014 / 0.026 | 0 | 0 |
| Φ, not-a-knot ends | 2.1e-3 / 0.30 | 0.017 / 0.93 | 1.9e-4 / 46 | 0.017 / 0.99 | 864 | 2,795 |

The handoff's Julia numbers for the same protocol are two fields 7.7e-6 / 5.1e-4 (U),
6.6e-5 / 7.0e-3 (p); $\Phi$ not-a-knot 0.016 / 0.47 (p), 2,600 points off: the C++
reproduces them within the sampling (different random points). The synthetic grid is
coarse in temperature (0.26 dex per cell at half resolution) and $\Phi$ grows like a
power of $T$; that is the handoff's "poor on a coarse grid" finding, and clamping removes
its tail but not its median (§7).

### 6.2 The accuracy protocol on the real tables

`eos_test --level accuracy` (`host/accuracy_audit.cpp`, `check_accuracy()`; the
protocol of the handoff's §7, CODE.md "M5d"), each scheme at half resolution against
itself on the full table, 20,000 points:

| table | scheme | U | p | cs² | T | U_s ≤ 0 | cs² ∉ (0,1) | p off by > 0.1 |
|---|---|---|---|---|---|---|---|---|
| SRO LS220 | two fields | 2.6e-5 / 0.018 | 6.8e-4 / 0.038 | 4.1e-5 / 0.028 | 3.6e-5 / 0.19 | 53 | 5 | 38 |
| | Φ, clamped | 1.9e-5 / 0.018 | 5.0e-4 / 0.026 | 9.0e-5 / 0.010 | 4.5e-4 / 0.29 | 0 | 11 | 37 |
| | Φ, not-a-knot | 2.1e-5 / 0.018 | 5.2e-4 / 0.031 | 9.1e-5 / 0.029 | 4.7e-4 / 0.32 | 0 | 34 | 63 |
| DD2 repaired | two fields | 3.0e-5 / 0.028 | 7.2e-4 / 0.18 | 2.8e-4 / 0.055 | 2.0e-5 / 0.50 | 4 | 54 | 430 |
| | Φ, clamped | 2.1e-5 / 0.024 | 6.2e-4 / 0.16 | 3.2e-4 / 0.095 | 3.6e-4 / 0.29 | 0 | 68 | 353 |
| | Φ, not-a-knot | 2.1e-5 / 0.025 | 6.2e-4 / 0.17 | 3.2e-4 / 0.047 | 3.5e-4 / 0.29 | 0 | 27 | 311 |

Handoff (Julia, not-a-knot): SRO LS220 two fields p 7.0e-4 / 0.040, 57 / 11 / 57;
$\Phi$ 5.2e-4 / 0.029, 0 / 9 / 56; DD2 repaired two fields 7.3e-4 / 0.20, 4 / 73 / 433;
$\Phi$ 6.1e-4 / 0.17, 0 / 37 / 325. The C++ reproduces the medians to a few percent and
the counts within the sampling. The temperature's median error is 12 (SRO LS220) and 18
(DD2) times the two-field view's, because the entropy is a derivative of the fit.

### 6.3 Two potentials where the first law fails

The same protocol, $\Phi$ against the two-field view, both on the full table:

| table | scheme | U | p | T | p off by > 0.1 |
|---|---|---|---|---|---|
| SRO LS220 | Φ, clamped | 3.8e-7 / 1.2e-4 | 1.9e-5 / 5.9e-3 | 3.5e-5 / 0.012 | 9 |
| | Φ, not-a-knot | 3.7e-7 / 1.2e-4 | 1.9e-5 / 6.1e-3 | 3.5e-5 / 0.013 | 21 |
| DD2 repaired | Φ, clamped | 1.1e-6 / 0.015 | 5.6e-5 / 0.30 | 5.7e-4 / 0.78 | 627 |
| | Φ, not-a-knot | 1.0e-6 / 0.016 | 5.5e-5 / 0.31 | 5.7e-4 / 0.78 | 642 |

(handoff: SRO LS220 p50 2·10⁻⁵, 11 points; DD2 669 points). Where a table violates the
first law the two views are different potentials, by more than 10% in pressure at 3% of
DD2's points. Which is closer to the physics the studies do not say (handoff §6,
question 1; open in CODE.md "Open decisions").

### 6.4 Adapter audits on the four tables

`eos_test --level adapter --representation free-energy` against the default two-field
view, same build options. Counts on the refined grids (in-box classes) and the
extension-band map (CODE.md "M3g empirical findings"), two-field → $\Phi$:

| class | LS220 | SRO LS220 | DD2 | SFHo |
|---|---|---|---|---|
| $d\sigma/du \le 0$, refined box | 275 → 1,253,337 | 3,844 → 1,450,202 | 8,258 → 2,324,333 | 8,355 → 2,083,225 |
| `That_nonpositive` | 1 → 0 | 1 → 0 | 0 → 0 | 0 → 0 |
| in-box `cs2_acausal` | 0 → 83 | 0 → 99 | 0 → 525 | 0 → 121 |
| in-box `cs2_nonpositive` | 6 → 8 | 7 → 13 | 1,915 → 2,289 | 437 → 2,244 |
| in-box `p_nonpositive` | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| u-low `cs2_acausal` | 23 → 235,556 | 46 → 8,704 | 286 → 188,812 | 281 → 188,220 |
| u-high `cs2_acausal` | 1 → 35,559 | 0 → 84,115 | 0 → 453,017 | 1 → 400,087 |
| u-high `p_nonpositive` | 59 → 26,375 | 387 → 61,942 | 0 → 152,671 | 0 → 11,772 |
| x-low `cs2_acausal` | 0 → 7 | 0 → 10 | 0 → 21 | 0 → 19 |
| x-low $d\sigma/du \le 0$ | 0 → 2,545 | 0 → 2,313 | 0 → 1,098 | 0 → 1,097 |

On the synthetic gas every class is identical to the two-field view's (all zero but
u-high `cs2_nonpositive`, 4,503 in both). The refined-box count of $d\sigma_\Phi/du \le 0$
is 0.6–1.5% of the samples (SRO LS220 lowest, DD2 highest), the handoff's 0.11% (SRO LS220) and 0.70% (DD2) of knots seen
on a 4×-refined grid; the T-solve is safeguarded and tolerates it (no `maxiter` in the
200,000-point soak on any table), but each such sample is a place where the entropy-to-temperature map is not
one-to-one. The extension bands are worse by orders of magnitude on every real table:
§4.4's seam samples carry the fit's third derivatives and its non-monotone entropy into
tails that were designed for well-behaved seam data.

### 6.5 con2prim on the four tables

`eos_test --level con2prim --states 20000` (20,000 warm states, 2,000 cold), failures
warm / cold, two-field → $\Phi$:

| | synthetic | dirty synthetic | LS220 | SRO LS220 | DD2 | SFHo |
|---|---|---|---|---|---|---|
| failed, warm / cold | 0/0 → 0/0 | 0/0 → 1/35 | 0/0 → 1/0 | 0/0 → 0/1 | 1/0 → 5/12 | 0/0 → 4/0 |
| fallbacks, warm / cold | 0/0 → 0/0 | 4/0 → 3/20 | 5/1 → 5/2 | 7/1 → 13/1 | 4/13 → 2/8 | 6/0 → 7/0 |
| `rt_tau` p99 | 8.5e-13 → 8.5e-13 | 8.5e-13 → 8.8e-13 | 7.9e-13 → 7.6e-13 | 7.8e-13 → 7.6e-13 | 8.0e-13 → 8.0e-13 | 8.0e-13 → 7.8e-13 |

The policy battery passes on every table in both views. Converged round trips are as
accurate as the two-field view's; the failures are few but more than the two-field view's
on every real table. On DD2 and SFHo every warm failure lies in the hottest decade
(T = 107–142 MeV) at w = 3.7–6.0, where the handoff also found both free-energy fits
worse than the adapter (54 points off by more than 0.1 in pressure against 14, not
examined there either). Larger samples (Symmetry, 2026-12-01, before the M5g gate) show the rate: on
DD2 repaired at 200,000 states the view fails 70 warm and 133 cold (two-field 0 and 0),
all at T ≈ 110–142 MeV, which the state policy absorbs with no false positives; on 2²⁰
cold states it fails 1.2 % on LS220 (12,486; worst entropy round trip 1.3·10⁵) and
2.8 % on DD2 (29,224), against 10 and 0 states for the two-field view.

### 6.6 Not measured

Evaluation speed: the handoff measured the free-energy forms 2–3 times faster than the
adapter from a warm start in Julia, without extensions and not like for like. The C++
view has the extensions and the same outputs; its speed has not been measured under
controlled conditions. On the GPU (H200, `eos-device-interface.md` §9) it evaluates at
1,071–1,178 M points/s on synthetic and LS220, as fast as the two-field view, but at
384 M/s on DD2, 2.6 times slower; warm con2prim runs at 1,113–1,163 M states/s.

## 7. Limitations

- **Derivative consistency in the bands.** Inside the box the analytic derivatives match
  finite differences to 4·10⁻⁷; in the extension bands to 0.043, against 0.046 for the
  two-field view (§6.1). Neither view's tails are an exact potential: both freeze the
  cross derivatives a tail cannot carry (M2d-2). The free-energy view's extra
  inconsistency, a jump at every $u$ knot inside the x-bands, is removed (§4.1).
- **Coarse grids.** On the synthetic gas at half resolution the median pressure error
  is 200 times the two-field view's (§6.1). $\Phi$ grows like a power of $T$, and a cubic
  in $u$ represents that poorly at 0.26 dex per cell. The handoff's remedy is the
  logarithmic thermal form (WP4), not part of 2.0.0.
- **Temperature.** Its median error is 10–20 times the two-field view's (§6.2), because
  the entropy is a derivative of the fit; this matters to consumers of `T_F_MeV`
  (neutrino rates, `composition()`). Open: handoff §6, question 4.
- **Non-monotone entropy.** Nothing enforces $d\sigma_\Phi/du > 0$ (§5, §6.4).
- **Cold con2prim.** 1–3 % of cold states fail on the real tables (§6.5), against
  essentially none for the two-field view; warm solves are as robust.
- **Extension bands.** Far more acausal and $p \le 0$ samples than the two-field view's
  on every real table (§6.4). A tail family designed for $\Phi$ is the open design task
  the handoff named; the derived extensions here are continuous and safe for the
  iteration, not a production-quality physics continuation.
- **Inconsistent tables.** A different potential where the first law fails (§6.3); the
  repair stages of §8 are the attempt to remove the reason.

For production use the two-field view remains the recommendation. The free-energy view
is for consistent tables (SRO LS220 is within 2·10⁻⁵ of the two-field view in median
pressure), for comparison studies, and as the base for WP4.

## 8. Repair for free-energy consistency (WP5; the first-law refit is on by default)

The two table defects that decide whether a table can carry a free-energy
representation are reported by `check_table()` since 2.0.0 (HANDOFF WP2,
`host/check.cpp`):

- **`first_law_bracket`**: for adjacent temperature points $j, j+1$ of a column with
  $s_{j+1} > s_j$ and $m_j = T_j\,\mathrm{MeV}/m_B$ the tabulated slope $d\epsilon/ds$, the
  first law requires $\theta = (\Delta\epsilon/\Delta s - m_j)/(m_{j+1} - m_j) \in [0, 1]$.
  Full tables (2026-12-01): LS220 16.34%, SRO LS220 0.10%, DD2 19.74%, DD2 repaired
  19.81%, SFHo 19.23% of intervals (handoff: 16.3 / 0.10 / 19.7 / 19.7 / 19.2).
- **`free_energy_rising`**: per column, $W_j = \Phi_0 - \Phi_j$ must stay $\ge 0$. Columns
  where it dips: DD2 28.2% (3,955 of 14,040), SRO LS220 3.3% (852; its negative-entropy
  corner), LS220 20.8%, SFHo 24.0%. The handoff counted only the half-resolution tables
  (DD2 repaired 994 of 3,510, SRO LS220 200 of 6,468).

Clean synthetic table 0 / 0. The dirty preset reported 1,264 intervals / 12 columns
from its older defects, the 12 being the negative-entropy corner's columns, where $\Phi$
rises legitimately ($d\Phi/dm = -s > 0$). It now also carries a planted
`LowEntropyDefect` (`host/synthetic.hpp`: irho 22–24, kYe 6–7, jT 0–2, s = 0.1, 0.2,
0.4) where $\Phi$ rises at positive entropy, as in DD2's cold matter, so that CI covers
both classes and treatment 1 has something it can fix; its counts with that patch
belong to the WP5 measurements below.

Two repair stages act on them, both last in `repair_table()` (after the causal cap),
both per $(\rho, Y_e)$ column on $\Phi_j = \epsilon_j - m_js_j$ (`host/repair.hpp`,
`RepairOptions`; `eos_repair --no-first-law-refit --first-law-concave
--free-energy-monotone --m-B`). Treatment 1 is opt-in; treatment 2 is on by default
since 2.0.0, in the guarded, entropy-only form of §8.1. The descriptions and the first
measurements below are of the stages run alone, without the guard:

- **`free_energy_monotone`** (handoff treatment 1): where $\Phi$ rises with $T$ by more
  than rounding, project the column's $\Phi$ onto non-increasing sequences
  (pool-adjacent-violators, then strictly decreasing by a few rounding units) and write
  back $\epsilon := \Phi' + ms$ at the rows that changed, an edit of `logenergy` alone.
  A column whose new $\epsilon$ would stop increasing in $T$ is left alone and counted
  (`FreeEnergySummary::columns_monotone_skipped`): where $s$ is small or negative $\Phi$
  legitimately rises, and no edit of $\epsilon$ alone can make it fall. Removes
  `free_energy_rising` from the columns it edits; leaves the bracket as it is.
- **`first_law_refit`** (treatment 2): refit a violating column to a concave,
  non-increasing $\Phi$ and move each node's entropy the least amount into
  $[-g_{j-1}, -g_j]$, $g$ the refit's interval slopes; then the bracket holds at every
  interval of an edited column. Columns with negative entropy, and columns whose new
  $s$ or $\epsilon$ would stop increasing in $T$ or whose new $s$ would be negative, are
  left alone and counted (`columns_refit_skipped`). A physics edit of `entropy` and
  `logenergy` together, of the size of the violations (in DD2's cold matter, factors in
  the entropy), and of a different order from anything the 1.x repair does. Since
  2.0.0 the default form edits the entropy alone (§8.1); this concave form is
  `--first-law-concave`.
- `RepairOptions::m_B_g` is the baryon mass both use for $m_j$.
- Treatment 3 of the handoff, leave the data alone and report, is what
  `--no-first-law-refit` gives: the WP2 classes report, and nothing is edited.

**Measured** (2026-12-01; each stage alone after the default repair; "2F" is the §6.2
protocol's p99 relative pressure error of the two-field view at half against full
resolution, "Φ/2F" that of the free-energy view against the two-field view at full
resolution; "2nd pass" is the number of entries a second identical repair logs).

DD2 repaired (amu):

| run | columns edited (skipped) | bracket | rising | 2nd pass | 2F | Φ/2F |
|---|---|---|---|---|---|---|
| default repair | – | 494,978 | 3,955 | – | 0.182 | 0.303 |
| + treatment 1 | 3,216 (792) | 495,389 | 792 | 0 | 0.160 | 0.297 |
| + treatment 2 | 11,627 (763) | 39,651 | 226 | 0 | 0.266 | 0.084 |

SRO LS220 (m_n):

| run | columns edited (skipped) | bracket | rising | 2nd pass | 2F |
|---|---|---|---|---|---|
| raw file | – | 4,284 | 852 | – | 0.038 |
| default repair | – | 109,674 | 3,754 | – | 0.0395 |
| + treatment 1 | 715 (3,040) | 115,681 | 3,040 | 0 | 0.039 |
| + treatment 2 | 5,452 (1,052) | 5,754 | 954 | 0 | 0.0395 |

- Both stages are idempotent (a second pass edits nothing on DD2 repaired, SRO and the
  dirty preset) and never make `entropy` or `logenergy` non-monotone in $T$.
- The decisive detail is the rounding bound: one tolerance per column, taken over all
  rows, is set by the hottest rows ($m s$ up to ~1e24 erg/g at low density) and hides
  the cold rows' rises while its strictness margins exceed their energy steps. The
  stages use a per-row bound $r_j = 8u\,[(1 + |L|\ln 10)\,10^L + |m_j s_j|]$.
- What limits treatment 1 is the default repair itself: the 792 DD2 columns it leaves
  rising all lie at $\log_{10}\rho \ge 15$, and 606 of them have `logenergy` steps at
  the `min_slope_logenergy` floor; of SRO's 3,040, 138 have negative entropy and the
  other 2,902 sit on the same floor. No `logenergy`-only edit can make $\Phi$ fall there.
  The default repair's own strictification is also what raises SRO's counts from the
  raw file's 4,284 / 852 to 109,674 / 3,754.
- Treatment 2 removes 92 % of DD2's bracket violations and 95 % of SRO's and brings the
  two views much closer on DD2 (Φ/2F p99 0.303 → 0.084; on SRO the $U_s$ and $T$ p99
  difference 0.73 → 0.032). On SRO it costs nothing measurable (largest entropy change
  0.18 k_B/baryon, `entropy_negative` unchanged at 6,826). On DD2 the entropy edits are
  large (|Δs|/|s| median 0.17, p99 ≈ 25: the handoff's "factors in the entropy"), and
  the half-resolution fit gets worse (2F p99 0.18 → 0.27; points off by more than 0.1:
  430 → 669).
- On the dirty preset the planted `LowEntropyDefect` gives 6 rising columns beside the
  12 negative-entropy ones; treatment 1 edits the 6 and skips the 12 (rising 18 → 12).
  Treatment 2 skips both (pooling would force entropy steps below
  `min_slope_entropy`), edits 230 other columns and skips 69; the bracket count goes
  1,312 → 630. After a full default repair $\Phi$ no longer rises anywhere on the dirty
  preset, so treatment 1 has nothing left to do there.
- An energy-only variant of treatment 2 (keep $s$, rebuild $\epsilon$ down from the
  hottest row) was tried and was worse on every measure; it is not kept.

What these measurements miss is the spline-level audits. Run as the last stage, the
concave refit undoes what the 1.x repair guarantees at (4,4,4): on DD2 repaired the
entropy and `logenergy` monotonicity violations go from 8,258 and 8,794 to 1,302,560 and
1,360,568, and the samples with $c_s^2 \ge 1$ from 461 to 100,121; LS220 (275 / 20,650 /
209 → 328,957 / 360,374 / 119,280), SFHo, SRO and APR alike; and no table's repair stays
a fixed point. An entropy-only refit applied unguarded to DD2 is worse still for
causality (19.9 million $c_s^2 \ge 1$ samples). Column-to-column differences in the
edits (edited and skipped neighbours, different rows where the edit stops) put large
$x$-derivatives into $\sigma$. Moving the refit earlier does not help: the later stages
break the first law again, and the next pass edits again.

### 8.1 The default: a guarded, entropy-only refit

Erik's decision (handoff §6, question 3) was that first-law consistency wins for every
table. Since the spline-level monotonicity and causality audits protect the solver, they
win where the two conflict, and the refit runs under a guard (`repair.cpp`,
`first_law_stage()`):

- The 1.x stages (`mono_causal_stages()`: monotonicity, spline-safe per column and in
  3D, causal cap) run first, unchanged.
- A round refits every violating column of the current state X, then checks the
  candidate repeatedly: no audited (4,4,4) total (entropy and `logenergy` monotonicity,
  $c_s^2 \ge$ `cs2_max`, $c_s^2 \le 0$ or indeterminate) may exceed X's, and once they
  hold, a re-run of `mono_causal_stages()` on a copy must leave the refit columns alone.
  The refit columns nearest each problem are reverted (in windows of 1, 2, 4, … cells),
  for up to 24 checks.
- Rounds repeat until one accepts nothing. That last round ran on the returned state,
  so a second repair repeats it exactly: the repair stays a one-run fixed point.
- The default form keeps the energy and sets each violating interval's entropy step to
  put θ at the nearest point of [0.01, 0.99], summing $s$ down from the column's hottest
  row (`RepairOptions::first_law_entropy_only`). It does not touch `logenergy`, and it
  survives the guard where the concave form does not (DD2: 99 columns against 45). It is
  not neutral to the 1.x stages, though: the causal audit and the causal cap follow
  adiabats, so moving the entropy moves the $c_s^2$ counts, and the guard rejects
  columns and re-runs the stages for this form too (LS220: 5,657 columns rejected, one
  stage re-run; on the cropped LS220 fixture $c_s^2 \le 0$ or indeterminate goes
  16,770 → 12,189, with 75 columns rejected and two re-runs).

Measured with `tools/repair_tables.sh --test` (2026-12-01):

| table | `first_law_bracket` before → after | `free_energy_rising` | columns refit (rule-skipped / guard-rejected) | fixed point |
|---|---|---|---|---|
| LS220 | 299,796 → 260,951 (−13 %) | 2,433 → 2,432 | 2,025 (2,768 / 5,657) | yes |
| SRO LS220 | 209,058 → 195,485 (−6.5 %) | 3,782 → 3,228 | 2,758 (3,563 / 286) | yes |
| DD2 | 494,978 → 494,694 (−0.06 %) | 3,955 → 3,955 | 99 (4,308 / 7,983) | yes |
| SFHo | 464,141 → 439,112 (−5.4 %) | 3,191 → 3,187 | 706 (5,083 / 5,881) | yes |
| APR-LDP | 182,894 → 182,339 (−0.3 %) | 1,155 → 1,155 | 240 (1,727 / 175) | yes |

- Every (4,4,4) monotonicity and causal count is equal to the 1.3.0 repair's or better
  (SRO: entropy violations 3,844 → 3,726, $c_s^2 \ge 1$ 5,118 → 5,109); no field becomes
  non-monotone in $T$; `entropy_negative` is unchanged.
- The adapter's `roundtrip_T` counts, con2prim failures and the §6.2 protocol are
  unchanged (DD2 two-field p99 0.182 → 0.182; free energy 0.157 → 0.160).
- The surviving edits lie at the cold edge: on DD2, 378 nodes (0.02 %), all below
  10⁵ g/cm³ and nearly all below 0.03 MeV, a mean entropy change of 0.02 %; on LS220,
  2.5 % of the nodes, all below 0.07 MeV, mostly at 10⁸–10¹¹ g/cm³, mean change 7 %.
  The unguarded refit would have changed about two-thirds of every table's nodes, and
  by more than 10 % in 11–13 % of them, concentrated below 0.1 MeV and above
  10¹⁴·⁸ g/cm³.
- Repair is about nine times slower, since each of the guard's checks (3 to 31 per
  table) re-runs the 1.x stages and the (4,4,4) audit: LS220 on 10 threads takes 214 s
  against 24 s with `--no-first-law-refit`. Tests that repair a real table in memory pay
  the same (Symmetry: `make integration` 199 → 663 s).
- On the dirty preset with all defaults the guard keeps nothing, because the 1.x
  pipeline itself is not a fixed point there; with the 3D stage off it keeps 226 columns
  (bracket 1,494 → 801).

Treatment 1 stays opt-in: it is safe but does little on real tables, because the
default repair's energy floor, not the stage, is what leaves $\Phi$ rising.

## 9. Open items

- A tail family designed for $\Phi$ (§7): the handoff's open design task; needed before
  this view could serve states far outside the box in production.
- WP4, the logarithmic thermal form, on top of this view (pencil and seed are ready for
  it; the handoff's formulas for $\Theta$ are its §8).
- A first-law refit that is smooth across columns, so that the spline-level audits
  survive it: the guard (§8.1) keeps little on DD2, SFHo and APR because neighbouring
  columns are edited differently.
- An entropy edit in treatment 1, or a different default energy floor, to remove the
  $\Phi$ rises the default repair's floor leaves (§8).
- A C++ speed measurement against the two-field view under controlled conditions
  (§6.6).
