# Method

## Users and design

Direction finding and beamforming require the complex response of each microphone
to sound from each direction. A free-field model uses the microphone coordinates
alone. On a device, the housing scatters sound and changes both magnitude and
phase. Developers can use a CAD model to calculate these changes before building
a prototype. For a model of a head, the responses at the two ears are head-related
transfer functions (HRTFs).

| Task | Calculation |
|---|---|
| Prepare the boundary | Read a closed STL surface or mesh a STEP solid. Separate solids may share one STEP file if air separates them. Merge overlapping parts before solving. |
| Locate microphones | Project flush microphones onto the mesh, including edges and vertices, or evaluate the field at specified points in air. |
| Sample the response | Choose frequencies and directions explicitly or use the bins of a fast Fourier transform (FFT). Store complex pressure relative to the incident pressure at the origin. |
| Solve for many directions | The adjoint method solves once per microphone and frequency. The automatic choice also considers the number of directions and the memory budget. |
| Check sharp changes | Compare responses on finer meshes. Interior equations address nonuniqueness of the boundary equation. An open cavity can also have a physical resonance. |

The [command line and Python interface](usage.md) share the mesh and receiver
setup in `simulation.py`. Gmsh meshes STEP solids in `step.py`. The STL path uses
`stl_io.py`, with optional voxel merging in `prep.py`. The solver in `bem_core.py`
uses NumPy and SciPy on the CPU or CuPy on the GPU. Direct solves factor a matrix
at each frequency that requires a solve. The [iterative solver](#iterative-solver) computes
matrix products in blocks without storing the full matrix.

## Problem

A rigid (sound-hard) body S in free space is exposed to a plane wave from direction **d** (unit vector towards
the source) or to the spherical wave of a point source (see below). The total pressure p = p_inc + p_scat satisfies
the Helmholtz equation outside the body, ∂p/∂n = 0 on S, and the Sommerfeld radiation condition for p_scat.

Convention: time dependence e^{+jωt}, wavenumber k = ω/c,

    p_inc(x) = exp(+j k d·x),        G(x, y) = exp(-j k r) / (4π r),  r = |x - y|,

normals point out of the body. For a signal s(t) arriving from **d**, microphone m receives s(t - τ_m) with
τ_m = -(d·x_m)/c; its FFT/STFT bin (kernel e^{-jωt}) is S(ω) exp(+j k d·x_m), i.e. the table value times the source
spectrum. **No conjugation is needed** to combine tables with FFT-domain signals.

**Point sources (near field).** A source at a finite position **s** radiates a spherical wave. stl2bem uses

    p_inc(x) = (r0 / r) exp(-j k (r - r0)),        r = |x - s|,  r0 = |s|,

that is, the free field of a monopole normalized by its value at the origin, as for near-field HRTFs. When
r0 grows, r - r0 → -d·x with d = s/r0 and r0/r → 1, so the point source tends to the plane wave from d: the plane
wave is the far-field limit of the point source. The usual boundary between the two regimes is the Fraunhofer
distance 2D²/λ (D the size of the body or array): a spherical wavefront deviates from a plane one by less than π/8
in phase across D beyond it. Closer sources need the point-source incidence, which also brings the level
difference between receivers (1/r). The boundary integral equations below are unchanged; only p_inc differs. Unlike
a plane wave, a point source is scattered even at 0 Hz (its field is not uniform), so the DC bin is solved too.
Sources must lie outside the body; within about two element sizes of the surface the incident field varies across
elements and the mesh should be refined there.

### Rigid sphere reference solution

For a plane wave travelling along **u**, let γ be the angle between **u** and the
receiver radius vector. In the exp(−jωt) convention the pressure at radius r ≥ a is

    p(r, γ) = Σₙ (2n + 1) jⁿ [jₙ(kr) − jₙ′(ka) hₙ(kr) / hₙ′(ka)] Pₙ(cos γ).

Here jₙ and hₙ are the spherical Bessel and first-kind Hankel functions.
At r = a the Wronskian reduces the bracket to j / [(ka)² hₙ′(ka)].
The solver convention uses the complex conjugate of this series with **u** = −**d**.

At small ka, hₙ′(ka) can overflow at high orders. The implementation checks that
the last retained terms have converged before discarding any terms affected by overflow.

## Boundary integral equations

With the double-layer operator

    (M p)(x) = - ∫_S p(y) ∂G(x, y)/∂n_y dS_y ,

the total pressure satisfies (rigid body, Kirchhoff-Helmholtz representation):

| where x is | equation |
|---|---|
| outside the body | p(x) = p_inc(x) - (M p)(x) |
| on the surface (smooth point) | ½ p(x) + (M p)(x) = p_inc(x)   (CBIE) |
| inside the body | 0 = p_inc(x) - (M p)(x) |

The CBIE alone is not uniquely solvable at the interior Dirichlet eigenfrequencies of the body (*irregular
frequencies*; for a sphere of radius a: zeros of j_n(ka), first ka = π). **CHIEF** (Schenck 1968) appends the
interior equation at points inside the body; the over-determined system is solved in the least-squares sense.
Candidate points are sampled uniformly in the bounding box, kept when a majority of three rays finds them inside,
filtered by their distance from the surface and spread by farthest-point sampling.

The default minimum clearance is 0.75 times the mean edge length. The solver uses
distance to the nearest centroid to estimate depth and rank candidates. For the
clearance test it measures the shortest distance to the triangles, including their
edges and vertices. A point next to a wall can be far from all nearby centroids.

A CHIEF row evaluates the representation formula inside the material. Near the
surface, the constant pressure approximation can distort that row and bias the
least-squares solution. In a bottle with a 4 mm wall and 6 mm elements, points too
close to the wall suppressed the Helmholtz resonance. If no candidate meets the
clearance, the solver uses the CBIE alone. For a body with thick and thin parts,
check that the remaining points cover the thick regions.

### Number and placement of interior points

Each CHIEF equation can remove at most one independent ambiguity in the surface
pressure. For a mode of multiplicity $g$, the interior equations must give $g$
independent constraints on its eigenspace. Even many points can miss a mode
if they all lie on a surface where that mode vanishes. For a sphere, a zero of
the spherical Bessel function $j_l$ has multiplicity $2l+1$.

The default placement rule estimates the depth of each candidate by its distance
to the nearest triangle centroid. Let $R$ be the largest such estimate in the
initial sample and $k_{\max}$ the wavenumber at the highest requested frequency.
The target number of points is

$$ N_c = \max\left(n, \left\lceil 0.25 (k_{\max} R)^2 \right\rceil\right). $$

The requested count $n$ defaults to 20. The coefficient 0.25 was fitted on two
spheres. The initial draw uses 60 candidates per requested point, with a minimum
of 200 candidates. If the target increases, the solver draws more candidates.
The surface clearance test can leave fewer than $N_c$ points.

Among the candidates that pass, the solver favours depths of at least 35% of
the largest remaining estimate. At high frequencies this threshold drops to
half a wavelength if that is smaller, so that modes concentrated near the surface
are sampled. If too few candidates meet the depth threshold, the solver draws
from the deepest available candidates that passed the clearance test.

For several thick regions joined by a narrow bridge, the depth of the largest
region alone can underestimate how many points are needed. Use `--chief_rule parts`
or `solve_table(..., chief_rule="parts")` to allocate points separately. Each
candidate moves to the centre of the deepest candidate ball containing it.
The ball radius is the estimated depth. Candidates reaching the same centre
form a part.

For part $p$, let $R_p$ be the depth at that centre and $V_p$ the volume
estimated by sampling. The allocation weight is

$$ a_p = 0.25 (k_{\max} R_p)^2 \frac{V_p}{(4\pi/3)R_p^3}. $$

Parts with $k_{\max} R_p < \pi/2$ receive zero weight. The target is the larger of
$n$ and the sum of the weights rounded up. The solver distributes that total
in proportion to the weights, using largest-remainder rounding. Each part has
its own depth threshold and candidate pool. No points are placed if all weights
vanish. See the [placement tests](validation.md#chief-points) for results on
spheres, cylinders, a head and torso, and two cubes joined by a bar.

### Frequency-dependent CHIEF weights

For a rigid scatterer, the irregular frequencies of the conventional boundary
integral equation are the interior Dirichlet eigenfrequencies of the solid.
A resonance of air in an open cavity can occur far below them. The two effects
can both produce sharp changes in pressure.

Let $L_x,L_y,L_z$ be the side lengths of the axis-aligned box enclosing the mesh.
The first Dirichlet frequency of this box is

$$ f_b = \frac{c}{2}\sqrt{L_x^{-2}+L_y^{-2}+L_z^{-2}}. $$

Extending a Dirichlet trial function by zero from the solid to the box preserves
its Rayleigh quotient. Minimizing over the larger domain can only decrease the
first eigenvalue. Thus $f_b$ is a lower bound for the continuous interior problem.

The optional `chief_band` rule uses the square boundary system through $f_0=f_b/2$.
Between $f_0$ and $1.5 f_0$, it multiplies both sides of every interior equation by
$w=\sin^2(\pi(f-f_0)/f_0)$. At and above $1.5 f_0$ the weight is one.
This gives zero slope at both ends. The transition interval is a numerical choice.
The bound does not certify the accuracy of a discrete mesh. Rotating the mesh can
change the enclosing box and hence the weights.

The direct solver and LSQR use the weighted system. GMRES solves the square system
and checks the unweighted interior residual where $w>0$ and points are available.
If automatic selection switches from GMRES to LSQR, LSQR uses the weight for that
frequency. Check `solver_krylov` for the method used at each completed frequency.

## Locally reacting surfaces

The normalized admittance of element l is βₗ(f) = ρc/Zₗ(f). Here ρ is the density of air,
c is the speed of sound and Z is pressure divided by particle velocity **into** the body
in Pa·s/m. With the outward normal and the time convention above, ∂p/∂n = +jkβₗp.
Rigid elements have βₗ = 0. Omitting both material inputs uses the rigid solver.

Replace M in the surface, CHIEF and field equations by M + V diag(d), where

    Vₘₗ = ∫_{Tₗ} G(xₘ, y) dS_y,     dₗ = jkβₗ = j2πfρ/Zₗ.

The coefficient multiplies the source column. Each row then sums contributions from all
materials. One material covering the entire body gives the same coefficient for every column.

The collocation diagonal includes both ½ and the single-layer self integral. For targets
within eight triangle radii of the centroid (radius measured to the farthest vertex), the
static 1/r integral is evaluated by edge integrals and the solid angle. The remainder uses
the triangle rule with the limit −jk for (exp(−jkr) − 1)/r at r = 0. More distant pairs use
the triangle rule for the full kernel.

Choose `formulation="chief"` with either `integration="analytic"` or `integration="near"`.
For impedance input, `backend="auto"` and `"numpy"` use the double-precision CPU path.
Explicit `backend="cupy"` supports single and double precision. The GPU direct solver
adds V diag(d) in place. Matrix-free kernels add each contribution before conjugation and
the preconditioner evaluates the selected single-layer entries on the GPU.
Burton–Miller currently supports only rigid bodies. For finite β the
single-layer term vanishes at DC. See [surface materials](usage.md#surface-materials)
for the input convention.

For a microphone on the surface, use the complete operator in the representation

    rep = p_inc − [M + V diag(d)] p,     p_mic ≈ (1 + Σ wₗ) rep − Σ wₗ pₗ.

The single layer is continuous across the surface. Only the double layer contributes
to the jump, so the weights below depend on geometry alone. In the adjoint solve the
row for the complete operator carries the same factor 1 + Σ wₗ.

When the lateral distance to a seam on a flat face is comparable to the evaluation
height h, the solid angles can differ substantially from their limits at h = 0.
With `resolve_seams=True`, the candidate radius is the larger of the contact tolerance
and √(hL), where L = √(2 area) for the closest triangle. If the nearby triangles lie in
one oriented plane, their solid angles at the evaluation point are normalized to sum
to one in the weights (S = ½). At noncoplanar edges the tangent-cone rule below still
applies. The receiver coordinates are unchanged.

## Discretization

Flat triangles, constant pressure per element, collocation at the element centroids (N unknowns).

**Integration.** The kernel is split into a static part and a frequency-dependent remainder,

    ∂G/∂n_y = ∂G0/∂n_y + ∂(G - G0)/∂n_y ,     G0 = 1 / (4π r).

* Static part, exactly: ∫_T ∂G0/∂n_y dS = -Ω/(4π), where Ω is the signed solid angle of triangle T seen from x
  (Van Oosterom & Strackee 1983, tan(Ω/2) = a·(b×c) / (abc + (a·b)c + (a·c)b + (b·c)a) with a, b, c the vectors from
  x to the vertices). This is the singular and near-singular part: neighboring elements at an edge, the two faces of
  a thin plate and a receiver just above the surface are integrated exactly.
* Radial derivative of the remainder: d/dr[(e^{-jkr} - 1)/(4π r)] = ((z - 1)e^z + 1)/(4π r²), z = -jkr, which tends to -k²/(8π) as
  r → 0 (a series is used for kr < 0.1). It is integrated with a symmetric 1-, 3- or 7-point triangle rule.
* The self term (x at the centroid of its own flat element) is zero.
* For a surface receiver, the dynamic double layer on each touching triangle
  tends to zero with the evaluation height. The solver uses this limit and
  retains the signed solid angle at the evaluation point. Sampling the remainder
  directly at a quadrature node would leave a finite contribution as the height
  tends to zero. The single layer for impedance boundaries is unchanged.

**Narrow gaps.** Let h be the signed distance from the target to the source
triangle's plane, positive on the side of its outward normal. The radial
derivative above is bounded, but the factor h/r in the double layer varies
rapidly across a triangle facing a nearby target. The default `analytic` rule
samples their product. With `--integration near`, the solver replaces the
quadrature of the leading term of M by its integral,

    −k² h / (8π) ∫_T dS/r.

The correction is exact for this term up to three triangle radii from the
centroid. The radius is the distance to the farthest vertex. Between three
and four radii the weight falls smoothly to zero. The remaining terms use
the selected triangle rule. Both solvers reuse the geometric coefficients
across frequencies. This correction leaves the pressure constant on each
element. Check [mesh refinement](usage.md#refining-a-closed-mesh) separately.

With `--integration centroid`, one sample at the triangle centroid represents the
entire kernel. The approximation loses accuracy when the source and target
separation is comparable to the element size. Surface receivers accept `analytic` and `near`.

**Receivers.** After solving for the element pressures p_j:

* *Field points* (outside the body): p(x) = p_inc(x) - (M p)(x), with the same integration.
* *Surface points* (microphones on the body): the microphone is projected onto the closest surface point x, on
  element j. Just outside the surface, the element under the point subtends a solid angle of -2π, so the
  representation returns ½ p_j + (the rest), whereas the exact field would give ½ p(x) + (the rest). The plain
  representation therefore equals ½ (p(x) + p_j) up to second-order terms; since p(x) - p_j is first order in the
  element size (the field varies across the element), it is only first-order accurate on the surface, like taking
  the element value itself. The corrected value

      p(x) ≈ 2 [p_inc(x) - (M p)(x)] - p_j

  removes the share ½ p_j of the element under the point, so that on a fixed mesh it equals the boundary value of the
  computed solution. On a rigid sphere it converged at second order (error ratio ≈ 4 when the element size is
  halved, examples/validation_sphere). It costs one extra row per microphone.
  In general the elements j touching x (one inside an element, several on an element edge or a vertex) subtend the
  fractions s_j of the full solid angle from just above x, S = Σ s_j, and the plain representation returns
  p(x) + Σ s_j (p_j − p(x)) up to second-order terms, so that

      p(x) ≈ ( [p_inc(x) − (M p)(x)] − Σ s_j p_j ) / (1 − S).

  1 − S is the free term of the boundary integral equation at edges and corners (Seybert et al. 1985). Inside an
  element, and on an edge or a vertex between elements of one flat face, S = ½ and this is the formula above. On an
  edge or a vertex of the body it is not: S = ¼ on a 90-degree convex edge and ⅛ at the vertex of a box, seen from
  1 nm above one face (the other faces are seen edge-on). The fractions are the limits for a vanishing height, from
  the tangent cone of each triangle at x (the whole plane, a half-plane or a sector, Van Oosterom & Strackee for the
  sector), so that a point inside an element gets exactly ½. `surface_receivers` returns them as weights
  w_j = s_j / (1 − S) and the solver evaluates (1 + Σ w_j) [p_inc − M p] − Σ w_j p_j; a single index per microphone
  means w = 1. Up to version 0.2.2 the weights were the solid angles normalized to 1 with the factor 2 kept, i.e.
  S = ½ assumed everywhere, which leaves half of the element-value error on edges and vertices of the body. At such
  points the field itself is singular (the pressure gradient grows like r^(−1/3) at a 90-degree edge), so no formula
  there is second order on uniform meshes. The evaluation point lies 1 nm along a direction that passes two tests:
  the point lies on none of the touching elements, and 0 < S < 1. The normal of the closest element is tried first.
  If it fails either test, as on a concave edge or vertex, where that point would lie on the neighbouring face (the
  other face extends along that normal), the normalized sum of the distinct normals of the touching elements is tried,
  into the open side. If that fails too, `surface_receivers` raises a ValueError (move the microphone off the edge). S
  is the interior solid-angle fraction of the tangent cone of the body at the point and does not depend on that
  direction (only its split into the s_j does): ¾ on a 90-degree concave edge, ⅜ where such an edge meets a flat face.
  Up to version 0.2.2 these points kept the normal of one face and the S of the convex case (¼), with no warning, and
  their values were off by more than the value itself (L-shaped block, docs/validation.md). On faceted curved surfaces
  the mesh edges and vertices are slightly convex (test sphere of 1,280 elements: S = 0.48-0.49 on edges, 0.46 at
  vertices), so microphones exactly on them changed from version 0.2.2 by at most 1.7 × 10⁻³ (1,280 elements) and
  2.9 × 10⁻⁴ (5,120) of the largest value, with the same error against the exact solution; microphones inside an
  element give identical tables. The formula holds in the limit of zero height above the element, and its error grows
  linearly with the height at which it is evaluated. Microphones are evaluated 1 nm above the surface (1 µm up to
  version 0.2.1), and their rows are computed from double-precision coordinates also in single precision (a nanometre
  is below the rounding of single-precision coordinates). On a sphere of 5,120 elements heights from 0.1 nm to 0.1 µm
  changed the error by at most 0.52 %, while at 0.1 and 1 mm the corrected value was 5-10 and 15-30 times less accurate
  than at 1 nm; on faces, edges and vertices of the test polyhedra the change grew in proportion to the height from
  10 nm to 0.1 mm, and the 1 nm value equalled the zero-height limit to 1.1 × 10⁻⁶.
* *Nearest centroid* (`--receivers snap`): each receiver takes the pressure of the
  element whose centroid is closest. The position error is first order in the element size.

**Linear algebra.** For every frequency: assemble ½I + M (N×N) and the CHIEF rows (N_c×N) into one matrix A (on the
GPU in one CUDA kernel, a thread per pair of target and element), then
* GPU: Householder QR in place (cuSOLVER geqrf). Q is never formed; it is applied to the few columns that need it
  (unmqr, in blocks of 256 reflectors);
* CPU: normal equations AᴴA x = Aᴴb in double precision, Cholesky. Rounding error cond(A)²·10⁻¹⁶ stays far below the
  error of the single-precision matrix for the moderate condition numbers of CHIEF-augmented systems. AᴴA is a
  Hermitian rank-k update (herk);
* without CHIEF: LU.

## Solves per receiver

The receiver values are linear in the surface solution x = A⁺b:

    y = c p_inc(receivers) + t x,

with t (R×N) the receiver rows: −M for field points (c = 1), −c M minus the jump weights w_j of the corrected
surface value for microphones on the surface (c = 1 + Σ w_j = 1/(1 − S), 2 on smooth points), the selected elements
in snap mode (c = 0). Solving x for every
plane-wave direction b costs O(N²) per direction. Instead, the transposed system is solved once for the R rows of t,

    W = t A⁺:   W = (Q [R⁻ᴴ tᴴ; 0])ᴴ with QR,   W = (A G⁻¹ tᴴ)ᴴ with G = AᴴA,   W = t A⁻¹ (conjugate-transposed LU solve),

and every direction then costs y = c p_inc + W b, O(R N). With CHIEF rows (m > N) Aᴴ wᴴ = tᴴ has infinitely many
solutions; W = t A⁺ is the minimum-norm one, the one in the range of A, which the QR and normal-equation formulas
above return and which LSQR started from zero converges to. Otani and Ise precomputed this receiver operator for HRTFs
from an explicit inverse, also with CHIEF points (2003), and later by a transposed solve of the square system (2006).
Unlike reciprocity, no source is modelled at the receiver. This is the adjoint, or transposed, solve: R solves per
frequency instead of D. It is chosen when there are fewer receivers than directions and the R×N rows fit the memory
budget (`adjoint="auto"`, `--solve_per auto`); field maps with many points are solved per direction. Both give the
same table up to rounding (validation.md#performance). Only receiver rows are stored.

### Mixed precision adjoint solves

For a rigid boundary with a square system, the direct solver can form A and t
in double precision and factor a single precision copy of A. It uses these LU
factors for the first estimate of W and for each correction ΔW. The residual
and the sum W + ΔW are computed in double precision.

    E = t − W A
    ΔW A = E

The stopping criterion is the largest Euclidean norm ratio ‖Eᵣ‖₂ / ‖tᵣ‖₂ over
receiver rows r, with denominator 1 for a zero row. A ratio at most 10⁻¹¹
accepts the solution. If the ratio stops decreasing, becomes nonfinite or
exceeds the tolerance after six corrections, the solver factors A again in
double precision. It also retries if the single precision factorization fails.

With active CHIEF rows, the GPU uses a single precision QR factorization of
the tall matrix A. The equation W A = t alone does not determine W uniquely.
The minimum-norm solution also satisfies Wᴴ = A Z for some Z. Starting with
Z = 0 and E = t, each step solves two triangular systems and updates W:

    Rᴴ Y = Eᴴ
    R ΔZ = Y
    Z ← Z + ΔZ
    W ← (A Z)ᴴ
    E ← t − W A

R is the triangular factor of the single precision copy. The products with A
use the original double precision matrix. The algorithm never forms Aᴴ A.
Rebuilding W from Z preserves the minimum-norm condition to the accuracy of
the product. The same residual and step limits apply. If refinement fails,
the GPU repeats the QR solve in double precision.

The row residual measures how closely W satisfies the discrete equations.
A poorly conditioned system can still give inaccurate pressures. Check
the pressures against a double precision solution and assess mesh convergence
separately.

## Iterative solver

`--solver iterative` (`solve_table(..., solver="iterative", tol=1e-5, maxiter=1000, krylov="auto")`) solves the
same discrete system without forming it. A = [½I + M; M_c] has m = N + N_c rows (N_c CHIEF points).

**Formulation.** Per direction x is the least-squares solution of A x = b. Per receiver the rows of W = t A⁺ are the
minimum-norm solutions of Aᴴ w_r = t_rᴴ (A has full column rank, so the system is consistent, and (t A⁺)ᴴ =
A (AᴴA)⁻¹ tᴴ lies in the range of A). Both are solved by LSQR (Paige & Saunders 1982), which needs only products
with A and Aᴴ. Without CHIEF rows, or by choice (below), the square CBIE C = ½I + M is solved by restarted GMRES
instead: C x = b per direction, Cᴴ w_r = t_rᴴ per receiver (restart length within `budget_mb`, 10 to 60). The k
right-hand sides of a solve (the R receiver rows, or a block of directions) iterate in lockstep so that each product
serves all of them; converged columns drop out of the products.

**Products on the fly.** Each product evaluates the entries again, exactly as the assembly does (solid angle,
1/3/7-point remainder, zero self term plus ½). The GPU computes A X with one thread per row and Aᴴ Y with
one thread per element. Each thread sums in chunks of 64 terms to limit rounding error. In single precision
with the default integration, CuPy compiles a kernel for each of 8, 9, 16 and 17 active columns on first use
and caches it. This lets 17 columns share one evaluation of each entry. Other configurations use passes of
up to 16 columns.

On the CPU, with Numba installed, each thread fills a tile of up to 64 rows (Aᴴ Y uses 64 conjugated columns)
with compiled code and multiplies it by BLAS. Without Numba, row tiles are assembled with NumPy,
multiplied and discarded. A product costs m N entry evaluations per pass plus m N k multiply-adds and
O((m + N) k) memory. Receivers per direction (p = p_inc − M p) are products too.

For impedance boundaries, the compiled CPU kernel shares distances and trigonometric
values between the two layers. At each frequency it caches the near entries of V for
nonrigid sources and inserts them in the tile before multiplication. Sparse storage
is proportional to the number of such pairs. The cache uses row order for A and
column order for Aᴴ. In the adjoint product the multiplier is conjugated with the
single-layer entry. The same boundary operator enters the CHIEF probe and receiver rows.

**Stopping rule.** GMRES stops on the true relative residual ‖b − C x‖ / ‖b‖ ≤ tol. With CHIEF rows the system is
inconsistent and ‖A x − b‖ levels off at the residual of the CHIEF
rows (10⁻⁵ to 10⁻³ of ‖b‖), so LSQR per direction stops on the normal-equation residual relative to its start,

    ‖Bᴴ r‖ / ‖Bᴴ b‖ ≤ tol,        r = b − B y,  B = A P⁻¹ (preconditioned, below);

The least-squares test in SciPy's `lsqr` compares ‖Bᴴ r‖ with atol ‖B‖ ‖r‖.
The two tests can stop at different iterations. The square CBIE
(no CHIEF points) and the solve per receiver are consistent and stop on ‖b − B y‖ / ‖b‖ ≤ tol. Both are LSQR's
recurrence estimates (no extra product). Single-precision products level the true residual off near 10⁻⁶: smaller
tolerances need `--precision double`.

**Pressure check.** A small normal-equation residual can hide error in a solution
component associated with a small singular value. With `check_pressure=True`,
the forward and adjoint solves use tolerances min(tol, 10⁻¹⁰) and min(tol, 10⁻⁸).
The file records both tolerances as `forward_tol` and `adjoint_tol`.
For each frequency the solver compares the complex pressures at storage precision
and takes the maximum over all microphones and directions,

    |p_forward − p_adjoint| / (10⁻⁵ + 10⁻³ |p_adjoint|).

Both solves must converge and the maximum must be at most one. The absolute
term limits the effect of a near-zero pressure. The table keeps the result
selected by `adjoint`. Both solves can share an error in the operator or mesh.

**Preconditioner.** Right preconditioning by an incomplete LU of the near-field matrix S, S_ij = A_ij for elements
whose centroids are closer than 2 mean edges (about 35 per row) and S_ii = ½ + V_ii d_i
(½ for rigid elements). LSQR runs on A P⁻¹ with x = P⁻¹ y per
direction, on P⁻ᴴ Aᴴ w = P⁻ᴴ tᴴ per receiver (same solutions as Aᴴ w = tᴴ, so LSQR from zero still returns the
minimum-norm one). Only the near pairs are evaluated; the factorization is SuperLU's `spilu` on the CPU (drop
tolerance 10⁻³, fill factor 1, minimum-degree ordering of S + Sᵀ: factors about as large as S), and each
application moves the k columns to the CPU and back. It cut the iterations by 20-45 % on the gallery star and
changes nothing on a rigid sphere. Jacobi scaling would do nothing on a rigid body.

**Cost.** Per frequency, with n_it iterations and s = 1 (single) or 2 (double precision):

| | |
|---|---|
| time | setup O(N) + n_it × 2 × (m N entry evaluations + m N k multiply-adds + a preconditioner solve O(35 N k)) |
| GPU memory | 16 (3m + 5N) k + 16 s (m + N + R) k bytes (Krylov vectors in double precision, product buffers) + 8 s R (N + m) (receiver rows and W) + the directions evaluated at once (their W b inputs limited by `budget_mb`; with the temporaries of the incident fields about three times that for plane waves); no N² term |
| RAM | near-field matrix and factors, about 2 kB per 38 entries before factorization |

For a locally refined mesh, the number of neighbours can vary widely. The command
line counts the diagonal and both orientations of each near pair. The estimate
uses that count for setup, triangular solves and storage. The size of the factors
also depends on fill during factorization.

**Iterations.** They grow with ka (a = half the largest dimension) and near interior resonances; `estimate_cost` and
the dry run assume 12 + 3 ka per solve at tol = 10⁻⁵ (proportional to log(1/tol)), which fits the gallery star and
overestimates a sphere about twice. The real count depends on the body; `estimate_cost(..., iterations=n)` takes a
count known from an earlier table of the same body (`solver_iterations`), and the estimate of the total time is then
within −26 % to +1 % on the runs it was fitted to and −24 % to −10 % on other runs
(validation.md#accuracy-of-the-resource-estimate). Thin walls make LSQR slow: it follows
the spread of the singular values of A, which nearly coincident faces widen, whereas GMRES follows the eigenvalues of
the second-kind operator. On the gallery (examples/benchmark/thin_walls.json) LSQR took 70-714 iterations on the boat,
94-902 on the mug and 90-376 on the bell, alike with 0, 20 or 60 CHIEF points and with an exact LU of S; GMRES on the
square CBIE took 14-41, 19-54 and 21-41 at the frequencies the check below accepts (two products per LSQR iteration,
one per GMRES iteration).

**Krylov method.** GMRES solves the square CBIE without the CHIEF rows, so close to an interior resonance of the
body it returns the contaminated CBIE solution. `krylov="auto"` (default) therefore uses

* GMRES when there are no CHIEF points (the same CBIE alone as the direct solver);
* GMRES with the CHIEF rows as a check when the body has thin walls, i.e. at least 25 % of the elements have a
  near-field partner (closer than 2 mean edges) facing the other way behind them (star 8 %, boat 35 %, mug 83 %,
  bell 92 %, bottle and pipe 97-98 %, convex bodies 0): a probe field of four plane waves is solved first, and when
  its solution misses the CHIEF rows by ρ = ‖M_c x − b_c‖ / ‖b_c‖ > 2 × 10⁻³, or needs more than 200 iterations,
  that frequency is solved by LSQR;
* LSQR otherwise.

A table from the GMRES branch is the CBIE solution, not the CHIEF least-squares one. At the frequencies the check
accepted, the two differed by at most 6 × 10⁻⁴ of the largest value on the gallery bodies (usually 10⁻⁵ to 10⁻⁴),
below the discretization error of these meshes; at the rejected ones by up to 2.7 × 10⁻² (boat), and 3.6 × 10⁻² on
a sphere at ka = π. That difference was 0.01 to 5 times ρ, so the threshold is empirical. The probe is one excitation:
near interior resonances of a box with a thin plate and of the boat, the worst of 16 plane waves missed the CHIEF
solution by 0.5 to 14 times ρ. In forced-GMRES runs at 70 frequencies near and away from these resonances the ρ
criterion passed at 3, all far from the resonances, where every direction was within 8.3 × 10⁻⁵ of the direct CHIEF
table, and failed at the other 67. Whether the probe converged was not recorded in these runs. This supports the
criterion as a conservative filter on these cases; it is not a certificate for other right-hand sides.
On the boat the check rejected 5 kHz and every frequency from 6 to 9.5 kHz, where `auto` fell back to LSQR, and LSQR
remains slow there; no preconditioner tried (near-field ILU or exact LU, wider near field) helped there. `krylov="lsqr"` always gives the CHIEF least-squares table,
`krylov="gmres"` always the CBIE one. The table stores, per frequency, the method, iterations, final residual
estimate, products, convergence and probe residual (`solver_krylov`, `solver_iterations`, `solver_residual`,
`solver_products`, `solver_converged`, `solver_chief_residual`).

#### Mixed precision GMRES

With `--solver iterative --precision mixed`, the matrix product in an Arnoldi
step uses single precision geometry and complex values. The near correction,
preconditioner, orthogonalization and solution update use double precision.
The CHIEF probe and any LSQR solve also use double precision.

For each right-hand side, a restart cycle aims to reduce the relative residual
to the larger of `tol` and one ten-thousandth of its value at the start of the
cycle. The solver then recomputes the residual with the double precision
operator. It discards updates that fail to reduce the residual or produce a
nonfinite norm. If any column fails to halve its residual, all remaining
steps in this block use double precision. The iteration limit still applies.
Only the recomputed residual determines convergence.

**Direct or iterative.** The direct solver pays one O(N³) factorization and 8 N² bytes, after which receivers and
directions are cheap; while the matrix fits it is usually as fast or faster, and it gives the CHIEF least-squares
table at every frequency. The iterative solver needs no N² memory and reaches far larger meshes, but each product still
costs O(N²) (no fast multipole method), and solving per direction repeats the iterations for every block of
directions. Burton-Miller is not supported: its hypersingular kernel has no fused product kernel and would cost
several times more per product.

## Burton-Miller (experimental option)

`--formulation burton-miller` (`solve_table(..., formulation="burton-miller")`) replaces CHIEF by the
Burton-Miller combination of the CBIE with the normal-derivative equation N p = ∂p_inc/∂n,

    (½ I + M) p + α N p = p_inc + α ∂p_inc/∂n,        α = -j/k,        (N p)(x) = ∂/∂n_x (M p)(x),

which is uniquely solvable at every frequency without interior points (square system, LU). With constant elements
the hypersingular operator N is collocated at the centroids:

* static part, exactly: ∂/∂n_x [Ω_j(x)/4π] = n_x·∇Ω_j(x)/4π. The gradient of the solid angle of a triangle is a sum
  over its edges, (u₁×u₂)(|u₁|+|u₂|) / (|u₁||u₂|(|u₁||u₂| + u₁·u₂)) with u the vectors from x to the edge ends (the
  Biot-Savart field of the edge loop). It is continuous across the element, so the self term is the finite-part
  value directly. Near an edge the denominator is evaluated as |u₁×u₂|² / (|u₁||u₂| - u₁·u₂) to stay accurate in
  single precision on sliver triangles;
* dynamic part: ∫ [B (n_x·n_y) - A (R·n_x)(R·n_y)/r²] dS with B = f/(4πr³), A = (3f - z²e^z)/(4πr³),
  f = (z-1)e^z + 1, z = -jkr, 7-point rule. Both A and B behave like -k²/(8πr); on the element itself the 1/r part
  is integrated analytically (∫ dS/r from the centroid, a sum over the edges) and the bounded rest numerically.

Comparison with the default on the gallery, both against bempp-cl
(examples/crosscheck_bempp/formulations.py, results_formulations.json):

| | default (CBIE + CHIEF; CBIE alone for the bottle and the pipe, which have no room for CHIEF points) | Burton-Miller |
|---|---|---|
| field on the slices, median difference | 0.010-0.42 % | 0.011-0.46 % |
| thick bodies (star, boat) | reference | comparable |
| thin walls (mug, pipe), 95th percentile | 2.8 %, 0.30 % | 3.6 %, 1.1 % |
| wine bottle resonance (bempp-cl: 145.35 Hz, half width 0.063 Hz, 61.4 dB) | 144.66 Hz, 0.061 Hz, 61.6 dB | 144.90 Hz, 0.166 Hz, 52.9 dB |
| elbow pipe resonance (bempp-cl: 1448.0 Hz) | 1447.0 Hz | 1442.3 Hz |
| relative solve time (GPU) | 1 | 2.5-7 |

Away from resonances both agree with bempp-cl to the same level. At the sharp Helmholtz resonance of the bottle the
Burton-Miller option (constant elements, collocation) introduces artificial damping (2.7 times the width, 8.6 dB less
at the peak); bempp-cl uses Burton-Miller with piecewise-linear elements and Galerkin discretization and does not
show it. Which ingredient causes the damping was not isolated. CBIE + CHIEF therefore remains the default.
Burton-Miller is kept for thick bodies at high ka, where CHIEF points may fall on nodal surfaces of an interior
mode: if CHIEF results look suspicious at some frequencies, solving with both formulations is a quick check.

## Accuracy guidelines

* Element size ≤ λ/6 for every element, measured by its longest edge. The report prints the resulting frequency
  limit, the 95th percentile and how many elements are larger at the highest frequency: a mean edge below λ/6 can
  hide a few large triangles, which CAD exports often have. The [validation cases](validation.md) show nearly
  second-order convergence on the sphere and order 1.3 on the box at ka = 2 under uniform refinement.
* Use closed, consistently oriented surfaces. For [hollow bodies](usage.md#hollow-bodies),
  keep walls facing the exterior air, including those inside open cavities. To merge overlapping
  CAD parts, use [voxel union](usage.md#preparing-cad). Features near the grid spacing can disappear.
* Check narrow ports at a finer pitch. For a single connected, closed and consistently wound input
  without added solid points, the preparation tool compares the number of through holes where both
  surfaces admit that count. It also samples one voxel in each of the eight largest regions filled
  by the grid. These checks can miss changes in passage width or connectivity. Use `--air_point`
  to check specific locations, including in assemblies. A point in air alone cannot establish
  that both ends of a duct are open.
* [Straight passage checks](usage.md#checking-straight-passages) use nearly convex inner rims
  on parallel planar faces. The rims must align and share a connected wall. Curved ducts,
  branches, sloping entrances and large changes of section can go undetected. An empty report
  gives no evidence that a cavity is sealed.
* The reported fraction counts sampled lines through the original opening that remain clear
  after voxelization. Each line extends one pitch beyond both rims. A shifted or curved path
  can still carry sound when none of these lines remains clear. Compare sections and microphone
  responses before choosing a pitch.
* For a port already present in a closed STL, [refine the walls](usage.md#refining-a-closed-mesh)
  around the mouth and along the passage. Check the response at each microphone as you reduce
  the local edge limit, then reduce the global limit separately. Compare complex pressures at
  the same frequencies and sample the peak more finely to detect a shift in resonance.
* The [gap and wall search](usage.md#finding-gaps-and-thin-walls) samples each original
  triangle at its centroid. The outward normal probes air and the inward normal probes
  solid material. The first surface hit must face the starting triangle to within 30°
  of opposite normals. Use disjoint, outward-oriented shells without enclosed surfaces.
  A narrow feature between samples or an oblique wall can be missed. Inspect the mesh
  and add refinement centres where needed. A detected gap may be a recess or the space
  between bodies. The sample count does not measure the number of ports.
* [Frequency and width limits](usage.md#sizing-edges-by-frequency-and-width) are starting
  points for a convergence check. The global limit is the smaller of the requested edge
  length and `c / (6 f_max)` when both are given. For a sampled width `w` and a requested
  ratio `n`, the local limit at distance `d` from an endpoint is
  `w/n + 0.7 max(d - radius, 0)`. At each edge midpoint the smallest applicable limit
  wins. A wavelength can be much larger than a resonant cavity. Tighten the global
  limit independently of the port limit and compare microphone responses.
* Thin plates: with exact static integration a plate thinner than the elements is no longer singular, but the CBIE
  of a body of vanishing thickness becomes ill-conditioned; check with two meshes.
* Sharp resonances: single precision (the default) loses accuracy where the response peaks strongly, because small
  rounding errors in the matrix are amplified there. Use `--precision double` near such peaks (twice the matrix
  memory).
* Microphones within about one element of an edge are not accurate with any of the three evaluations; at a re-entrant
  corner the correction brings no gain over the element value, and where a re-entrant edge ends on a face the accuracy
  is not resolved.
* The default CHIEF count follows the depth of one part: bodies with several thick parts of similar size (two, three
  or six equal blocks in the tests) need `--chief_rule parts` or more points.

### Comparing pressure tables

For each microphone, frequency and elevation, let $p$ and $q$ contain the complex
pressures over $D$ azimuth samples, with $q$ from the second table. The relative
difference is $100\|p-q\|_2/\|q\|_2$ percent. If the reference is weak, also check
`incident_rms_pct`, which is $100\|p-q\|_2/\sqrt{D}$ for unit incident pressure.
`peak_azimuth_deg` locates the largest absolute complex difference.

Level differences are the absolute values of $20\log_{10}(|p|/|q|)$ in dB.
Phase differences are the absolute angles of $p\overline{q}$ in degrees, wrapped
to at most 180 degrees. The report gives the 95th percentile and maximum of each.
A zero in either table excludes that pair from both statistics, increments `nulls`
and prevents the group from passing the requested limits. Near a null these
statistics can be large even for a small absolute change in pressure.

### Refinement by frequency

For a fixed microphone and elevation, write $a,b,c$ for the pressure vectors
on three meshes in order of increasing triangle count. In
`refine_frequencies`, all three pairs must meet the limits. The relative
pressure difference uses the finer mesh as the denominator. The level and
phase tests use the maximum over directions to retain isolated discrepancies.

The final comparison allows for a further change as large as the last one.
For complex pressures, let $d=\|b-c\|_2/\|c\|_2$. If $d\geq1$, continue refining.
Otherwise the triangle inequality gives a margin test in percent,

$$
100\,\frac{\|a-c\|_2/\|c\|_2+d}{1-d}.
$$

For level and phase, add the maxima for $a,c$ and $b,c$, capping the phase
sum at 180 degrees. Apply the same limits to these three values. Exact nulls
leave the comparison unresolved. If an independent reference is supplied,
compare $c$ directly with that reference as well.

The observed change $d$ need not bound the next change. Splitting the triangles
of a faceted STL cannot recover the curvature of the original surface. For
curved parts, repeat the comparison with meshes made from the STEP solid.
A local refinement checks only the effect of varying the mesh in that region.
Check the rest of the surface separately.

## Memory and time

Dense matrices: memory ~ N² × 8 bytes on the GPU (A, factorized in place), ~ N² × 40 bytes on the CPU (A in single, A
and AᴴA in double). Time per frequency grows as N³ (factorization) + R·N·D for R receivers and D directions (N²·D when
solving per direction). Memory for N elements with CHIEF points (single precision): GPU about 0.7 GB + 8 bytes × N²,
CPU about 0.5 GB + 40 bytes × N², or the block of directions if that is larger (below); Burton-Miller needs 8
bytes × N² more on the GPU (`estimate_cost`, validation.md#performance). 24,300 elements take 5.1 GB.

The solve per receiver has two phases that never hold their arrays at the same time: the matrix phase (the system
matrix 8 M N bytes for M = N + N_c rows, the QR workspace, the receiver rows) and the direction phase (W, R × M, and
the incident fields of a block of B = `doa_chunk` directions with their temporaries). `solve_table` frees the
factorization, and on the GPU returns it to the device, before the directions; otherwise CuPy's memory pool keeps the
matrix block, which the fields can reuse only in pieces that fit, and the two phases partly add up. The peak is
therefore the larger phase. The fields take about 24 bytes × N B for plane waves in single precision and about
104 bytes × N B for point sources, whose differences, distances and phases are computed in double precision so that
r − r₀ keeps its digits for distant sources (88 bytes of arrays, the rest pieces of the pool). The direction phase
of point sources exceeds the matrix phase when 104 B > 8 M, i.e. for blocks of more than about N / 13 sources:
`--doa_chunk` sets that block and does not change the table. Solving per direction keeps the factorization, the
right-hand sides and the fields together, so they add up.

Point sources also cost time that grows with N D: their fields (in double precision, at every frequency) and, once
per table, a ray cast per source against the triangles that checks that no source lies inside the body. With many
sources and few elements these dominate (validation.md#accuracy-of-the-resource-estimate).

The iterative solver (above) needs no N² memory but still O(N²) time per product. Large
bodies at high frequencies need fast multipole methods (e.g. NumCalc in Mesh2HRTF), which this package does not
implement; with the solves per receiver, such a method would also need only R solves per frequency.

## References

* H. A. Schenck, "Improved integral formulation for acoustic radiation problems", J. Acoust. Soc. Am. 44(1), 1968.
* C. C. Paige, M. A. Saunders, "LSQR: an algorithm for sparse linear equations and sparse least squares", ACM
  Trans. Math. Softw. 8(1), 1982.
* A. Van Oosterom, J. Strackee, "The solid angle of a plane triangle", IEEE Trans. Biomed. Eng. 30(2), 1983.
* D. A. Dunavant, "High degree efficient symmetrical Gaussian quadrature rules for the triangle",
  Int. J. Numer. Meth. Eng. 21, 1985.
* A. F. Seybert, B. Soenarko, F. J. Rizzo, D. J. Shippy, "An advanced computational method for radiation and
  scattering of acoustic waves in three dimensions", J. Acoust. Soc. Am. 77(2), 1985.
* M. Otani, S. Ise, "A fast calculation method of the head-related transfer functions for multiple source points based
  on the boundary element method", Acoust. Sci. Technol. 24(5), 2003.
* M. Otani, S. Ise, "Fast calculation system specialized for head-related transfer function based on boundary element
  method", J. Acoust. Soc. Am. 119(5), 2006.
* C. Ericson, *Real-Time Collision Detection*, 2005 (closest point on a triangle).
* J. H. DiBiase, "A high-accuracy, low-latency technique for talker localization in reverberant environments using
  microphone arrays", PhD thesis, Brown University, 2000 (SRP-PHAT).
