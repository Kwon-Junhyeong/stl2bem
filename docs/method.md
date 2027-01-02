# Method

stl2bem solves for the pressure on a closed boundary and evaluates the total
pressure at each microphone. The [receiver correction](#discretization)
accounts for a microphone placed on a face, edge or vertex. For a small array
and many source directions, [one solve per receiver](#solves-per-receiver)
can reduce the cost at each frequency.

See the [usage guide](usage.md) for inputs and [validation](validation.md)
for comparisons with exact solutions and measurements.

## Problem

Let **d** be a unit vector from the phase origin toward the source.
The scalar product dᵀx projects x onto this direction.
With time dependence exp(+jωt) and wavenumber k = ω/c, the incident
plane wave and the free-space Green function are

    p_inc(x) = exp(+j k dᵀx),
    G(x, y) = exp(−j k r) / (4π r),        r = |x − y|.

The total pressure p = p_inc + p_scat satisfies the Helmholtz equation
outside the body away from the source. The scattered field p_scat satisfies
the Sommerfeld radiation condition. On a rigid surface S, ∂p/∂n = 0 with
the normal pointing out of the body. For a [locally reacting surface](#locally-reacting-surfaces)
the boundary condition depends on the material.

**Microphone response.** A plane wave in free space has relative delay
τ_m = −dᵀx_m/c at microphone m. Its free-field transfer function is
exp(−jωτ_m). With the body present, the table stores

    H_m(ω) = [p_inc(x_m) + p_scat(x_m)] / p_inc(0).

The incident pressure at the phase origin is normalized to one. If S(ω) is
the incident spectrum there, the microphone spectrum is S(ω) H_m(ω) for
an FFT with kernel exp(−jωt). Multiply directly without conjugation.
[Microphone coordinates](usage.md#microphone-coordinates) describes the
choice of phase origin.

**Point sources.** For a monopole at **s**, normalization by the incident
pressure at the origin gives

    p_inc(x) = (r0 / r) exp(−j k (r − r0)),        r = |x − s|,  r0 = |s|.

As r0 grows, r − r0 approaches −dᵀx for d = s/r0 and r0/r approaches one.
The result tends to the plane wave above. The CLI reports the Fraunhofer
distance 2D²/λ using the largest body dimension D as a guide. At shorter
distances the wavefront curvature and the 1/r amplitude variation can
both affect the array. Place sources in exterior air and refine the mesh
where the incident field varies rapidly. Even at 0 Hz the point-source
field varies across the surface, so the solver computes the static
scattered field. At 0 Hz a plane wave gives a uniform response of one
in free space and two above a rigid reflecting plane.

### Rigid sphere reference solution

For a plane wave travelling along **u**, let γ be the angle between **u** and the
receiver radius vector. In the exp(−jωt) convention the pressure at radius r ≥ a is

    p(r, γ) = Σₙ (2n + 1) jⁿ [jₙ(kr) − jₙ′(ka) hₙ(kr) / hₙ′(ka)] Pₙ(cos γ).

Here jₙ and hₙ are the spherical Bessel and first-kind Hankel functions.
At r = a the Wronskian reduces the bracket to j / [(ka)² hₙ′(ka)].
The solver convention uses the complex conjugate of this series with **u** = −**d**.

For a rigid sphere, the solver uses ratios of successive outgoing Hankel
functions. At small ka this avoids forming individual terms that can
overflow at high orders. At zero frequency the plane-wave response is one.

## Boundary integral equations

Define the double-layer operator by

    (M p)(x) = −∫_S p(y) ∂G(x, y)/∂n_y dS_y.

For a rigid body, the Kirchhoff-Helmholtz representation gives the
following equations.

| where x is | equation |
|---|---|
| outside the body | p(x) = p_inc(x) - (M p)(x) |
| on the surface (smooth point) | ½ p(x) + (M p)(x) = p_inc(x)   (CBIE) |
| inside the body | 0 = p_inc(x) - (M p)(x) |

The conventional boundary integral equation (CBIE) loses uniqueness at
the interior Dirichlet eigenfrequencies, also called irregular frequencies.
For a sphere of radius a these are the zeros of j_n(ka), starting at ka = π.
**CHIEF** adds equations at interior points and solves the resulting
overdetermined system by least squares.
Candidate points are sampled uniformly in the bounding box. For separated
closed shells, the solver uses individual boxes if their combined volume is
less than half that of the full box. It selects a box in proportion to its
volume and accepts points in overlaps only from the first box covering them.
This preserves a uniform sampling density. Small components can still
receive few candidates. Three rays from each
point test whether the number of surface crossings is odd. Rays that meet a triangle
edge or vertex are excluded. A tied vote is resolved by the parity of the winding
number. The solver filters interior candidates by distance from the surface and
spreads the selected points by farthest-point sampling.

User-supplied CHIEF points must lie strictly inside the body, including after
rounding to the solver precision. The clearance rule below applies to automatic
selection.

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

### Rigid reflecting plane

For a plane at z = h, let R map (x, y, z) to (x, y, 2h − z). Reflection
preserves the sign of pressure on a rigid plane. In the equations above,
use the incident field and boundary operator

    b(x) = p_inc(x) + p_inc(Rx),
    (M_h p)(x) = (M p)(x) + (M p)(Rx).

The sum has zero normal derivative at the plane. The pressure reference is
the incoming wave at the origin, before reflection. For a source direction
with vertical component d_z, reflecting the direction introduces the factor
exp(+2j k h d_z). Omitting it would place the plane at the phase origin.

The boundary, interior and microphone rows all include the image term.
Only the physical surface has a jump at a boundary microphone. The image
contribution is evaluated after the correction on the touching triangles.
The physical surface pressure is the unknown in both terms. Solving this
system includes repeated reflections without meshing the plane or adding
unknowns on a second body. See [the input limits](usage.md#reflection-from-a-rigid-plane).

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
in Pa s/m. With the outward normal and the time convention above, ∂p/∂n = +jkβₗp.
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

Choose `formulation="chief"` with `integration="auto"`, `"analytic"` or `"near"`.
For impedance input, `backend="auto"` and `"numpy"` use the double-precision CPU path.
Explicit `backend="cupy"` supports single and double precision. The GPU direct solver
adds V diag(d) in place. Matrix-free kernels add each contribution before conjugation and
the preconditioner evaluates the selected single-layer entries on the GPU.
Burton-Miller supports only rigid bodies. For finite β the
single-layer term vanishes at DC. See [surface materials](usage.md#surface-materials)
for the input convention.

For a microphone on the surface, use the complete operator in the representation

    rep = p_inc − [M + V diag(d)] p,     p_mic ≈ (1 + Σ wₗ) rep − Σ wₗ pₗ.

The single layer is continuous across the surface. Only the double layer contributes
to the jump, so the weights below depend on geometry alone. In the adjoint solve the
row for the complete operator carries the same factor 1 + Σ wₗ.

When the lateral distance to a seam on a flat face is comparable to the evaluation
height h, the solid angles can differ substantially from their limits at h = 0.
By default the correction follows shared edges across the flat face. The search
radius is the larger of the contact tolerance and √(hL), where L = √(2 area) for
the closest triangle. A small tilt from STL rounding is allowed if the change
in height across this radius is at most h and the difference in unit normals
is at most √ε, where ε is single precision machine epsilon. The solid angles
at the evaluation point give weights that sum to one (S = ½). A nearby side
wall does not contribute to this average. At a sharp edge the tangent cone
determines S. Use `resolve_seams=False` to include only touching triangles.

For a binary STL, the input microphone coordinates are also compared with
the vertices in the original file units. Each stored coordinate represents
an interval bounded by the midpoints to its two neighbours in single precision.
An edge matches if a single interpolation fraction places the input inside all
three interpolated intervals. The correction uses all elements incident on a
matched vertex or a uniquely identified edge. After subdivision the test
uses the original STL triangle containing the nearest child. New vertices
and edges use mesh coordinates.

## Discretization

Each of the N flat triangles carries one unknown constant pressure.
The boundary equation is enforced at the centroid of each triangle.

**Integration.** Split the kernel into a static part and a frequency-dependent remainder.

    ∂G/∂n_y = ∂G0/∂n_y + ∂(G - G0)/∂n_y ,     G0 = 1 / (4π r).

* The static integral ∫_T ∂G0/∂n_y dS equals -Ω/(4π), where Ω is the signed solid angle
  of triangle T seen from x. Let a, b and c point from x to the vertices and let A, B and C
  be their lengths. Then tan(Ω/2) = aᵀ(b×c) / (ABC + (aᵀb)C + (aᵀc)B + (bᵀc)A).
  This gives the exact static contribution for adjacent elements, opposite faces of a thin
  plate and receivers just above the surface.
* The radial derivative of the remainder is ((z − 1)e^z + 1)/(4π r²), with
  z = −jkr. It tends to −k²/(8π) as r → 0. The solver uses a series for
  kr < 0.1 and a symmetric one-, three- or seven-point triangle rule.
* The self term (x at the centroid of its own flat element) is zero.
* For a surface receiver, the dynamic double layer on each touching triangle
  tends to zero with the evaluation height. The solver uses this limit and
  retains the signed solid angle at the evaluation point. Sampling the remainder
  directly at a quadrature node would leave a finite contribution as the height
  tends to zero. The single layer for impedance boundaries is unchanged.

**Narrow gaps.** Let h be the signed distance from the target to the source
triangle's plane, positive on the side of its outward normal. The radial
derivative above is bounded, but the factor h/r in the double layer varies
rapidly across a triangle facing a nearby target. The `analytic` rule
samples their product. With `--integration near`, the solver replaces the
quadrature of the leading term of M by its integral,

    −k² h / (8π) ∫_T dS/r.

The correction is exact for this term up to three triangle radii from the
centroid. The radius is the distance to the farthest vertex. Between three
and four radii the weight falls smoothly to zero. The remaining terms use
the selected triangle rule. Both solvers reuse the geometric coefficients
across frequencies. This correction leaves the pressure constant on each
element. Check [mesh refinement](usage.md#refining-a-closed-mesh) separately.

The default `--integration auto` checks for opposing faces once per mesh.
For each triangle of area S, the solver looks for another centroid within
√(2S)/16 of the triangle with a normal pointing within 30 degrees of the
opposite direction. It measures distance to the triangle itself, including
its edges. For the conventional equation, at least 1% of the triangles
in one component must meet this test to select `near` for the whole sweep.
With a rigid plane, a gap smaller than half the longest edge of any
triangle also selects `near`. The gap for each triangle is the height of
its lowest vertex above the plane.

For Burton-Miller, a single opposing pair suffices. The solver also checks
tilted edges. Within the same distance limit it accepts any angle if the distance
is less than a quarter of the shortest altitude of the triangle containing
the target centroid. The default elsewhere is `analytic`. Choosing `near`
explicitly keeps the rule fixed when comparing meshes.

With `--integration centroid`, one sample at the triangle centroid represents the
entire kernel. The approximation loses accuracy when the source and target
separation is comparable to the element size. Surface receivers accept `auto`, `analytic` and `near`.

**Receivers.** For a microphone in exterior air, evaluate the total
pressure from the element pressures using the same integration rule.
For a rigid boundary the representation is

    rep(x) = p_inc(x) − (M p)(x).

For [impedance boundaries](#locally-reacting-surfaces), include the
single layer in this expression. A flush microphone requires an additional
correction because the double layer jumps at the surface.

Project the microphone onto the closest surface point x. Inside a triangle j,
the triangle subtends a solid angle of −2π in the limit from the exterior.
Using the element pressure p_j in the representation contributes half of
p_j at this point. Replacing this contribution with half of the local
pressure leads to the corrected value

    p_mic ≈ 2 rep(x⁺) − p_j.

At an edge or vertex, let s_j be the solid-angle fractions of the touching
triangles and S their sum. Removing the element contributions gives

    p_mic ≈ [rep(x⁺) − Σ s_j p_j] / (1 − S).

The interior solid angle of the body's tangent cone determines S. It is
½ on a flat face, ¼ at a right-angled convex edge, ⅛ at a box vertex and
¾ at a right-angled concave edge. The split between triangles uses their
signed solid angles at the evaluation point x⁺. On a flat face the
[seam correction](#locally-reacting-surfaces) can also include nearby triangles.
`surface_receivers` returns weights w_j = s_j / (1 − S), so each microphone
requires one additional row,

    p_mic ≈ (1 + Σ w_j) rep(x⁺) − Σ w_j p_j.

The evaluation point is normally 1 nm outside the surface. The solver
tries the nearest triangle normal first, then the normalized sum of
distinct incident normals if needed. The point must clear the touching
triangles and the solid-angle sum must lie strictly between zero and one.
If placement fails, check the input using [`inspect_microphones`](usage.md#microphone-coordinates)
and choose a point on the intended face. The solver uses double precision
for the receiver coordinates even in a single precision solve.

The [surface comparison on a sphere](validation.md#pressure-on-and-around-a-01-m-sphere)
and [box tests](validation.md#microphones-on-edges-and-vertices) illustrate
how the correction behaves on smooth surfaces and at corners.
The optional `--receivers snap` mode assigns the nearest unused triangle
center in microphone order and returns its element pressure. The assigned
positions can change when the mesh or channel order changes.

**Linear algebra.** Let B denote the square boundary matrix and D the
weighted CHIEF rows. Without CHIEF the direct solver uses LU. With CHIEF
the GPU normally factors A = [B; D] by Householder QR in place. It applies the
reflectors to the required columns in blocks of 256 without storing Q.

For at least 512 elements and at most one CHIEF row per 16 elements
(up to 64 rows), the CPU factors B in place. It solves U B = D and
forms H = I + U Uᴴ. For boundary and interior data b and g, the
least-squares solution satisfies B x = b + Uᴴ H⁻¹ (g − U b). For a
receiver row t, set w B = t and y H = w Uᴴ. The corresponding row of
t A⁺ is [w − y U, y].

Near an interior resonance B alone may be singular. A large U can also
cause cancellation in w − y U. The CPU rebuilds A and uses column-pivoted
QR if LU fails or the estimated reciprocal condition number of B in
the 1-norm is at most 64 √ε (1 + ‖U‖<sub>F</sub>²). Here ε is double
precision machine epsilon and the subscript F denotes the Frobenius norm.
This threshold is a heuristic. For a single precision input the CPU
reassembles A from the original geometry in double precision. The incident
fields and receiver rows keep their requested precision.

For plane waves incident on a rigid body, the GPU can also use the row
formula above in double precision. This applies to direct receiver solves
with at least 1,024 elements, 1 to 32 CHIEF rows, at most 16 receivers
and analytic or near integration with one or three dynamic quadrature points.

Let T contain the receiver rows and W the computed rows of T A⁺. The GPU
reassembles B in its original storage and checks both W A = T and A Z = Wᴴ.
The second check tests whether the conjugate transpose of each row lies in
the range of A, as required for the minimum-norm solution. The residual
limits are 10⁻¹¹ times the corresponding row norms of T and W. These checks,
pivot sizes, solution norms and four fixed random right-hand sides screen
for numerical failure. They give no bound on the pressure error. If a check
fails, the GPU repeats the solve with QR.

For other sizes the CPU forms the upper triangle of G = AᴴA in double
precision and tries Cholesky factorization. The condition number of G in
the Euclidean norm is the square of that of A. If Cholesky fails or the
estimated reciprocal condition number of G in the 1-norm is at most √ε,
the solver switches to column-pivoted QR of A.
For A P = Q R, it permutes the receiver rows to t P and undoes the
permutation on the forward solution.

With Numba on the CPU, systems of at least 1,024 elements can use column
assembly when the coordinates and matrix entries have matching precision.
A worker holds the source triangle fixed and evaluates consecutive target
centroids. For Burton-Miller in double precision it adds the normal
derivative in the same columns. The inner loop visits the targets for one
quadrature point at a time. The array implementation handles larger phase
arguments and systems with too little workspace for one column per worker.

For single precision the CPU also estimates the work across the requested
frequencies to limit the cost of first-time compilation. With q dynamic
quadrature points and F frequencies requiring a solve, the threshold is
N² F [1 + (q − 1)/4] ≥ 128 million. The estimate counts the extra dynamic
terms at a quarter of the cost of the first point, which includes the
static integral. A resumed calculation uses the original frequency list.
Splitting that list into separate files can change the assembly method and
roundoff. The actual break-even point depends on the CPU and thread counts.

## Solves per receiver

At a fixed frequency let A be the boundary matrix, A⁺ its pseudoinverse
and b the boundary and interior data for one incident field. The receiver
pressures depend linearly on the surface solution x = A⁺b.

    y = c p_inc(receivers) + t x.

Here t has one row per microphone and c scales the incident field at each
receiver. For a rigid body, field points use t = −M and c = 1. A corrected
surface receiver uses c = 1 + Σ w_j and subtracts the jump weights w_j
from the corresponding entries of −c M. For an element value the row
selects that element and c = 0.

An adjoint solve combines the receiver rows with the pseudoinverse once
per frequency,

    W = t A⁺,        y = c p_inc(receivers) + W b.

For a full-column-rank matrix with CHIEF rows, Aᴴ Wᴴ = tᴴ has infinitely
many solutions. Wᴴ is the minimum-norm solution in the range of A.
For a thin QR factorization A = Q R, it equals Q R⁻ᴴ tᴴ.
The normal equations give A (AᴴA)⁻¹ tᴴ. LSQR started at zero converges
to the minimum-norm solution. For a nonsingular square system the solver
can use the LU factors directly.

With R receivers and O(N) interior and boundary rows, applying W costs
O(R N) per direction. Solving for the surface pressures from dense
factors costs O(N²) per direction. The automatic choice (`adjoint="auto"`,
`--solve_per auto`) uses receiver solves when R is smaller than the number
of directions and the R × N receiver rows fit the workspace budget.
[Saving receiver rows](usage.md#evaluating-new-directions-from-saved-receiver-rows)
also selects this path. See [timing measurements](validation.md#performance)
for examples.

### Single precision coordinates

An observation point near an edge can make both arguments of the
solid-angle arctangent nearly zero. A long, narrow triangle can cause
the same cancellation. The solver checks the triangle aspect ratios
and distances from panel centres to nearby edges. On affected meshes
it uses double precision coordinates and recomputes sensitive angles
with compensated cross products.

A large common translation can round nearby vertices to the same point.
The solver can subtract the centre of the bounding box before assembly.
For a translation a and a direction d, multiplying by exp(+j k dᵀa) restores
the original phase. Point sources retain their original distances to the
origin. A saved `operator_origin` records the translation used by the solver.

One translation may leave small parts far apart. The solver checks the largest
absolute coordinate against 256 times the smaller of the typical element size
√(2 median area) and 1/k at the highest frequency. It also checks the shortest
altitude of each triangle. A triangle is flagged if its longest edge exceeds
32 times this altitude, or the combined rounding displacements of the centroid
and worst vertex exceed 256 single precision machine epsilons times the altitude.
The solver checks the centred coordinates before increasing precision. A scale
violation or flagged triangles covering at least 1% of a component by count
select double precision coordinates. These thresholds are empirical.

With double precision coordinates the solver computes incident phases and
accumulates receiver products in double precision. Rigid direct solves
also check for slender triangles and small gaps. The solver flags a
triangle of area S if it fails the aspect ratio test above or an opposing
centroid lies within √(2S)/16 of its centroid. For Burton-Miller the
distance is measured to the closest point on the triangle. This catches
staggered panels where the opposing centroid lies close to a quadrature
point. The precision check also runs with an explicit integration rule.
If at least 1% of a component is flagged, the solver uses a complex128
matrix and saves complex128 receiver rows. Burton-Miller also uses double
precision for a single pair within √(2S)/16 if its separation is less
than 1/32 of the target triangle's shortest altitude, at any angle.
Other single precision solves keep complex64 matrix entries and rows.
These empirical tests do not bound the pressure error near a resonance.

For promoted receiver solves with active CHIEF rows, the GPU can use
the QR refinement below without keeping two matrices. It computes the
products A Z and Aᴴ(A Z) from the same block of double precision entries.
This requires at least 1,280 elements and enough workspace for a block.
If the residual test fails, the solver discards the single precision
factors, assembles the full double precision matrix and factors it again.
The memory estimate allows for this retry.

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
Z = 0 and E = t, each step solves two triangular systems to update W.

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

### Sharing a surface across designs

For rigid bodies with common panels, put their equations first. At each
frequency the boundary and CHIEF system and its receiver rows have the form

    A = [ F  B ]      W = [ X  Y ]      t = [ t_f  t_m ].
        [ C  D ]

Only F depends exclusively on the unchanged triangles. The lower rows include
all interior points for that design. With a single LU factorization of F,
solve for P = t_f F^-1 and Q = C F^-1 by transposed solves. Eliminating X
from W A = t gives

    Y (D - Q B) = t_m - P B,       X = P - Y Q.

A pivoted QR factorization of the reduced matrix gives a particular solution
Y of minimum norm. The combined row [X Y] can still have a component in the
left null space of A. Let N have orthonormal columns spanning the left null
space of D - Q B, and let H = N^H Q. For this choice of Y, Y N = 0.
Minimize the norm of the combined row by solving the small positive definite
system

    Z (I + H H^H) = X H^H

and replacing X by X - Z H and Y by Y + Z N^H. Both the boundary equations
and the minimum-norm condition matter when CHIEF adds rows.

The implementation checks W A = t and reconstructs V to check A V = W^H.
It also limits amplification in the elimination and receiver solves. If a
conditioning, gain or residual check fails, the solver assembles the complete
system and uses a separate pivoted QR solve. These tests concern the
discretized equations. The [mesh comparison](usage.md#checking-a-change-on-finer-meshes)
examines the response to refinement.

## Iterative solver

`--solver iterative` (`solve_table(..., solver="iterative", tol=1e-5, maxiter=1000, krylov="auto")`) solves the
same discrete system without forming it. A = [½I + M; M_c] has m = N + N_c rows (N_c CHIEF points).

**Formulation.** Per direction x is the least-squares solution of A x = b. Per receiver the rows of W = t A⁺ are the
minimum-norm solutions of Aᴴ w_r = t_rᴴ (A has full column rank, so the system is consistent, and (t A⁺)ᴴ =
A (AᴴA)⁻¹ tᴴ lies in the range of A). Both are solved by LSQR, which needs only products
with A and Aᴴ. Without CHIEF rows, or by choice (below), the square CBIE C = ½I + M is solved by restarted GMRES
instead. The equations are C x = b per direction and Cᴴ w_r = t_rᴴ per receiver.
Within a block, the right-hand sides share each matrix product. GMRES drops
converged columns at the next restart.

GMRES stores the basis vectors for each right-hand side in consecutive rows.
Each of the two Gram-Schmidt passes projects the new vector onto these rows
without copying the full basis. The CPU uses batched matrix products. On the
GPU, threads sum the projections in parallel across rows and right-hand sides.
The solver recomputes the residual with the original operator at each restart.

The restart length ranges from 10 to 60 steps, limited by the remaining
iteration count. If the bases for all receivers would exceed `budget_mb`,
GMRES processes consecutive blocks of receivers, with at least one receiver
per block. On the GPU the solver can shorten a block to avoid an extra pass
over the mesh. A single basis at the minimum restart length can exceed a
very small budget.

At each restart in full precision, GMRES checks the reduction in residual
against the progress needed to meet the tolerance within the iteration limit.
If progress is slow, it can use fewer columns and keep a longer basis for
each one. The current solutions and iteration counts carry over. The time
estimate uses the initial block sizes, so it can miss the additional products
in these longer cycles.

**Products on the fly.** The iterative solver evaluates entries in blocks using the
same integration as the direct solver (solid angle, 1/3/7-point remainder, zero self
term plus ½). The GPU computes A X with one thread per row and Aᴴ Y with
one thread per element. Each thread sums in chunks of 64 terms to limit rounding error. In single precision
with the default integration, CuPy compiles and caches kernels for blocks
of 8, 9, 16 and 17 columns. For example, 33 active columns use one pass of
17 and one of 16. Other configurations use up to 16 columns per pass.

With Numba, each CPU thread fills a tile of up to 64 rows or conjugated
columns and calls BLAS. Without Numba, NumPy assembles one row block at a
time. For k < N it computes Aᴴ Y as the conjugate of Aᵀ conj(Y), so the
temporary copy has k columns. An independent product evaluates m N entries
per pass and performs m N k multiply-adds.

For rigid systems, double precision LSQR can reuse a row block for two
consecutive products with analytic or near integration. With u = A x − α v,
each block supplies part of u and the corresponding contribution to Aᴴ u.
The solver sums the contributions and divides
both vectors by the column norms of u. In an adjoint solve, the second product
starts the next iteration. Once the receiver rows meet the stopping criteria,
LSQR skips the next pair of products. If a block does not fit, the products
run separately and the solver skips the last basis update. The product count
includes checks against the original equations.

On the CPU this requires Numba, at least 1,024 elements and room for the
partial sums and at least eight rows per worker. When all workers can use
64-row blocks, they retain as many complete blocks as fit for later
iterations. The total is limited to half the surface rows and the space
left in `budget_mb` after reserving work arrays and contiguous copies of the
inputs. The blocks belong to one solve at one frequency. Converged columns
drop out without changing the row partition. Near corrections and CHIEF
weights are applied at each step.

With `dyn_quad=3`, the paired CPU products can evaluate the sine and cosine
at the first quadrature point and use angle addition for the other two.
The distance between two quadrature points bounds the difference in their
distances to any target. At each frequency the solver multiplies the largest
separation from the first point by the wavenumber. If the result exceeds
1/8 radian or leaves too little room for rounding, the solver evaluates
each phase separately. The small phase differences use Taylor polynomials
of degree nine for the sine and ten for the cosine.

For a target on a flat face, the double layer vanishes on distant panels
in the same plane. The paired CPU kernel can skip these entries in runs
of at least 128 consecutive panels on an axis-aligned plane. It keeps
a neighbourhood of the target, the diagonal term and the near corrections.
This saves no work on a sphere. The dense block products still traverse
the zero entries.

On the GPU, LSQR reuses a block immediately and releases it before the next
iteration. The minimum is 512 rows for 1,280 to 4,095 elements and 256 rows
for larger systems. The maximum is 1,024 rows. For k columns and r rows the
workspace estimate is 16 [(N + 1) k + r (N + 2k + 2)] bytes, excluding the
two output arrays. The command line also uses the active GPU's streaming
multiprocessor count to estimate partial sums for separate products. Supply
that count as `gpu_multiprocessors` when calling `estimate_cost` directly.

For impedance boundaries, the compiled CPU kernel shares distances and trigonometric
values between the two layers. At each frequency it caches the near entries of V for
nonrigid sources and inserts them in the tile before multiplication. Sparse storage
is proportional to the number of such pairs. The cache uses row order for A and
column order for Aᴴ. In the adjoint product the multiplier is conjugated with the
single-layer entry. The same boundary operator enters the CHIEF probe and receiver rows.

**Stopping rule.** GMRES stops on the true relative residual ‖b − C x‖ / ‖b‖ ≤ tol. With CHIEF rows the system is
inconsistent and ‖A x − b‖ levels off at the residual of the CHIEF
rows (10⁻⁵ to 10⁻³ of ‖b‖), so LSQR per direction stops on the normal-equation residual relative to its start,

    ‖Bᴴ r‖ / ‖Bᴴ b‖ ≤ tol,        r = b − B y,  B = A P⁻¹.

The least-squares test in SciPy's `lsqr` compares ‖Bᴴ r‖ with atol ‖B‖ ‖r‖.
The two tests can stop at different iterations. The square CBIE
(no CHIEF points) and the solve per receiver are consistent and stop on ‖b − B y‖ / ‖b‖ ≤ tol. Both are LSQR's
recurrence estimates. Single precision products can leave a residual near
10⁻⁶ even when the estimate is smaller.

For rigid bodies, double precision LSQR with `tol < 1e-5` checks the
original equations when CHIEF points are active or the square system
has closely spaced opposing panels. Each receiver row must satisfy
‖w A − t‖ ≤ tol ‖t‖. Each incident direction must satisfy
‖Aᴴ(Ax − b)‖ ≤ tol ‖Aᴴb‖ with active CHIEF points or
‖Ax − b‖ ≤ tol ‖b‖ for a square system. A zero reference norm gives
an absolute test. Columns that miss the limit keep iterating within
the original iteration budget. `solver_equation_residual` records the
largest relative or absolute residual. With `check_pressure=True`,
the separate pressure and row limits apply instead.

**Initial receiver solutions.** With `reuse_adjoint=True`, the solver
retains up to three vectors per receiver in double precision. The storage
limit is `budget_mb`. For a constant frequency step, let v₁ be the most
recent vector and v₂ and v₃ the preceding ones. The prediction is v₁,
2v₁ − v₂ or 3(v₁ − v₂) + v₃, depending on the number available.

GMRES retains the receiver solution w. In LSQR with CHIEF points, the
minimum-norm solution of Aᴴw = tᴴ lies in the column space of A.
Reusing w directly can leave a component in the null space of the new
Aᴴ even at zero residual. LSQR tracks y such that w = Ay by applying
the same rotations to the vectors before multiplication by A. It
retains y and multiplies the prediction by A at the new frequency.

A receiver starts from zero unless the prediction reduces the initial
residual by more than half. LSQR uses the preconditioned residual and
scales it by the norm of the original preconditioned right-hand side.
The product count includes both forming and checking the initial guess.

The thresholds are empirical. A better initial residual can still lead
to more iterations. If the previous receiver solve took over half of
`maxiter`, the next one starts independently. The solver stops predicting
on the current grid after a rejected guess or if the cost in products
exceeds that of the first independent solve. While the history fills,
the cost comparison excludes one product per GMRES block or two for LSQR. Very short
independent solves can skip prediction altogether.

A new mesh, a change of spacing, impedance or CHIEF weight, a switch
between methods, a failed check or a gap in the computed indices clears the history.
Each run starts independently, including after a pause. No solution is
carried across zero frequency.

**Pressure accuracy.** A small residual relative to the incident field
can hide a large pressure error at a microphone, especially where the
incident and scattered fields nearly cancel. GMRES and LSQR limit the
relative residual target to 10⁻⁷ in double and mixed precision.
A tighter user tolerance still applies.

**Single precision GMRES.** The relative residual target is at most 10⁻⁶.

For a single precision solve per direction, let p be the smallest pressure magnitude among
the requested receivers for one direction, x the boundary solution,
b the incident field at the surface centroids and r the relative residual.
The solver checks that direction again when

    4 max(‖b‖₂, ‖x‖₂) max(r, ε) ≥ 10⁻⁵ + 10⁻³ p

where ε is single precision machine epsilon. The factor of four is empirical.
This test can miss errors and can also select accurate solutions. Two
consecutive restarts with an optimistic convergence estimate also trigger
a correction if there are iterations left.

A receiver row w can be applied to directions outside the current grid.
Its check therefore uses the row itself. The solver selects a row when
‖w‖₂ > 4 max(1, ‖t‖₂), where t is the corresponding receiver functional,
or when two restarts overestimate convergence. This threshold is empirical.

A correction starts from the current solution. It recomputes the residual
using the original geometry and any boundary impedance in double precision.
The basis products can still use single precision. GMRES discards an initial column whose
residual is at least as large as the residual at zero. The original iteration
limit covers both stages.

Let h be the square root of twice the mean triangle area. A point source
less than 2h from a surface centroid always triggers a second check in
single precision GMRES. For these sources let B be the largest incident
magnitude at a centroid. The relative tolerance for corrections and
for double and mixed precision solves is at most
min(10⁻¹⁰, max(10⁻¹³, 10⁻⁵ / (4 B))). For plane waves and more distant
sources the correction uses at most 10⁻¹⁰ per direction or 10⁻⁸ per receiver.
Check mesh resolution separately when a source is close to the body.

Single precision GMRES receiver solves compute plane-wave phases in double
precision. At frequencies with corrected rows the solver also sums their
contributions in double precision. The recorded residual is measured
before rounding the rows to complex64. It does not bound pressure errors
at new directions.

**Near-field inverse gain.** On rigid bodies, the solver can test how much
the inverse of the near-field preconditioner P amplifies two fixed vectors of
random signs. The larger value of ‖P⁻¹q‖₂ / ‖q‖₂ is a diagnostic. It can miss
sensitive directions. Inverting the diagonal alone would give a gain of 2.

**GMRES on closely spaced surfaces.** For panels whose normals differ by more
than 150 degrees, the solver measures the distance from one centroid to the
other triangle. This search uses each triangle's size. The near-field matrix
uses the mean edge length and can miss a pair of large, staggered panels.

A distance below √(area / π) triggers the inverse gain test. GMRES tightens
the tolerance if the gain exceeds 4 or if at least 1% of a shell's triangles
have an opposing centroid within √(2 area) / 16. The second test also applies
with an explicit integration rule. The residual limit is then min(tol, 10⁻¹⁰)
per direction or min(tol, 10⁻⁸) per receiver. Mixed precision uses double
precision throughout that frequency. Single precision leaves it incomplete.

For a gap between facing panels and a gain above 4, the solver refactors the
rigid near field before computing pressures. It omits off-diagonal entries
of magnitude at most 0.01 from the preconditioner and allows more fill during
elimination. The drop tolerance is 10⁻⁴. The fill factor is the original entry
count divided by the retained count, capped at 4. If the factorization fails,
the solver restores the original preconditioner. The boundary equation,
residual check and iteration limit are unchanged.

**Point sources and LSQR.** If any source lies less than 2h from a
centroid, LSQR uses the near-source tolerance above. The solver then
runs the entire sweep in double precision even if single precision was
requested. This applies to `krylov="lsqr"` and to `krylov="auto"` with
available CHIEF points. A large incident pressure near the source can
otherwise mask a weak response at a distant microphone.

**LSQR on rigid bodies.** With active CHIEF points, LSQR tests the inverse
gain when solving only per direction or only per receiver. With no active
CHIEF points, the system is square. This includes zero CHIEF weight.
Automatic selection uses GMRES on the square system. Selecting LSQR
explicitly on closely spaced opposing panels enables the inverse gain
test even on a square system.

In single precision the target for either solve is
min(tol, max(10⁻⁶, tol / 10)), giving 10⁻⁶ at the default `tol=1e-5`.
A gain above 4 leaves the frequency incomplete in single precision.
In double precision a gain above 4 clears the receiver history and
changes the preconditioner as follows.

- With active CHIEF points the solver compares P with the shifted
  factorization described below and keeps the one with lower gain.
  The target is at most 10⁻¹³ per direction or 10⁻¹⁰ per receiver.
- For a square system the solver retains the original diagonal and
  refactors with a drop tolerance of 10⁻⁴ and a fill factor of 2.
  If this fails, it restores P. The target is at most 10⁻¹⁰ in either
  direction.

The iteration limit stays the same. When the gain exceeds 4, a solve
without `check_pressure` must also satisfy the original equations.

| Solve | Relative residual | Double precision limit |
|---|---|---:|
| Per direction, active CHIEF points | ‖Aᴴ(Ax − b)‖₂ / ‖Aᴴb‖₂ | 10⁻⁸ |
| Per direction, square system | ‖Ax − b‖₂ / ‖b‖₂ | 10⁻⁸ |
| Per receiver | ‖Aᴴw − tᴴ‖₂ / ‖t‖₂ | 10⁻⁵ |

Here w denotes the column of adjoint weights for row t. A zero denominator
gives an absolute test. If a tighter limit applies, the solver uses the
smaller of the two. A failed check leaves the frequency incomplete.

The gain threshold can reject usable single precision results. Passing
the tests gives no bound on the error at a microphone. Use double precision
and the pressure check to compare both solve directions.

**Pressure check.** A small normal-equation residual can hide error in a solution
component associated with a small singular value. With `check_pressure=True`,
the forward and adjoint targets are at most min(tol, 10⁻¹⁰) and
min(tol, 10⁻⁸). The file records the limits for the sweep as `forward_tol`
and `adjoint_tol`. A tighter target from the square system check still applies.
For each frequency the solver compares the complex pressures at storage precision
and takes the maximum over all microphones and directions,

    |p_forward − p_adjoint| / (10⁻⁵ + 10⁻³ |p_adjoint|).

Both solves must converge and the maximum must be at most one. The absolute
term limits the effect of a near-zero pressure. The table keeps the result
selected by `adjoint`. The solver compares each block of directions before
reusing the output buffer.

In LSQR the adjoint residual estimate refers to the preconditioned equations.
A small estimate can hide a large error in a receiver row. The pressure check
therefore applies the original operator once more and requires
‖w A − t‖₂ / ‖t‖₂ ≤ 10⁻⁵ for each receiver row t and its computed weights w.
For a zero row it uses the absolute residual. A includes the weighted CHIEF
equations. These tests do not bound the pressure error against a direct
solve or account for errors in the mesh.

For a rigid body with CHIEF points, LSQR can meet both residual tolerances
while the pressures disagree or a receiver row fails this test. The solver spends the remaining
iteration budget on one retry. It factors S + 0.001j I with an ILU drop
tolerance of 10⁻⁴ and a fill factor of 2. The shift applies only to the
preconditioner. Both solves start from zero and use the original boundary
operator. The retry must pass the same residual and pressure tests. The
iteration budget is reduced by the maximum number of steps in the first
attempt. The solver keeps the first solution whenever it passes all tests.

**Preconditioner.** The sparse matrix S contains entries of A for
centroids within two mean edge lengths. Its diagonal is ½ + V_ii d_i,
or ½ on rigid elements. The initial preconditioner P is an incomplete LU
factorization of S computed on the CPU using `spilu`, a drop tolerance of
10⁻³, a fill factor of one and minimum-degree ordering on S + Sᵀ.

For direction solves LSQR uses A P⁻¹ and recovers x = P⁻¹ y. For receiver
solves it uses P⁻ᴴ Aᴴ w = P⁻ᴴ tᴴ. The latter system has the same solution
set as Aᴴ w = tᴴ, preserving the minimum-norm solution from a zero start.
GPU solves transfer the active columns to the CPU and back for each
application of the preconditioner.

**Cost.** For a block of k right-hand sides, let n_it be the iteration count
and s be 1 in single precision or 2 in double precision.

| | |
|---|---|
| LSQR products | two per iteration, each with m N k multiply-adds and a preconditioner solve. A paired step shares the entry evaluations between the two products |
| GMRES products | one per iteration and one residual check per restart cycle, plus a probe when CHIEF points are present |
| GPU memory | 16 (3m + 5N) k + 16 s (m + N + R) k bytes for Krylov vectors and product buffers. Receiver solves add 8 s R (N + m) bytes for the rows and W plus a block of incident fields limited by `budget_mb`. |
| RAM | near-field matrix and factors, about 2 kB per 38 entries before factorization |

For a GMRES cycle of up to j steps, add 16 N k (j + 1) bytes for the basis
and 16 N k bytes for the current vectors during orthogonalization. The
preconditioner is shared across blocks at the same frequency.

With `reuse_adjoint`, allow 16 R m bytes per previous frequency. GMRES
uses up to 32 N k additional bytes for the next block. The LSQR estimate
reserves another 8 arrays of 16 R m bytes for the prediction and recurrence.
The previous vectors remain in memory during a forward pressure check.

Large field maps can use more memory during receiver evaluation than during
the boundary solve. The estimate includes receiver coordinates, the incident
field, the double-layer product and its partial sums or near correction.
GPU near corrections sum each row in a fixed order for a given block width.
Different widths can still change the rounding of a sum.

For a locally refined mesh, the number of neighbours can vary widely. The command
line counts the diagonal and both orientations of each near pair. The estimate
uses that count for setup, triangular solves and storage. For double precision
LSQR, `nearfield_gb` includes another 20 bytes per entry for a complex value
and a row index. The actual size depends on fill during factorization.

**Iterations.** The iteration count depends on the geometry, frequency,
resonances and stopping tolerance. `estimate_cost` assumes 12 + 3 ka
iterations at a tolerance of 10⁻⁵, scaled by log(1/tol). Here a is half
the largest dimension and k is evaluated at half the maximum frequency
in the band. Supply `iterations=` with a measured count from
`solver_iterations` on the same mesh for a closer estimate.
See [calibration results](validation.md#accuracy-of-the-resource-estimate).

**Krylov method.** Nearly coincident faces can spread the singular values
of A and slow LSQR. GMRES uses the square CBIE, which can give unreliable
pressures near irregular frequencies. The automatic method (`krylov="auto"`)
chooses a solver at each frequency.

* Without active CHIEF rows, use GMRES.
* With CHIEF rows, use LSQR unless at least 25% of the elements lie in thin
  walls. An element counts as thin if a near-field neighbor lies behind
  it across the material and their normals differ by more than 120°.
* For thin walls with CHIEF rows, first solve a GMRES probe combining four
  plane waves. Switch to LSQR if the probe fails to converge within the
  smaller of 200 and `maxiter` steps, or if the relative residual
  ‖M_c x − b_c‖ / ‖b_c‖ at the interior points exceeds 0.002.

The probe tests a single excitation. Its residual cannot bound the error
for all incident fields. The [thin-wall tests](validation.md#thin-walls)
compare the two solvers near resonances. Forcing `krylov="gmres"` retains
the square system even if the probe fails. With `krylov="lsqr"` the solve
includes all active CHIEF rows. The [HDF5 diagnostics](usage.md#hdf5-datasets)
record the method, iterations, residuals, product count and convergence
at each frequency.

#### Mixed precision GMRES

With `--solver iterative --precision mixed`, the matrix product in an Arnoldi
step uses single precision geometry and complex values. The near correction,
preconditioner, orthogonalization and solution update use double precision.
The CHIEF probe and any LSQR solve also use double precision. On closely
spaced surfaces the GMRES checks above can require double precision for
all products at a frequency.

For each right-hand side, a restart cycle aims to reduce the relative residual
to the larger of `tol` and one ten-thousandth of its value at the start of the
cycle. The solver then recomputes the residual with the double precision
operator. It discards updates that fail to reduce the residual or produce a
nonfinite norm. If any column fails to halve its residual, all remaining
steps in this block use double precision. The iteration limit still applies.
Only the recomputed residual determines convergence.

**Direct or iterative.** The direct solver factors a dense system at each
frequency. The factorization costs O(N³) operations. Each complex matrix
entry takes 8 bytes in single precision or 16 in double precision. The CPU
uses double precision for the CHIEF factorization even when the input is
single precision. Use `--dry_run` to include workspace and other arrays.

The iterative solver avoids storing the full matrix. Each product still
costs O(N²) operations. The number of iterations depends on the geometry,
frequency and tolerance. For large meshes, compare both solvers at a few
frequencies where the direct solve fits in memory. Solving per direction
repeats the iterations for every block of directions. Burton-Miller
requires the direct solver.

## Burton-Miller (experimental option)

`--formulation burton-miller` (`solve_table(..., formulation="burton-miller")`)
combines the CBIE and its normal derivative without interior points.
For positive wavenumbers k, the equation at each centroid is

    (½ I + M) p + α N p = p_inc + α ∂p_inc/∂n,      (N p)(x) = ∂/∂n_x (M p)(x).

The usual coefficient −j/k grows without bound at low frequencies.
It can amplify discretization errors even in double precision, especially
for a nearby point source.
Here each closed surface has its own length L, the diameter of a sphere
of the same area S. A large body then leaves the coefficient on a nearby
small body unchanged. The solver uses the following rule on both sides
of the equation, with L measured in metres.

    L = √(S/π),     γ = min(1, (kL)²),     α = −j γ/k.

For kL ≥ 1 this gives −j/k. Below this threshold α tends to zero with k.
At zero frequency the point-source problem uses the conventional equation.
The choice of L is empirical. For thin walls and cavities, check convergence
on a finer mesh, particularly around resonances.

The solver computes the incident field once per block of directions.
For a plane wave with direction d towards the source, the right-hand side
is (1 + γ nᵀd) p_inc. For a point source at s with r = |x − s|, it is
[1 + γ (j/(kr) − 1) (x − s)ᵀn/r] p_inc.

For constant elements, collocate the hypersingular operator N at the centroids.

* The static term is $\mathbf n_x \cdot \nabla\Omega_j(x)/(4\pi)$. The gradient of the solid angle sums
  the contributions $(u_1 \times u_2)(|u_1|+|u_2|)/[|u_1||u_2|(|u_1||u_2| + u_1 \cdot u_2)]$
  over all edges, where u₁ and u₂ point from x to the edge endpoints.
  The expression is continuous across the element and gives the finite
  part of the self term directly. Near an edge, the solver evaluates
  $|u_1||u_2| + u_1 \cdot u_2$ as $|u_1 \times u_2|^2/(|u_1||u_2| - u_1 \cdot u_2)$ to reduce cancellation.
* The dynamic term uses a seven-point rule for
  $\int [B (n_x \cdot n_y) - A (R \cdot n_x)(R \cdot n_y)/r^2] \,dS$ with B = f/(4πr³),
  A = (3f − z²e^z)/(4πr³), f = (z−1)e^z + 1 and z = −jkr.
  Both A and B behave like −k²/(8πr). On the element itself, the solver
  integrates the 1/r part analytically and the bounded remainder numerically.

With `--integration near`, neighbouring triangles receive a correction
to the leading dynamic term of N as well as M. Write h = (x - y)ᵀn_y
and r = |x - y|. The term in N is

    -k²/(8π) ∂/∂n_x [h ∫ dS/r].

The solver replaces the seven-point estimate of this derivative by the
integral evaluated from the triangle edges. Both corrections use the
same distance weights and the same pairs of triangles. The coefficients
are computed once per mesh and multiplied by k² at each frequency.
The diagonal still uses the self integral above.

CBIE with CHIEF remains the default. If the CHIEF points lie near a nodal
surface of an interior mode, compare the two formulations near that
frequency. On a coarse mesh, Burton-Miller can broaden a narrow resonance
and reduce its peak. Check the peak again after refining the mesh.

## Vented housings

`simulate_vented` closes the port with a virtual plane and couples the
exterior boundary integral to the two air columns inside the housing.
The opening remains acoustically connected to the exterior. The bounding
box gives a lower bound on the first interior Dirichlet frequency of the
closed exterior surface. The solver stays below this bound.

On each polygonal cross section, quadratic triangular finite elements
give the transverse Neumann eigenvalues λ and mass-normalized modes.
For each mode the pressure along the vertical axis satisfies

    p″ = γ² p,     γ² = λ − k².

Let w and g be the upward pressure derivatives at the bottom and top
of the port. Over a length L, the bottom and top pressures are

    p_bottom = B g − D w,     p_top = D g − B w,
    D = coth(γ L)/γ,          B = csch(γ L)/γ.

Each coefficient acts on one mode. To apply it to the aperture,
project the piecewise constant derivative onto the modes and average
the resulting pressure over each triangle. The projection uses the
triangle areas. For the cavity, the floor derivative is zero. Let C
denote the corresponding D for the cavity depth, restricted to the
opening. Pressure continuity gives (C + D) w = B g.

The exterior solve gives a second relation, p_top = a − Z g. Here a
is the pressure on the sealed opening and Z includes the radiation
from the port and its scattering by the housing. The principal value
of the double layer vanishes between points on the flat top face.
The remaining surface limit is half the local pressure, so the solver
can eliminate the top face before factoring the wall matrix.

The two pressure derivatives satisfy

    (C + D) w − B g = 0,
    −B w + (D + Z) g = a.

Solving both equations together keeps the radiation load in the
system even when C + D is singular. Near a pole of a single section,
the solver keeps the corresponding modal pressure as an extra unknown.
At cutoff both B and D diverge, but their difference
B − D = −tanh(γ L / 2) / γ tends to −L / 2. The plane-wave
solution at zero frequency is one.

The solver checks the conditioning of the wall and interface matrices
and the residual of each receiver row. To check the predicted pressure
near a resonance, refine the surface and cross sections and sample
both sides of the peak.

## Accuracy guidelines

For a point source, let d be its shortest distance to one triangle and
h the length of that triangle's longest edge. The ratio of the largest
to smallest value of 1/r on the triangle is at most 1 + h/d. Local
[refinement](usage.md#refinement-near-point-sources) limits h/d on each
face. Use a wavelength limit as well to resolve the phase. Neither limit
accounts for the amplification of discretization errors in a narrow gap.

* Start with a longest edge of at most λ/6 on every triangle. A short mean
  edge can hide a few large triangles. The [validation cases](validation.md)
  show nearly second-order convergence on the sphere and order 1.3 on the
  box at ka = 2 under uniform refinement.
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
* For a thin plate, exact static integration helps with nearly coincident
  panels. The CBIE still becomes ill-conditioned as the thickness approaches
  zero. Check the solution on a finer mesh.
* Near a sharp resonance, small rounding errors in the matrix can be
  amplified. Use `--precision double` and check the [memory estimate](#memory-and-time).
* At an edge or re-entrant corner, pressure gradients can be singular.
  Check the microphone position after each refinement and compare the
  complex response across meshes.
* The default CHIEF count follows the depth of one part. For several thick
  parts of similar size, test `--chief_rule parts` or additional points.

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

### Limits on level increases

Fix a microphone, incident field and frequency. On mesh level $i$, let
$z_i$ be the complex pressure or the ratio $p_{m,i}/p_{r,i}$ between
a microphone $m$ and a reference $r$. Form this ratio using pressures
from the **same** table. For two designs A and B the signed change in dB
and the phase change are

$$
\Delta_{ij}=20\log_{10}\left|\frac{z_{B,j}}{z_{A,i}}\right|,\qquad
\phi_{ij}=\arg(z_{B,j}\overline{z_{A,i}}).
$$

`pressure_ratios` gives the phase in degrees in $[-180,180)$ for the
first pair. For level tests, combine every A mesh with every B mesh.
Let $l=\min_{ij}\Delta_{ij}$, $h=\max_{ij}\Delta_{ij}$ and $w=h-l$.
The endpoints used for a decision are $L=l-w$ and $U=h+w$. The extra
width measures sensitivity to the available meshes. Even two fine
meshes can share an error larger than this margin. A small denominator,
an under-resolved edge or an irregular frequency can make the interval
very wide.

For microphone ratios, express the levels relative to the first A
table before taking their extrema. This avoids subtracting two large
logarithms for the initial change. Near unity the calculation uses the
original binary pressure components to evaluate the fractional change
in squared magnitude before taking the logarithm. Comparisons use the
computed endpoints at double precision. A difference in the last digit
can change a decision at a threshold.

For the [one-sided test](usage.md#checking-an-increase-limit) at a
nonnegative limit $T$, one sample with $L>T$ establishes a violation.
A within result requires $U\le T$ at every sample. If any participating
pressure magnitude is at or below the floor, that sample supports
neither conclusion. For this test one can treat its endpoints as
$-\infty$ and $+\infty$. In particular, a weak reference invalidates
every ratio to that reference at this sample.

**Why can a recheck skip frequencies?** Retain every earlier level,
including every cross-mesh pairing. At a fixed sample $l$ can only
decrease or stay constant, and $h$ can only increase or stay constant.
Consequently $L$ cannot increase and $U$ cannot decrease. Weak samples
remain weak. This gives three cases for a fixed set of microphones.

- If an earlier violation exists, only earlier violations can still
  exceed the limit under this rule. One surviving witness suffices.
  If all are withdrawn, the answer is unresolved. An old violation
  cannot turn into a within result by adding levels.
- If every sample was within, a new level can make a sample uncertain
  or weak. The answer then becomes unresolved. Otherwise all samples
  must be checked again to retain the within result.
- If the answer was unresolved, no new violation or within result is
  possible under this rule.

For `goal="each"` apply the argument to each selected microphone. For
`goal="any"` apply it once to their union. One frequency solve covers
all the directions and microphones. `order="coverage"` counts how many
pending microphone decisions each frequency could affect. Neither this
order nor the high-frequency order guarantees the fewest solves.

The argument is about stored samples. It makes no assumption about
smoothness between frequencies. It no longer applies if you discard
coarser levels, change the grid or compare different observables.
When the limit, floor or microphone selection changes, `refine_limits`
starts the decision again from all earlier pressures.

### A peak between two frequencies

Even exact pressures at two frequencies can miss a violation between
them. Increase the radius of a rigid sphere from 100 to 100.5 mm.
Place two microphones 125 mm from the centre, at azimuths 0° and 30°.
A plane wave arrives from the positive x axis. How much does the level
of the second microphone relative to the first increase?

```python
import numpy as np
from stl2bem.analytic import rigid_sphere

angles = np.deg2rad([0, 30])
points = .125 * np.column_stack((np.cos(angles), np.sin(angles), np.zeros(2)))

def ratio(hz, radius):
    k = 2 * np.pi * hz / 343
    p = rigid_sphere(k, radius, points, [[1., 0., 0.]])
    return p[1, 0] / p[0, 0]

for hz in (3430, 3981, 4400):
    change = 20 * np.log10(abs(ratio(hz, .1005) / ratio(hz, .1000)))
    print(hz, round(change, 3))
```

The increase is 0.004 dB at 3430 Hz and 0.182 dB at 4400 Hz.
At 3981 Hz it reaches 0.972 dB, above a 0.5 dB limit. This calculation
uses the rigid sphere series without a surface mesh.
A finer mesh alone cannot recover a missing frequency.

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

With `cpu_band_threads`, the CPU caches the static solid angles and
quadrature geometry, then assembles up to four boundary matrices at a
time. For closely spaced, uniformly sampled wavenumbers the kernel
advances the phase from one sample to the next. It evaluates the phase
separately when the spacing is irregular or too large. Each frequency
still has its own matrix and factorization. The cache and matrices
occupy `band_bytes` in `estimate_cost`. A group of B matrices alone
needs 16 B N² bytes for N elements.

With N elements and p CHIEF points, A has M = N + p rows. The GPU factors
A in place using 8 M N bytes in single precision. On the CPU the boundary
LU and the two factors U and H occupy 16 (M N + p²) bytes, excluding
workspace and pivots. If this approach fails the conditioning check, the
CPU releases those arrays before rebuilding A for pivoted QR. For sizes
that use the normal equations, A and AᴴA occupy 16 M N + 16 N² bytes.
Conversion from single precision uses up to 64 temporary columns.
Without CHIEF points the CPU factors A in place. Burton-Miller assembly
adds the hypersingular term directly to A. On the GPU one thread evaluates
all seven quadrature points of an off-diagonal entry. The diagonal is
computed separately.
For M proportional to N, dense factorization takes O(N³) work per
frequency. Solving for R receiver rows then takes O(N² R) work.
Applying the rows to D incident fields takes O(R N D). Solving directly
for the D fields instead costs O(N² D) after factorization, followed by
receiver evaluation. See [resource estimates](validation.md#performance).

On the GPU the solve per receiver has two phases. The first holds the
system matrix, factorization workspace and receiver rows. Then `solve_table` releases
the factors and returns their storage to the device. The second phase holds
the R × M matrix W and the incident fields for B = `doa_chunk` directions
with their temporary arrays. The larger phase determines the peak.
Plane waves take about 24 bytes × N B in single precision. For point
sources the GPU computes each distance and phase in double precision
and writes one complex value per pair, 8 or 16 bytes × N B. It stores
coordinates and source radii separately. To retain phase for a distant
source s, the kernel evaluates the path difference at x as

    |x − s| − |s| = (xᵀx − 2 xᵀs) / (|x − s| + |s|).

`--doa_chunk` sets B. The last digits of the pressure can change with
the block size because matrix products can sum terms in a different
order. Solving per direction keeps the factorization, right-hand sides
and receiver rows in memory together.

Evaluating the incident fields costs O(N D) work per frequency. The
solver checks source positions once per table. It skips the interior
test for sources outside the bounding box. See the
[resource estimates](validation.md#accuracy-of-the-resource-estimate).

The iterative solver avoids storing the full dense matrix. Each product
with k active columns still takes O(M N k) work. For an adjoint sweep,
sum this cost over all products and receiver blocks at each frequency,
then add preconditioning, orthogonalization, residual checks and the
O(R M D) application to the incident fields. Iteration counts can vary
with frequency even on a fixed mesh. The near matrix and its factors
can grow faster than N when many panels are close together.

The memory estimates include fixed allowances for libraries and workspace.
For direct solves these are 0.7 GB on the GPU and 0.5 GB on the CPU.
For iterative solves they are 0.3 GB and 0.5 GB respectively. The CPU
estimate also includes 8 R D bytes for the output at one frequency.
Actual peaks depend on the libraries and temporary allocations.

The [iterative solver](#iterative-solver) estimates include product
buffers and, for GMRES, the basis for each restart cycle. On a GPU,
the workspace estimate uses the larger requirement of partial sums
and paired LSQR products. The CPU uses row tiles. The near-field matrix
and its factors use additional CPU memory, reported as `nearfield_gb`.
Double precision LSQR adds 20 bytes per nonzero entry to that estimate
for the second factorization.

For `simulate_vented`, let C and P count the degrees of freedom in
the cavity and port cross sections. The two dense eigenproblems cost
O(C³ + P³) once per sweep. With L aperture triangles, projecting
the modes costs O(L² (C + P)) per nonzero frequency. The interface
has J unknowns, two derivatives per triangle plus one amplitude per
mode near a pole. Let E count wall panels after eliminating T panels
on the top face, including the opening. Elimination costs O(E² T).
The two factorizations cost O(E³ + J³). Forming the radiation load
and receiver rows costs O(E² (L + R) + E L (L + R) + J² R).
Applying the rows to D directions costs O(R (E + T) D).
