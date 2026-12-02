# Method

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

CHIEF points must lie about one element away from the surface (by default, at least 0.75 x the mean edge from the
nearest element centroid): a CHIEF row is the representation formula evaluated inside the material, and with
constant elements that formula is inaccurate close to the surface. Inaccurate CHIEF rows pull the least-squares solution away from the correct one. With a
thin-walled bottle (4 mm glass, 6 mm elements) they flattened the Helmholtz resonance and put a notch where the
peak should be, while the plain CBIE gave the expected single sharp peak. Thin-walled bodies (mugs, bells, pipes,
bottles) need no CHIEF at all in practice: the irregular frequencies belong to the material region, and for a wall
of thickness t they start near c / (2t) (about 40 kHz for 4 mm), far above the band such a mesh resolves. When no
interior point is deep enough, stl2bem solves the CBIE alone and reports it.

## Discretization

Flat triangles, constant pressure per element, collocation at the element centroids (N unknowns).

**Integration.** The kernel is split into a static part and a smooth remainder,

    ∂G/∂n_y = ∂G0/∂n_y + ∂(G - G0)/∂n_y ,     G0 = 1 / (4π r).

* Static part, exactly: ∫_T ∂G0/∂n_y dS = -Ω/(4π), where Ω is the signed solid angle of triangle T seen from x
  (Van Oosterom & Strackee 1983, tan(Ω/2) = a·(b×c) / (abc + (a·b)c + (a·c)b + (b·c)a) with a, b, c the vectors from
  x to the vertices). This is the singular and near-singular part: neighboring elements at an edge, the two faces of
  a thin plate and a receiver just above the surface are integrated exactly.
* Smooth remainder: d/dr[(e^{-jkr} - 1)/(4π r)] = ((z - 1)e^z + 1)/(4π r²), z = -jkr, which tends to -k²/(8π) as
  r → 0 (a series is used for kr < 0.1). It is integrated with a symmetric 1-, 3- or 7-point triangle rule.
* The self term (x at the centroid of its own flat element) is zero.

The original, unreleased code evaluated the whole kernel once at the element centroid (one-point rule). That rule
is exact in the far field but fails when the distance between elements is comparable to their size;
`--integration centroid` keeps it for comparison.

**Receivers.** After solving for the element pressures p_j:

* *Field points* (outside the body): p(x) = p_inc(x) - (M p)(x), with the same integration.
* *Surface points* (microphones on the body): the microphone is projected onto the closest surface point x, on
  element j. Just outside the surface, the element under the point subtends a solid angle of -2π, so the
  representation returns ½ p_j + (the rest), whereas the exact field would give ½ p(x) + (the rest). The plain
  representation therefore equals ½ (p(x) + p_j) up to second-order terms; since p(x) - p_j is first order in the
  element size (the field varies across the element), it is only first-order accurate on the surface, like taking
  the element value itself. The corrected value

      p(x) ≈ 2 [p_inc(x) - (M p)(x)] - p_j

  removes the first-order term and is second-order accurate at any point of the surface (rigid sphere: error ratio
  ≈ 4 when the element size is halved, examples/validation_sphere). It costs one extra row per microphone. The
  formula holds in the limit of zero height above the element, and its error grows linearly with the height at
  which it is evaluated. With 1 µm, the height up to version 0.2.1, single microphones on the 1,280-element sphere of
  examples/validation_sphere were off by up to 3 × 10⁻³ of the largest value at 2 kHz, and this error hardly falls
  with the element size (mean 1.8 × 10⁻⁴ with 1,280 and 1.3 × 10⁻⁴ with 5,120 elements, where the discretization
  error falls by 4). Microphones are therefore evaluated 1 nm above the surface, and their rows are computed from
  double-precision coordinates also in single precision (a nanometre is below the rounding of single-precision
  coordinates).
* *Original code*: the value of the element whose centroid is closest (`--receivers snap`), 2-4 mm away on typical
  meshes; first-order accurate.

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

with t (R×N) the receiver rows: −M for field points (c = 1), −2M minus the jump weights of the corrected surface
value for microphones on the surface (c = 2), the selected elements in snap mode (c = 0). Solving x for every
plane-wave direction b costs O(N²) per direction. Instead, the transposed system is solved once for the R rows of t,

    W = t A⁺:   W = (Q [R⁻ᴴ tᴴ; 0])ᴴ with QR,   W = (A G⁻¹ tᴴ)ᴴ with G = AᴴA,   W = t A⁻¹ (conjugate-transposed LU solve),

and every direction then costs y = c p_inc + W b, O(R N). This is the adjoint, or transposed, solve: R solves per
frequency instead of D. It is chosen when there are fewer receivers than directions and the R×N rows
fit the memory budget (`adjoint="auto"`, `--solve_per auto`); field maps with many points are solved per direction.
Both give the same table up to rounding (validation.md#performance). Only receiver rows are stored.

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
1/3/7-point remainder, zero self term plus ½). On the GPU a CUDA kernel computes A X with a thread per row, another
Aᴴ Y with a thread per element; each thread loops over the other index and accumulates the entries into up to 16
columns, summing in chunks of 64 terms (two-level summation) so that the single-precision rounding error does not
grow with N. On the CPU, row tiles are assembled, multiplied and discarded. A product costs m N entry evaluations
plus m N k multiply-adds and O((m + N) k) memory. Receivers per direction (p = p_inc − M p) are products too.

**Stopping rule.** GMRES stops on the true relative residual ‖b − C x‖ / ‖b‖ ≤ tol. With CHIEF rows the system is
inconsistent and ‖A x − b‖ levels off at the residual of the CHIEF
rows (10⁻⁵ to 10⁻³ of ‖b‖), so LSQR per direction stops on the normal-equation residual relative to its start,

    ‖Bᴴ r‖ / ‖Bᴴ b‖ ≤ tol,        r = b − B y,  B = A P⁻¹ (preconditioned, below);

SciPy's `lsqr(atol=...)` compares ‖Bᴴ r‖ with atol ‖B‖ ‖r‖ instead, a looser test on these systems. The square CBIE
(no CHIEF points) and the solve per receiver are consistent and stop on ‖b − B y‖ / ‖b‖ ≤ tol. Both are LSQR's
recurrence estimates (no extra product). Single-precision products level the true residual off near 10⁻⁶: smaller
tolerances need `--precision double`.

**Preconditioner.** Right preconditioning by an incomplete LU of the near-field matrix S, S_ij = A_ij for elements
whose centroids are closer than 2 mean edges (about 35 per row) and S_ii = ½: LSQR on A P⁻¹ with x = P⁻¹ y per
direction, on P⁻ᴴ Aᴴ w = P⁻ᴴ tᴴ per receiver (same solutions as Aᴴ w = tᴴ, so LSQR from zero still returns the
minimum-norm one). Only the near pairs are evaluated; the factorization is SuperLU's `spilu` on the CPU (drop
tolerance 10⁻³, fill factor 1, minimum-degree ordering of S + Sᵀ: factors about as large as S), and each
application moves the k columns to the CPU and back. It cut the iterations by 20-45 % on the gallery star and
changes nothing on a sphere. Jacobi scaling would do nothing (the CBIE diagonal is exactly ½).

**Cost.** Per frequency, with n_it iterations and s = 1 (single) or 2 (double precision):

| | |
|---|---|
| time | setup O(N) + n_it × 2 × (m N entry evaluations + m N k multiply-adds + a preconditioner solve O(35 N k)) |
| GPU memory | 16 (3m + 5N) k + 16 s (m + N + R) k bytes (Krylov vectors in double precision, product buffers) + 8 s R (N + m) (receiver rows and W) + the directions evaluated at once (limited by `budget_mb`); no N² term |
| RAM | near-field matrix and factors, about 2 kB per element |

**Iterations.** They grow with ka (a = half the largest dimension) and near interior resonances; `estimate_cost`
and the dry run assume 12 + 3 ka per solve at tol = 10⁻⁵ (proportional to log(1/tol)), which fits the gallery star
and overestimates a sphere. Thin walls make LSQR slow: it follows the spread of the singular values of A, which
nearly coincident faces widen, whereas GMRES follows the eigenvalues of the second-kind operator. On the gallery
(examples/benchmark/thin_walls.json) LSQR took 70-717 iterations on the boat, 94-902 on the mug and 91-376 on the
bell, alike with 0, 20 or 60 CHIEF points and with an exact LU of S; GMRES on the square CBIE took 14-41, 19-54
and 21-41 at the frequencies the check below accepts (two products per LSQR iteration, one per GMRES iteration).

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
a sphere at ka = π. That difference was 0.01 to 5 times ρ, so the threshold is empirical.
On the boat above 6 kHz most frequencies are rejected and LSQR remains slow; no preconditioner tried (near-field
ILU or exact LU, wider near field) helped there. `krylov="lsqr"` always gives the CHIEF least-squares table,
`krylov="gmres"` always the CBIE one. The table stores, per frequency, the method, iterations, final residual
estimate, products, convergence and probe residual (`solver_krylov`, `solver_iterations`, `solver_residual`,
`solver_products`, `solver_converged`, `solver_chief_residual`).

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
| thin walls (mug, pipe), 95th percentile | 2.8 %, 0.29 % | 3.6 %, 1.1 % |
| wine bottle resonance (bempp-cl: 145.35 Hz, half width 0.063 Hz, 61.4 dB) | 144.66 Hz, 0.061 Hz, 61.6 dB | 144.90 Hz, 0.166 Hz, 52.9 dB |
| elbow pipe resonance (bempp-cl: 1448.0 Hz) | 1447.0 Hz | 1442.3 Hz |
| relative solve time (GPU) | 1 | 1.1-1.5 |

Away from resonances both agree with bempp-cl to the same level. At the sharp Helmholtz resonance of the bottle the
constant-element Burton-Miller system introduces artificial damping (2.7 times the width, 8.6 dB less at the peak);
bempp-cl uses Burton-Miller with piecewise-linear elements and does not show it. CBIE + CHIEF therefore remains the
default.
Burton-Miller is kept for thick bodies at high ka, where CHIEF points may fall on nodal surfaces of an interior
mode: if CHIEF results look suspicious at some frequencies, solving with both formulations is a quick check.

## Accuracy guidelines

* Element size ≤ λ/6 for every element, measured by its longest edge. The report prints the resulting frequency
  limit, the 95th percentile and how many elements are larger at the highest frequency: a mean edge below λ/6 can
  hide a few large triangles, which CAD exports often have. The error of constant elements falls with the square of
  the element size (examples/validation_sphere).
* Closed, consistently oriented surface. Assemblies exported from CAD usually are not: merge them with
  `stl2bem-prep` (voxel union).
* Thin plates: with exact static integration a plate thinner than the elements is no longer singular, but the CBIE
  of a body of vanishing thickness becomes ill-conditioned; check with two meshes.
* Sharp resonances: single precision (the default) loses accuracy where the response peaks strongly, because small
  rounding errors in the matrix are amplified there. Use `--precision double` near such peaks (twice the matrix
  memory).

## Memory and time

Dense matrices: memory ~ N² × 8 bytes on the GPU (A, factorized in place), ~ N² × 40 bytes on the CPU (A in single,
A and AᴴA in double). Time per frequency grows as N³ (factorization) + R·N·D for R receivers and D directions
(N²·D when solving per direction). Memory for N elements with CHIEF points (single precision): GPU about 0.7 GB +
8 bytes × N², CPU about 0.5 GB + 40 bytes × N², plus the block of directions solved at once; Burton-Miller needs
8 bytes × N² more on the GPU (`estimate_cost`, validation.md#performance). 24,300 elements take 6.0 GB.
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
* C. Ericson, *Real-Time Collision Detection*, 2005 (closest point on a triangle).
* J. H. DiBiase, "A high-accuracy, low-latency technique for talker localization in reverberant environments using
  microphone arrays", PhD thesis, Brown University, 2000 (SRP-PHAT).
