"""Neumann modes and pressure traces of straight ducts with polygonal cross sections."""
import numpy as np
from scipy import linalg
from scipy.sparse import coo_matrix
from scipy.spatial import ConvexHull, Delaunay

from .kernels import QUAD_RULES


def _boundary(vertices, spacing):
    """Subdivide polygon edges without rounding the corners."""
    parts = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        count = int(np.ceil(np.linalg.norm(a - b) / spacing))
        parts.append(np.linspace(a, b, count, endpoint=False))
    return np.vstack(parts)


def _areas(nodes, cells):
    jac = nodes[cells[:, 1:]] - nodes[cells[:, :1]]
    return np.linalg.det(jac) / 2


def _triangulate(nodes):
    """Triangulate a section, omitting roundoff slivers along straight edges."""
    cells = Delaunay(nodes).simplices
    sides = nodes[cells] - nodes[np.roll(cells, 1, axis=1)]
    length2 = np.einsum("ijk,ijk->ij", sides, sides).max(axis=1)
    # The element matrices lose precision as the squared aspect ratio grows.
    return cells[2 * _areas(nodes, cells) > np.sqrt(np.finfo(float).eps) * length2]


def _matches_boundary(cells, first, count):
    """Check that only the consecutive edges of the polygon have one incident face."""
    pairs = cells[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    boundary = np.arange(first, first + count)
    loop = np.column_stack((boundary, np.roll(boundary, 1)))
    edges = np.sort(np.vstack((pairs, loop)), axis=1)
    return np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)


def _mesh_section(cavity, port, spacing, layers):
    """Build matching triangulations on the cavity floor and the port."""
    center = port.mean(axis=0)
    rim = _boundary(port, spacing) - center
    radial = 1 - (1 - np.arange(1, layers + 1) / layers)**(5 / 3)
    opening = np.vstack([center, *[center + r * rim for r in radial]])
    patch = _triangulate(opening)
    hull = ConvexHull(cavity)
    lines = hull.equations
    normals, offset = lines[:, :2], lines[:, 2]
    edge = _boundary(cavity, spacing)
    gap = -(port @ normals.T + offset).max()
    width = min(.2, .3 * gap / np.linalg.norm(rim, axis=1).max())
    rings = [center + (1 + d * width) * rim for d in (1, 2)]
    axes = [np.arange(low + spacing / 2, high, spacing)
            for low, high in zip(cavity.min(axis=0), cavity.max(axis=0))]
    grid = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    keep = np.ones(len(grid), bool)
    for normal, intercept in zip(normals, offset):
        keep &= grid @ normal + intercept < -.4 * spacing
    outer = ConvexHull(rings[-1]).equations
    away = np.zeros(len(grid), bool)
    for row in outer:
        away |= grid @ row[:2] + row[2] > .3 * spacing
    nodes = np.vstack([opening, *rings, edge, grid[keep & away]])
    # Triangulate outside the opening without the closely spaced radial nodes.
    # Otherwise a diagonal can cross the rim before the two meshes are joined.
    start = len(opening) - len(rim)
    cells = _triangulate(nodes[start:]) + start
    cells = np.vstack([patch, cells[cells.max(axis=1) >= len(opening)]])
    area = _areas(nodes, cells)
    if (not len(area) or area.min() <= 0 or np.unique(cells).size != len(nodes)
            or not _matches_boundary(patch, start, len(rim))
            or not _matches_boundary(cells, len(opening) + 2 * len(rim), len(edge))
            or abs(area.sum() / hull.volume - 1) > 1e-10
            or abs(area[:len(patch)].sum() / ConvexHull(port).volume - 1) > 1e-10):
        raise ValueError("the triangulations do not match along the opening")
    return (nodes, cells), (opening, patch)


def _modes(nodes, cells, count, limit):
    """Return squared transverse wavenumbers and mean mode shapes on the opening."""
    pairs = cells[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, ids = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
    size = len(nodes) + len(edges)
    if size > limit:
        raise ValueError(f"the section needs {size} modes, exceeding max_order={limit}")
    dofs = np.column_stack([cells, len(nodes) + ids.reshape(-1, 3)])
    jac = nodes[cells[:, 1:]] - nodes[cells[:, :1]]
    area = np.linalg.det(jac) / 2
    grad = np.array([[-1., -1.], [1., 0.], [0., 1.]]) @ np.linalg.inv(jac).transpose(0, 2, 1)
    mass = np.zeros((6, 6))
    stiffness = np.zeros((len(cells), 6, 6))
    for lam, weight in zip(*QUAD_RULES[7]):
        nxt = np.roll(lam, -1)
        basis = np.r_[lam * (2 * lam - 1), 4 * lam * nxt]
        edge = grad * nxt[:, None] + np.roll(grad, -1, axis=1) * lam[:, None]
        db = np.concatenate((grad * (4 * lam - 1)[:, None], 4 * edge), axis=1)
        mass += weight * np.outer(basis, basis)
        stiffness += weight * db @ db.transpose(0, 2, 1)
    i, j = np.broadcast_arrays(dofs[:, :, None], dofs[:, None, :])

    def assemble(values):
        entries = (values * area[:, None, None]).ravel()
        matrix = coo_matrix((entries, (i.ravel(), j.ravel())), shape=(size, size))
        return matrix.toarray(order="F")

    values, vectors = linalg.eigh(assemble(stiffness), assemble(mass), overwrite_a=True,
                                  overwrite_b=True, driver="gvd")
    if values[1] <= 0 or abs(values[0]) > 1e-7 * values[1]:
        raise ArithmeticError("the constant mode of the section is unresolved")
    values[0] = 0.
    # Only the three edge functions have nonzero mean on a quadratic triangle.
    traces = sum(vectors[dofs[:count, j]] / 3 for j in range(3, 6))
    if np.max(abs(abs(traces[:, 0]) * np.sqrt(area.sum()) - 1)) > 1e-7:
        raise ArithmeticError("the lowest mode varies across the opening")
    return values, traces, area[:count]


def _project(modes, weights):
    _, traces, area = modes
    return ((traces * weights) @ traces.T) * area


def _junction(k, cavity, port, depth, length, *, admittance=False, limit=None):
    """Map upward derivatives to mean pressures, or reverse the map at axial poles."""
    gamma = np.sqrt((port[0] - k*k).astype(complex))
    decay = np.exp(-gamma * length)
    delta = -np.expm1(-2 * gamma * length)
    pole = abs(delta) < 1e-3
    if admittance:
        pole[0] = True
    denominator = gamma * delta
    denominator[pole] = 1.
    diagonal = ((1 + decay**2) / denominator).real
    coupling = (2 * decay / denominator).real
    if pole.any():
        # Near an axial resonance, A = coth(gamma L)/gamma and
        # B = csch(gamma L)/gamma diverge. Keep A times the flux difference
        # as an unknown and evaluate B - sign * A before projection.
        z = gamma[pole]
        sign = np.where(decay[pole].real < 0, -1., 1.)
        ratio = (1 - sign * decay[pole]) / (1 + sign * decay[pole])
        regular = np.divide(ratio, z, out=np.full_like(z, length / 2), where=z != 0)
        diagonal[pole] = 0.
        coupling[pole] = -sign * regular.real
        inverse = (z * delta[pole] / (2 - delta[pole])).real
        modes = port[1][:, pole]
    diag = _project(port, diagonal)
    cross = _project(port, coupling)

    gamma = np.sqrt((cavity[0] - k*k).astype(complex))
    delta = -np.expm1(-2 * gamma * depth)
    # Keep amplitudes near a cavity pole in the interface system.
    near = abs(delta) < .1
    if admittance:
        near[0] = True
    regular = np.zeros(len(gamma))
    regular[~near] = ((2 - delta[~near]) / (gamma[~near] * delta[~near])).real
    top = diag + _project(cavity, regular)
    n = len(diag)
    order = n * (2 if admittance else 1) + np.count_nonzero(near) + np.count_nonzero(pole)
    if limit is not None and order > limit:
        raise ValueError("the interface matrix exceeds max_order")
    if admittance:
        # At low frequencies the uniform pressure grows as 1/k**2 for a
        # fixed flux. Prescribe pressure and solve for both interface fluxes.
        tc = cavity[1][:, near]
        ic = (gamma[near] * delta[near] / (2 - delta[near])).real
        zero = np.zeros_like(tc)
        block = np.block([[top, -cross], [-cross, diag]])
        trace = np.block([[tc, modes], [zero, -modes * sign]])
        inv = np.r_[ic, inverse]
        area = np.tile(port[2], 2)
        matrix = np.block([[block, trace], [trace.T * area, -np.diag(inv)]])
        rhs = np.zeros((len(matrix), n))
        rhs[n:2*n] = np.eye(n)
    elif near.any() or pole.any():
        trace = cavity[1][:, near]
        inv = (gamma[near] * delta[near] / (2 - delta[near])).real
        lower = np.zeros((len(inv), n))
        if pole.any():
            trace = np.column_stack([trace, modes])
            inv = np.r_[inv, inverse]
            lower = np.vstack([lower, sign[:, None] * modes.T * port[2]])
        matrix = np.block([[top, trace], [trace.T * cavity[2], -np.diag(inv)]])
        rhs = np.vstack([cross, lower])
    else:
        matrix, rhs = top, cross
    flux = linalg.solve(matrix, rhs)
    if not np.linalg.norm(matrix @ flux - rhs) <= 1e-8 * np.linalg.norm(rhs):
        raise ArithmeticError("the pressure traces disagree at the cavity opening")
    if admittance:
        result = flux[n:2*n]
    else:
        result = diag - cross @ flux[:n]
    if pole.any() and not admittance:
        result -= (modes * sign) @ flux[-len(sign):]
    weighted = result * port[2][:, None]
    if not np.linalg.norm(weighted - weighted.T) <= 1e-8 * np.linalg.norm(weighted):
        raise ArithmeticError("the aperture pressure map failed reciprocity")
    return result


def port_modes(cavity, port, spacing, layers, limit):
    """Return the aperture triangles and modes of the two air columns."""
    with np.errstate(over="ignore", divide="ignore"):
        extents = np.maximum(np.ptp(cavity, axis=0) / spacing, 1.)
        rim = np.ceil(np.linalg.norm(port - np.roll(port, 1, axis=0), axis=1) / spacing)
        oversized = layers > limit or np.prod(extents) > limit or rim.sum() > limit / layers
    if oversized:
        raise ValueError("section mesh exceeds max_order, increase the spacing or reduce layers")
    outer, inner = _mesh_section(cavity, port, spacing, layers)
    count = len(inner[1])
    return (inner[0][inner[1]], _modes(*outer, count, limit), _modes(*inner, count, limit))
