"""Match the cavity and port to the radiation load on the opening."""
import warnings

import numpy as np
from scipy import linalg


def _coefficients(k, eigenvalues, height):
    """Evaluate the pair of modal impedances or their regular parts near a pole."""
    root = np.sqrt(eigenvalues)
    with np.errstate(under="ignore"):
        q = np.sqrt(abs((root - k) * (root + k)))
    q[root == 0] = k
    phase = q * height
    wave = root < k
    sine = np.sin(phase)
    cosine = np.cos(phase)
    # For a thin section D / (D - B) tends to 2 / phase**2. Keep the
    # amplitude as an unknown before the ratio exceeds about 5000.
    pole = np.where(wave, abs(sine) <= .08, phase <= .02)
    sign = np.where(wave & (cosine < 0), -1., 1.)
    d = np.zeros_like(q)
    b = np.zeros_like(q)
    inverse = np.zeros_like(q)

    live = wave & ~pole
    b[live] = -1 / (q[live] * sine[live])
    d[live] = b[live] * cosine[live]
    live = ~wave & ~pole
    t = phase[live]
    d[live] = 1 / (q[live] * np.tanh(t))
    with np.errstate(under="ignore"):
        b[live] = 2 * np.exp(-t) / (q[live] * -np.expm1(-2 * t))

    # Store 1/D and B - sign D at a pole. At cutoff B - D tends to -height/2.
    near = wave & pole
    inverse[near] = -q[near] * sine[near] / cosine[near]
    b[near] = -(sine[near] / q[near]) / (1 + sign[near] * cosine[near])
    near = ~wave & pole & (q > 0)
    inverse[near] = q[near] * np.tanh(phase[near])
    b[near] = -np.tanh(.5 * phase[near]) / q[near]
    b[phase == 0] = -.5 * height
    return d, b, pole, inverse[pole], sign[pole]


def _interface(k, room, neck, depth, length, radiation, limit):
    """Assemble the two fluxes and any pole amplitudes in area-weighted coordinates."""
    c, _, cavity, ci, _ = _coefficients(k, room[0], depth)
    d, b, duct, di, sign = _coefficients(k, neck[0], length)
    sw = np.sqrt(neck[2])
    m = len(sw)
    order = 2 * m + len(ci) + len(di)
    if order > limit:
        raise ValueError(f"the interface needs {order} rows, exceeding max_order={limit}")
    if not np.isfinite(radiation).all():
        raise ArithmeticError("the radiation load is not finite")
    a = np.zeros((order, order), dtype=complex, order="F")
    w, g = slice(0, m), slice(m, 2 * m)
    upper = sw[:, None] * neck[1]
    lower = sw[:, None] * room[1]
    a[w, w] = (upper * d) @ upper.T
    a[g, g] = a[w, w] + sw[:, None] * radiation / sw
    a[w, w] += (lower * c) @ lower.T
    a[w, g] = -(upper * b) @ upper.T
    a[g, w] = a[w, g].T
    # Scale pole amplitudes by a length. A large load such as -i/k needs the
    # flux rows and the pressure columns to have comparable magnitudes.
    h = max(np.linalg.norm(sw), np.linalg.norm(a[g, g], np.inf))
    j = 2 * m + len(ci)
    a[w, 2*m:j] = h * lower[:, cavity]
    a[w, j:] = h * upper[:, duct]
    a[g, j:] = -a[w, j:] * sign
    a[2*m:, :2*m] = a[:2*m, 2*m:].T
    i = np.arange(2 * m, order)
    a[i, i] = -h**2 * np.r_[ci, di]
    return a, sw


def _solve_rows(a, rows, system):
    """Solve X A = rows and check each residual in the original equations."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", linalg.LinAlgWarning)
            lu, piv = linalg.lu_factor(a)
        rc, info = linalg.lapack.zgecon(lu, linalg.norm(a, 1))
        if info or not rc > np.finfo(float).eps * len(a):
            raise ArithmeticError(f"the {system} is numerically singular")
        x = linalg.lu_solve((lu, piv), rows.T, trans=1).T
    except (linalg.LinAlgWarning, linalg.LinAlgError) as exc:
        raise ArithmeticError(f"the {system} could not be solved") from exc
    error = np.linalg.norm(x @ a - rows, axis=1)
    if not np.all(error <= 1e-8 * np.linalg.norm(rows, axis=1)):
        raise ArithmeticError(f"the {system} failed the receiver row check")
    return x


def _receiver_map(k, room, neck, depth, length, radiation, receiver, limit):
    """Return H such that microphone pressure is a_m - H a for the sealed response a."""
    a, sw = _interface(k, room, neck, depth, length, radiation, limit)
    g = slice(len(sw), 2 * len(sw))
    rows = np.zeros((len(receiver), len(a)), dtype=complex)
    rows[:, g] = receiver / sw
    return _solve_rows(a, rows, "port interface")[:, g] * sw
