"""Evidence for a one-sided limit on a fixed grid of sampled pressures."""
from __future__ import annotations

import numpy as np

from ._inputs import positive_count
from .changes import _levels
from .ratios import _ratio_bounds
from .report import _azimuths


def _microphones(count, microphone, reference):
    def index(number, name):
        if number is None:
            return None
        number = positive_count(number, name)
        if number > count:
            raise ValueError(f"{name} exceeds the microphone count")
        return number - 1

    mic = index(microphone, "microphone")
    ref = index(reference, "reference")
    rows = [i for i in range(count) if i != ref and (mic is None or mic == i)]
    if not rows:
        raise ValueError("choose a microphone different from the reference")
    return rows, ref


class _Evidence:
    """Keep counts and one example of each outcome per receiver."""

    def __init__(self, base, limit, floor, rows, reference):
        self.limit = limit
        self.floor = floor
        self.rows = rows
        self.reference = reference
        az, self.el = base.az_el
        self.az = _azimuths(az)
        self.radii = None if base.sources is None else np.linalg.norm(base.sources, axis=1)
        n = len(rows)
        self.over = np.zeros(n, dtype=np.int64)
        self.weak = np.zeros(n, dtype=np.int64)
        self.uncertain = np.zeros(n, dtype=np.int64)
        self.witness = [None] * n
        self.ambiguity = [None] * n
        self.peak = [None] * n

    def _range(self, values):
        if self.reference is None:
            if len(self.rows) != len(values[0]):
                values = [p[self.rows] for p in values]
            return _levels(values[::2], values[1::2], self.floor)[-2:]
        return _ratio_bounds(values, self.rows, self.reference, self.floor)

    def add(self, hz, values, *, withdrawals=None):
        low, high = self._range(values)
        spread = high - low
        lower, upper = low - spread, high + spread
        weak = ~np.isfinite(low)
        over = lower > self.limit
        uncertain = ~over & (upper > self.limit)
        if withdrawals is not None:
            a, b = self._range(values[:-2])
            prior = a - (b - a)
            lost = (prior > self.limit) & ~over
        self.over += over.sum(axis=1)
        self.weak += weak.sum(axis=1)
        self.uncertain += uncertain.sum(axis=1)

        def sample(i, j):
            info = dict(source=int(j + 1), frequency_hz=float(hz), azimuth_deg=float(self.az[j]),
                        elevation_deg=float(self.el[j]),
                        distance_m=None if self.radii is None else float(self.radii[j]))
            if weak[i, j]:
                return dict(info, weak=True, min_db=None, max_db=None, lower_db=None, upper_db=None)
            return dict(info, weak=False, min_db=float(low[i, j]), max_db=float(high[i, j]),
                        lower_db=float(lower[i, j]), upper_db=float(upper[i, j]))

        def keep(rows, i, j, field, value):
            previous = rows[i]
            if (previous is None or value > previous[field] or
                    (value == previous[field] and hz < previous["frequency_hz"])):
                rows[i] = sample(i, j)

        for i in range(len(low)):
            if withdrawals is not None and lost[i].any():
                j = lost[i].argmax()
                withdrawals.append(dict(sample(i, j), microphone=self.rows[i] + 1,
                                        previous_lower_db=float(prior[i, j])))
            if over[i].any():
                j = np.nanargmax(lower[i])
                keep(self.witness, i, j, "lower_db", lower[i, j])
            if weak[i].any():
                previous = self.ambiguity[i]
                if previous is None or not previous["weak"] or hz < previous["frequency_hz"]:
                    self.ambiguity[i] = sample(i, weak[i].argmax())
            elif not self.weak[i] and uncertain[i].any():
                j = np.where(uncertain[i], upper[i], -np.inf).argmax()
                keep(self.ambiguity, i, j, "upper_db", upper[i, j])
            if not self.weak[i]:
                j = high[i].argmax()
                keep(self.peak, i, j, "max_db", high[i, j])
        return over.sum(axis=1)


class Survey:
    """Each extra mesh can widen the range or invalidate a sample, never narrow it."""

    def __init__(self, base, pairs, limit, floor, shift, *, extending,
                 microphone=None, reference=None):
        self.base = base
        self.shift = shift
        self.pairs = pairs
        self.rows, self.ref = _microphones(len(shift), microphone, reference)
        self.initial = _Evidence(base, limit, floor, self.rows, self.ref) if extending else None
        self.current = _Evidence(base, limit, floor, self.rows, self.ref)
        self.candidates = np.zeros((len(self.rows), len(base.freqs)), dtype=np.int64)
        self.checked = np.zeros(len(base.freqs), dtype=bool)
        self.history = []

    def record(self, k, values):
        examples = [] if self.candidates[:, k].any() else None
        counts = self.current.add(self.base.freqs[k], values, withdrawals=examples)
        self.checked[k] = True
        if self.initial is not None:
            self.history.append(dict(frequency_hz=float(self.base.freqs[k]),
                                     previous_violations=self.candidates[:, k].tolist(),
                                     violations=counts.tolist(), withdrawn_examples=examples or []))

    def states(self):
        # An untested violation may survive. An untested pass may become uncertain.
        now = self.current
        blocked = (now.weak + now.uncertain) > 0
        if self.initial is not None:
            old = self.initial
            blocked |= (old.over + old.weak + old.uncertain) > 0
        possible = self.candidates[:, ~self.checked].any(axis=1)
        complete = self.checked.all()
        over = now.over > 0
        status = np.select([over, possible, blocked, complete],
                           ["violation", "pending", "unresolved", "within"], default="pending")
        if over.any():
            overall = "violation"
        elif possible.any():
            overall = "pending"
        elif blocked.any():
            overall = "unresolved"
        else:
            overall = "within" if complete else "pending"
        return overall, status

    def remaining(self, goal, order):
        """Frequencies that can still affect the requested answer, in priority order."""
        available = np.flatnonzero(~self.checked)
        if goal == "all" or not len(available):
            return available
        overall, status = self.states()
        if goal == "any" and overall != "pending":
            return available[:0]
        candidates = self.candidates[status == "pending"][:, available] > 0
        if goal == "each" or not candidates.any():
            candidates[~candidates.any(axis=1)] = True
        score = candidates.sum(axis=0)
        valid = score > 0
        rank = score[valid] if order == "coverage" else np.zeros(valid.sum())
        indices = available[valid]
        return indices[np.lexsort((self.base.freqs[indices], rank))[::-1]]

    def summary(self, goal, order):
        now, old = self.current, self.initial
        overall, states = self.states()
        remaining = self.remaining(goal, order)
        complete = bool(self.checked.all())
        hz = self.base.freqs
        rows = []
        samples = int(self.checked.sum()) * len(self.base.doa)
        for i, status in enumerate(states):
            counts = dict(violation=int(now.over[i]), weak=int(now.weak[i]),
                          uncertain=int(now.uncertain[i]))
            counts["within"] = samples - sum(counts.values())
            mic = self.rows[i]
            row = dict(microphone=mic + 1, position_m=self.base.positions[mic].tolist(),
                       max_shift_m=float(self.shift[mic]), status=str(status),
                       checked_counts=counts,
                       witness=now.witness[i], ambiguity=now.ambiguity[i],
                       largest_increase=now.peak[i] if complete and not now.weak[i] else None)
            if old is not None:
                previous = ("violation" if old.over[i] else
                            "unresolved" if old.weak[i] or old.uncertain[i] else "within")
                row.update(previous_status=previous, previous_witness=old.witness[i],
                           previous_ambiguity=old.ambiguity[i],
                           possible_violations=int(self.candidates[i, ~self.checked].sum()),
                           withdrawn=int(self.candidates[i, self.checked].sum() - now.over[i]))
            rows.append(row)
        ref = self.ref
        return dict(status=overall, goal=goal, finished=not len(remaining), complete=complete,
                    reference=None if ref is None else ref + 1,
                    reference_position_m=None if ref is None else self.base.positions[ref].tolist(),
                    reference_shift_m=None if ref is None else float(self.shift[ref]),
                    limit_db=now.limit, floor=now.floor, pairs=self.pairs,
                    sources=len(self.base.doa), checked_hz=hz[self.checked].tolist(),
                    unchecked_hz=hz[~self.checked].tolist(),
                    next_hz=float(hz[remaining[0]]) if len(remaining) else None,
                    microphones=rows, history=self.history)
