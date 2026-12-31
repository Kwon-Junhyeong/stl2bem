"""Compute two surface responses at 2 kHz for 72 source directions."""
import numpy as np
import stl2bem as bem

points = [
    [25, -31.909342, 14.5],
    [64.083824, 31.449199, 14.5],
]
angles = np.arange(0, 360, 5)
table = bem.simulate(
    "sensor.stl", points,
    units="mm", mic_units="mm",
    recenter="none",
    receivers="snap",
    freqs=[2000], azimuths=angles,
    out="sensor.h5",
    integration="near", dyn_quad=3,
)
a, b = table.p[:, :, 0]
difference = 20 * np.log10(abs(b / a))
print(table.p.shape)
i = difference.argmin()
print(angles[i], round(difference[i], 2))
