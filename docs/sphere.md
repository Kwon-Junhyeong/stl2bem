[Back to validation](../README.md#validation)

# Pressure around a rigid sphere

The two meshes approximate a sphere of radius 10 mm. The four probes are 12 mm from its centre along the positive and negative x and y axes. Each frequency has 36 source azimuths at 10° intervals.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="../docs/art/accuracy-small.png">
    <img src="../docs/art/accuracy.png" width="896" alt="Increasing the surface resolution from 320 to 1,280 triangles reduces the maximum error from 4 percent to under 1 percent.">
  </picture>
</p>

The solver evaluates both meshes at the same 144 combinations of probe and source. At each frequency divide the L2 norm of the complex differences by the L2 norm of the exact values. The maximum of these 48 errors occurs at 24 kHz for both meshes. It is not a bound on every probe.

## Reproduce the comparison

Download [sphere.py](../examples/scenes/sphere.py) and run it in a folder without existing sphere results.

```bash
python sphere.py
```

The CPU and GPU paths use double precision. The plotted run used `python sphere.py --gpu`. The output `sphere.npz` includes both numerical solutions, the analytical values and the two error curves. See the [separate 769-frequency test](validation.md#frequency-response-up-to-24-khz) for a denser frequency grid.
