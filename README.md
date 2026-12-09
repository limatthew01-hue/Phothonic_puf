# Photonic PUF simulation

Python models for optical power in ideal interferometer networks with
simulated fabrication variation.

## Optical model check

```sh
python -m pip install numpy matplotlib
python verify_optical_model.py
```

The [recorded run](results/optical-model-check.json) checks 361 phase points
of a single ideal Mach–Zehnder interferometer against the analytical
`cos²(phase / 2)` output and verifies total normalized output power. The
largest absolute analytical error was `6.66e-16`. A seeded run then
evaluated 500 shared phase vectors across 20 modeled eight-stage chips.
All 10,000 normalized power values lay between zero and one.

These are numerical checks of a lossless model. They do not establish
fabricated-device performance or physical repeatability. The two-port
analytical comparison uses the normalized output power and is independent
of the separate machine-learning comparisons in this repository.
