"""Reproduce deterministic checks for the lossless linear photonic model."""
import json

import numpy as np

from puf_network import get_response, mzi_transfer, simulate_chip


def main():
    phases = np.linspace(0, 2 * np.pi, 361)
    input_field = np.array([1, 0])
    fields = np.array([mzi_transfer(phase) @ input_field for phase in phases])
    powers = np.abs(fields) ** 2
    closed_form_error = float(np.max(np.abs(powers[:, 1] - np.cos(phases / 2) ** 2)))
    power_balance_error = float(np.max(np.abs(powers.sum(axis=1) - 1)))
    if closed_form_error > 1e-12 or power_balance_error > 1e-12:
        raise ValueError("The MZI disagrees with the ideal analytical model")

    chips = [simulate_chip(n_stages=8, seed=i) for i in range(20)]
    shared_phases = np.random.default_rng(42).uniform(0, 2 * np.pi, (500, 8))
    responses = np.array([[get_response(chip, phase) for phase in shared_phases]
                          for chip in chips])
    if not np.all(np.isfinite(responses) & (responses >= 0) & (responses <= 1)):
        raise ValueError("Invalid simulated normalized output power")

    print(json.dumps({
        "model": "ideal lossless MZI stages with simulated phase offsets",
        "numpy": np.__version__,
        "phase_points": len(phases),
        "closed_form_max_absolute_error": closed_form_error,
        "power_balance_max_absolute_error": power_balance_error,
        "phase_seed": 42,
        "offset_seeds": [0, 19],
        "stages": 8,
        "simulated_devices": responses.shape[0],
        "shared_phase_vectors": responses.shape[1],
        "in_range_responses": responses.size,
        "mean_across_device_standard_deviation": float(responses.std(axis=0).mean()),
    }, indent=2))


if __name__ == "__main__":
    main()
