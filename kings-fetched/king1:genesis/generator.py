"""Genesis baseline generator — the un-earnable floor that seeds the throne.

Deliberately simple: each series is a linear trend + one or two seasonal
sinusoids + light AR(1) noise, with an occasional level shift. That is enough
structure for a Toto2 model to learn something real (so the genesis king trains
a valid checkpoint), but it is a LOW bar — any miner whose data captures richer
dynamics should clear it easily. Its job is only to stop the genesis throne from
being handed, unearned, to whoever submits first: a challenger must actually
beat this floor to take the crown.

Fully seed-deterministic (the trainer audits this): every draw comes from a
single ``np.random.default_rng(seed)`` stream, so two runs at the same seed
produce byte-identical corpora. No wall-clock, no os.urandom, no un-seeded RNG.

The class MUST be named ``Generator`` and subclass
``cascade.interface.DataGenerator``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from cascade.interface import DataGenerator

# Seasonal periods a forecaster should find easy — daily/weekly/monthly/yearly
# shapes plus a couple of business cycles.
_PERIODS = (7.0, 12.0, 24.0, 30.0, 52.0, 96.0, 168.0, 365.0)


class Generator(DataGenerator):
    def __init__(self, config_dir: str, *, seed: int) -> None:
        cfg_path = Path(config_dir) / "config.json"
        self._cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        self._seed = int(seed)
        self._min_len = int(self._cfg.get("min_length", 128))
        self._max_len = int(self._cfg.get("max_length", 2048))

    @property
    def name(self) -> str:
        return "genesis-baseline-trend-seasonal-noise"

    def generate(self, n_series: int) -> Iterator[np.ndarray]:
        rng = np.random.default_rng(self._seed)
        for _ in range(n_series):
            length = int(rng.integers(self._min_len, self._max_len + 1))
            t = np.arange(length, dtype=np.float64)

            # 1) Linear trend around a random level.
            level = rng.normal(0.0, 1.0)
            slope = rng.normal(0.0, 0.01)
            series = level + slope * t

            # 2) One or two clean seasonal sinusoids (periods scaled to fit).
            for _ in range(int(rng.integers(1, 3))):
                period = float(rng.choice(_PERIODS))
                if period >= length:                     # too long to show a cycle
                    period = max(2.0, length / 3.0)
                amp = rng.uniform(0.3, 2.0)
                phase = rng.uniform(0.0, 2.0 * np.pi)
                series += amp * np.sin(2.0 * np.pi * t / period + phase)

            # 3) Light AR(1) noise — mild autocorrelation, small variance.
            phi = rng.uniform(0.0, 0.6)
            sigma = rng.uniform(0.05, 0.4)
            noise = np.empty(length, dtype=np.float64)
            noise[0] = rng.normal(0.0, sigma)
            for i in range(1, length):
                noise[i] = phi * noise[i - 1] + rng.normal(0.0, sigma)
            series += noise

            # 4) Occasional single level shift (a cheap regime change).
            if rng.random() < 0.15:
                at = int(rng.integers(length // 4, max(length // 4 + 1, 3 * length // 4)))
                series[at:] += rng.normal(0.0, 1.5)

            yield series.astype(np.float64)
