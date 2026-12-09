"""Paper-style DGP."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRUE_BETA = -0.42


def generate(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.default_rng(seed)
    meeting = rng.binomial(1, 0.4, size=n)
    experience = rng.normal(5, 2, size=n)
    noise = rng.normal(0, 0.35, size=n)
    log_throughput = 2.1 + TRUE_BETA * meeting + 0.05 * experience + noise
    return pd.DataFrame(
        {"meeting": meeting, "experience": experience, "log_throughput": log_throughput}
    )
