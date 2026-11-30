"""Synthetic bids for revenue-weighted recall.

Real bids are not public. Each item gets one bid from a log-normal distribution, heavy-tailed
like real ad prices, scaled so the mean bid is 1. Bids are independent of the item and the
model, so a model that never sees them should score about the same revenue-weighted recall as
plain recall. The metric exists to catch methods that change which items survive.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def synthetic_bids(items: int, sigma: float = 1.0, seed: int = 0) -> NDArray[np.float64]:
    bids = np.random.default_rng(seed).lognormal(mean=0.0, sigma=sigma, size=items)
    scaled: NDArray[np.float64] = bids / bids.mean()
    return scaled
