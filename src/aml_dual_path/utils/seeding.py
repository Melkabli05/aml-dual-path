"""Deterministic seeding for every RNG used by the experiments."""

from __future__ import annotations

import random

import numpy as np
import torch

DEFAULT_SEED = 42


def seed_everything(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Seed Python, NumPy (legacy + Generator) and torch; return a fresh NumPy Generator.

    The exact call sequence matches the one used for the Gate 2 GNN runs
    (``torch.manual_seed``, ``np.random.seed``, ``np.random.default_rng``) so results reproduce.
    Note: multi-threaded CPU scatter-add in torch is still non-deterministic; for bit-exact
    GNN runs additionally call ``torch.set_num_threads(1)``.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)
