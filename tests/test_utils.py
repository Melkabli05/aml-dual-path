import logging

import numpy as np

from aml_dual_path.utils.logging_utils import configure_logging, kv
from aml_dual_path.utils.seeding import seed_everything


def test_seed_everything_is_reproducible() -> None:
    a = seed_everything(7).random(3)
    b = seed_everything(7).random(3)
    np.testing.assert_array_equal(a, b)


def test_kv_and_configure_logging_idempotent() -> None:
    assert kv(model="M1", seed=42) == "model=M1 seed=42"
    configure_logging()
    configure_logging()
    handlers = [h for h in logging.getLogger().handlers if getattr(h, "_aml_handler", False)]
    assert len(handlers) == 1
