"""Verify the shared trainer without loading the planned native model."""
from importlib.metadata import version

from particle_sliders.engine import DEFAULT_PRESET, PG_VERSION
from hypergan.backend import recipe


def test_pinned_runtime_resolves_stock_unified_v20():
    assert version("particle-sliders-core") == PG_VERSION == version("particlegan") == "0.18.0"
    assert DEFAULT_PRESET == "unified_v20"
    resolved = recipe(DEFAULT_PRESET, ema_decay=0.0)
    assert resolved.critic_formulation == resolved.prior_regularizer == DEFAULT_PRESET
    assert resolved.optimizer_family == "unified_v20_equil"
