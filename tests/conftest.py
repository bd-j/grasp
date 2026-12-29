"""Shared pytest configuration for the grasp test suite."""

import jax

# grasp requires float64 throughout (PLAN.md D9); the library itself never
# changes this setting, so the test suite enables it once here.
jax.config.update("jax_enable_x64", True)
