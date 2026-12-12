"""Chebyshev multidomain pseudospectral solvers (CMD, SICMD) for
reaction-diffusion systems in JAX.

float64 is enabled on import (spectral accuracy needs it).  Set the
environment variable ``CMDJAX_X64=0`` before importing to keep JAX's float32
default, e.g. on consumer GPUs with slow fp64.
"""
import os as _os

import jax as _jax

if _os.environ.get("CMDJAX_X64", "1") != "0":
    _jax.config.update("jax_enable_x64", True)

from .chebyshev import diff_matrices, lobatto_points  # noqa: E402
from .integrators import Simulation  # noqa: E402
from .models import Karma, MinimalVentricular  # noqa: E402
from .multidomain import Grid1D, extend_all  # noqa: E402
from .solvers import BACKENDS, make_solver  # noqa: E402
from .tensor_cmd import TensorCMD  # noqa: E402
from .bidomain import Bidomain  # noqa: E402
from . import fibres, nifti  # noqa: E402,F401  (nibabel is only imported when reading files)

__all__ = ["Grid1D", "Simulation", "Karma", "MinimalVentricular", "make_solver",
           "BACKENDS", "lobatto_points", "diff_matrices", "extend_all", "TensorCMD", "Bidomain",
           "fibres", "nifti"]
__version__ = "0.1.0"
