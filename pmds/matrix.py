"""Weighted inner products, perpendicular projection, and shared constants."""

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Scalar: TypeAlias = float
Phase: TypeAlias = float
TaskPosition: TypeAlias = NDArray[np.float64]
TaskPositions: TypeAlias = NDArray[np.float64]
TaskError: TypeAlias = NDArray[np.float64]
TaskVelocity: TypeAlias = NDArray[np.float64]

# Default cutoff on squared weighted tangent speed <mvf, mvf>_W.
EPS: float = 1e-2
# SE(3) metric weight used in the RA-L demonstration replays:
# diag(1, 1, 1, 0.1, 0.1, 0.1) on [linear (m/s), angular (rad/s)].
DEFAULT_SE3_WEIGHT: tuple[float, ...] = (1.0, 1.0, 1.0, 0.1, 0.1, 0.1)


def _as_pd_weight(weight, dimension: int) -> NDArray[np.float64]:
    if weight is None:
        matrix = np.eye(dimension)
    else:
        if isinstance(weight, str):
            weight = weight.split(",")
        value = np.asarray(weight, dtype=float)
        if value.ndim == 0:
            matrix = float(value) * np.eye(dimension)
        elif value.ndim == 1 and value.size == dimension:
            matrix = np.diag(value)
        elif value.shape == (dimension, dimension):
            matrix = value.copy()
        else:
            raise ValueError(
                f"weight must be scalar, ({dimension},), or ({dimension},{dimension})"
            )
    if not np.all(np.isfinite(matrix)) or not np.allclose(matrix, matrix.T, atol=1e-10):
        raise ValueError("weight must be finite and symmetric")
    if np.min(np.linalg.eigvalsh(matrix)) <= 0.0:
        raise ValueError("weight must be positive definite")
    return matrix


def _inner(x: NDArray[np.float64], y: NDArray[np.float64], W: NDArray[np.float64]) -> float:
    return x.T @ W @ y


def _perp(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    W: NDArray[np.float64],
    eps: float = EPS,
) -> NDArray[np.float64]:
    den = _inner(y, y, W)
    if den < eps:
        return x
    return x - _inner(y, x, W) / den * y
