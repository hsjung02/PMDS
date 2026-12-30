"""Phase-Modulated Dynamical System (PMDS) on SE(3) and Euclidean R^d."""

from typing import Literal

import numpy as np

from pmds.geometry import (
    Adjoint,
    MatrixExp6,
    MatrixLog6,
    MatrixLog6_batch,
    TransInv,
    dexpInv6,
)
from pmds.matrix import (
    EPS,
    Phase,
    TaskError,
    TaskPosition,
    TaskPositions,
    TaskVelocity,
    _as_pd_weight,
    _inner,
    _perp,
)

Space = Literal["se3", "euclidean"]


class PMDS:
    """Single-demonstration Phase-Modulated Dynamical System on SE(3) or Euclidean R^d.

    Follows a demonstrated trajectory ``demo`` sampled every ``dt`` seconds:

    - ``space="se3"`` (default): ``demo`` has shape ``(N, 4, 4)`` in SE(3) and
      velocities are body twists ``[vx, vy, vz, wx, wy, wz]`` in ``[m/s, rad/s]``.
    - ``space="euclidean"``: ``demo`` has shape ``(N, d)`` in R^d and
      velocities are d-dimensional Euclidean vectors.

    Typical control loop::

        model.reset(X0)
        for step in ...:
            V_cmd = model.gvf(X)
            # Execute motion on the robot / simulator to obtain actual velocity V_actual
            model.update_phase(X, V_actual, dt_control)
    """

    def __init__(
        self,
        demo: TaskPositions,
        dt: float = 0.001,
        k: float = 1.0,
        weight=None,
        projection_eps: float = EPS,
        space: Space = "se3",
    ) -> None:
        """Create a PMDS model from a sequence of poses or Euclidean points.

        ``weight=None`` uses the identity metric of size ``dim`` (6 for SE(3),
        ``d`` for R^d). ``projection_eps`` thresholds the squared weighted
        tangent speed ``<mvf, mvf>_W`` and governs both perpendicular projection
        in ``cvf`` and the zero-tangent unit-rate continuation branch in
        ``update_phase``.
        """
        if not isinstance(space, str):
            raise ValueError("space must be 'se3' or 'euclidean'")
        space_norm = space.lower()
        if space_norm not in ("se3", "euclidean"):
            raise ValueError(f"space must be 'se3' or 'euclidean', got {space!r}")
        self.space: Space = space_norm  # type: ignore[assignment]

        points = np.asarray(demo, dtype=float)
        if self.space == "se3":
            if points.ndim != 3 or points.shape[1:] != (4, 4) or len(points) < 2:
                hint = " (pass space='euclidean' for (N, d) Euclidean trajectories)" if points.ndim == 2 else ""
                raise ValueError(
                    f"for space='se3', demo must have shape (N, 4, 4) with N >= 2, got {points.shape}{hint}"
                )
            self.dim = 6
        else:
            if points.ndim != 2 or points.shape[1] < 1 or len(points) < 2:
                raise ValueError(
                    f"for space='euclidean', demo must have shape (N, d) with N >= 2 and d >= 1, got {points.shape}"
                )
            self.dim = int(points.shape[1])

        if not np.all(np.isfinite(points)):
            raise ValueError("demo points must be finite")

        self.dt = float(dt)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be finite and positive")

        self.k = float(k)
        if not np.isfinite(self.k):
            raise ValueError("k must be finite")

        self.projection_eps = float(projection_eps)
        if not np.isfinite(self.projection_eps) or self.projection_eps <= 0.0:
            raise ValueError("projection_eps must be finite and positive")

        self.points = points.copy()
        self.weight = _as_pd_weight(weight, self.dim)
        self.weight_inverse = np.linalg.inv(self.weight)

        self.points_length = len(points) - 1
        self.duration = self.points_length * self.dt

        self.s = 0.0
        self._reference_stop: float | None = None

        self.exp_function = MatrixExp6
        self.log_function = MatrixLog6
        self.dexp_inverse_function = dexpInv6
        self.inverse_function = TransInv
        self.adjoint_function = Adjoint

        if self.space == "se3":
            self._delta = np.stack(
                [
                    np.zeros(6)
                    if np.array_equal(start, end)
                    else self.log_function(self.inverse_function(start) @ end)
                    for start, end in zip(points[:-1], points[1:])
                ]
            )
        else:
            self._delta = points[1:] - points[:-1]

        self.last_error = np.zeros(self.dim)

    def _as_euclidean_state(self, X: TaskPosition) -> TaskPosition:
        arr = np.asarray(X, dtype=float)
        if arr.shape != (self.dim,):
            raise ValueError(f"expected state of shape ({self.dim},) for space='euclidean', got {arr.shape}")
        return arr

    def reset(self, T: TaskPosition | None = None) -> Phase:
        """Reset phase to 0.0, or to the nearest demonstrated state to ``T``."""
        if T is None:
            self.s = 0.0
        else:
            self.set_s_from_point(T)

        return self.s

    def set_s_from_point(self, T: TaskPosition) -> Phase:
        """Set phase to the demonstrated sample minimizing weighted error."""
        if self.space == "se3":
            Tinv = self.inverse_function(T)
            errors = MatrixLog6_batch(np.einsum("ij,njk->nik", Tinv, self.points))
        else:
            x = self._as_euclidean_state(T)
            errors = self.points - x
        costs = np.einsum("ni,ij,nj->n", errors, self.weight, errors)
        self.s = float(min(int(np.argmin(costs)) * self.dt, self.duration))

        return self.s

    def set_reference_stop(self, phase: Phase | None) -> None:
        """Stop the reference at a pending phase boundary, in demonstration seconds.

        At/beyond this phase the reference state is fixed and its tangent is
        zero, so the contracting field regulates the full state error. ``None``
        resumes the full reference. Call between completed control intervals,
        before computing a new field.
        """
        if phase is not None:
            phase = float(phase)
            if not np.isfinite(phase) or not 0.0 <= phase <= np.nextafter(self.duration, np.inf):
                raise ValueError("reference stop must lie in [0, duration]")
            phase = min(phase, self.duration)
        self._reference_stop = phase

    def _index(self) -> tuple[int, float]:
        phase = self.s if self._reference_stop is None else min(self.s, self._reference_stop)
        if phase >= self.duration:
            return len(self.points) - 2, 1.0
        quotient = float(np.clip(phase / self.dt, 0.0, len(self.points) - 1))
        index = int(np.clip(np.floor(quotient), 0, len(self.points) - 2))

        return index, quotient - index

    def _phase_pose(self) -> TaskPosition:
        index, factor = self._index()
        if self.space == "se3":
            return self.points[index] @ self.exp_function(factor * self._delta[index])
        return self.points[index] + factor * self._delta[index]

    def _phase_twist(self) -> TaskVelocity:
        if (
            self.s < 0.0
            or self.s >= self.duration - 1e-14
            or (self._reference_stop is not None and self.s >= self._reference_stop)
        ):
            return np.zeros(self.dim)
        index, _ = self._index()

        return self._delta[index] / self.dt

    def _error(self, T: TaskPosition, desired: TaskPosition | None = None) -> TaskError:
        ref = self._phase_pose() if desired is None else desired
        if self.space == "se3":
            return self.inverse_function(T) @ ref
        return self._as_euclidean_state(ref) - self._as_euclidean_state(T)

    def mvf(
        self,
        T: TaskPosition,
        *,
        reference: tuple[TaskPosition, TaskVelocity] | None = None,
    ) -> TaskVelocity:
        """Transport the reference tangent to ``T``.

        A supplied ``(state, tangent)`` pair replaces the recorded sample for
        this evaluation only. Tangents are per second of demonstrated phase.
        """
        if self.space == "se3":
            if reference is None:
                return self.adjoint_function(self._error(T)) @ self._phase_twist()
            desired, tangent = reference
            return self.adjoint_function(self._error(T, desired)) @ tangent

        # In Euclidean R^d (Abelian Lie group), Ad_E = I_d.
        self._as_euclidean_state(T)
        if reference is None:
            return self._phase_twist().copy()
        _, tangent = reference
        return np.asarray(tangent, dtype=float).copy()

    def spring(
        self,
        T: TaskPosition,
        *,
        reference: tuple[TaskPosition, TaskVelocity] | None = None,
    ) -> TaskVelocity:
        """Full-space Riemannian gradient toward the reference."""
        desired = None if reference is None else reference[0]
        if self.space == "se3":
            error_matrix = self._error(T, desired)
            error = self.log_function(error_matrix)
            return self.weight_inverse @ self.dexp_inverse_function(error).T @ self.weight @ error
        # In Euclidean R^d, dexp_e^{-1} = I_d so W^{-1} I_d^T W e = e = x_d - x.
        return self._error(T, desired)

    def cvf(
        self,
        T: TaskPosition,
        mvf: TaskVelocity | None = None,
        *,
        reference: tuple[TaskPosition, TaskVelocity] | None = None,
    ) -> TaskVelocity:
        """Contract toward the reference orthogonally to ``mvf`` in the ``W`` metric."""
        spring = self.spring(T, reference=reference)

        if mvf is None:
            mvf = self.mvf(T, reference=reference)

        return _perp(spring, mvf, self.weight, eps=self.projection_eps)

    def gvf(self, T: TaskPosition) -> TaskVelocity:
        """Return the guiding velocity ``mvf(T) + k * cvf(T)`` without advancing phase."""
        mvf = self.mvf(T)
        cvf = self.cvf(T, mvf)
        self.last_error = cvf.copy()

        return mvf + self.k * cvf

    def update_phase(
        self,
        T: TaskPosition,
        V: TaskVelocity,
        dt: float | None = None,
    ) -> Phase:
        """Advance phase from the pre-step state ``T`` and executed velocity ``V``."""
        mvf = self.mvf(T)

        den = _inner(mvf, mvf, self.weight)
        if den < self.projection_eps:
            sdot = 1.0
        else:
            sdot = _inner(mvf, V, self.weight) / den

        _dt = dt if dt is not None else self.dt

        self.s += sdot * _dt
        self.s = float(np.clip(self.s, 0.0, self.duration))

        return self.s

    @property
    def phase(self) -> Phase:
        """Current phase ``s`` in demonstration seconds."""
        return self.s

    @property
    def goal(self) -> TaskPosition:
        """Final demonstrated state."""
        return self.points[-1].copy()

    @property
    def reference(self) -> TaskPosition:
        """Demonstrated state at the current phase."""
        return self._phase_pose()
