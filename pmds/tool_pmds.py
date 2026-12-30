"""ToolPMDS: bidirectional phase coupling between an end effector and a tool."""

import numpy as np
from numpy.typing import NDArray

from pmds.matrix import (
    EPS,
    Phase,
    Scalar,
    TaskPosition,
    TaskPositions,
    TaskVelocity,
    _inner,
)
from pmds.pmds import PMDS, Space

# Default phase coupling gain (1/s). When one subsystem is held while the other
# tracks its command ideally, the leading phase approaches 1 / K_S seconds ahead.
K_S: float = 1.5


class ToolPMDS:
    """End effector and one tool following their demonstrations with coupled phases.

    The end effector follows the demonstrated poses ``demo`` of shape ``(N, 4, 4)``,
    sampled every ``dt`` seconds, at phase ``s``. The tool follows its demonstrated
    signal of shape ``(N,)`` at phase ``s_q``: a continuous rate signal such as a
    spindle angular velocity, or with ``discrete=True`` a binary 0/1 command such
    as a gripper state. Sample ``n`` holds over ``[n*dt, (n+1)*dt)``, and the last
    sample holds from the demonstration's end onward. Passing ``signal=None``
    reduces ``ToolPMDS`` to standard ``PMDS``.

    Coupling. Each subsystem receives a nominal rate corrected by the phase gap::

        alpha   = nominal_rate      - k_s * (s - s_q)
        alpha_q = tool_nominal_rate + k_s * (s - s_q)

    where ``nominal_rate`` defaults to 1.0 and ``tool_nominal_rate`` defaults to
    ``nominal_rate``.

    End effector. With ``E = T^{-1} T_d(s)``::

        mvf = Ad_E V_d(s)
        cvf = Perp(W^{-1} dexp_e^{-T} W e, mvf)
        V   = alpha * mvf + k * cvf
        s_dot = <mvf, V_actual>_W / <mvf, mvf>_W   (or alpha if <mvf, mvf>_W < projection_eps)

    Supplying ``reference=(T_d, V_d)`` to both ``gvf`` and ``update_phase``
    evaluates these equations at an external reference for that control interval.

    Continuous tool. With ``q = int sigma dt`` and ``q_d(s_q) = int sigma_d ds``::

        sigma_cmd = alpha_q * mvf_q,         s_q_dot = sigma_actual / mvf_q
        sigma_cmd = k * (q_d(s_q) - q),      s_q_dot = alpha_q   (where mvf_q^2 < projection_eps)

    Discrete tool::

        sigma_cmd = mvf_q,    s_q_dot = alpha_q if sigma_actual == mvf_q else 0

    Twists are body twists ``[linear m/s, angular rad/s]``. Both phases are in
    demonstration seconds and are clipped to ``[0, duration]``.
    """

    def __init__(
        self,
        demo: TaskPositions,
        signal: NDArray[np.float64] | None = None,
        *,
        discrete: bool = False,
        dt: Scalar = 0.001,
        k: Scalar = 1.0,
        k_s: Scalar = K_S,
        weight=None,
        projection_eps: Scalar = EPS,
        full_contraction: bool = False,
        space: Space = "se3",
    ) -> None:
        self._pmds = PMDS(demo, dt=dt, k=k, weight=weight, projection_eps=projection_eps, space=space)
        self.space: Space = self._pmds.space
        self.dim: int = self._pmds.dim
        self.dt = self._pmds.dt
        self.duration = self._pmds.duration
        self.k = float(k)
        self.k_s = float(k_s)
        if not np.isfinite(self.k_s) or self.k_s <= 0.0:
            raise ValueError("k_s must be finite and positive")
        self.discrete = bool(discrete)
        self.full_contraction = bool(full_contraction)

        samples = len(self._pmds.points)
        if signal is None:
            self._signal = None
        else:
            self._signal = np.array(signal, dtype=float).reshape(-1)
            if self._signal.size != samples:
                raise ValueError(
                    f"the signal must have {samples} samples, one per pose, got {self._signal.size}"
                )
            if not np.all(np.isfinite(self._signal)):
                raise ValueError("the signal must be finite")
            if self.discrete and not np.isin(self._signal, (0.0, 1.0)).all():
                raise ValueError("a discrete signal must be 0 or 1")
            # q_d at the samples: the integral of the signal held over each interval.
            self._integral = np.concatenate([[0.0], np.cumsum(self._signal[:-1]) * self.dt])

        # The tool's phase and variable start synchronized with the end effector's phase.
        self.reset()

    def reset(self, T: TaskPosition | None = None, *, phase: Phase | None = None) -> Phase:
        """Reset both phases to the nearest pose to ``T``, an explicit ``phase``, or 0.0.

        The tool's cumulative variable ``q`` is initialized on its reference ``q_d(s_q)``.
        """
        if phase is None:
            self._pmds.reset(T)
        else:
            if T is not None:
                raise ValueError("Specify either T or phase")
            phase = float(phase)
            if not 0.0 <= phase <= np.nextafter(self.duration, np.inf):
                raise ValueError("phase must be in [0, duration]")
            self._pmds.s = min(phase, self.duration)
        self._tool_phase = self.phase
        self._q = self._tool_reference(self._tool_phase)
        return self.phase

    def gvf(
        self,
        T: TaskPosition,
        *,
        reference: tuple[TaskPosition, TaskVelocity] | None = None,
        nominal_rate: Scalar = 1.0,
        tool_nominal_rate: Scalar | None = None,
    ) -> tuple[TaskVelocity, float | None]:
        """Return the body twist (6,) at ``T`` (4, 4) and optional tool command without advancing phase.

        ``reference`` optionally supplies an external ``(pose, body_tangent)`` pair
        at the current phase. ``nominal_rate`` sets the arm's nominal progression
        rate (default 1.0); ``tool_nominal_rate`` optionally sets an independent
        nominal rate for the tool.
        """
        alpha, alpha_q = self._rates(float(nominal_rate), tool_nominal_rate)
        mvf = self._pmds.mvf(T, reference=reference)
        contraction = (
            self._pmds.spring(T, reference=reference)
            if self.full_contraction
            else self._pmds.cvf(T, mvf, reference=reference)
        )
        V = alpha * mvf + self.k * contraction
        if self._signal is None:
            return V, None

        demonstrated = self._tool_signal(self._tool_phase)
        if self.discrete:
            return V, demonstrated
        if demonstrated**2 < self._pmds.projection_eps:
            return V, self.k * (self._tool_reference(self._tool_phase) - self._q)

        return V, alpha_q * demonstrated

    def update_phase(
        self,
        T: TaskPosition,
        V: TaskVelocity,
        dt: Scalar | None = None,
        *,
        signal: Scalar | None = None,
        reference: tuple[TaskPosition, TaskVelocity] | None = None,
        nominal_rate: Scalar = 1.0,
        tool_nominal_rate: Scalar | None = None,
    ) -> Phase:
        """Integrate both phases and the tool variable over ``dt`` and return the arm phase.

        ``T`` (4, 4) is the pose before the step and ``V`` (6,) is the executed
        body twist. ``signal`` is the actual tool signal reported over the step
        (required whenever a tool demonstration was provided). Pass the same
        ``reference`` that was supplied to ``gvf`` for this control interval.
        """
        _dt = dt if dt is not None else self.dt
        alpha, alpha_q = self._rates(float(nominal_rate), tool_nominal_rate)

        mvf = self._pmds.mvf(T, reference=reference)
        den = _inner(mvf, mvf, self._pmds.weight)
        if den < self._pmds.projection_eps:
            sdot = alpha
        else:
            v_proj = V - self.k * self._pmds.spring(T, reference=reference) if self.full_contraction else V
            sdot = _inner(mvf, v_proj, self._pmds.weight) / den

        if self._signal is not None:
            if signal is None:
                raise ValueError("a demonstration with a tool needs the tool's actual signal")
            signal = float(signal)
            demonstrated = self._tool_signal(self._tool_phase)
            if self.discrete:
                tool_sdot = alpha_q if signal == demonstrated else 0.0
            elif demonstrated**2 < self._pmds.projection_eps:
                tool_sdot = alpha_q
            else:
                tool_sdot = signal / demonstrated
            self._tool_phase = float(np.clip(self._tool_phase + tool_sdot * _dt, 0.0, self.duration))
            self._q += signal * _dt

        self._pmds.s = float(np.clip(self._pmds.s + sdot * _dt, 0.0, self.duration))

        return self.phase

    def _tool_signal(self, phase: Phase) -> float:
        """Demonstrated signal held at ``phase``; a continuous signal is 0 at the end."""
        if phase >= self.duration - 1e-14:
            return float(self._signal[-1]) if self.discrete else 0.0

        return float(self._signal[min(int(phase / self.dt), len(self._signal) - 2)])

    def _tool_reference(self, phase: Phase) -> float:
        """Reference integral ``q_d`` at ``phase``; 0.0 without a tool."""
        if self._signal is None:
            return 0.0
        if phase >= self.duration - 1e-14:
            return float(self._integral[-1])
        index = min(int(phase / self.dt), len(self._signal) - 2)

        return float(self._integral[index] + self._signal[index] * (phase - index * self.dt))

    @property
    def phase(self) -> Phase:
        """End effector phase ``s`` in demonstration seconds."""
        return self._pmds.phase

    @property
    def tool_phase(self) -> Phase:
        """Tool phase ``s_q`` in demonstration seconds (equals ``phase`` without a tool)."""
        return self._tool_phase if self._signal is not None else self.phase

    def _rates(
        self,
        nominal_rate: float = 1.0,
        tool_nominal_rate: Scalar | None = None,
    ) -> tuple[float, float]:
        """Coupled nominal rates ``(alpha, alpha_q)``."""
        if self._signal is None:
            return nominal_rate, nominal_rate
        lead = self.phase - self._tool_phase
        q_rate = nominal_rate if tool_nominal_rate is None else float(tool_nominal_rate)
        return nominal_rate - self.k_s * lead, q_rate + self.k_s * lead

    @property
    def rates(self) -> tuple[float, float]:
        """Coupled nominal rates ``(alpha, alpha_q)``; ``(1.0, 1.0)`` without a tool."""
        return self._rates(1.0)

    @property
    def reference(self) -> TaskPosition:
        """Recorded pose (4, 4) at the current arm phase."""
        return self._pmds.reference

    @property
    def goal(self) -> TaskPosition:
        """Final demonstrated pose (4, 4)."""
        return self._pmds.goal

    @property
    def tool_signal(self) -> float | None:
        """Demonstrated tool signal at ``tool_phase``; ``None`` without a tool."""
        return None if self._signal is None else self._tool_signal(self._tool_phase)

    @property
    def tool_reference(self) -> float | None:
        """Cumulative tool reference ``q_d(s_q)``; ``None`` without a tool."""
        return None if self._signal is None else self._tool_reference(self._tool_phase)

    @property
    def tool_variable(self) -> float | None:
        """Actual cumulative tool variable ``q``; ``None`` without a tool."""
        return None if self._signal is None else self._q
