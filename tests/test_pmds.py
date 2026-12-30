"""Unit and demonstration replay tests for PMDS."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pmds import DEFAULT_SE3_WEIGHT, EPS, PMDS
from pmds.geometry import Adjoint, MatrixExp6, MatrixLog6, TransInv, dexpInv6
from pmds.matrix import _inner

DEMO_DIR = Path(__file__).resolve().parents[1] / "demonstrations"


@pytest.fixture
def pmds():
    twist = np.array([0.5, -0.2, 0.1, 0.2, 0.1, -0.3])
    points = np.stack([MatrixExp6(t * twist) for t in [0.0, 0.4, 0.8]])
    return PMDS(points, dt=0.4, k=1.7, weight=[1, 2, 3, 4, 5, 6])


@pytest.mark.parametrize("phase", [-0.2, 0.0, 0.17, 0.4, 0.79, 0.8, 1.2])
def test_local_fields_match_equations(pmds, phase):
    pmds.s = phase
    T = MatrixExp6(np.array([0.2, 0.1, -0.1, 0.1, -0.2, 0.25]))
    pmds.last_error[:] = 9.0
    actual_mvf = pmds.mvf(T)
    actual_cvf = pmds.cvf(T)
    assert pmds.s == phase
    np.testing.assert_array_equal(pmds.last_error, np.full(6, 9.0))

    # Independently verify field equations.
    error_transform = TransInv(T) @ pmds.reference
    error = MatrixLog6(error_transform)
    spring = np.linalg.solve(pmds.weight, dexpInv6(error).T @ pmds.weight @ error)
    mvf = Adjoint(error_transform) @ pmds._phase_twist()
    den = mvf @ pmds.weight @ mvf
    cvf = spring if den < EPS else spring - (mvf @ pmds.weight @ spring) / den * mvf
    np.testing.assert_allclose(actual_mvf, mvf, atol=1e-13)
    np.testing.assert_allclose(actual_cvf, cvf, atol=1e-13)
    np.testing.assert_allclose(pmds.gvf(T), mvf + pmds.k * cvf, atol=1e-13)
    np.testing.assert_allclose(pmds.last_error, cvf, atol=1e-13)
    assert pmds.s == phase


def test_constant_extension_and_terminal_index(pmds):
    pmds.s = -0.2
    assert pmds._index() == (0, 0.0)
    np.testing.assert_allclose(pmds.reference, pmds.points[0], atol=1e-14)
    np.testing.assert_array_equal(pmds._phase_twist(), np.zeros(6))
    np.testing.assert_array_equal(pmds.mvf(np.eye(4)), np.zeros(6))
    pmds.s = 0.0
    np.testing.assert_allclose(pmds._phase_twist(), pmds._delta[0] / pmds.dt)
    pmds.s = pmds.duration - 5e-15
    np.testing.assert_array_equal(pmds._phase_twist(), np.zeros(6))
    pmds.s = pmds.duration + 1.0
    assert pmds._index() == (len(pmds.points) - 2, 1.0)
    np.testing.assert_allclose(pmds.reference, pmds.goal, atol=1e-14)
    np.testing.assert_array_equal(pmds._phase_twist(), np.zeros(6))


def test_cvf_honors_caller_tangent(pmds):
    T = MatrixExp6(np.array([0.1, -0.3, 0.2, 0.2, 0.1, 0.0]))
    supplied = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    error = MatrixLog6(TransInv(T) @ pmds.reference)
    spring = np.linalg.solve(pmds.weight, dexpInv6(error).T @ pmds.weight @ error)
    expected = spring - (supplied @ pmds.weight @ spring) / (supplied @ pmds.weight @ supplied) * supplied
    np.testing.assert_allclose(pmds.cvf(T, mvf=supplied), expected)
    np.testing.assert_allclose(pmds.cvf(T, mvf=np.zeros(6)), spring)
    assert not np.allclose(pmds.cvf(T, mvf=supplied), pmds.cvf(T))


def test_repeated_rotated_pose_has_zero_motion_before_resuming():
    pose = MatrixExp6([0.3, -0.4, 0.2, 0.4, 0.1, -0.3])
    twist = np.array([0.5, -0.2, 0.1, 0.2, 0.1, -0.3])
    points = np.stack([pose, pose, pose @ MatrixExp6(0.2 * twist)])
    field = PMDS(points, dt=0.2)
    field.s = 0.1
    np.testing.assert_array_equal(field.reference, pose)
    np.testing.assert_array_equal(field.mvf(np.eye(4)), np.zeros(6))
    assert field.update_phase(np.eye(4), np.zeros(6), dt=0.05) == pytest.approx(0.15)
    field.s = 0.2
    np.testing.assert_allclose(field.mvf(pose), twist, atol=1e-14)


def test_gvf_retains_callable_geometry_attributes(pmds):
    pmds.s = 0.1
    expected = pmds.gvf(np.eye(4))
    counts = {}
    names = [
        "exp_function",
        "log_function",
        "dexp_inverse_function",
        "inverse_function",
        "adjoint_function",
    ]
    for name in names:
        original = getattr(pmds, name)

        def wrapped(value, _original=original, _name=name):
            counts[_name] = counts.get(_name, 0) + 1
            return _original(value)

        setattr(pmds, name, wrapped)
    np.testing.assert_allclose(pmds.gvf(np.eye(4)), expected)
    assert all(counts.get(name, 0) > 0 for name in names)


def test_update_phase_hold_reversal_continuation_and_clipping(pmds):
    pmds.s = 0.2
    T = np.eye(4)
    # Holding stops phase when <mvf, mvf>_W >= projection_eps.
    assert _inner(pmds.mvf(T), pmds.mvf(T), pmds.weight) >= pmds.projection_eps
    assert pmds.update_phase(T, np.zeros(6), dt=0.1) == pytest.approx(0.2)
    # Reversing decreases phase and clips at 0.0.
    assert pmds.update_phase(T, -2.0 * pmds.mvf(T), dt=0.2) == 0.0
    # Advancing scales proportionally and clips at duration.
    assert pmds.update_phase(T, 2.0 * pmds.mvf(T), dt=0.1) == pytest.approx(0.2)
    assert pmds.update_phase(T, 2.0 * pmds.mvf(T), dt=1.0) == pmds.duration
    # Demonstrated dwell advances at unit rate even when V = 0.
    dwell = PMDS(np.stack([np.eye(4), np.eye(4)]), dt=0.2)
    assert dwell.update_phase(np.eye(4), np.zeros(6), dt=0.1) == 0.1
    assert dwell.update_phase(np.eye(4), np.zeros(6), dt=1.0) == 0.2


def test_reset_properties_and_goal_immutability(pmds):
    assert pmds.reset(pmds.points[1]) == pmds.dt
    assert pmds.phase == pmds.dt
    goal = pmds.goal
    goal[:] = 0.0
    assert np.any(pmds.goal)
    assert pmds.reset() == 0.0


@pytest.mark.parametrize("weight", [np.zeros(6), np.full(6, np.inf)])
def test_invalid_weights(weight):
    with pytest.raises(ValueError):
        PMDS(np.stack([np.eye(4), np.eye(4)]), weight=weight)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(demo=np.eye(4)),
        dict(demo=np.eye(4)[None]),
        dict(demo=np.repeat(np.eye(4)[None], 2, axis=0), dt=0.0),
        dict(demo=np.repeat(np.eye(4)[None], 2, axis=0), projection_eps=0.0),
    ],
)
def test_invalid_constructor_inputs(kwargs):
    with pytest.raises(ValueError):
        PMDS(**kwargs)


def test_numpy_only_import():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import pmds; assert 'pinocchio' not in sys.modules; assert 'pybullet' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "name, expected_samples, expected_duration, max_err_mm",
    [
        ("spiral", 7454, 14.906, 0.005),
        ("threeturn", 10000, 19.998, 0.005),
        ("stopgo", 7108, 14.214, 1e-4),
        ("return", 6426, 12.850, 1e-4),
    ],
)
def test_shipped_demonstrations_replay(name, expected_samples, expected_duration, max_err_mm):
    data = np.load(DEMO_DIR / f"{name}.npz")
    points = data["points"]
    dt = float(data["dt"])
    assert len(points) == expected_samples

    field = PMDS(points, dt=dt, k=1.0, weight=DEFAULT_SE3_WEIGHT)
    assert field.duration == pytest.approx(expected_duration, abs=1e-3)
    field.reset(points[0])

    T = points[0].copy()
    for _ in range(len(points) - 1):
        V = field.gvf(T)
        field.update_phase(T, V, dt)
        T = T @ MatrixExp6(V * dt)

    end_err_mm = float(np.linalg.norm(T[:3, 3] - points[-1, :3, 3]) * 1000.0)
    assert field.phase == pytest.approx(field.duration, abs=1e-9)
    assert end_err_mm < max_err_mm


def test_stopgo_demonstrated_pause_advances_phase_while_stationary():
    data = np.load(DEMO_DIR / "stopgo.npz")
    points = data["points"]
    dt = float(data["dt"])
    field = PMDS(points, dt=dt, k=1.0, weight=DEFAULT_SE3_WEIGHT)

    # Locate an interior sample where the recorded pose is stationary (<mvf, mvf>_W < eps).
    dwell_phases = []
    for idx in range(1000, len(points) - 1000, 10):
        field.s = idx * dt
        mvf = field.mvf(points[idx])
        if _inner(mvf, mvf, field.weight) < field.projection_eps:
            dwell_phases.append(idx)
    assert len(dwell_phases) > 50

    mid_idx = dwell_phases[len(dwell_phases) // 2]
    field.s = mid_idx * dt
    T_hold = points[mid_idx].copy()
    s_before = field.phase
    for _ in range(50):
        field.update_phase(T_hold, np.zeros(6), dt)
    assert field.phase - s_before == pytest.approx(50 * dt, abs=1e-9)
