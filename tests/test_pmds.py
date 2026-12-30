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


@pytest.mark.parametrize("dim", [1, 2, 3, 7])
def test_euclidean_replay_hold_reversal_and_pause(dim):
    dt = 0.05
    n_move, n_pause = 20, 10
    p0 = np.zeros(dim)
    p1 = np.arange(1, dim + 1, dtype=float) * 0.2
    seg1 = np.linspace(p0, p1, n_move + 1)
    pause = np.repeat(p1[None], n_pause, axis=0)
    seg2 = np.linspace(p1, 2.0 * p1, n_move + 1)[1:]
    demo = np.vstack([seg1, pause, seg2])

    model = PMDS(demo, dt=dt, k=2.0, space="euclidean")
    assert model.space == "euclidean" and model.dim == dim
    assert model.reset(demo[0]) == 0.0

    # Ideal replay reaches goal and final phase
    x = demo[0].copy()
    for _ in range(len(demo) - 1):
        v = model.gvf(x)
        model.update_phase(x, v, dt)
        x = x + v * dt
    assert model.phase == pytest.approx(model.duration, abs=1e-9)
    np.testing.assert_allclose(x, demo[-1], atol=1e-12)

    # Hold during moving segment freezes phase; reverse decreases phase
    model.s = 0.5
    x_mid = model.reference
    assert model.update_phase(x_mid, np.zeros(dim), dt) == pytest.approx(0.5)
    assert model.update_phase(x_mid, -model.mvf(x_mid), dt) == pytest.approx(0.5 - dt)

    # Demonstrated pause advances phase at unit rate even when V = 0
    model.s = (n_move + 2) * dt
    assert model.update_phase(p1, np.zeros(dim), dt) == pytest.approx((n_move + 3) * dt)


def test_euclidean_3d_matches_fixed_orientation_se3_and_general_spd_weight():
    dt = 0.01
    u = np.linspace(0.0, 1.0, 101)
    pts_3d = np.stack([0.4 * np.cos(2 * np.pi * u), 0.3 * np.sin(4 * np.pi * u), 0.1 * u], axis=1)
    pts_se3 = np.repeat(np.eye(4)[None], len(pts_3d), axis=0)
    pts_se3[:, :3, 3] = pts_3d

    # Isotropic position weight: fixed-orientation SE(3) has zero rotational coupling (eta x c*eta = 0),
    # so Euclidean PMDS and SE(3) PMDS agree to machine precision at every step.
    m_euc = PMDS(pts_3d, dt=dt, k=2.5, weight=[1.0, 1.0, 1.0], space="euclidean")
    m_se3 = PMDS(pts_se3, dt=dt, k=2.5, weight=DEFAULT_SE3_WEIGHT, space="se3")

    x0 = pts_3d[15] + np.array([0.07, -0.05, 0.03])
    T0 = np.eye(4)
    T0[:3, 3] = x0
    assert m_euc.reset(x0) == pytest.approx(m_se3.reset(T0))

    x = x0.copy()
    T = T0.copy()
    for step in range(40):
        v_euc = m_euc.gvf(x)
        v_se3 = m_se3.gvf(T)
        np.testing.assert_allclose(v_euc, v_se3[:3], atol=1e-13)
        np.testing.assert_allclose(v_se3[3:], np.zeros(3), atol=1e-13)

        v_act = 0.8 * v_euc if step % 5 != 0 else -0.4 * v_euc
        V_act = np.r_[v_act, np.zeros(3)]
        assert m_euc.update_phase(x, v_act, dt) == pytest.approx(m_se3.update_phase(T, V_act, dt), abs=1e-13)
        x = x + v_act * dt
        T = T @ MatrixExp6(V_act * dt)
        np.testing.assert_allclose(x, T[:3, 3], atol=1e-13)

    # General anisotropic SPD weight in R^3: cvf is strictly W-orthogonal to mvf.
    W_pos = np.array([[2.0, 0.3, -0.1], [0.3, 1.5, 0.2], [-0.1, 0.2, 1.2]])
    m_aniso = PMDS(pts_3d, dt=dt, k=2.5, weight=W_pos, space="euclidean")
    m_aniso.reset(x0)
    mvf = m_aniso.mvf(x0)
    cvf = m_aniso.cvf(x0)
    assert _inner(mvf, cvf, W_pos) == pytest.approx(0.0, abs=1e-13)
    np.testing.assert_allclose(m_aniso.gvf(x0), mvf + 2.5 * cvf, atol=1e-14)


def test_space_validation_and_shape_checks():
    pts_2d = np.array([[0.0, 0.0], [1.0, 0.0]])
    pts_se3 = np.repeat(np.eye(4)[None], 2, axis=0)

    with pytest.raises(ValueError, match="space"):
        PMDS(pts_se3, space="so3")
    with pytest.raises(ValueError, match="space='euclidean'"):
        PMDS(pts_2d, space="se3")
    with pytest.raises(ValueError, match="space='euclidean'"):
        PMDS(pts_se3, space="euclidean")

    model = PMDS(pts_2d, dt=0.1, space="euclidean")
    with pytest.raises(ValueError, match="expected state"):
        model.gvf(np.zeros(3))
    with pytest.raises(ValueError, match="expected state"):
        model.reset(np.eye(4))

