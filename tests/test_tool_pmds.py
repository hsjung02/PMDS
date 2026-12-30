"""ToolPMDS: end effector and tool following their demonstrations with bidirectional phase coupling."""

import numpy as np
import pytest

from pmds import PMDS, ToolPMDS
from pmds.geometry import MatrixExp6, MatrixLog6, TransInv

DT, CONTROL_DT = 0.01, 0.001
# Synthetic demonstration (s): a reach, a wait in which a spindle turns and then a
# gripper closes, and a carry in which the gripper opens.
REACH, WAIT, CARRY = 1.0, 1.0, 1.0
TURN, CLOSE, OPEN = 0.6, 1.8, 2.6
K_S = 5.0


def min_jerk(count):
    u = np.linspace(0.0, 1.0, count)
    return 10 * u**3 - 15 * u**4 + 6 * u**5


def demonstration():
    """Poses (N, 4, 4), spindle velocity (N,) in rad/s, discrete gripper command (N,), and times (N,)."""
    first = np.array([0.3, 0.1, 0.0, 0.0, 0.0, 0.4])
    second = np.array([0.0, 0.2, 0.1, 0.2, 0.0, 0.0])
    reach = [MatrixExp6(u * first) for u in min_jerk(round(REACH / DT) + 1)]
    wait = [reach[-1]] * round(WAIT / DT)
    carry = [reach[-1] @ MatrixExp6(u * second) for u in min_jerk(round(CARRY / DT) + 1)[1:]]
    poses = np.stack(reach + wait + carry)

    times = np.arange(len(poses)) * DT
    turning = REACH + np.linspace(0.0, TURN, round(TURN / DT) + 1)
    angle = 2.0 * np.interp(times, turning, min_jerk(len(turning)))
    spindle = np.append(np.diff(angle) / DT, 0.0)
    grip = ((times > CLOSE - DT / 2) & (times < OPEN - DT / 2)).astype(float)

    return poses, spindle, grip, times


@pytest.fixture
def demo():
    return demonstration()


def run(field, T, duration, execute=None):
    """Execute field from pose T for duration (s) at CONTROL_DT."""
    T = T.copy()
    history = []
    for step in range(round(duration / CONTROL_DT)):
        time = step * CONTROL_DT
        V, command = field.gvf(T)
        V, signal = (V, command) if execute is None else execute(time, V, command)
        history.append((time, field.phase, field.tool_phase, command, signal, field.tool_variable, *T[:3, 3]))
        field.update_phase(T, V, CONTROL_DT, signal=signal)
        T = T @ MatrixExp6(V * CONTROL_DT)

    return np.array(history, dtype=float)


def switches(history):
    """Times at which the tool's command changed."""
    return history[1:, 0][np.diff(history[:, 3]) != 0]


def test_without_a_tool_it_is_pmds():
    twist = np.array([0.5, -0.2, 0.1, 0.2, 0.1, -0.3])
    points = np.stack([MatrixExp6(t * twist) for t in [0.0, 0.4, 0.8]])
    settings = dict(dt=0.4, k=1.7, weight=[1, 2, 3, 4, 5, 6])
    field, pmds = ToolPMDS(points, **settings), PMDS(points, **settings)
    T = MatrixExp6([0.2, 0.1, -0.1, 0.1, -0.2, 0.25])

    assert field.reset(T) == pmds.reset(T)
    for _ in range(3):
        V, signal = field.gvf(T)
        np.testing.assert_allclose(V, pmds.gvf(T), atol=1e-14)
        assert signal is None
        assert field.update_phase(T, 0.7 * V, 0.05) == pytest.approx(pmds.update_phase(T, 0.7 * V, 0.05), abs=1e-14)
        T = T @ MatrixExp6(0.7 * V * 0.05)
    np.testing.assert_array_equal(field.reference, pmds.reference)
    np.testing.assert_array_equal(field.goal, pmds.goal)
    assert field.rates == (1.0, 1.0) and field.tool_phase == field.phase
    assert field.tool_signal is None and field.tool_reference is None and field.tool_variable is None


def test_replay_reproduces_the_motion_and_switches_the_gripper_on_time(demo):
    poses, _, grip, times = demo
    field = ToolPMDS(poses, grip, discrete=True, dt=DT, k=5.0, k_s=K_S, projection_eps=1e-8)
    field.reset(poses[0])
    history = run(field, poses[0], times[-1])

    np.testing.assert_allclose(history[:, 1], history[:, 0], atol=1e-9)
    np.testing.assert_allclose(history[:, 2], history[:, 0], atol=1e-9)
    positions = np.stack([np.interp(history[:, 0], times, poses[:, axis, 3]) for axis in range(3)], axis=1)
    assert np.linalg.norm(history[:, 6:9] - positions, axis=1).max() < 1e-3
    np.testing.assert_allclose(switches(history), [CLOSE, OPEN], atol=2 * CONTROL_DT)


def test_a_held_robot_stops_the_tool_phase_one_over_k_s_ahead_and_the_gripper_keeps_its_signal(demo):
    poses, _, grip, _ = demo

    def held(start, stop):
        return lambda t, V, signal: (np.zeros(6) if start <= t < stop else V, signal)

    # Held in the reach, more than 1 / k_s before the gripper closes: the gripper waits.
    field = ToolPMDS(poses, grip, discrete=True, dt=DT, k=5.0, k_s=K_S, projection_eps=1e-8)
    field.reset(poses[0])
    history = run(field, poses[0], 4.0, held(0.5, 1.5))
    within = (history[:, 0] >= 0.5) & (history[:, 0] < 1.5)
    lead = history[within, 2] - history[within, 1]
    assert lead.max() < 1.0 / K_S + 1e-9 and lead[-1] == pytest.approx(1.0 / K_S, abs=2e-3)
    assert np.all(history[within, 3] == 0.0)
    # Once released, the gripper closes at the demonstrated phase.
    closing = history[1:][np.diff(history[:, 3]) > 0][0]
    assert closing[0] > 1.5 and closing[2] == pytest.approx(CLOSE, abs=2 * CONTROL_DT)

    # Held in the carry while closed: the gripper stays closed.
    field.reset(poses[0])
    history = run(field, poses[0], 4.0, held(2.0, 3.0))
    within = (history[:, 0] >= 2.0) & (history[:, 0] < 3.0)
    assert np.all(history[within, 3] == 1.0)
    assert history[within, 2][-1] - history[within, 1][-1] == pytest.approx(1.0 / K_S, abs=2e-3)


def test_a_gripper_that_does_not_close_holds_its_phase_and_the_robot_waits_for_it(demo):
    poses, _, grip, times = demo
    field = ToolPMDS(poses, grip, discrete=True, dt=DT, k=5.0, k_s=K_S, projection_eps=1e-8)
    field.reset(poses[0])
    # The gripper reports open until 2.3 s, whatever it was sent.
    history = run(field, poses[0], times[-1] + 1.0, lambda t, V, signal: (V, 0.0 if t < 2.3 else signal))
    stuck = (history[:, 0] > 2.0) & (history[:, 0] < 2.3)

    np.testing.assert_allclose(history[stuck, 2], CLOSE, atol=2 * DT)
    lead = history[stuck, 1] - history[stuck, 2]
    assert lead.max() < 1.0 / K_S
    elapsed = history[stuck, 0][-1] - CLOSE
    assert lead[-1] == pytest.approx((1.0 - np.exp(-K_S * elapsed)) / K_S, abs=2e-3)
    # Reference snapshot at t = 2.3 s
    idx_resume = round(2.3 / CONTROL_DT)
    assert history[idx_resume, 1] == pytest.approx(1.985, abs=2e-3)
    assert history[idx_resume, 2] == pytest.approx(1.801, abs=2e-3)
    # Once it reports closed, both go on and the gripper opens again.
    assert history[-1, 1] == pytest.approx(times[-1]) and history[-1, 3] == 0.0


def test_a_continuous_tool_turns_as_demonstrated_and_a_slow_spindle_slows_its_phase(demo):
    poses, spindle, _, times = demo
    angle = np.concatenate([[0.0], np.cumsum(spindle[:-1]) * DT])
    field = ToolPMDS(poses, spindle, dt=DT, k=5.0, k_s=K_S, projection_eps=1e-8)
    field.reset(poses[0])
    history = run(field, poses[0], times[-1])

    np.testing.assert_allclose(history[:, 2], history[:, 0], atol=1e-9)
    np.testing.assert_allclose(history[:, 5], np.interp(history[:, 0], times, angle), atol=1e-2)

    # A spindle at half the commanded velocity advances the tool's phase at half its rate.
    field.reset(poses[round((REACH + TURN / 2) / DT)])
    T = field.reference
    _, command = field.gvf(T)
    _, alpha_q = field.rates
    before = field.tool_phase
    field.update_phase(T, np.zeros(6), CONTROL_DT, signal=command / 2)
    assert (field.tool_phase - before) / CONTROL_DT == pytest.approx(alpha_q / 2, rel=1e-9)


def test_where_the_demonstrated_signal_is_zero_the_tool_is_pulled_to_its_reference(demo):
    poses, spindle, _, _ = demo
    field = ToolPMDS(poses, spindle, dt=DT, k=2.0, k_s=K_S, projection_eps=1e-8)
    field.reset(poses[0])
    for _ in range(100):
        field.update_phase(poses[0], np.zeros(6), CONTROL_DT, signal=1.5)

    _, command = field.gvf(poses[0])
    assert field.tool_signal == 0.0
    assert field.tool_variable == pytest.approx(0.15)
    assert command == pytest.approx(2.0 * (field.tool_reference - 0.15))


def test_reset_starts_both_phases_at_the_nearest_pose_and_the_variable_on_its_reference(demo):
    poses, spindle, _, times = demo
    angle = np.concatenate([[0.0], np.cumsum(spindle[:-1]) * DT])
    field = ToolPMDS(poses, spindle, dt=DT, projection_eps=1e-8)

    assert field.reset() == 0.0 and field.tool_phase == 0.0
    for index in (0, 50, 100, 220, 280):
        assert field.reset(poses[index]) == pytest.approx(times[index])
        assert field.tool_phase == field.phase
        assert field.tool_variable == pytest.approx(angle[index], abs=1e-12)
        assert field.rates == (1.0, 1.0)


def test_from_the_end_on_the_pose_and_the_tool_are_regulated(demo):
    poses, spindle, grip, _ = demo
    field = ToolPMDS(poses, spindle, dt=DT, k=1.3, projection_eps=1e-8)
    field.reset(poses[-1])
    T = poses[-1] @ MatrixExp6([0.02, -0.01, 0.03, 0.05, 0.0, -0.04])
    for _ in range(10):
        field.update_phase(T, np.zeros(6), CONTROL_DT, signal=1.0)

    V, command = field.gvf(T)
    np.testing.assert_allclose(V, 1.3 * MatrixLog6(TransInv(T) @ poses[-1]), atol=1e-2)
    assert field.tool_signal == 0.0 and command == pytest.approx(1.3 * (field.tool_reference - field.tool_variable))

    # A discrete tool keeps the demonstration's last command.
    field = ToolPMDS(poses, 1.0 - grip, discrete=True, dt=DT)
    field.reset(poses[-1])
    assert field.gvf(poses[-1])[1] == 1.0


@pytest.mark.parametrize(
    "change, match",
    [
        (dict(signal=np.zeros(10)), "samples"),
        (dict(signal=np.full(301, np.nan)), "finite"),
        (dict(signal=np.full(301, 0.5), discrete=True), "0 or 1"),
        (dict(k_s=0.0), "k_s"),
        (dict(k_s=np.nan), "k_s"),
    ],
)
def test_constructor_rejects_invalid_signals_and_settings(demo, change, match):
    poses, spindle, _, _ = demo
    arguments = dict(signal=spindle, dt=DT)
    arguments.update(change)

    with pytest.raises(ValueError, match=match):
        ToolPMDS(poses, **arguments)


def test_update_phase_needs_the_tools_actual_signal(demo):
    poses, _, grip, _ = demo
    field = ToolPMDS(poses, grip, discrete=True, dt=DT)

    with pytest.raises(ValueError, match="actual signal"):
        field.update_phase(poses[0], np.zeros(6), CONTROL_DT)


def test_tool_pmds_supports_euclidean_space():
    dt = 0.01
    t = np.arange(101) * dt
    pts_2d = np.stack([0.5 * t, np.zeros_like(t)], axis=1)
    grip = (t >= 0.4).astype(float)

    model = ToolPMDS(pts_2d, grip, discrete=True, dt=dt, k=5.0, k_s=5.0, projection_eps=1e-8, space="euclidean")
    assert model.space == "euclidean" and model.dim == 2
    model.reset(pts_2d[0])

    x = pts_2d[0].copy()
    for step in range(80):
        v_cmd, g_cmd = model.gvf(x)
        assert v_cmd.shape == (2,)
        # Gripper delayed until t = 0.6 s
        g_act = 0.0 if step * dt < 0.6 else g_cmd
        model.update_phase(x, v_cmd, dt, signal=g_act)
        x = x + v_cmd * dt

    assert model.phase > model.tool_phase >= 0.4
    assert model.phase - model.tool_phase < 1.0 / 5.0 + 1e-6

