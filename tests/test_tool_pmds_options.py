"""Tests for ToolPMDS full interface: explicit phase, external reference, nominal rates, full_contraction."""

import numpy as np
import pytest

from pmds import ToolPMDS


def _linear_demo():
    ee = np.tile(np.eye(4), (11, 1, 1))
    ee[:, 0, 3] = np.arange(11) * 0.01
    signal = np.zeros(11)
    signal[2:8] = 1.0
    return ee, signal, 0.1


def test_full_contraction_and_projection_eps_cutoff():
    ee, signal, dt = _linear_demo()
    T = ee[0]
    desired = T.copy()
    desired[0, 3] = 0.02
    # Squared tangent speed 0.05^2 = 0.0025 lies between 1e-6 and 1e-2.
    ref = (desired, np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0]))

    for eps, expected_s in ((1e-6, 0.0), (1e-2, 0.1)):
        field = ToolPMDS(
            ee,
            signal,
            dt=dt,
            discrete=True,
            k=1.0,
            projection_eps=eps,
            full_contraction=True,
        )
        field.reset(phase=0.0)
        V, sig = field.gvf(T, reference=ref)
        # Full contraction applies 6-DoF spring (0.05 + 0.02 = 0.07) regardless of cutoff.
        assert V[0] == pytest.approx(0.07)
        # With V_actual = 0, full_contraction subtracts k * spring before projecting when den >= eps;
        # here k * spring = +0.02 along +mvf, so projection gives negative sdot clipped to 0.0 when den >= eps,
        # and advances by alpha * dt = 0.1 when den < eps.
        field.update_phase(T, np.zeros(6), dt, signal=sig, reference=ref)
        assert field.phase == pytest.approx(expected_s)


def test_external_reference_overrides_field_and_projection_without_replacing_demo():
    ee, signal, dt = _linear_demo()
    field = ToolPMDS(ee, signal, dt=dt, discrete=True, k=2.0)
    T = ee[0]
    target = T.copy()
    target[2, 3] = 0.1
    tangent = np.array([0.0, 0.4, 0.0, 0.0, 0.0, 0.0])

    command, sig = field.gvf(T, reference=(target, tangent))
    np.testing.assert_allclose(command, [0.0, 0.4, 0.2, 0.0, 0.0, 0.0], atol=1e-14)
    assert field.phase == field.tool_phase == 0.0
    # Without reference override, the recorded demonstration is untouched.
    np.testing.assert_allclose(field.gvf(T)[0], [0.1, 0.0, 0.0, 0.0, 0.0, 0.0])

    field.update_phase(T, command / 2.0, dt, signal=sig, reference=(target, tangent))
    assert field.phase == pytest.approx(0.05)
    assert field.tool_phase == pytest.approx(0.1)


def test_explicit_phase_resets_tool_state_and_zero_tangent_advances_at_coupled_rate():
    ee, signal, dt = _linear_demo()
    field = ToolPMDS(ee, signal, dt=dt, discrete=True)
    field.reset(phase=0.35)
    assert field.phase == field.tool_phase == 0.35
    assert field.tool_variable == field.tool_reference == pytest.approx(0.15)

    reference = (ee[1], np.zeros(6))
    cmd, sig = field.gvf(ee[0], reference=reference)
    np.testing.assert_allclose(cmd, [0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert sig == 1.0

    field.update_phase(ee[0], cmd, dt, reference=reference, signal=sig)
    assert field.phase == field.tool_phase == pytest.approx(0.45)

    with pytest.raises(ValueError):
        field.reset(ee[0], phase=0.2)
    for invalid in (-0.01, 1.01, np.nan):
        with pytest.raises(ValueError):
            field.reset(phase=invalid)
    assert field.phase == pytest.approx(0.45)


def test_nominal_rate_and_independent_tool_nominal_rate():
    ee, signal, dt = _linear_demo()
    # Continuous tool with constant velocity 2.0 rad/s
    cont_signal = np.full(len(ee), 2.0)
    field = ToolPMDS(ee, cont_signal, dt=dt, discrete=False, k=1.0, k_s=2.0, projection_eps=1e-8)
    field.reset(phase=0.2)

    # At synchronized phases (s == s_q), alpha = nominal_rate and alpha_q = tool_nominal_rate.
    V, tool_cmd = field.gvf(ee[2], nominal_rate=0.5, tool_nominal_rate=1.2)
    np.testing.assert_allclose(V, [0.05, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-14)
    assert tool_cmd == pytest.approx(2.4)

    # With a zero-tangent dwell reference, nominal_rate and tool_nominal_rate drive each phase directly.
    field_disc = ToolPMDS(ee, signal, dt=dt, discrete=True, k=1.0, k_s=2.0, projection_eps=1e-8)
    field_disc.reset(phase=0.2)
    ref_zero = (ee[2], np.zeros(6))
    _, sig = field_disc.gvf(ee[2], reference=ref_zero, nominal_rate=0.6, tool_nominal_rate=1.4)
    field_disc.update_phase(
        ee[2],
        np.zeros(6),
        dt,
        signal=sig,
        reference=ref_zero,
        nominal_rate=0.6,
        tool_nominal_rate=1.4,
    )
    assert field_disc.phase == pytest.approx(0.2 + 0.6 * dt)
    assert field_disc.tool_phase == pytest.approx(0.2 + 1.4 * dt)


def test_full_contraction_phase_update_subtracts_spring_component():
    ee, _, dt = _linear_demo()
    field = ToolPMDS(ee, None, dt=dt, k=2.0, projection_eps=1e-8, full_contraction=True)
    field.reset(phase=0.0)
    # Displace backward along x by 0.05 m: spring = +0.05, k * spring = +0.10, mvf = +0.10 -> V_cmd = +0.20.
    T = np.eye(4)
    T[0, 3] = -0.05
    V_cmd, sig = field.gvf(T)
    assert sig is None
    np.testing.assert_allclose(V_cmd, [0.2, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-14)
    # Executing exactly V_cmd should advance phase at nominal rate 1.0 (not 2.0) because k*spring is subtracted.
    field.update_phase(T, V_cmd, dt)
    assert field.phase == pytest.approx(dt, abs=1e-12)
