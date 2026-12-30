"""A pending reference stop must halt the reference tangent as well as its pose."""

import numpy as np
import pytest

from pmds import PMDS
from pmds.geometry import MatrixExp6, MatrixLog6, TransInv, dexpInv6


def test_reference_stop_regulates_full_weighted_pose_error_and_resumes():
    twist = np.array([0.3, -0.1, 0.2, 0.2, 0.1, -0.3])
    points = np.stack([MatrixExp6(t * twist) for t in [0.0, 0.4, 0.8]])
    field = PMDS(points, dt=0.4, k=2.0, weight=[1, 2, 3, 4, 5, 6])
    original = PMDS(points, dt=0.4, k=2.0, weight=[1, 2, 3, 4, 5, 6])
    pose = MatrixExp6([0.1, -0.2, 0.3, 0.1, -0.2, 0.1])
    field.set_reference_stop(0.4)
    field.s = original.s = 0.2
    np.testing.assert_array_equal(field.gvf(pose), original.gvf(pose))
    for phase in [0.4, 0.6, 1.0]:
        field.s = phase
        np.testing.assert_allclose(field.reference, points[1], atol=1e-14)
        np.testing.assert_array_equal(field.mvf(pose), np.zeros(6))
        error = MatrixLog6(TransInv(pose) @ points[1])
        spring = np.linalg.solve(field.weight, dexpInv6(error).T @ field.weight @ error)
        np.testing.assert_allclose(field.gvf(pose), field.k * spring, atol=1e-13)
        assert field.phase == phase  # Output calculation never integrates phase.
    field.set_reference_stop(None)
    field.s = original.s = 0.4
    np.testing.assert_array_equal(field.gvf(pose), original.gvf(pose))
    assert np.linalg.norm(field.mvf(pose)) > 0.1
    field.set_reference_stop(0.0)
    np.testing.assert_allclose(field.reference, points[0], atol=1e-14)
    np.testing.assert_array_equal(field.mvf(pose), np.zeros(6))


@pytest.mark.parametrize("phase", [-0.01, 0.81, np.nan, np.inf])
def test_reference_stop_rejects_invalid_event_phase(phase):
    field = PMDS(np.repeat(np.eye(4)[None], 3, axis=0), dt=0.4)
    with pytest.raises(ValueError, match="reference stop"):
        field.set_reference_stop(phase)


def test_reference_stop_pulls_back_displacement_along_next_outgoing_tangent():
    # Two consecutive translational segments meeting at s = 0.5 s.
    p0 = np.eye(4)
    p1 = np.eye(4)
    p1[0, 3] = 0.2
    p2 = p1.copy()
    p2[1, 3] = 0.3
    field = PMDS(np.stack([p0, p1, p2]), dt=0.5, k=3.0)
    field.s = 0.5
    field.set_reference_stop(0.5)

    # Displace along the next outgoing segment (+y). With reference stop active,
    # the tangent is zero so full 6-DoF contraction restores the pose to p1.
    perturbed = p1.copy()
    perturbed[1, 3] += 0.03
    cmd = field.gvf(perturbed)
    np.testing.assert_allclose(cmd, [0.0, -0.09, 0.0, 0.0, 0.0, 0.0], atol=1e-13)

    # Once released, the outgoing tangent along +y resumes immediately.
    field.set_reference_stop(None)
    np.testing.assert_allclose(field.mvf(p1), [0.0, 0.6, 0.0, 0.0, 0.0, 0.0], atol=1e-13)
