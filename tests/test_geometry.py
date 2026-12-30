"""Independent SE(3) and SO(3) Lie group identities for pmds.geometry."""

import numpy as np
import pytest

from pmds.geometry import (
    Adjoint,
    MatrixExp3,
    MatrixExp3_batch,
    MatrixExp6,
    MatrixExp6_batch,
    MatrixLog3,
    MatrixLog3_batch,
    MatrixLog6,
    MatrixLog6_batch,
    TransInv,
    dexpInv6,
)


@pytest.mark.parametrize("scale", [0.0, 1e-8, 1e-6, 1e-5, 1e-4, 0.3, 1.0])
def test_exp_log_roundtrip_across_small_angle_branches(scale):
    vector = np.array([0.4, -0.2, 0.1, scale, -0.2 * scale, 0.3 * scale])
    T = MatrixExp6(vector)
    np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(MatrixLog6(T), vector, atol=2e-10, rtol=2e-9)
    np.testing.assert_allclose(MatrixExp6(MatrixLog6(T)), T, atol=2e-10, rtol=2e-9)


def test_scalar_batch_agreement_and_roundtrip():
    rng = np.random.default_rng(27)
    vectors = rng.normal(size=(30, 6)) * 0.4
    vectors[:4, 3:] *= np.array([0.0, 1e-8, 1e-6, 1e-4])[:, None]
    transforms = MatrixExp6_batch(vectors)
    np.testing.assert_allclose(transforms, np.stack([MatrixExp6(x) for x in vectors]), atol=1e-13)
    np.testing.assert_allclose(
        MatrixLog6_batch(transforms),
        np.stack([MatrixLog6(T) for T in transforms]),
        atol=2e-10,
    )
    np.testing.assert_allclose(MatrixLog6_batch(transforms), vectors, atol=2e-9)
    rotations = MatrixExp3_batch(vectors[:, 3:])
    np.testing.assert_allclose(rotations, np.stack([MatrixExp3(x[3:]) for x in vectors]), atol=1e-13)
    np.testing.assert_allclose(
        MatrixLog3_batch(rotations),
        np.stack([MatrixLog3(R) for R in rotations]),
        atol=1e-13,
    )


def test_adjoint_linear_first_conjugation():
    T = MatrixExp6(np.array([0.4, -0.2, 0.1, 0.3, -0.1, 0.5]))
    V = np.array([0.1, -0.3, 0.25, 0.4, 0.05, -0.2])
    np.testing.assert_allclose(T @ MatrixExp6(V) @ TransInv(T), MatrixExp6(Adjoint(T) @ V), atol=1e-13)


@pytest.mark.parametrize("angular_scale", [0.0, 1e-7, 1e-5, 0.2, 0.9])
def test_dexp_inverse_matches_left_velocity_finite_difference(angular_scale):
    error = np.array([0.2, -0.15, 0.1, angular_scale, 0.3 * angular_scale, -0.2 * angular_scale])
    velocity = np.array([-0.1, 0.07, 0.12, 0.2, -0.13, 0.04])
    transform = MatrixExp6(error)
    h = 2e-6
    derivative = (
        MatrixLog6(MatrixExp6(h * velocity) @ transform)
        - MatrixLog6(MatrixExp6(-h * velocity) @ transform)
    ) / (2 * h)
    np.testing.assert_allclose(dexpInv6(error) @ velocity, derivative, atol=2e-7, rtol=2e-6)


def test_error_dynamics_convention_interior_segment():
    T = MatrixExp6(np.array([0.2, 0.1, -0.1, 0.15, -0.1, 0.2]))
    reference = MatrixExp6(np.array([0.4, -0.1, 0.2, -0.2, 0.25, 0.1]))
    V = np.array([0.12, -0.07, 0.09, 0.1, 0.05, -0.12])
    reference_twist = np.array([0.2, 0.1, -0.15, 0.2, -0.12, 0.05])
    sdot = 0.7
    error_transform = TransInv(T) @ reference
    error = MatrixLog6(error_transform)
    h = 1e-6

    def evolve(dt):
        return MatrixLog6(TransInv(T @ MatrixExp6(dt * V)) @ reference @ MatrixExp6(dt * sdot * reference_twist))

    derivative = (evolve(h) - evolve(-h)) / (2 * h)
    expected = dexpInv6(error) @ (-V + Adjoint(error_transform) @ reference_twist * sdot)
    np.testing.assert_allclose(derivative, expected, atol=1e-8, rtol=1e-7)
