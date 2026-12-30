import numpy as np
from math import sin, cos, acos
from numpy.typing import ArrayLike, NDArray


def validate_poses(T):
    """Validate finite homogeneous transforms with arbitrary batch dimensions."""
    T = np.asarray(T, dtype=float)
    if T.shape[-2:] != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError("poses must be finite 4 by 4 matrices")
    if not np.allclose(T[..., 3, :], [0, 0, 0, 1], atol=1e-10, rtol=0):
        raise ValueError("poses must have homogeneous bottom row [0,0,0,1]")
    R = T[..., :3, :3]
    if not np.allclose(np.swapaxes(R, -1, -2) @ R, np.eye(3), atol=1e-8, rtol=0):
        raise ValueError("pose rotation matrices must be orthogonal")
    if not np.allclose(np.linalg.det(R), 1.0, atol=1e-8, rtol=0):
        raise ValueError("pose rotations must have determinant +1")


def isNearZero(a, tol=10e-6):
    if np.abs(a) < tol:
        return True
    else:
        return False


def TransInv(T):
    """
    Return the inverse matrix of transformation matrix T

    :param T: Transformation matrix
    :return: Inverse matrix of transformation matrix T
    """
    R = T[0:3, 0:3]
    p = T[0:3, 3]

    Tinv = np.identity(4)
    Tinv[0:3, 0:3] = R.T
    Tinv[0:3, 3] = -R.T @ p
    return Tinv


def VecToso3(vec):
    """
    :param np.ndarray vec: [wx, wy, wz]

    :return: [[0,-wz,wy],[wz,0,-wx],[-wy,wx,0]]
    :rtype: np.ndarray (3-by-3)
    """
    wx = vec[0]
    wy = vec[1]
    wz = vec[2]

    return np.array([[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]])


def so3ToVec(so3):
    """
    :param np.ndarray so3: [[0,-wz,wy],[wz,0,-wx],[-wy,wx,0]]

    :return: [wx, wy, wz]
    :rtype: np.ndarray (3-by-3)
    """
    wx = so3[2, 1]
    wy = so3[0, 2]
    wz = so3[1, 0]

    return np.array([wx, wy, wz])


def VecTose3(vec):
    """
    :param np.ndarray vec: [vx, vy, vz, wx, wy, wz]

    :return: se3
    :rtype: np.ndarray (4-by-4)
    """
    v = vec[0:3]
    w = vec[3:6]
    w_ceil = VecToso3(w)
    top = np.concatenate([w_ceil, v], axis=1)
    btm = np.zeros([1, 4])

    return np.concatenate([top, btm], axis=0)


def se3ToVec(se3):
    w = so3ToVec(se3[0:3, 0:3])
    v = se3[0:3, 3]

    return np.concatenate([v, w])


def rotate_twist(rotation: np.ndarray, twist: np.ndarray) -> np.ndarray:
    """Rotate a twist's axes without moving its reference point.

    ``rotation`` is (3,3), mapping source components into destination axes.
    ``twist`` and the returned array are (6,), ordered [linear, angular].
    The linear velocity remains at the SAME physical point; this is not an
    SE(3) Adjoint transform to a different origin.
    """
    return np.concatenate((rotation @ twist[:3], rotation @ twist[3:]))


def Adjoint(T):
    """
    Return the Adjoint transformation matrix Adj of transformation matrix T

    :param T: Transformation matrix T
    :return: Adjoint transformation matrix Adj
    """
    R = T[0:3, 0:3]
    p = T[0:3, 3]
    p_ceil = VecToso3(p)

    top = np.concatenate([R, p_ceil @ R], axis=1)
    btm = np.concatenate([np.zeros([3, 3]), R], axis=1)

    return np.concatenate([top, btm], axis=0)


def AdjointInv(T):
    """
    Return the Adjoint transformation matrix Adj of transformation matrix T

    :param T: Transformation matrix T
    :return: Adjoint transformation matrix Adj
    """
    R = T[0:3, 0:3]
    p = T[0:3, 3]
    p_ceil = VecToso3(p)

    top = np.concatenate([R.T, -R.T @ p_ceil], axis=1)
    btm = np.concatenate([np.zeros([3, 3]), R.T], axis=1)

    return np.concatenate([top, btm], axis=0)


def adjoint(V):
    v = V[0:3]
    w = V[3:6]

    ad = np.zeros([6, 6])
    ad[0:3, 0:3] = VecToso3(w)
    ad[3:6, 3:6] = VecToso3(w)
    ad[0:3, 3:6] = VecToso3(v)

    return ad

def adjointx(V):
    v = V[0:3]
    w = V[3:6]

    adx = np.zeros([6, 6])
    adx[0:3, 3:6] = - VecToso3(v)
    adx[3:6, 3:6] = - VecToso3(w)
    adx[3:6, 0:3] = - VecToso3(v)

    return adx


def MatrixExp3(xi):
    xi = np.asarray(xi, dtype=float)
    if xi.shape == (3, 3):
        xi = so3ToVec(xi)
    K = VecToso3(xi)
    theta = np.linalg.norm(xi)
    # Sinc avoids cancellation and keeps even tiny rotations on SO(3).
    A = np.sinc(theta / np.pi)
    B = 0.5 * np.sinc(theta / (2.0 * np.pi)) ** 2
    return np.eye(3) + A * K + B * (K @ K)


def MatrixLog3(R):
    rotation = np.asarray(R, dtype=float)
    if rotation.shape != (3, 3):
        raise ValueError(f"rotation must have shape (3,3), got {rotation.shape}")
    gram = rotation @ rotation.T
    gram[0, 0] -= 1.0
    gram[1, 1] -= 1.0
    gram[2, 2] -= 1.0
    det = (
        rotation[0, 0] * (rotation[1, 1] * rotation[2, 2] - rotation[1, 2] * rotation[2, 1])
        - rotation[0, 1] * (rotation[1, 0] * rotation[2, 2] - rotation[1, 2] * rotation[2, 0])
        + rotation[0, 2] * (rotation[1, 0] * rotation[2, 1] - rotation[1, 1] * rotation[2, 0])
    )
    if not (np.max(np.abs(gram)) <= 1e-7 and det > 0.0):
        U, _, Vt = np.linalg.svd(rotation)
        projected = U @ Vt
        if np.linalg.det(projected) < 0.0:
            U[:, -1] *= -1.0
            projected = U @ Vt
        if np.linalg.norm(rotation - projected, ord="fro") > 1e-4:
            raise ValueError("rotation is not close to SO(3)")
        rotation = projected
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    theta = float(np.arccos(cosine))
    if theta < 1e-7:
        # return 0.5 * MatrixLog3(rotation - rotation.T)
        return 0.5 * so3ToVec(rotation - rotation.T)

    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(max(trace + 1.0, 0.0))
        quaternion = np.array(
            [
                0.25 * scale,
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
            ]
        )
    elif rotation[0, 0] >= rotation[1, 1] and rotation[0, 0] >= rotation[2, 2]:
        scale = 2.0 * np.sqrt(max(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2], 0.0))
        quaternion = np.array(
            [
                (rotation[2, 1] - rotation[1, 2]) / scale,
                0.25 * scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
            ]
        )
    elif rotation[1, 1] >= rotation[2, 2]:
        scale = 2.0 * np.sqrt(max(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2], 0.0))
        quaternion = np.array(
            [
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                0.25 * scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
            ]
        )
    else:
        scale = 2.0 * np.sqrt(max(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1], 0.0))
        quaternion = np.array(
            [
                (rotation[1, 0] - rotation[0, 1]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
                0.25 * scale,
            ]
        )
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0.0:
        quaternion = -quaternion
    vector_norm = float(np.linalg.norm(quaternion[1:]))
    if vector_norm < 1e-14:
        return np.zeros(3)
    # if vector_norm < 1e-14:
    #     return np.zeros(3)
    angle = 2.0 * float(np.arctan2(vector_norm, max(float(quaternion[0]), 0.0)))
    return angle / vector_norm * quaternion[1:]


def MatrixExp6(lamb):
    lamb = np.asarray(lamb, dtype=float)
    if lamb.shape == (4, 4):
        lamb = se3ToVec(lamb)
    T = np.eye(4)
    T[:3, :3] = MatrixExp3(lamb[3:])
    T[:3, 3] = dexp3(lamb[3:]) @ lamb[:3]
    return T


def MatrixLog6(T):
    transform = np.asarray(T, dtype=float)
    angular = MatrixLog3(transform[:3, :3])
    return np.r_[dexpInv3(angular) @ transform[:3, 3], angular]


def dexp3(xi):
    K = VecToso3(xi)
    theta = np.linalg.norm(xi)
    theta2 = theta * theta
    B = 0.5 * np.sinc(theta / (2.0 * np.pi)) ** 2
    if theta < 1e-2:
        C = 1.0 / 6.0 - theta2 / 120.0 + theta2**2 / 5040.0 - theta2**3 / 362880.0
    else:
        C = (theta - sin(theta)) / theta**3
    return np.eye(3) + B * K + C * (K @ K)


def dexpInv3(xi):
    K = VecToso3(xi)
    theta = np.linalg.norm(xi)
    theta2 = theta * theta
    if theta < 1e-2:
        D = 1.0 / 12.0 + theta2 / 720.0 + theta2**2 / 30240.0 + theta2**3 / 1209600.0
    else:
        D = (1.0 - 0.5 * theta / np.tan(0.5 * theta)) / theta2
    return np.eye(3) - 0.5 * K + D * (K @ K)


def dexp6(lamb):
    eta = lamb[0:3]
    xi = lamb[3:6]

    dexp = dexp3(xi)

    res = np.zeros([6, 6])
    res[0:3, 0:3] = dexp
    res[3:6, 3:6] = dexp
    res[0:3, 3:6] = ddexp3(xi, eta)

    return res


def dexpInv6(lamb):
    eta = lamb[0:3]
    xi = lamb[3:6]

    dexpInv = dexpInv3(xi)

    res = np.zeros([6, 6])
    res[0:3, 0:3] = dexpInv
    res[3:6, 3:6] = dexpInv
    res[0:3, 3:6] = ddexpInv3(xi, eta)

    return res


def ddexp3(xi, dxi):
    xi_ceil = VecToso3(xi)
    dxi_ceil = VecToso3(dxi)

    xi_norm = np.linalg.norm(xi)
    if xi_norm < 1e-2:
        theta2 = xi_norm**2
        B = 0.5 - theta2 / 24.0 + theta2**2 / 720.0 - theta2**3 / 40320.0
        C = 1.0 / 6.0 - theta2 / 120.0 + theta2**2 / 5040.0 - theta2**3 / 362880.0
        dB = -1.0 / 12.0 + theta2 / 180.0 - theta2**2 / 6720.0
        dC = -1.0 / 60.0 + theta2 / 1260.0 - theta2**2 / 60480.0
        dot = np.dot(xi, dxi)
        return (B * dxi_ceil + C * (xi_ceil @ dxi_ceil + dxi_ceil @ xi_ceil)
                + dB * dot * xi_ceil + dC * dot * (xi_ceil @ xi_ceil))
    else:
        alpha = sin(xi_norm) / xi_norm
        beta = 2 * (1 - np.cos(xi_norm)) / (xi_norm ** 2)

        res = beta / 2 * dxi_ceil
        res += (1 - alpha) / xi_norm ** 2 * (xi_ceil @ dxi_ceil + dxi_ceil @ xi_ceil)
        res += (alpha - beta) / xi_norm ** 2 * np.dot(xi.T, dxi) * xi_ceil
        res += -1 / xi_norm ** 2 * (3 * (1 - alpha) / xi_norm ** 2 - beta / 2) * np.dot(xi.T, dxi) * xi_ceil @ xi_ceil

        return res


def ddexpInv3(xi, dxi):
    xi_ceil = VecToso3(xi)
    dxi_ceil = VecToso3(dxi)

    xi_norm = np.linalg.norm(xi)
    if xi_norm < 1e-2:
        theta2 = xi_norm**2
        D = 1.0 / 12.0 + theta2 / 720.0 + theta2**2 / 30240.0 + theta2**3 / 1209600.0
        dD = 1.0 / 360.0 + theta2 / 7560.0 + theta2**2 / 201600.0
        return (-0.5 * dxi_ceil + D * (xi_ceil @ dxi_ceil + dxi_ceil @ xi_ceil)
                + dD * np.dot(xi, dxi) * (xi_ceil @ xi_ceil))
    else:
        alpha = sin(xi_norm) / xi_norm
        beta = 2 * (1 - np.cos(xi_norm)) / (xi_norm ** 2)
        gamma = alpha / beta

        res = -1 / 2 * dxi_ceil
        res += (1 - gamma) / xi_norm ** 2 * (xi_ceil @ dxi_ceil + dxi_ceil @ xi_ceil)
        res += 1 / xi_norm ** 2 * (1 / beta + gamma - 2) / xi_norm ** 2 * np.dot(xi.T, dxi) * xi_ceil @ xi_ceil

        return res


def ddexp6(lamb, dlamb):
    eta = lamb[0:3]
    deta = dlamb[0:3]
    xi = lamb[3:6]
    dxi = dlamb[3:6]

    ddexp = ddexp3(xi, dxi)

    res = np.zeros([6, 6])
    res[0:3, 0:3] = ddexp
    res[3:6, 3:6] = ddexp
    res[0:3, 3:6] = dddexp3(xi, dxi, eta, deta)

    return res


def ddexpInv6(lamb, dlamb):
    eta = lamb[0:3]
    deta = dlamb[0:3]
    xi = lamb[3:6]
    dxi = dlamb[3:6]

    ddexpInv = ddexpInv3(xi, dxi)

    res = np.zeros([6, 6])
    res[0:3, 0:3] = ddexpInv
    res[3:6, 3:6] = ddexpInv
    res[0:3, 3:6] = dddexpInv3(xi, dxi, eta, deta)
    return res


def dddexp3(xi, dxi, y=None, dy=None):
    if y is None:
        y = xi
    if dy is None:
        dy = dxi

    xi_ceil = VecToso3(xi)
    dxi_ceil = VecToso3(dxi)
    y_ceil = VecToso3(y)
    dy_ceil = VecToso3(dy)

    xi_norm = np.linalg.norm(xi)

    if isNearZero(xi_norm):
        return 1 / 2 * dy_ceil + 1 / 6 * (y_ceil @ dxi_ceil + dxi_ceil @ y_ceil)
    else:
        alpha = sin(xi_norm) / xi_norm
        beta = 2 * (1 - np.cos(xi_norm)) / (xi_norm ** 2)

        zeta = np.dot(xi.T, y) * np.dot(xi.T, dxi) / xi_norm ** 2
        G1 = (1 - alpha) / xi_norm ** 2
        G2 = (alpha - beta) / xi_norm ** 2
        G3 = (beta / 2 - 3 * G1) / xi_norm ** 2
        G4 = - G2 / beta
        G5 = (G1 + 2 * G2) / (beta * xi_norm ** 2)

        d0 = np.dot(dxi.T, y) + np.dot(xi.T, dy)
        d1 = np.dot(xi.T, y) * dxi_ceil + np.dot(xi.T, dxi) * y_ceil + (d0 - 4 * zeta) * xi_ceil
        d2 = np.dot(xi.T, y) * (xi_ceil @ dxi_ceil + dxi_ceil @ xi_ceil) + \
             np.dot(xi.T, dxi) * (xi_ceil @ y_ceil + y_ceil @ xi_ceil) + (d0 - 5 * zeta) * xi_ceil @ xi_ceil
        d3 = np.dot(xi.T, y) * (xi_ceil @ dxi_ceil + dxi_ceil @ xi_ceil) + \
             np.dot(xi.T, dxi) * (xi_ceil @ y_ceil + y_ceil @ xi_ceil) + (d0 - 3 * zeta) * xi_ceil @ xi_ceil

        res = beta / 2 * (dy_ceil - zeta * xi_ceil)
        res += G1 * (dy_ceil @ xi_ceil + xi_ceil @ dy_ceil + y_ceil @ dxi_ceil + dxi_ceil @ y_ceil + zeta * xi_ceil)
        res += G2 * (d1 + zeta * xi_ceil @ xi_ceil) + G3 * d2
        return res


def dddexpInv3(xi, dxi, y, dy):
    if y is None:
        y = xi
    if dy is None:
        dy = dxi

    xi_ceil = VecToso3(xi)
    dxi_ceil = VecToso3(dxi)
    y_ceil = VecToso3(y)
    dy_ceil = VecToso3(dy)

    xi_norm = np.linalg.norm(xi)

    if isNearZero(xi_norm):
        return -1 / 2 * dy_ceil + 1 / 12 * (y_ceil @ dxi_ceil + dxi_ceil @ y_ceil)
    else:
        alpha = sin(xi_norm) / xi_norm
        beta = 2 * (1 - np.cos(xi_norm)) / (xi_norm ** 2)
        gamma = alpha / beta

        zeta = np.dot(xi.T, y) * np.dot(xi.T, dxi) / xi_norm ** 2
        G1 = (1 - alpha) / xi_norm ** 2
        G2 = (alpha - beta) / xi_norm ** 2
        G3 = (beta / 2 - 3 * G1) / xi_norm ** 2
        G4 = - G2 / beta
        G5 = (G1 + 2 * G2) / (beta * xi_norm ** 2)

        d0 = np.dot(dxi.T, y) + np.dot(xi.T, dy)
        d1 = np.dot(xi.T, y) * dxi_ceil + np.dot(xi.T, dxi) * y_ceil + (d0 - 4 * zeta) * xi_ceil
        d2 = np.dot(xi.T, y) * (xi_ceil @ dxi_ceil + dxi_ceil @ xi_ceil) + \
             np.dot(xi.T, dxi) * (xi_ceil @ y_ceil + y_ceil @ xi_ceil) + (d0 - 5 * zeta) * xi_ceil @ xi_ceil
        d3 = np.dot(xi.T, y) * (xi_ceil @ dxi_ceil + dxi_ceil @ xi_ceil) + \
             np.dot(xi.T, dxi) * (xi_ceil @ y_ceil + y_ceil @ xi_ceil) + (d0 - 3 * zeta) * xi_ceil @ xi_ceil

        res = -1 / 2 * dy_ceil
        res += 2 / xi_norm ** 2 * (1 - gamma / beta) / xi_norm ** 2 * zeta * xi_ceil @ xi_ceil
        res += G4 * (dy_ceil @ xi_ceil + xi_ceil @ dy_ceil + y_ceil @ dxi_ceil + dxi_ceil @ y_ceil)
        res += G5 * d3

        return res


def PoseVecToSE3(pose_vec):
    T = np.eye(4)
    T[0:3, 3] = pose_vec[0:3]
    T[0:3, 0:3] = MatrixExp3(VecToso3(pose_vec[3:6]))
    return T



def _VecToso3_batch(vectors):
    """Vectorized hat map for arrays with shape (..., 3)."""
    vectors = np.asarray(vectors, dtype=float)
    if vectors.ndim < 1 or vectors.shape[-1] != 3:
        raise ValueError(f"vectors must have shape (...,3), got {vectors.shape}")

    matrices = np.zeros((*vectors.shape[:-1], 3, 3), dtype=vectors.dtype)
    matrices[..., 0, 1] = -vectors[..., 2]
    matrices[..., 0, 2] = vectors[..., 1]
    matrices[..., 1, 0] = vectors[..., 2]
    matrices[..., 1, 2] = -vectors[..., 0]
    matrices[..., 2, 0] = -vectors[..., 1]
    matrices[..., 2, 1] = vectors[..., 0]
    return matrices


def _so3ToVec_batch(matrices):
    """Vectorized vee map for arrays with shape (..., 3, 3)."""
    matrices = np.asarray(matrices, dtype=float)
    if matrices.ndim < 2 or matrices.shape[-2:] != (3, 3):
        raise ValueError(f"matrices must have shape (...,3,3), got {matrices.shape}")

    return np.stack(
        [matrices[..., 2, 1], matrices[..., 0, 2], matrices[..., 1, 0]],
        axis=-1,
    )


def MatrixExp3_batch(vectors):
    """Batched SO(3) exponential with the same stable formula as MatrixExp3."""
    vectors = np.asarray(vectors, dtype=float)
    if vectors.ndim < 1 or vectors.shape[-1] != 3:
        raise ValueError(f"vectors must have shape (...,3), got {vectors.shape}")
    K = _VecToso3_batch(vectors)
    theta = np.linalg.norm(vectors, axis=-1)
    A = np.sinc(theta / np.pi)
    B = 0.5 * np.sinc(theta / (2.0 * np.pi)) ** 2
    return np.eye(3) + A[..., None, None] * K + B[..., None, None] * (K @ K)


def MatrixLog3_batch(matrices):
    """
    Batched version of MatrixLog3.

    The implementation preserves MatrixLog3's SVD projection, SO(3)
    proximity check, quaternion branch selection, and principal-angle output.

    Parameters
    ----------
    matrices : array_like, shape (..., 3, 3)
        Matrices close to SO(3).

    Returns
    -------
    vectors : ndarray, shape (..., 3)
        Principal rotation vectors.
    """
    matrices = np.asarray(matrices, dtype=float)
    if matrices.ndim < 2 or matrices.shape[-2:] != (3, 3):
        raise ValueError(f"matrices must have shape (...,3,3), got {matrices.shape}")

    batch_shape = matrices.shape[:-2]
    rotation = matrices.reshape(-1, 3, 3)
    if rotation.shape[0] == 0:
        return np.zeros((*batch_shape, 3), dtype=rotation.dtype)

    gram = rotation @ np.swapaxes(rotation, -1, -2)
    gram[:, 0, 0] -= 1.0
    gram[:, 1, 1] -= 1.0
    gram[:, 2, 2] -= 1.0
    gram_err = np.max(np.abs(gram), axis=(-2, -1))
    det = (
        rotation[:, 0, 0] * (rotation[:, 1, 1] * rotation[ :, 2, 2] - rotation[:, 1, 2] * rotation[:, 2, 1])
        - rotation[:, 0, 1] * (rotation[:, 1, 0] * rotation[:, 2, 2] - rotation[:, 1, 2] * rotation[:, 2, 0])
        + rotation[:, 0, 2] * (rotation[:, 1, 0] * rotation[:, 2, 1] - rotation[:, 1, 1] * rotation[:, 2, 0])
    )
    need_svd = ~((gram_err <= 1e-7) & (det > 0.0))
    if np.any(need_svd):
        sub = rotation[need_svd]
        U, _, Vt = np.linalg.svd(sub)
        projected = U @ Vt

        reflected = np.linalg.det(projected) < 0.0
        if np.any(reflected):
            U = U.copy()
            U[reflected, :, -1] *= -1.0
            projected = U @ Vt

        projection_error = np.linalg.norm(sub - projected, axis=(-2, -1))
        invalid = projection_error > 1e-4
        if np.any(invalid):
            bad_indices = np.flatnonzero(need_svd)[invalid].tolist()
            raise ValueError(
                "rotation is not close to SO(3) for flattened batch indices "
                f"{bad_indices}"
            )
        rotation = rotation.copy()
        rotation[need_svd] = projected
    trace = np.trace(rotation, axis1=-2, axis2=-1)
    cosine = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cosine)

    vectors = np.zeros((rotation.shape[0], 3), dtype=rotation.dtype)
    near_zero = theta < 1e-7
    if np.any(near_zero):
        skew_part = rotation[near_zero] - np.swapaxes(rotation[near_zero], -1, -2)
        vectors[near_zero] = 0.5 * _so3ToVec_batch(skew_part)

    active = ~near_zero
    if np.any(active):
        R = rotation[active]
        tr = trace[active]
        quaternion = np.zeros((R.shape[0], 4), dtype=R.dtype)

        branch_w = tr > 0.0
        branch_x = (
            ~branch_w
            & (R[:, 0, 0] >= R[:, 1, 1])
            & (R[:, 0, 0] >= R[:, 2, 2])
        )
        branch_y = ~branch_w & ~branch_x & (R[:, 1, 1] >= R[:, 2, 2])
        branch_z = ~branch_w & ~branch_x & ~branch_y

        if np.any(branch_w):
            S = 2.0 * np.sqrt(np.maximum(tr[branch_w] + 1.0, 0.0))
            Q = quaternion[branch_w]
            Q[:, 0] = 0.25 * S
            Q[:, 1] = (R[branch_w, 2, 1] - R[branch_w, 1, 2]) / S
            Q[:, 2] = (R[branch_w, 0, 2] - R[branch_w, 2, 0]) / S
            Q[:, 3] = (R[branch_w, 1, 0] - R[branch_w, 0, 1]) / S
            quaternion[branch_w] = Q

        if np.any(branch_x):
            Rx = R[branch_x]
            S = 2.0 * np.sqrt(
                np.maximum(1.0 + Rx[:, 0, 0] - Rx[:, 1, 1] - Rx[:, 2, 2], 0.0)
            )
            Q = quaternion[branch_x]
            Q[:, 0] = (Rx[:, 2, 1] - Rx[:, 1, 2]) / S
            Q[:, 1] = 0.25 * S
            Q[:, 2] = (Rx[:, 0, 1] + Rx[:, 1, 0]) / S
            Q[:, 3] = (Rx[:, 0, 2] + Rx[:, 2, 0]) / S
            quaternion[branch_x] = Q

        if np.any(branch_y):
            Ry = R[branch_y]
            S = 2.0 * np.sqrt(
                np.maximum(1.0 + Ry[:, 1, 1] - Ry[:, 0, 0] - Ry[:, 2, 2], 0.0)
            )
            Q = quaternion[branch_y]
            Q[:, 0] = (Ry[:, 0, 2] - Ry[:, 2, 0]) / S
            Q[:, 1] = (Ry[:, 0, 1] + Ry[:, 1, 0]) / S
            Q[:, 2] = 0.25 * S
            Q[:, 3] = (Ry[:, 1, 2] + Ry[:, 2, 1]) / S
            quaternion[branch_y] = Q

        if np.any(branch_z):
            Rz = R[branch_z]
            S = 2.0 * np.sqrt(
                np.maximum(1.0 + Rz[:, 2, 2] - Rz[:, 0, 0] - Rz[:, 1, 1], 0.0)
            )
            Q = quaternion[branch_z]
            Q[:, 0] = (Rz[:, 1, 0] - Rz[:, 0, 1]) / S
            Q[:, 1] = (Rz[:, 0, 2] + Rz[:, 2, 0]) / S
            Q[:, 2] = (Rz[:, 1, 2] + Rz[:, 2, 1]) / S
            Q[:, 3] = 0.25 * S
            quaternion[branch_z] = Q

        quaternion /= np.linalg.norm(quaternion, axis=-1, keepdims=True)
        quaternion[quaternion[:, 0] < 0.0] *= -1.0

        vector_norm = np.linalg.norm(quaternion[:, 1:], axis=-1)
        nonzero_vector = vector_norm >= 1e-14
        active_vectors = np.zeros((R.shape[0], 3), dtype=R.dtype)
        if np.any(nonzero_vector):
            angle = 2.0 * np.arctan2(
                vector_norm[nonzero_vector],
                np.maximum(quaternion[nonzero_vector, 0], 0.0),
            )
            active_vectors[nonzero_vector] = (
                angle / vector_norm[nonzero_vector]
            )[:, None] * quaternion[nonzero_vector, 1:]

        vectors[active] = active_vectors

    return vectors.reshape(*batch_shape, 3)


def MatrixExp6_batch(vectors):
    """Batched SE(3) exponential for linear-first vectors (..., 6)."""
    vectors = np.asarray(vectors, dtype=float)
    if vectors.ndim < 1 or vectors.shape[-1] != 6:
        raise ValueError(f"vectors must have shape (...,6), got {vectors.shape}")
    w = vectors[..., 3:]
    K = _VecToso3_batch(w)
    theta = np.linalg.norm(w, axis=-1)
    theta2 = theta**2
    B = 0.5 * np.sinc(theta / (2.0 * np.pi)) ** 2
    small = theta < 1e-2
    C = np.empty_like(theta)
    C[small] = 1.0 / 6.0 - theta2[small] / 120.0 + theta2[small]**2 / 5040.0 - theta2[small]**3 / 362880.0
    np.divide(theta - np.sin(theta), theta**3, out=C, where=~small)
    J = np.eye(3) + B[..., None, None] * K + C[..., None, None] * (K @ K)
    transforms = np.zeros((*vectors.shape[:-1], 4, 4))
    transforms[..., :3, :3] = MatrixExp3_batch(w)
    transforms[..., :3, 3] = (J @ vectors[..., :3, None])[..., 0]
    transforms[..., 3, 3] = 1.0
    return transforms


def _dexpInv3_batch(vectors):
    """Batched inverse SO(3) Jacobian; retains small rotation coupling."""
    vectors = np.asarray(vectors, dtype=float)
    K = _VecToso3_batch(vectors)
    theta = np.linalg.norm(vectors, axis=-1)
    theta2 = theta**2
    small = theta < 1e-2
    D = np.empty_like(theta)
    D[small] = 1.0 / 12.0 + theta2[small] / 720.0 + theta2[small]**2 / 30240.0 + theta2[small]**3 / 1209600.0
    t = theta[~small]
    D[~small] = (1.0 - 0.5 * t / np.tan(0.5 * t)) / t**2
    return np.eye(3) - 0.5 * K + D[..., None, None] * (K @ K)


def MatrixLog6_batch(matrices):
    """
    Batched version of MatrixLog6.

    Parameters
    ----------
    matrices : array_like, shape (..., 4, 4)

    Returns
    -------
    vectors : ndarray, shape (..., 6)
        Vectors ordered as [v, w], matching MatrixLog6.
    """
    matrices = np.asarray(matrices, dtype=float)
    if matrices.ndim < 2 or matrices.shape[-2:] != (4, 4):
        raise ValueError(f"matrices must have shape (...,4,4), got {matrices.shape}")

    angular = MatrixLog3_batch(matrices[..., :3, :3])
    linear = (_dexpInv3_batch(angular) @ matrices[..., :3, 3, None])[..., 0]
    return np.concatenate([linear, angular], axis=-1)


def PoseVecToSE3_batch(pose_vectors):
    """
    Convert batched pose vectors [p, r] to SE(3) matrices.
    """

    positions = pose_vectors[..., :3]
    rotation_vectors = pose_vectors[..., 3:]

    matrices = np.zeros((*pose_vectors.shape[:-1], 4, 4))

    matrices[..., :3, :3] = MatrixExp3_batch(rotation_vectors)
    matrices[..., :3, 3] = positions
    matrices[..., 3, 3] = 1.0

    return matrices
