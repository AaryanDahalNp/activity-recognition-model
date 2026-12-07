"""3D rotation augmentation (E4a).

A phone in a different pocket/orientation sees the same motion through rotated axes.
We simulate that by rotating each window's acceleration triad AND gyro triad with the
SAME rotation matrix (they are both vectors in the same phone frame). Rotations
preserve vector length, so the magnitude at every time step is unchanged.
"""
import math
import torch


def _rodrigues(axis, angle):
    """Rotation matrices [n,3,3] for unit `axis` [n,3] and `angle` [n] radians (Rodrigues' formula)."""
    zero = torch.zeros_like(angle)
    x, y, z = axis.unbind(-1)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(-1, 3, 3)  # cross-product matrix
    I = torch.eye(3).expand(len(angle), 3, 3)
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    return I + s * K + (1 - c) * (K @ K)


def _random_axis(n, generator):
    a = torch.randn(n, 3, generator=generator)
    return a / a.norm(dim=-1, keepdim=True)


def random_rotations(n, max_angle_deg=180.0, generator=None):
    """Training-time augmentation: random axis, angle uniform in [0, max_angle]."""
    angle = torch.rand(n, generator=generator) * math.radians(max_angle_deg)
    return _rodrigues(_random_axis(n, generator), angle)


def fixed_angle_rotations(n, angle_deg, generator=None):
    """Test-time sweep: random axis per window, but a FIXED rotation angle."""
    angle = torch.full((n,), math.radians(angle_deg))
    return _rodrigues(_random_axis(n, generator), angle)


def rotate_windows(x, R):
    """x: [B, 6, T] (acc xyz, gyro xyz); R: [B, 3, 3]. Same R for both triads."""
    acc = torch.einsum("bij,bjt->bit", R, x[:, :3])
    gyr = torch.einsum("bij,bjt->bit", R, x[:, 3:])
    return torch.cat([acc, gyr], dim=1)
