"""Rotation augmentation must keep vector magnitudes at every time step."""
import torch
from har.augment import fixed_angle_rotations, random_rotations, rotate_windows


def test_rotated_window_keeps_magnitude_at_every_timestep():
    torch.manual_seed(0)
    x = torch.randn(32, 6, 128)
    for R in (random_rotations(32, 180.0), fixed_angle_rotations(32, 90.0)):
        y = rotate_windows(x, R)
        assert torch.allclose(x[:, :3].norm(dim=1), y[:, :3].norm(dim=1), atol=1e-5)   # acceleration
        assert torch.allclose(x[:, 3:].norm(dim=1), y[:, 3:].norm(dim=1), atol=1e-5)   # gyro


def test_rotations_are_proper_and_same_matrix_for_both_triads():
    R = random_rotations(16, 180.0)
    eye = torch.eye(3).expand(16, 3, 3)
    assert torch.allclose(R @ R.transpose(1, 2), eye, atol=1e-5)          # orthogonal
    assert torch.allclose(torch.linalg.det(R), torch.ones(16), atol=1e-5)  # no reflection
    x = torch.randn(16, 3, 10)
    both = rotate_windows(torch.cat([x, x], 1), R)
    assert torch.allclose(both[:, :3], both[:, 3:], atol=1e-6)            # same R on acc and gyro


def test_zero_angle_is_identity():
    x = torch.randn(4, 6, 128)
    assert torch.allclose(rotate_windows(x, fixed_angle_rotations(4, 0.0)), x, atol=1e-6)
