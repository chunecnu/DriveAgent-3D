"""Provenance-preserving LaserMix / PolarMix adapted from OpenPCSeg.

Reference: BAI-Yeqi/OpenPCSeg, commit 305e5f7cdc80d1b51564124f28348f922be3fe63,
pcseg/data/dataset/semantickitti/{LaserMix,PolarMix}_semantickitti.py.
PolarMix upstream: https://github.com/xiaoaoran/polarmix
See docs/litept_mix_protocol.md for attribution and intentional adaptations.
"""
import numpy as np


POINT_KEYS = ("coord", "strength", "segment", "sensor_range", "scene_index",
              "source_frame_index", "source_point_index", "copy_index")


def validate_sample(sample):
    n = len(sample["coord"])
    if sample["coord"].shape != (n, 3) or n == 0:
        raise ValueError("Mixing requires nonempty XYZ points")
    for key in POINT_KEYS:
        if len(sample[key]) != n:
            raise ValueError("Point-aligned field mismatch: " + key)
    if sample['strength'].shape != (n, 1):
        raise ValueError('Expected one intensity channel per point')
    for key in ('segment', 'sensor_range', 'scene_index', 'source_frame_index', 'source_point_index', 'copy_index'):
        if sample[key].shape != (n,):
            raise ValueError('Expected one scalar per point: ' + key)
    for key in ('segment', 'scene_index', 'source_frame_index', 'source_point_index', 'copy_index'):
        if not np.issubdtype(sample[key].dtype, np.integer):
            raise ValueError('Labels/provenance must use integer arrays: ' + key)
    for key in ('source_frame_index', 'source_point_index', 'copy_index'):
        if (sample[key] < 0).any():
            raise ValueError('Negative provenance index: ' + key)
    if not np.isfinite(sample["coord"]).all() or not np.isfinite(sample["strength"]).all():
        raise ValueError("Nonfinite LiDAR input")
    if not np.isfinite(sample["sensor_range"]).all() or (sample["sensor_range"] < 0).any():
        raise ValueError("Invalid physical range")
    if ((sample["segment"] < -1) | (sample["segment"] >= 16)).any():
        raise ValueError("Expected nuScenes mapped labels -1..15")
    if (sample["scene_index"] < 0).any():
        raise ValueError("Mixing accepts training scene identities only")


def select(sample, indices):
    return {key: sample[key][indices].copy() for key in POINT_KEYS}


def concatenate(parts):
    return {key: np.concatenate([part[key] for part in parts], axis=0) for key in POINT_KEYS}


class LaserPolarMix:
    """Equal-probability dispatcher. All randomness follows the worker NumPy RNG.

    FOV defaults follow nuScenes' documented +10 / -30 degrees. Out-of-FOV
    points belong to the outermost bands rather than being silently dropped.
    Classes 1..6,8,9 are nuScenes vehicles/pedestrian; 0/7 are barrier/cone.
    """
    def __init__(self, laser_probability=0.5, pitch_limits=(-30.0, 10.0),
                 laser_bands=(3, 4, 5, 6), instance_classes=(1, 2, 3, 4, 5, 6, 8, 9)):
        if not 0 <= laser_probability <= 1:
            raise ValueError("Invalid LaserMix probability")
        if len(pitch_limits) != 2 or not -90 < pitch_limits[0] < pitch_limits[1] < 90:
            raise ValueError("pitch_limits must be ascending degrees")
        if not laser_bands or any(int(x) != x or x < 2 for x in laser_bands):
            raise ValueError("LaserMix requires at least two bands")
        if not instance_classes or any(x < 0 or x > 15 for x in instance_classes):
            raise ValueError("Invalid mapped nuScenes instance classes")
        self.laser_probability = float(laser_probability)
        self.pitch_limits = tuple(pitch_limits)
        self.laser_bands = tuple(laser_bands)
        self.instance_classes = tuple(instance_classes)

    def laser(self, first, second, rng, bands=None):
        bands = int(rng.choice(self.laser_bands)) if bands is None else int(bands)
        if bands < 2:
            raise ValueError("Invalid band count")
        # arctan2 is radians: correct the upstream degrees/radians mismatch.
        boundaries = np.deg2rad(np.linspace(*self.pitch_limits, bands + 1)[1:-1])
        parts = []
        for parity, sample in enumerate((first, second)):
            xyz = sample["coord"]
            pitch = np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1]))
            # Number from top to bottom, as in the reference implementation.
            band = bands - 1 - np.searchsorted(boundaries, pitch, side="left")
            parts.append(select(sample, (band % 2) == parity))
        return concatenate(parts)

    def polar(self, first, second, rng, swap=None, alpha=None, omega=None):
        alpha = (rng.random() - 1.0) * np.pi if alpha is None else float(alpha)
        beta = alpha + np.pi
        swap = rng.random() < 0.5 if swap is None else bool(swap)
        if swap:
            yaw_first = -np.arctan2(first["coord"][:, 1], first["coord"][:, 0])
            yaw_second = -np.arctan2(second["coord"][:, 1], second["coord"][:, 0])
            parts = [select(first, ~((yaw_first > alpha) & (yaw_first < beta))),
                     select(second, (yaw_second > alpha) & (yaw_second < beta))]
        else:
            parts = [select(first, slice(None))]
        # Reference rotates/pastes semantic instance-class points, not boxes.
        instances = concatenate([select(second, second["segment"] == c)
                                 for c in self.instance_classes])
        if omega is None:
            omega = (rng.random() * 2 * np.pi / 3, (rng.random() + 1) * 2 * np.pi / 3)
        for copy_id, angle in enumerate((0.0, *omega), start=1):
            copied = select(instances, slice(None))
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array(((c, s, 0), (-s, c, 0), (0, 0, 1)), dtype=first["coord"].dtype)
            copied["coord"] = copied["coord"] @ rotation
            copied["copy_index"][:] = copy_id
            # Original range and true source scene survive rotation/copy.
            parts.append(copied)
        return concatenate(parts)

    def __call__(self, first, second, rng=None, method=None, omega=None):
        rng = np.random if rng is None else rng
        validate_sample(first)
        validate_sample(second)
        if method is None:
            method = "laser" if rng.random() < self.laser_probability else "polar"
        if method not in ("laser", "polar"):
            raise ValueError("Unknown mix method")
        mixed = self.laser(first, second, rng) if method == "laser" else self.polar(first, second, rng, omega=omega)
        if not len(mixed["coord"]):
            raise ValueError("Empty mixed sample; no silent fallback")
        validate_sample(mixed)
        mixed["name"] = first.get("name", "mixed")
        mixed["index_valid_keys"] = list(POINT_KEYS)
        mixed["mix_method"] = 0 if method == "laser" else 1
        return mixed
