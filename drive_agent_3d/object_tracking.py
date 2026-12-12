"""Associate CenterPoint observations in the first keyframe's ego coordinates."""
from dataclasses import dataclass

import numpy as np

# Gates in metres per second. Immobile classes only need localization tolerance.
SPEED_LIMIT = {"pedestrian": 3.5, "bicycle": 10, "barrier": 0, "traffic_cone": 0,
               "construction_vehicle": 9, "trailer": 16, "bus": 18}
MAX_GAP_SECONDS = 1.2


def transform_xyz(points, pose):
    return np.asarray(points) @ pose[:3, :3].T + pose[:3, 3]


def transform_box(box, pose):
    return dict(box, center=transform_xyz(box["center"], pose),
                rotation=pose[:3, :3] @ box["rotation"])


@dataclass
class Track:
    category: str
    timestamp: float
    positions: list
    velocity: np.ndarray
    size: np.ndarray


def associate_window(detections, timestamps, poses):
    """Return causal, one-to-one tracks; timestamps are seconds, poses ego-to-reference."""
    active = {}
    next_id = 1
    output = []
    for boxes, now, pose in zip(detections, timestamps, poses, strict=True):
        active = {k: t for k, t in active.items() if now - t.timestamp <= MAX_GAP_SECONDS}
        frame = []
        centers = transform_xyz(np.array([b["center"] for b in boxes]).reshape(-1, 3), pose)
        names = np.array([b["name"] for b in boxes], dtype=str)
        sizes = np.array([b["size"] for b in boxes]).reshape(-1, 3)
        candidates = []
        for track_id, track in active.items():
            dt = now - track.timestamp
            same = np.flatnonzero(names == track.category)
            if not len(same):
                continue
            expected = track.positions[-1] + dt * track.velocity
            delta = centers[same] - expected
            distance = np.linalg.norm(delta[:, :2], axis=1)
            size_error = np.max(np.abs(np.log(sizes[same] / track.size)), axis=1)
            speed = SPEED_LIMIT.get(track.category, 25)
            gate = 1.25 + dt * (speed if len(track.positions) == 1 else speed * .45)
            valid = (distance <= gate) & (np.abs(delta[:, 2]) <= 1.8) & (size_error < .8)
            for i in np.flatnonzero(valid):
                j = int(same[i])
                cost = distance[i] + 1.5 * size_error[i]
                candidates.append((boxes[j]["score"] < .3, cost, track_id, j))
        assigned, used = {}, set()
        for _, _, track_id, j in sorted(candidates):
            if track_id not in used and j not in assigned:
                assigned[j] = track_id
                used.add(track_id)
        for j, box in enumerate(boxes):
            track_id = assigned.get(j)
            if track_id is None:
                track_id = next_id
                next_id += 1
                active[track_id] = Track(box["name"], now, [], np.zeros(3), sizes[j])
            track = active[track_id]
            if track.positions:
                dt = now - track.timestamp
                measured = (centers[j] - track.positions[-1]) / dt
                track.velocity = measured if len(track.positions) == 1 else .7 * measured + .3 * track.velocity
            track.timestamp = now
            track.size = sizes[j]
            track.positions.append(centers[j])
            # Keep current-ego geometry for spatial queries; history is in reference coordinates.
            frame.append(dict(box, id=f"T{track_id:03d}", history=np.array(track.positions)))
        output.append(frame)
    return output
