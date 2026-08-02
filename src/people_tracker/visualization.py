from __future__ import annotations

import cv2
import numpy as np

from people_tracker.geometry import BBox, centroid
from people_tracker.tracking import GhostTrack, Track


def draw_dashed_rectangle(
    frame: np.ndarray,
    bbox: BBox,
    color: tuple[int, int, int],
    *,
    dash_length: int = 8,
    thickness: int = 1,
) -> None:
    x1, y1, x2, y2 = bbox

    for x in range(x1, x2, dash_length * 2):
        cv2.line(
            frame,
            (x, y1),
            (min(x + dash_length, x2), y1),
            color,
            thickness,
        )
        cv2.line(
            frame,
            (x, y2),
            (min(x + dash_length, x2), y2),
            color,
            thickness,
        )

    for y in range(y1, y2, dash_length * 2):
        cv2.line(
            frame,
            (x1, y),
            (x1, min(y + dash_length, y2)),
            color,
            thickness,
        )
        cv2.line(
            frame,
            (x2, y),
            (x2, min(y + dash_length, y2)),
            color,
            thickness,
        )


def annotate_frame(
    frame: np.ndarray,
    *,
    fence_points: list[tuple[int, int]],
    tracks: list[Track],
    ghosts: list[GhostTrack],
    occupancy: int,
    latency_ms: float,
) -> np.ndarray:
    output = frame.copy()

    polygon = np.asarray(fence_points, dtype=np.int32)
    overlay = output.copy()
    cv2.fillPoly(overlay, [polygon], (0, 255, 0))
    cv2.addWeighted(overlay, 0.18, output, 0.82, 0, output)
    cv2.polylines(output, [polygon], True, (0, 255, 0), 2)

    for track in tracks:
        center = centroid(track.bbox)
        color = track.color or (255, 255, 255)
        status = "INSIDE" if track.inside else "OUTSIDE"
        label = f"ID:{track.id} {status} ({track.hits} hits)"

        cv2.circle(output, center, 4, color, -1)
        cv2.putText(
            output,
            label,
            (track.bbox[0], max(15, track.bbox[1] - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
        )

    for ghost in ghosts:
        draw_dashed_rectangle(
            output,
            ghost.track.bbox,
            (128, 128, 128),
        )
        cv2.putText(
            output,
            f"ID:{ghost.track.id} LOST ({ghost.ghost_age})",
            (
                ghost.track.bbox[0],
                max(15, ghost.track.bbox[1] - 7),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (128, 128, 128),
            1,
        )

    cv2.putText(
        output,
        f"Occupancy: {occupancy}",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 0, 255),
        2,
    )
    cv2.putText(
        output,
        f"Active: {len(tracks)}  Ghosts: {len(ghosts)}",
        (20, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        output,
        f"Latency: {latency_ms:.1f} ms",
        (20, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
    )

    return output
