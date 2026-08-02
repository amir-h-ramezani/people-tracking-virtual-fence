from __future__ import annotations

import cv2
import numpy as np


BBox = tuple[int, int, int, int]
Point = tuple[int, int]


def bbox_iou(first: BBox, second: BBox) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection

    return intersection / union if union > 0 else 0.0


def centroid(bbox: BBox) -> Point:
    return ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)


def point_in_polygon(point: Point, polygon: list[Point]) -> bool:
    contour = np.asarray(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(contour, point, False) >= 0


def resolve_fence_points(
    configured_points: list[list[float]],
    *,
    normalized: bool,
    frame_width: int,
    frame_height: int,
) -> list[Point]:
    if normalized:
        return [
            (
                int(round(x * frame_width)),
                int(round(y * frame_height)),
            )
            for x, y in configured_points
        ]

    return [(int(round(x)), int(round(y))) for x, y in configured_points]
