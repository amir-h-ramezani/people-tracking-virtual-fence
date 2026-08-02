from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from people_tracker.config import TrackerConfig
from people_tracker.geometry import BBox, bbox_iou, centroid


Feature = np.ndarray | None


@dataclass
class Track:
    id: int
    bbox: BBox
    feature: Feature
    hits: int = 1
    age: int = 0
    color: tuple[int, int, int] | None = None
    inside: bool | None = None
    centroids: deque[tuple[int, int]] = field(
        default_factory=lambda: deque(maxlen=5)
    )
    features: deque[np.ndarray] = field(
        default_factory=lambda: deque(maxlen=30)
    )

    def __post_init__(self) -> None:
        self.centroids.append(centroid(self.bbox))
        if self.feature is not None:
            self.features.append(self.feature)
        self.avg_feature = self.feature

    def velocity(self) -> tuple[int, int]:
        if len(self.centroids) < 2:
            return (0, 0)

        first = self.centroids[-2]
        second = self.centroids[-1]
        return (second[0] - first[0], second[1] - first[1])

    def predicted_centroid(self) -> tuple[int, int]:
        current = self.centroids[-1]
        velocity = self.velocity()
        return (current[0] + velocity[0], current[1] + velocity[1])

    def update(self, bbox: BBox, feature: Feature) -> None:
        self.bbox = bbox
        self.age = 0
        self.hits += 1
        self.centroids.append(centroid(bbox))

        if feature is not None:
            self.features.append(feature)
            average = np.mean(np.stack(self.features), axis=0)
            norm = np.linalg.norm(average)
            self.avg_feature = average / norm if norm > 1e-8 else average


@dataclass
class GhostTrack:
    track: Track
    ghost_age: int = 0


class MultiCueTracker:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self.active_tracks: list[Track] = []
        self.ghost_tracks: list[GhostTrack] = []
        self.next_id = 0

    @staticmethod
    def _color_for_id(track_id: int) -> tuple[int, int, int]:
        generator = np.random.default_rng(track_id * 7 + 13)
        return tuple(int(value) for value in generator.integers(100, 255, 3))

    def _similarity(
        self,
        bbox: BBox,
        feature: Feature,
        score: float,
        track: Track,
    ) -> float:
        weights = self.config.weights

        iou_score = bbox_iou(bbox, track.bbox)

        detection_centroid = centroid(bbox)
        track_centroid = track.centroids[-1]

        centroid_distance = float(
            np.linalg.norm(
                np.asarray(detection_centroid) - np.asarray(track_centroid)
            )
        )
        centroid_score = np.exp(
            -centroid_distance / self.config.centroid_sigma
        )

        predicted = track.predicted_centroid()
        motion_distance = float(
            np.linalg.norm(
                np.asarray(detection_centroid) - np.asarray(predicted)
            )
        )
        motion_score = np.exp(-motion_distance / self.config.motion_sigma)

        appearance_score = 0.0
        if feature is not None and track.avg_feature is not None:
            appearance_score = float(
                np.clip(np.dot(feature, track.avg_feature), -1.0, 1.0)
            )
            appearance_score = (appearance_score + 1.0) / 2.0

        seniority_score = track.hits / (
            track.hits + self.config.seniority_constant
        )

        velocity = track.velocity()
        displacement = (
            detection_centroid[0] - track_centroid[0],
            detection_centroid[1] - track_centroid[1],
        )

        if velocity != (0, 0) and displacement != (0, 0):
            velocity_array = np.asarray(velocity, dtype=float)
            displacement_array = np.asarray(displacement, dtype=float)
            cosine = float(
                np.dot(velocity_array, displacement_array)
                / (
                    np.linalg.norm(velocity_array)
                    * np.linalg.norm(displacement_array)
                )
            )
            direction_score = (np.clip(cosine, -1.0, 1.0) + 1.0) / 2.0
        else:
            direction_score = centroid_score

        similarity = (
            weights.iou * iou_score
            + weights.appearance * appearance_score
            + weights.motion * motion_score
            + weights.seniority * seniority_score
            + weights.centroid * centroid_score
            + weights.direction * direction_score
        )

        return float(np.clip(similarity * score, 0.0, 1.0))

    def _associate(
        self,
        detection_indices: list[int],
        track_indices: list[int],
        boxes: list[BBox],
        scores: list[float],
        features: list[Feature],
    ) -> tuple[list[tuple[int, int]], set[int], set[int]]:
        if not detection_indices or not track_indices:
            return [], set(), set()

        cost = np.zeros((len(detection_indices), len(track_indices)))

        for row, detection_index in enumerate(detection_indices):
            for column, track_index in enumerate(track_indices):
                similarity = self._similarity(
                    boxes[detection_index],
                    features[detection_index],
                    scores[detection_index],
                    self.active_tracks[track_index],
                )
                cost[row, column] = 1.0 - similarity

        rows, columns = linear_sum_assignment(cost)

        matches: list[tuple[int, int]] = []
        matched_detections: set[int] = set()
        matched_tracks: set[int] = set()

        maximum_cost = 1.0 - self.config.association_threshold

        for row, column in zip(rows, columns):
            if cost[row, column] > maximum_cost:
                continue

            detection_index = detection_indices[row]
            track_index = track_indices[column]
            matches.append((detection_index, track_index))
            matched_detections.add(detection_index)
            matched_tracks.add(track_index)

        return matches, matched_detections, matched_tracks

    def _reactivate_ghosts(
        self,
        detection_indices: list[int],
        boxes: list[BBox],
        scores: list[float],
        features: list[Feature],
    ) -> set[int]:
        if not detection_indices or not self.ghost_tracks:
            return set()

        cost = np.full(
            (len(detection_indices), len(self.ghost_tracks)),
            fill_value=1.0,
            dtype=float,
        )

        for row, detection_index in enumerate(detection_indices):
            box = boxes[detection_index]
            detection_centroid = np.asarray(centroid(box), dtype=float)

            for column, ghost in enumerate(self.ghost_tracks):
                ghost_centroid = np.asarray(
                    centroid(ghost.track.bbox),
                    dtype=float,
                )
                distance = float(
                    np.linalg.norm(detection_centroid - ghost_centroid)
                )

                if distance > self.config.ghost_distance_threshold:
                    continue

                similarity = self._similarity(
                    box,
                    features[detection_index],
                    scores[detection_index],
                    ghost.track,
                )
                cost[row, column] = 1.0 - similarity

        rows, columns = linear_sum_assignment(cost)
        maximum_cost = 1.0 - self.config.association_threshold

        used_detections: set[int] = set()
        used_ghosts: list[int] = []

        for row, column in zip(rows, columns):
            if cost[row, column] > maximum_cost:
                continue

            detection_index = detection_indices[row]
            ghost = self.ghost_tracks[column]
            ghost.track.update(
                boxes[detection_index],
                features[detection_index],
            )
            self.active_tracks.append(ghost.track)
            used_detections.add(detection_index)
            used_ghosts.append(column)

        for index in sorted(used_ghosts, reverse=True):
            self.ghost_tracks.pop(index)

        return used_detections

    def update(
        self,
        boxes: list[BBox],
        scores: list[float],
        features: list[Feature],
        *,
        high_threshold: float,
    ) -> tuple[list[Track], list[GhostTrack]]:
        if not (len(boxes) == len(scores) == len(features)):
            raise ValueError("boxes, scores, and features must have equal length")

        for track in self.active_tracks:
            track.age += 1

        for ghost in self.ghost_tracks:
            ghost.ghost_age += 1

        self.ghost_tracks = [
            ghost
            for ghost in self.ghost_tracks
            if ghost.ghost_age <= self.config.ghost_lifetime
        ]

        high_indices = [
            index for index, score in enumerate(scores)
            if score >= high_threshold
        ]
        low_indices = [
            index for index, score in enumerate(scores)
            if score < high_threshold
        ]

        all_track_indices = list(range(len(self.active_tracks)))

        high_matches, used_high, matched_tracks = self._associate(
            high_indices,
            all_track_indices,
            boxes,
            scores,
            features,
        )

        for detection_index, track_index in high_matches:
            self.active_tracks[track_index].update(
                boxes[detection_index],
                features[detection_index],
            )

        unmatched_track_indices = [
            index for index in all_track_indices
            if index not in matched_tracks
        ]

        low_matches, used_low, matched_low_tracks = self._associate(
            low_indices,
            unmatched_track_indices,
            boxes,
            scores,
            features,
        )

        for detection_index, track_index in low_matches:
            self.active_tracks[track_index].update(
                boxes[detection_index],
                features[detection_index],
            )

        matched_track_indices = matched_tracks | matched_low_tracks

        survivors: list[Track] = []
        for index, track in enumerate(self.active_tracks):
            if index in matched_track_indices or track.age <= self.config.max_lost_frames:
                survivors.append(track)
            else:
                self.ghost_tracks.append(GhostTrack(track=track))

        self.active_tracks = survivors

        used_detections = used_high | used_low
        unmatched_detections = [
            index for index in range(len(boxes))
            if index not in used_detections
        ]

        reactivated = self._reactivate_ghosts(
            unmatched_detections,
            boxes,
            scores,
            features,
        )
        used_detections |= reactivated

        for detection_index in range(len(boxes)):
            if detection_index in used_detections:
                continue

            track = Track(
                id=self.next_id,
                bbox=boxes[detection_index],
                feature=features[detection_index],
                color=self._color_for_id(self.next_id),
            )
            self.next_id += 1
            self.active_tracks.append(track)

        return self.active_tracks, self.ghost_tracks
