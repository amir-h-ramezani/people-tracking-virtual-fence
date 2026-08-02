from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class DetectorConfig:
    confidence_threshold: float = 0.35
    high_threshold: float = 0.75
    head_fraction: float = 0.30


@dataclass
class TrackerWeights:
    iou: float = 0.15
    appearance: float = 0.30
    motion: float = 0.20
    seniority: float = 0.10
    centroid: float = 0.10
    direction: float = 0.15

    def validate(self) -> None:
        total = (
            self.iou
            + self.appearance
            + self.motion
            + self.seniority
            + self.centroid
            + self.direction
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Tracker weights must sum to 1.0; received {total:.6f}")


@dataclass
class TrackerConfig:
    association_threshold: float = 0.35
    max_lost_frames: int = 30
    ghost_lifetime: int = 120
    ghost_distance_threshold: float = 80.0
    weights: TrackerWeights = field(default_factory=TrackerWeights)
    motion_sigma: float = 30.0
    centroid_sigma: float = 50.0
    seniority_constant: float = 50.0


@dataclass
class FenceConfig:
    points: list[list[float]] = field(
        default_factory=lambda: [
            [0.25, 0.10],
            [0.75, 0.10],
            [0.75, 0.85],
            [0.25, 0.85],
        ]
    )
    normalized: bool = True


@dataclass
class OutputConfig:
    video_name: str = "annotated.mp4"
    events_name: str = "events.csv"
    occupancy_name: str = "occupancy.csv"
    codec: str = "mp4v"


@dataclass
class AppConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    fence: FenceConfig = field(default_factory=FenceConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> None:
        if not (0.0 <= self.detector.confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be between 0 and 1")
        if not (
            self.detector.confidence_threshold
            <= self.detector.high_threshold
            <= 1.0
        ):
            raise ValueError(
                "high_threshold must be between confidence_threshold and 1"
            )
        if not (0.05 <= self.detector.head_fraction <= 1.0):
            raise ValueError("head_fraction must be between 0.05 and 1.0")
        if len(self.fence.points) < 3:
            raise ValueError("Fence polygon must contain at least three points")
        if self.tracker.max_lost_frames < 0:
            raise ValueError("max_lost_frames cannot be negative")
        if self.tracker.ghost_lifetime < 0:
            raise ValueError("ghost_lifetime cannot be negative")
        self.tracker.weights.validate()


def _construct(data: dict[str, Any]) -> AppConfig:
    detector_data = data.get("detector", {})
    tracker_data = data.get("tracker", {})
    fence_data = data.get("fence", {})
    output_data = data.get("output", {})

    weights = TrackerWeights(**tracker_data.get("weights", {}))
    tracker_without_weights = {
        key: value for key, value in tracker_data.items() if key != "weights"
    }

    config = AppConfig(
        detector=DetectorConfig(**detector_data),
        tracker=TrackerConfig(weights=weights, **tracker_without_weights),
        fence=FenceConfig(**fence_data),
        output=OutputConfig(**output_data),
    )
    config.validate()
    return config


def load_config(path: str | Path | None) -> AppConfig:
    if path is None:
        config = AppConfig()
        config.validate()
        return config

    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return _construct(data)
