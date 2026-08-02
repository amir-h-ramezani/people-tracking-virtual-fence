from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from people_tracker.config import AppConfig
from people_tracker.geometry import point_in_polygon, resolve_fence_points
from people_tracker.models import AppearanceEncoder, PersonHeadDetector
from people_tracker.tracking import MultiCueTracker
from people_tracker.visualization import annotate_frame


def run_pipeline(
    *,
    input_video: Path,
    output_directory: Path,
    config: AppConfig,
    display: bool,
    device_name: str,
) -> None:
    if not input_video.is_file():
        raise FileNotFoundError(f"Input video not found: {input_video}")

    output_directory.mkdir(parents=True, exist_ok=True)

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    print(f"Using device: {device}")
    print("Loading detector and appearance encoder...")

    detector = PersonHeadDetector(
        device,
        confidence_threshold=config.detector.confidence_threshold,
        head_fraction=config.detector.head_fraction,
    )
    encoder = AppearanceEncoder(device)
    tracker = MultiCueTracker(config.tracker)

    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open: {input_video}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    fence_points = resolve_fence_points(
        config.fence.points,
        normalized=config.fence.normalized,
        frame_width=width,
        frame_height=height,
    )

    output_video = output_directory / config.output.video_name
    fourcc = cv2.VideoWriter_fourcc(*config.output.codec)
    writer = cv2.VideoWriter(
        str(output_video),
        fourcc,
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not create output video using codec "
            f"{config.output.codec!r}"
        )

    events_path = output_directory / config.output.events_name
    occupancy_path = output_directory / config.output.occupancy_name

    try:
        with (
            events_path.open("w", newline="", encoding="utf-8") as event_file,
            occupancy_path.open("w", newline="", encoding="utf-8")
            as occupancy_file,
        ):
            event_writer = csv.writer(event_file)
            occupancy_writer = csv.writer(occupancy_file)

            event_writer.writerow(
                ["timestamp", "frame", "track_id", "event", "occupancy"]
            )
            occupancy_writer.writerow(
                [
                    "timestamp",
                    "frame",
                    "occupancy",
                    "active_tracks",
                    "ghost_tracks",
                    "latency_ms",
                ]
            )

            frame_number = 0

            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                frame_number += 1
                started = time.perf_counter()
                timestamp = datetime.now().isoformat()

                boxes, scores = detector.detect(frame)
                features = encoder.encode_many(frame, boxes)

                tracks, ghosts = tracker.update(
                    boxes,
                    scores,
                    features,
                    high_threshold=config.detector.high_threshold,
                )

                occupancy = 0
                pending_events: list[tuple[int, str]] = []

                for track in tracks:
                    center = track.centroids[-1]
                    inside = point_in_polygon(center, fence_points)

                    if track.inside is None:
                        pending_events.append(
                            (track.id, "ENTER" if inside else "OUTSIDE")
                        )
                    elif inside != track.inside:
                        pending_events.append(
                            (track.id, "ENTER" if inside else "EXIT")
                        )

                    track.inside = inside
                    if inside:
                        occupancy += 1

                latency_ms = (time.perf_counter() - started) * 1000.0

                for track_id, event in pending_events:
                    event_writer.writerow(
                        [
                            timestamp,
                            frame_number,
                            track_id,
                            event,
                            occupancy,
                        ]
                    )

                occupancy_writer.writerow(
                    [
                        timestamp,
                        frame_number,
                        occupancy,
                        len(tracks),
                        len(ghosts),
                        f"{latency_ms:.3f}",
                    ]
                )

                annotated = annotate_frame(
                    frame,
                    fence_points=fence_points,
                    tracks=tracks,
                    ghosts=ghosts,
                    occupancy=occupancy,
                    latency_ms=latency_ms,
                )
                writer.write(annotated)

                if display:
                    cv2.imshow("People Tracking with Virtual Fence", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("Stopped by user.")
                        break

                if frame_number % 50 == 0:
                    print(
                        f"Frame {frame_number}: "
                        f"occupancy={occupancy}, "
                        f"active={len(tracks)}, "
                        f"ghosts={len(ghosts)}, "
                        f"latency={latency_ms:.1f} ms"
                    )
    finally:
        capture.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"Annotated video: {output_video}")
    print(f"Events log: {events_path}")
    print(f"Occupancy log: {occupancy_path}")
