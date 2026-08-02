from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np
import torch
import torchvision
from torchvision.transforms import functional as F


BBox = tuple[int, int, int, int]


class PersonHeadDetector:
    """Detect people and convert each person box into a top-region box."""

    def __init__(
        self,
        device: torch.device,
        *,
        confidence_threshold: float,
        head_fraction: float,
    ) -> None:
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.head_fraction = head_fraction

        weights = (
            torchvision.models.detection
            .FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        )
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=weights
        )
        self.model.to(device)
        self.model.eval()

    def detect(self, frame: np.ndarray) -> tuple[list[BBox], list[float]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_tensor = F.to_tensor(rgb).to(self.device)

        with torch.inference_mode():
            output = self.model([image_tensor])[0]

        frame_height, frame_width = frame.shape[:2]
        boxes: list[BBox] = []
        scores: list[float] = []

        for box, score, label in zip(
            output["boxes"],
            output["scores"],
            output["labels"],
        ):
            score_value = float(score.item())

            if score_value < self.confidence_threshold:
                continue
            if int(label.item()) != 1:
                continue

            x1, y1, x2, y2 = [int(round(value)) for value in box.tolist()]
            x1 = max(0, min(frame_width - 1, x1))
            y1 = max(0, min(frame_height - 1, y1))
            x2 = max(x1 + 1, min(frame_width, x2))
            y2 = max(y1 + 1, min(frame_height, y2))

            head_height = max(1, int(round((y2 - y1) * self.head_fraction)))
            boxes.append((x1, y1, x2, min(y2, y1 + head_height)))
            scores.append(score_value)

        return boxes, scores


class AppearanceEncoder:
    """Create normalized 512-D appearance embeddings using ResNet-18."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        weights = torchvision.models.ResNet18_Weights.DEFAULT
        backbone = torchvision.models.resnet18(weights=weights)
        self.model = torch.nn.Sequential(*list(backbone.children())[:-2])
        self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
        self.normalize = weights.transforms()
        self.model.to(device)
        self.model.eval()

    def encode_one(
        self,
        frame: np.ndarray,
        bbox: BBox,
    ) -> np.ndarray | None:
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = F.to_pil_image(rgb)
        tensor = self.normalize(tensor).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            features = self.model(tensor)
            features = self.pool(features).flatten(1)
            features = torch.nn.functional.normalize(features, p=2, dim=1)

        return features[0].cpu().numpy()

    def encode_many(
        self,
        frame: np.ndarray,
        boxes: Iterable[BBox],
    ) -> list[np.ndarray | None]:
        return [self.encode_one(frame, box) for box in boxes]
