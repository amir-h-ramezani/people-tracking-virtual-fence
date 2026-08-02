# People Tracking with a Virtual Fence

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Computer%20Vision-red)
![OpenCV](https://img.shields.io/badge/OpenCV-Video%20Analytics-green)
![License](https://img.shields.io/badge/Code-MIT-yellow)

A configurable multi-object people-tracking pipeline for occupancy monitoring
and virtual-fence event detection.

The project combines person detection, appearance embeddings, motion cues, and
ghost-track re-identification to maintain identities across short occlusions.
It produces an annotated video together with structured event and occupancy
logs.

> The original evaluation video is not included because it is third-party
> material. Users must provide video they own or are authorized to process.

## Repository Description

Use this as the GitHub repository description:

> Multi-object people tracking and virtual-fence occupancy analytics using Faster R-CNN, appearance embeddings, motion cues, and ghost re-identification.

## Features

- Faster R-CNN person detection using a COCO-pretrained ResNet-50 FPN model
- Configurable head-region tracking based on the top portion of each person box
- ResNet-18 appearance embeddings for re-identification
- Two-stage high/low-confidence association
- Multi-cue matching:
  - Intersection over Union
  - Centroid distance
  - Motion prediction
  - Direction consistency
  - Appearance similarity
  - Track seniority
- Ghost-track recovery after short-term occlusion
- Pixel or normalized virtual-fence polygons
- ENTER, EXIT, and initial-state event logging
- Per-frame occupancy logging
- Annotated MP4 output
- Optional live display
- CPU and CUDA support
- Docker configuration
- Unit tests for geometry and tracking behavior

## Architecture

```text
Input video
    │
    ▼
Faster R-CNN person detection
    │
    ▼
Head-region extraction
    │
    ├── ResNet-18 appearance embedding
    │
    └── Position / motion features
             │
             ▼
       Multi-cue association
             │
      ┌──────┴────────┐
      │               │
Active tracks     Ghost tracks
      │               │
      └──── re-identify ────┘
             │
             ▼
Virtual-fence state and occupancy
             │
      ┌──────┼───────────┐
      ▼      ▼           ▼
Annotated  Events CSV  Occupancy CSV
video
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Install:

```bash
pip install -r requirements.txt
pip install -e .
```

The pretrained detector and embedding weights are downloaded by TorchVision on
first use and cached locally.

## Run

```bash
python -m people_tracker \
  --input path/to/authorized-video.mp4 \
  --config configs/example.json \
  --output-dir outputs
```

Windows PowerShell:

```powershell
python -m people_tracker `
  --input ".\videos\authorized-video.mp4" `
  --config ".\configs\example.json" `
  --output-dir ".\outputs"
```

Show the live preview:

```bash
python -m people_tracker \
  --input path/to/authorized-video.mp4 \
  --config configs/example.json \
  --output-dir outputs \
  --display
```

Press `q` to stop the preview safely.

## Configuration

The example configuration uses normalized polygon coordinates so it can adapt
to different frame sizes:

```json
{
  "fence": {
    "normalized": true,
    "points": [
      [0.25, 0.10],
      [0.75, 0.10],
      [0.75, 0.85],
      [0.25, 0.85]
    ]
  }
}
```

Detection and tracking thresholds should be tuned for the camera angle, crowd
density, lighting, and expected occlusion level.

## Outputs

```text
outputs/
├── annotated.mp4
├── events.csv
└── occupancy.csv
```

`events.csv`:

```text
timestamp,frame,track_id,event,occupancy
2026-01-01T12:00:00.000000,1,0,ENTER,1
2026-01-01T12:00:03.200000,97,0,EXIT,0
```

`occupancy.csv`:

```text
timestamp,frame,occupancy,active_tracks,ghost_tracks,latency_ms
2026-01-01T12:00:00.000000,1,1,1,0,91.2
```

Synthetic example logs are included in `examples/`. They are not derived from
the unavailable third-party video.

## Reported Benchmark

The original implementation was tested on:

- Intel Core i5-7500
- NVIDIA RTX 2060 6 GB
- 16 GB RAM

Reported performance was approximately:

- Faster R-CNN detection: 8–10 FPS
- Appearance extraction: 5–10 ms per detection
- Overall pipeline: 10–12 FPS
- Average latency: 80–100 ms

These values are hardware- and scene-dependent and are not guaranteed.

## Limitations

- The “head detector” is a geometric crop of the top portion of a detected
  person box, not a dedicated head-detection model.
- Dense crowds and prolonged occlusion can cause identity switches.
- A track can lose its identity after exceeding the ghost lifetime.
- Faster R-CNN is computationally expensive on CPU.
- Fixed-camera virtual fences require camera-specific calibration.
- This repository does not include the original evaluation video.

## Privacy and Responsible Use

Use this software only on recordings you own or are authorized to process.
Comply with applicable privacy, surveillance, workplace, and biometric laws.

Do not use the system for covert surveillance, sensitive-trait inference,
facial recognition, or automated high-impact decisions.

See [Data and privacy policy](docs/DATA_POLICY.md).

## Model Files

The uploaded `nano.pt` and `yolov8n.pt` files are not used by this Faster R-CNN
architecture and are intentionally excluded from the repository. TorchVision
downloads the required public pretrained weights at runtime.

## Author

**Amir Hossein Ramezani**

- GitHub: [amir-h-ramezani](https://github.com/amir-h-ramezani)
- Email: ramezani.a.h.work@gmail.com

## License

The original source code in this repository is released under the MIT License.
Pretrained models, datasets, and third-party dependencies remain subject to
their own terms.
