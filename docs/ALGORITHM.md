# Algorithm Notes

## Detection

The detector uses Faster R-CNN with a ResNet-50 FPN backbone pretrained on
COCO. Only detections with the COCO person label are retained.

The tracked region is the top configurable fraction of each person box. This is
a geometric approximation and should not be described as a dedicated head
detector.

## Appearance Embeddings

A pretrained ResNet-18 backbone produces a normalized 512-dimensional feature
vector for each tracked region. A track stores a rolling feature history and
uses its normalized mean for appearance comparison.

## Two-Stage Association

1. High-confidence detections are associated with all active tracks.
2. Lower-confidence detections are associated only with tracks unmatched in the
   first stage.

This prevents one active track from being updated by both stages in the same
frame.

## Multi-Cue Similarity

The association score combines:

- Bounding-box IoU
- Appearance similarity
- Distance from the predicted centroid
- Distance from the last centroid
- Direction consistency
- Track seniority

The configured weights must sum to 1.0.

## Ghost Re-identification

Tracks that remain unmatched beyond `max_lost_frames` become ghosts. Unmatched
detections can reactivate a ghost if the association score and spatial-distance
gate are satisfied.

Ghosts are removed after `ghost_lifetime` frames.

## Virtual Fence

A track's current centroid is tested against a polygon with
`cv2.pointPolygonTest`. The polygon can be specified in absolute pixels or as
normalized coordinates.

## Known Failure Modes

- Long or complete occlusion
- Dense crossing trajectories
- Very small people
- Strong appearance changes
- Moving cameras
- Incorrect fence calibration
- Poor lighting or motion blur
