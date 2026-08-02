import unittest

import numpy as np

from people_tracker.config import TrackerConfig
from people_tracker.tracking import MultiCueTracker


class TrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = TrackerConfig(
            association_threshold=0.20,
            max_lost_frames=1,
            ghost_lifetime=5,
            ghost_distance_threshold=100.0,
        )
        self.tracker = MultiCueTracker(self.config)
        self.feature = np.ones(8, dtype=float)
        self.feature /= np.linalg.norm(self.feature)

    def test_track_id_is_preserved_for_nearby_detection(self) -> None:
        tracks, _ = self.tracker.update(
            [(10, 10, 30, 30)],
            [0.95],
            [self.feature],
            high_threshold=0.75,
        )
        first_id = tracks[0].id

        tracks, _ = self.tracker.update(
            [(12, 10, 32, 30)],
            [0.96],
            [self.feature],
            high_threshold=0.75,
        )
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].id, first_id)
        self.assertEqual(tracks[0].hits, 2)

    def test_new_distant_detection_gets_new_id(self) -> None:
        tracks, _ = self.tracker.update(
            [(0, 0, 20, 20)],
            [0.95],
            [self.feature],
            high_threshold=0.75,
        )
        first_id = tracks[0].id

        tracks, _ = self.tracker.update(
            [(500, 500, 520, 520)],
            [0.95],
            [-self.feature],
            high_threshold=0.75,
        )

        ids = {track.id for track in tracks}
        self.assertIn(first_id, ids)
        self.assertIn(first_id + 1, ids)


if __name__ == "__main__":
    unittest.main()
