import unittest

from people_tracker.geometry import (
    bbox_iou,
    point_in_polygon,
    resolve_fence_points,
)


class GeometryTests(unittest.TestCase):
    def test_identical_boxes_have_unit_iou(self) -> None:
        box = (10, 10, 30, 30)
        self.assertAlmostEqual(bbox_iou(box, box), 1.0)

    def test_disjoint_boxes_have_zero_iou(self) -> None:
        self.assertEqual(
            bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)),
            0.0,
        )

    def test_polygon_membership(self) -> None:
        polygon = [(0, 0), (100, 0), (100, 100), (0, 100)]
        self.assertTrue(point_in_polygon((50, 50), polygon))
        self.assertFalse(point_in_polygon((150, 50), polygon))

    def test_normalized_fence_resolution(self) -> None:
        result = resolve_fence_points(
            [[0.0, 0.0], [1.0, 1.0], [0.5, 0.25]],
            normalized=True,
            frame_width=200,
            frame_height=100,
        )
        self.assertEqual(result, [(0, 0), (200, 100), (100, 25)])


if __name__ == "__main__":
    unittest.main()
