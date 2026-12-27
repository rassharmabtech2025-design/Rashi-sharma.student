import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import collect_data


class CollectDataTests(unittest.TestCase):
    def test_cli_moving_flag_routes_to_video_collection_folder(self):
        with tempfile.TemporaryDirectory() as output_dir:
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "collect_data.py",
                        "wave",
                        "--moving",
                        "--output",
                        output_dir,
                        "--camera",
                        "1",
                    ],
                ),
                patch.object(collect_data, "collect_moving_sign") as collect,
            ):
                collect_data.main()

            collect.assert_called_once_with(
                "wave",
                os.path.join(output_dir, "moving_signs"),
                1,
            )

    def test_static_label_path_traversal_is_rejected_before_camera_open(self):
        with patch.object(collect_data, "open_camera") as open_camera:
            with self.assertRaisesRegex(ValueError, "Static sign labels"):
                collect_data.collect("..\\outside", "dataset", 0)
        open_camera.assert_not_called()

    def test_moving_label_length_is_checked_before_camera_open(self):
        with patch.object(collect_data, "open_camera") as open_camera:
            with self.assertRaisesRegex(ValueError, "40 characters"):
                collect_data.collect_moving_sign("x" * 41, "dataset", 0)
        open_camera.assert_not_called()


if __name__ == "__main__":
    unittest.main()
