import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from hand_detection import HandDetector
from dashboard import (
    start_sentence_recording,
    stop_sentence_recording,
    stream_sentence_frame,
)
from sentence_model import (
    MINIMUM_CLIPS_PER_SENTENCE,
    sentence_clip_counts,
    sentence_directory_name,
    resample_sequence,
    save_sentence_clip,
    train_sentence_model,
)


class SentenceModelTests(unittest.TestCase):
    def test_recording_callback_buffers_resized_camera_frames(self):
        state, _ = start_sentence_recording()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        _, state = stream_sentence_frame(frame, state)
        status, state = stop_sentence_recording(state)

        self.assertFalse(state["recording"])
        self.assertEqual(len(state["frames"]), 1)
        self.assertEqual(state["frames"][0].shape, (240, 320, 3))
        self.assertIn("1 frames", status)

    def test_resample_sequence_keeps_first_and_last_frames(self):
        sequence = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)

        result = resample_sequence(sequence, target_length=5)

        self.assertEqual(result.shape, (5, 1))
        self.assertEqual(result[0, 0], 1.0)
        self.assertEqual(result[-1, 0], 3.0)

    def test_sentence_directory_name_avoids_punctuation_collisions(self):
        self.assertNotEqual(
            sentence_directory_name("hello!"),
            sentence_directory_name("hello?"),
        )

    def test_saved_clip_is_playable_and_counted_by_transcript(self):
        frames = [np.full((240, 320, 3), value, dtype=np.uint8) for value in (0, 80, 160)]
        with tempfile.TemporaryDirectory() as dataset_dir:
            video_path = save_sentence_clip(frames, "नमस्ते दुनिया", dataset_dir)

            self.assertTrue(os.path.isfile(video_path))
            capture = cv2.VideoCapture(video_path)
            try:
                success, frame = capture.read()
            finally:
                capture.release()
            self.assertTrue(success)
            self.assertEqual(frame.shape, (240, 320, 3))
            self.assertEqual(sentence_clip_counts(dataset_dir), {"नमस्ते दुनिया": 1})

            annotation_path = os.path.splitext(video_path)[0] + ".json"
            with open(annotation_path, "r", encoding="utf-8") as annotation_file:
                annotation = json.load(annotation_file)
            self.assertEqual(annotation["sentence"], "नमस्ते दुनिया")

    def test_training_refuses_sentence_labels_below_clip_minimum(self):
        with tempfile.TemporaryDirectory() as dataset_dir:
            for sentence_index, sentence in enumerate(("hello", "goodbye")):
                label_dir = os.path.join(dataset_dir, f"sentence-{sentence_index}")
                os.makedirs(label_dir)
                for clip_index in range(MINIMUM_CLIPS_PER_SENTENCE - 1):
                    video_name = f"clip-{clip_index}.avi"
                    with open(os.path.join(label_dir, video_name), "wb"):
                        pass
                    with open(
                        os.path.join(label_dir, f"clip-{clip_index}.json"),
                        "w",
                        encoding="utf-8",
                    ) as annotation_file:
                        json.dump(
                            {"sentence": sentence, "video": video_name},
                            annotation_file,
                        )

            with self.assertRaisesRegex(RuntimeError, "Capture at least"):
                train_sentence_model(dataset_dir=dataset_dir)

    def test_sentence_features_keep_left_and_right_hands_in_fixed_slots(self):
        right_points = [
            SimpleNamespace(x=index / 21, y=0.25, z=-0.1)
            for index in range(21)
        ]
        left_points = [
            SimpleNamespace(x=0.75, y=index / 21, z=0.1)
            for index in range(21)
        ]
        result = SimpleNamespace(
            hand_landmarks=[right_points, left_points],
            handedness=[
                [SimpleNamespace(category_name="Right")],
                [SimpleNamespace(category_name="Left")],
            ],
        )

        detector = HandDetector.__new__(HandDetector)
        features = detector.sentence_features_from_result(result)

        self.assertEqual(features.shape, (128,))
        self.assertEqual(features[126:].tolist(), [1.0, 1.0])
        expected_left = np.asarray(
            [[point.x, point.y, point.z] for point in left_points],
            dtype=np.float32,
        ).flatten()
        expected_right = np.asarray(
            [[point.x, point.y, point.z] for point in right_points],
            dtype=np.float32,
        ).flatten()
        np.testing.assert_array_equal(features[:63], expected_left)
        np.testing.assert_array_equal(features[63:126], expected_right)


if __name__ == "__main__":
    unittest.main()
