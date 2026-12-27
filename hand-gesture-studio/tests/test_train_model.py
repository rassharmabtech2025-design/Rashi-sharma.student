import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import train_model


class TrainModelTests(unittest.TestCase):
    def test_failed_model_save_preserves_existing_model_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset_dir = os.path.join(directory, "dataset")
            model_path = os.path.join(directory, "model", "gesture_model.npz")
            labels_path = os.path.join(directory, "model", "labels.txt")
            os.makedirs(os.path.dirname(model_path))
            with open(model_path, "wb") as model_file:
                model_file.write(b"previous model")
            with open(labels_path, "w", encoding="utf-8") as labels_file:
                labels_file.write("previous labels")

            for label in ("alpha", "beta"):
                label_dir = os.path.join(dataset_dir, label)
                os.makedirs(label_dir)
                for index in range(train_model.MINIMUM_SAMPLES_PER_LABEL):
                    with open(os.path.join(label_dir, f"{index}.jpg"), "wb"):
                        pass

            class Detector:
                def extract_features(self, _frame):
                    return np.zeros(63, dtype=np.float32)

                def close(self):
                    pass

            class Model:
                def save(self, path, labels):
                    del path, labels
                    raise OSError("simulated interrupted save")

            with (
                patch.object(train_model, "HandDetector", return_value=Detector()),
                patch.object(train_model.cv2, "imread", return_value=np.zeros((2, 2, 3))),
                patch.object(
                    train_model,
                    "train_prototype_classifier",
                    return_value=(Model(), 0.5),
                ),
            ):
                with self.assertRaisesRegex(OSError, "interrupted save"):
                    train_model.train(dataset_dir, model_path, labels_path)

            with open(model_path, "rb") as model_file:
                self.assertEqual(model_file.read(), b"previous model")
            with open(labels_path, "r", encoding="utf-8") as labels_file:
                self.assertEqual(labels_file.read(), "previous labels")
            self.assertFalse(os.path.exists(f"{model_path}.tmp"))
            self.assertFalse(os.path.exists(f"{labels_path}.tmp"))


if __name__ == "__main__":
    unittest.main()
