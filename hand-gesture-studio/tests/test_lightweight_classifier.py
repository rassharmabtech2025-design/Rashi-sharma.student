import os
import tempfile
import unittest

import numpy as np

from lightweight_classifier import PrototypeClassifier, train_prototype_classifier


class LightweightClassifierTests(unittest.TestCase):
    def test_training_saves_a_roundtrippable_model_and_uses_matching_shapes(self):
        samples = np.asarray(
            [[0.0, 0.1], [0.1, 0.0], [1.0, 0.9], [0.9, 1.0]],
            dtype=np.float32,
        )
        labels = ["open", "closed"]

        model, accuracy = train_prototype_classifier(
            samples,
            [0, 0, 1, 1],
            labels,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "gesture_model.npz")
            model.save(path, labels)
            loaded, loaded_labels = PrototypeClassifier.load(path)

        self.assertEqual(loaded_labels, labels)
        self.assertEqual(accuracy, 1.0)
        self.assertEqual(int(np.argmax(loaded.predict([[0.05, 0.05]]))), 0)
        self.assertEqual(int(np.argmax(loaded.predict([[0.95, 0.95]]))), 1)

    def test_rejects_features_with_a_different_shape(self):
        model = PrototypeClassifier(
            prototypes=np.zeros((2, 2), dtype=np.float32),
            scales=np.ones(2, dtype=np.float32),
            feature_shape=(2,),
        )

        with self.assertRaisesRegex(ValueError, "Expected features"):
            model.predict(np.zeros((1, 3), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
