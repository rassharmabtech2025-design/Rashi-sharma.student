import os

import numpy as np


class PrototypeClassifier:
    def __init__(self, prototypes, scales, feature_shape):
        self.prototypes = np.asarray(prototypes, dtype=np.float32)
        self.scales = np.asarray(scales, dtype=np.float32)
        self.feature_shape = tuple(int(size) for size in feature_shape)
        if (
            self.prototypes.ndim != 2
            or self.scales.shape != (self.prototypes.shape[1],)
            or not self.prototypes.shape[0]
            or not self.prototypes.shape[1]
            or any(size < 1 for size in self.feature_shape)
            or int(np.prod(self.feature_shape)) != self.prototypes.shape[1]
            or not np.isfinite(self.prototypes).all()
            or not np.isfinite(self.scales).all()
            or np.any(self.scales <= 0)
        ):
            raise ValueError("The saved prototype model is invalid.")

    def predict(self, features, verbose=0):
        del verbose
        values = np.asarray(features, dtype=np.float32)
        if values.ndim == len(self.feature_shape):
            values = values[np.newaxis, ...]
        if values.shape[1:] != self.feature_shape:
            raise ValueError(
                f"Expected features shaped like {self.feature_shape}, "
                f"received {values.shape[1:]}."
            )
        values = values.reshape(len(values), -1)
        if not np.isfinite(values).all():
            raise ValueError("Input features must be finite numbers.")

        differences = (
            values[:, np.newaxis, :] - self.prototypes[np.newaxis, :, :]
        ) / self.scales[np.newaxis, np.newaxis, :]
        distances = np.mean(np.square(differences), axis=2)
        similarities = 1.0 / (0.25 + distances)
        return similarities / np.sum(similarities, axis=1, keepdims=True)

    def save(self, model_path, labels):
        if len(labels) != len(self.prototypes):
            raise ValueError("The number of labels must match the model classes.")
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        temporary_path = f"{model_path}.tmp"
        try:
            with open(temporary_path, "wb") as model_file:
                np.savez_compressed(
                    model_file,
                    prototypes=self.prototypes,
                    scales=self.scales,
                    feature_shape=np.asarray(self.feature_shape, dtype=np.int32),
                    labels=np.asarray(labels, dtype=np.str_),
                )
            os.replace(temporary_path, model_path)
        finally:
            if os.path.isfile(temporary_path):
                os.remove(temporary_path)

    @classmethod
    def load(cls, model_path):
        with np.load(model_path, allow_pickle=False) as model_file:
            required = {"prototypes", "scales", "feature_shape", "labels"}
            if not required.issubset(model_file.files):
                raise ValueError("The saved prototype model is incomplete.")
            model = cls(
                model_file["prototypes"],
                model_file["scales"],
                model_file["feature_shape"],
            )
            labels = model_file["labels"].tolist()
        if (
            not isinstance(labels, list)
            or len(labels) != len(model.prototypes)
            or not all(isinstance(label, str) and label for label in labels)
        ):
            raise ValueError("The saved prototype labels are invalid.")
        return model, labels


def train_prototype_classifier(features, targets, labels, random_state=42):
    samples = np.asarray(features, dtype=np.float32)
    target_indices = np.asarray(targets, dtype=np.int32)
    if samples.ndim < 2 or not len(samples) or len(samples) != len(target_indices):
        raise ValueError("Training requires matching feature samples and labels.")
    if not np.isfinite(samples).all():
        raise ValueError("Training features must be finite numbers.")
    if not labels or np.any(target_indices < 0) or np.any(target_indices >= len(labels)):
        raise ValueError("Training labels do not match the feature samples.")
    if set(target_indices.tolist()) != set(range(len(labels))):
        raise ValueError("Training requires at least one sample for each label.")

    feature_shape = samples.shape[1:]
    flattened = samples.reshape(len(samples), -1)
    scales = np.maximum(np.std(flattened, axis=0), 0.05).astype(np.float32)
    rng = np.random.default_rng(random_state)
    train_indices = []
    validation_indices = []
    for label_index in range(len(labels)):
        label_samples = np.flatnonzero(target_indices == label_index)
        if len(label_samples) < 2:
            raise ValueError("Each label needs at least two training examples.")
        label_samples = rng.permutation(label_samples)
        validation_count = max(1, int(round(len(label_samples) * 0.2)))
        validation_indices.extend(label_samples[:validation_count])
        train_indices.extend(label_samples[validation_count:])

    prototypes = np.stack(
        [
            np.mean(flattened[train_indices][
                target_indices[train_indices] == label_index
            ], axis=0)
            for label_index in range(len(labels))
        ]
    )
    model = PrototypeClassifier(prototypes, scales, feature_shape)
    validation_predictions = np.argmax(model.predict(samples[validation_indices]), axis=1)
    accuracy = float(
        np.mean(validation_predictions == target_indices[validation_indices])
    )
    return model, accuracy
