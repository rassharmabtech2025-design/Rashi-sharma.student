import os

import cv2
import numpy as np

from hand_detection import HandDetector
from lightweight_classifier import train_prototype_classifier


DATASET_DIR = "dataset"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "gesture_model.npz")
LABELS_PATH = os.path.join(MODEL_DIR, "gesture_model_labels.txt")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
MINIMUM_SAMPLES_PER_LABEL = 20


def find_gesture_folders(dataset_dir):
    return sorted(
        os.path.join(dataset_dir, name)
        for name in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, name))
        and any(
            file.lower().endswith(IMAGE_EXTENSIONS)
            for file in os.listdir(os.path.join(dataset_dir, name))
        )
    )


def train(dataset_dir=DATASET_DIR, model_path=MODEL_PATH, labels_path=LABELS_PATH):
    folders = find_gesture_folders(dataset_dir)
    if len(folders) < 2:
        raise RuntimeError(
            "Add images to at least two gesture folders in the dataset directory."
        )

    labels = [os.path.basename(folder) for folder in folders]
    label_to_index = {label: index for index, label in enumerate(labels)}
    detector = HandDetector()
    features = []
    targets = []
    try:
        for folder in folders:
            label = os.path.basename(folder)
            for name in os.listdir(folder):
                if not name.lower().endswith(IMAGE_EXTENSIONS):
                    continue
                frame = cv2.imread(os.path.join(folder, name))
                if frame is not None:
                    feature = detector.extract_features(frame)
                    if feature is not None:
                        features.append(feature)
                        targets.append(label_to_index[label])
    finally:
        detector.close()

    samples_per_label = np.bincount(
        np.asarray(targets, dtype=np.int32),
        minlength=len(labels),
    )
    if np.any(samples_per_label < MINIMUM_SAMPLES_PER_LABEL):
        missing_samples = [
            f"{labels[index]}: {count}/{MINIMUM_SAMPLES_PER_LABEL} usable hand images"
            for index, count in enumerate(samples_per_label)
            if count < MINIMUM_SAMPLES_PER_LABEL
        ]
        raise RuntimeError(
            "Not enough usable hand images. Make sure each photo shows the labeled "
            "hand sign clearly, then capture more samples: "
            + ", ".join(missing_samples)
        )

    model, validation_accuracy = train_prototype_classifier(
        features, targets, labels
    )
    os.makedirs(os.path.dirname(labels_path) or ".", exist_ok=True)
    temporary_labels_path = f"{labels_path}.tmp"
    try:
        model.save(model_path, labels)
        with open(temporary_labels_path, "w", encoding="utf-8") as labels_file:
            labels_file.write("\n".join(labels))
        os.replace(temporary_labels_path, labels_path)
    finally:
        if os.path.isfile(temporary_labels_path):
            os.remove(temporary_labels_path)

    return validation_accuracy


if __name__ == "__main__":
    accuracy = train()
    print(f"Model trained. Validation accuracy: {accuracy:.0%}")