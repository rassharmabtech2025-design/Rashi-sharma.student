import hashlib
import json
import os
import re
import uuid
from datetime import datetime

import cv2
import numpy as np

from hand_detection import HandDetector
from lightweight_classifier import train_prototype_classifier


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SENTENCE_DATASET_DIR = os.path.join(ROOT_DIR, "dataset", "sentences")
MODEL_PATH = os.path.join(ROOT_DIR, "model", "sentence_model.npz")
LABELS_PATH = os.path.join(ROOT_DIR, "model", "sentence_labels.json")
MOVING_SIGN_DATASET_DIR = os.path.join(ROOT_DIR, "dataset", "moving_signs")
MOVING_SIGN_MODEL_PATH = os.path.join(ROOT_DIR, "model", "moving_sign_model.npz")
MOVING_SIGN_LABELS_PATH = os.path.join(ROOT_DIR, "model", "moving_sign_labels.json")
MINIMUM_CLIPS_PER_SENTENCE = 8
MINIMUM_CLIPS_PER_MOVING_SIGN = 8
SEQUENCE_LENGTH = 32
FEATURE_SIZE = 128
CAPTURE_FPS = 10.0


def sentence_directory_name(sentence):
    readable = re.sub(r"[^a-zA-Z0-9]+", "-", sentence.strip().lower()).strip("-")
    readable = readable[:32] or "sentence"
    digest = hashlib.sha256(sentence.strip().casefold().encode("utf-8")).hexdigest()[:10]
    return f"{readable}-{digest}"


def resample_sequence(sequence, target_length=SEQUENCE_LENGTH):
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.ndim != 2 or len(sequence) == 0:
        raise ValueError("A sequence must contain at least one feature frame.")
    if target_length < 1:
        raise ValueError("The target sequence length must be positive.")
    indices = np.linspace(0, len(sequence) - 1, target_length).round().astype(int)
    return sequence[indices]


def _labeled_clip_counts(dataset_dir, label_field):
    counts = {}
    if not os.path.isdir(dataset_dir):
        return counts

    for current_dir, _, filenames in os.walk(dataset_dir):
        for filename in sorted(filenames):
            if not filename.lower().endswith(".json"):
                continue
            annotation_path = os.path.join(current_dir, filename)
            with open(annotation_path, "r", encoding="utf-8") as annotation_file:
                annotation = json.load(annotation_file)
            label = annotation.get(label_field)
            video_name = annotation.get("video")
            if not isinstance(label, str) or not label.strip():
                raise RuntimeError(f"Clip label is missing in {annotation_path}.")
            if not isinstance(video_name, str) or os.path.basename(video_name) != video_name:
                raise RuntimeError(f"Video filename is invalid in {annotation_path}.")
            if not video_name.lower().endswith(".avi"):
                raise RuntimeError(f"Expected an AVI clip in {annotation_path}.")
            video_path = os.path.join(current_dir, video_name)
            if not os.path.isfile(video_path):
                raise RuntimeError(f"Annotated video is missing: {video_path}")
            counts[label.strip()] = counts.get(label.strip(), 0) + 1
    return counts


def sentence_clip_counts(dataset_dir=SENTENCE_DATASET_DIR):
    return _labeled_clip_counts(dataset_dir, "sentence")


def moving_sign_clip_counts(dataset_dir=MOVING_SIGN_DATASET_DIR):
    return _labeled_clip_counts(dataset_dir, "sign")


def _save_labeled_clip(frames, label, dataset_dir, label_field, label_type, max_length):
    if not isinstance(label, str):
        raise ValueError(f"Enter a {label_type} label as text.")
    label = " ".join(label.split())
    if not label or len(label) > max_length:
        raise ValueError(
            f"Enter a {label_type} label between 1 and {max_length} characters."
        )
    if len(frames) < 2:
        raise ValueError("Record at least two camera frames before saving.")

    frame_height, frame_width = frames[0].shape[:2]
    if frame_width < 1 or frame_height < 1:
        raise ValueError("The recorded video has an invalid frame size.")

    label_dir = os.path.join(dataset_dir, sentence_directory_name(label))
    os.makedirs(label_dir, exist_ok=True)
    clip_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:8]}"
    video_name = f"{clip_id}.avi"
    video_path = os.path.join(label_dir, video_name)
    annotation_path = os.path.join(label_dir, f"{clip_id}.json")
    writer = cv2.VideoWriter(
        video_path,
        cv2.VideoWriter_fourcc(*"MJPG"),
        CAPTURE_FPS,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError("Could not create the video file. Check OpenCV video codec support.")

    try:
        for frame in frames:
            if not isinstance(frame, np.ndarray):
                raise ValueError("A captured frame has an unsupported image format.")
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("A captured frame has an unsupported image format.")
            if frame.shape[:2] != (frame_height, frame_width):
                frame = cv2.resize(frame, (frame_width, frame_height))
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    except (OSError, ValueError, cv2.error):
        if os.path.isfile(video_path):
            os.remove(video_path)
        raise
    finally:
        writer.release()

    try:
        with open(annotation_path, "w", encoding="utf-8") as annotation_file:
            json.dump(
                {
                    label_field: label,
                    "video": video_name,
                    "fps": CAPTURE_FPS,
                    "frame_count": len(frames),
                    "captured_at": datetime.now().isoformat(timespec="seconds"),
                },
                annotation_file,
                ensure_ascii=False,
                indent=2,
            )
    except OSError:
        if os.path.isfile(video_path):
            os.remove(video_path)
        raise

    return video_path


def save_sentence_clip(frames, sentence, dataset_dir=SENTENCE_DATASET_DIR):
    return _save_labeled_clip(
        frames,
        sentence,
        dataset_dir,
        "sentence",
        "sentence",
        160,
    )


def save_moving_sign_clip(frames, sign, dataset_dir=MOVING_SIGN_DATASET_DIR):
    return _save_labeled_clip(
        frames,
        sign,
        dataset_dir,
        "sign",
        "moving sign",
        40,
    )


def _read_clip_sequence(video_path, detector):
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open sentence video: {video_path}")

    sequence = []
    active_frames = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame = cv2.flip(frame, 1)
            result = detector.detect(frame)
            features = detector.sentence_features_from_result(result)
            if features[126:].any():
                active_frames += 1
            sequence.append(features)
    finally:
        capture.release()

    if active_frames < 2:
        raise RuntimeError(
            f"Fewer than two frames with a detected hand were found in {video_path}."
        )
    return resample_sequence(sequence)


def _load_annotated_clips(dataset_dir, label_field):
    clips = {}
    for current_dir, _, filenames in os.walk(dataset_dir):
        for filename in sorted(filenames):
            if not filename.lower().endswith(".json"):
                continue
            annotation_path = os.path.join(current_dir, filename)
            with open(annotation_path, "r", encoding="utf-8") as annotation_file:
                annotation = json.load(annotation_file)
            label = annotation.get(label_field)
            video_name = annotation.get("video")
            if not isinstance(label, str) or not label.strip():
                raise RuntimeError(f"Clip label is missing in {annotation_path}.")
            if not isinstance(video_name, str) or os.path.basename(video_name) != video_name:
                raise RuntimeError(f"Video filename is invalid in {annotation_path}.")
            if not video_name.lower().endswith(".avi"):
                raise RuntimeError(f"Expected an AVI clip in {annotation_path}.")
            video_path = os.path.join(current_dir, video_name)
            if not os.path.isfile(video_path):
                raise RuntimeError(f"Annotated video is missing: {video_path}")
            clips.setdefault(label.strip(), []).append(video_path)
    return clips


def _train_clip_model(
    dataset_dir,
    model_path,
    labels_path,
    label_field,
    label_type,
    minimum_clips,
):
    clips_by_label = _load_annotated_clips(dataset_dir, label_field)
    if len(clips_by_label) < 2:
        raise RuntimeError(f"Add clips for at least two different {label_type} labels.")

    insufficient = [
        f"{label}: {len(paths)}/{minimum_clips} clips"
        for label, paths in sorted(clips_by_label.items())
        if len(paths) < minimum_clips
    ]
    if insufficient:
        raise RuntimeError(
            f"Capture at least {minimum_clips} videos for each {label_type}: "
            + ", ".join(insufficient)
        )

    labels = sorted(clips_by_label)
    detector = HandDetector(max_hands=2, detection_confidence=0.5)
    sequences = []
    targets = []
    try:
        for label_index, label in enumerate(labels):
            sentence_sequences = [
                _read_clip_sequence(path, detector)
                for path in clips_by_label[label]
            ]
            sequences.extend(sentence_sequences)
            targets.extend([label_index] * len(sentence_sequences))
    finally:
        detector.close()

    model, validation_accuracy = train_prototype_classifier(
        sequences, targets, labels
    )
    os.makedirs(os.path.dirname(labels_path) or ".", exist_ok=True)
    temporary_labels_path = f"{labels_path}.tmp"
    try:
        model.save(model_path, labels)
        with open(temporary_labels_path, "w", encoding="utf-8") as labels_file:
            json.dump(labels, labels_file, ensure_ascii=False, indent=2)
        os.replace(temporary_labels_path, labels_path)
    finally:
        if os.path.isfile(temporary_labels_path):
            os.remove(temporary_labels_path)

    return labels, validation_accuracy


def train_sentence_model(
    dataset_dir=SENTENCE_DATASET_DIR,
    model_path=MODEL_PATH,
    labels_path=LABELS_PATH,
):
    return _train_clip_model(
        dataset_dir,
        model_path,
        labels_path,
        "sentence",
        "sentence",
        MINIMUM_CLIPS_PER_SENTENCE,
    )


def train_moving_sign_model(
    dataset_dir=MOVING_SIGN_DATASET_DIR,
    model_path=MOVING_SIGN_MODEL_PATH,
    labels_path=MOVING_SIGN_LABELS_PATH,
):
    return _train_clip_model(
        dataset_dir,
        model_path,
        labels_path,
        "sign",
        "moving sign",
        MINIMUM_CLIPS_PER_MOVING_SIGN,
    )
