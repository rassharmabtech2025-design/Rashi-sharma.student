import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import zipfile
from datetime import datetime

import cv2
import gradio as gr
import numpy as np

from hand_detection import HandDetector
from lightweight_classifier import PrototypeClassifier
from text_to_speech import speak
from sentence_model import (
    CAPTURE_FPS,
    MINIMUM_CLIPS_PER_SENTENCE,
    MINIMUM_CLIPS_PER_MOVING_SIGN,
    MODEL_PATH as SENTENCE_MODEL_PATH,
    LABELS_PATH as SENTENCE_LABELS_PATH,
    SENTENCE_DATASET_DIR,
    MOVING_SIGN_DATASET_DIR,
    MOVING_SIGN_MODEL_PATH,
    MOVING_SIGN_LABELS_PATH,
    moving_sign_clip_counts,
    SEQUENCE_LENGTH,
    resample_sequence,
    save_moving_sign_clip as persist_moving_sign_clip,
    save_sentence_clip as persist_sentence_clip,
    sentence_clip_counts,
    train_moving_sign_model,
    train_sentence_model,
)
from train_model import IMAGE_EXTENSIONS, MINIMUM_SAMPLES_PER_LABEL, train


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT_DIR, "model", "gesture_model.h5")
LABELS_PATH = os.path.join(ROOT_DIR, "model", "labels.txt")
DATASET_DIR = os.path.join(ROOT_DIR, "dataset")
SESSION_MODEL_PATH = os.path.join(ROOT_DIR, "model", "gesture_model.npz")
SESSION_LABELS_PATH = os.path.join(ROOT_DIR, "model", "gesture_model_labels.txt")
SESSION_ROOT = os.path.join(tempfile.gettempdir(), "hand-gesture-studio-workspaces")

_engines = {}
_engine_errors = {}
_engine_lock = threading.Lock()
_hand_detector = None
_sentence_engines = {}
_moving_sign_engines = {}
_training_lock = threading.Lock()
_recording_lock = threading.Lock()
_workspace_lock = threading.Lock()
_active_clip_recording = None
MAX_SENTENCE_RECORDING_FRAMES = 60
SENTENCE_CAMERA_SIZE = (320, 240)
MAX_STATIC_LABELS = 12
MAX_SAMPLES_PER_LABEL = 200
MAX_SENTENCE_LABELS = 8
MAX_CLIPS_PER_SENTENCE = 40
MAX_MOVING_SIGN_LABELS = 12
MAX_CLIPS_PER_MOVING_SIGN = 40
MAX_ACTIVE_WORKSPACES = 10
MAX_WORKSPACE_BYTES = 50 * 1024 * 1024
DASHBOARD_CSS = """
.gradio-container {max-width: 1180px !important; margin: auto !important;}
.hero {padding: 26px 30px; border-radius: 20px; margin-bottom: 16px;
       background: linear-gradient(120deg, #10243b, #172f50 60%, #214963);}
.hero h1 {margin: 0 0 8px; font-size: 2rem;}
.hero p {margin: 0; color: #c5d5e6; font-size: 1rem;}
.step-card {border: 1px solid var(--border-color-primary); border-radius: 16px;
            padding: 18px; min-height: 100%;}
.step-card h3 {margin-top: 0;}
.hint {color: var(--body-text-color-subdued); font-size: .92rem;}
"""


def _session_key(request=None):
    if request is None:
        if os.environ.get("RENDER") == "true" or os.environ.get("PORT"):
            raise RuntimeError(
                "A private browser session could not be established. Reload the page."
            )
        return "local"
    session_hash = getattr(request, "session_hash", None)
    if not session_hash:
        raise RuntimeError(
            "A private browser session could not be established. Reload the page."
        )
    return hashlib.sha256(str(session_hash).encode("utf-8")).hexdigest()


def workspace_paths(request=None):
    if request is None and (
        os.environ.get("RENDER") == "true" or os.environ.get("PORT")
    ):
        raise RuntimeError(
            "A private browser session could not be established. Reload the page."
        )
    session_hash = getattr(request, "session_hash", None)
    if not session_hash:
        if request is not None:
            raise RuntimeError(
                "A private browser session could not be established. Reload the page."
            )
        root = ROOT_DIR
        return {
            "root": root,
            "dataset": DATASET_DIR,
            "sentences": SENTENCE_DATASET_DIR,
            "model": SESSION_MODEL_PATH,
            "labels": SESSION_LABELS_PATH,
            "sentence_model": SENTENCE_MODEL_PATH,
            "sentence_labels": SENTENCE_LABELS_PATH,
            "moving_signs": MOVING_SIGN_DATASET_DIR,
            "moving_sign_model": MOVING_SIGN_MODEL_PATH,
            "moving_sign_labels": MOVING_SIGN_LABELS_PATH,
        }

    session_id = _session_key(request)
    root = os.path.join(SESSION_ROOT, session_id)
    return {
        "root": root,
        "dataset": os.path.join(root, "dataset", "signs"),
        "sentences": os.path.join(root, "dataset", "sentences"),
        "model": os.path.join(root, "model", "gesture_model.npz"),
        "labels": os.path.join(root, "model", "labels.txt"),
        "sentence_model": os.path.join(root, "model", "sentence_model.npz"),
        "sentence_labels": os.path.join(root, "model", "sentence_labels.json"),
        "moving_signs": os.path.join(root, "dataset", "moving_signs"),
        "moving_sign_model": os.path.join(root, "model", "moving_sign_model.npz"),
        "moving_sign_labels": os.path.join(root, "model", "moving_sign_labels.json"),
    }


def _workspace_size(workspace):
    total = 0
    if not os.path.isdir(workspace["root"]):
        return total
    for current_dir, _, filenames in os.walk(workspace["root"]):
        for filename in filenames:
            path = os.path.join(current_dir, filename)
            if os.path.isfile(path):
                total += os.path.getsize(path)
    return total


def _claim_workspace(request, workspace):
    if not getattr(request, "session_hash", None):
        return True
    with _workspace_lock:
        os.makedirs(SESSION_ROOT, exist_ok=True)
        if os.path.isdir(workspace["root"]):
            return True
        with os.scandir(SESSION_ROOT) as entries:
            active_workspaces = sum(
                entry.is_dir(follow_symlinks=False) for entry in entries
            )
        if active_workspaces >= MAX_ACTIVE_WORKSPACES:
            return False
        os.makedirs(workspace["root"])
        return True


def load_engine(request=None):
    workspace = workspace_paths(request)
    model_path = workspace["model"]
    labels_path = workspace["labels"]
    if os.path.isfile(model_path) and os.path.getsize(model_path) > 0:
        model, labels = PrototypeClassifier.load(model_path)
        if os.path.isfile(labels_path):
            with open(labels_path, "r", encoding="utf-8") as labels_file:
                saved_labels = [line.strip() for line in labels_file if line.strip()]
            if saved_labels != labels:
                raise RuntimeError("The saved gesture model and labels do not match.")
        return model, labels

    if not os.path.isfile(MODEL_PATH) or os.path.getsize(MODEL_PATH) == 0:
        counts = dataset_sample_counts(request)
        samples = ", ".join(
            f"{label}: {count}" for label, count in counts.items() if count > 0
        ) or "none"
        raise RuntimeError(
            "Your gesture model is not ready yet.\n\n"
            "Next steps:\n"
            "1. Open Build your dataset and save clear hand photos for each sign.\n"
            f"   You need at least {MINIMUM_SAMPLES_PER_LABEL} usable photos per sign "
            "for at least two signs.\n"
            "2. Open Training & progress and click Train gesture model.\n\n"
            f"Saved photos so far: {samples}.\n"
            "Use the same name for every photo of the same sign."
        )
    if not os.path.isfile(LABELS_PATH):
        raise RuntimeError(
            "Your model is missing its sign labels. Open Training & progress and "
            "click Train gesture model to rebuild it."
        )

    with open(LABELS_PATH, "r", encoding="utf-8") as labels_file:
        labels = [line.strip() for line in labels_file if line.strip()]
    if not labels:
        raise RuntimeError(
            "Your model's sign label list is empty. Open Training & progress and "
            "click Train gesture model to rebuild it."
        )

    from mobile_app import GestureClassifier

    legacy_model = GestureClassifier.load(MODEL_PATH, labels)

    class BatchClassifier:
        def predict(self, features, verbose=0):
            del verbose
            return np.asarray([legacy_model.predict(row) for row in features])

    return BatchClassifier(), labels


def _get_hand_detector():
    global _hand_detector
    if _hand_detector is None:
        _hand_detector = HandDetector()
    return _hand_detector


def _model_files_signature(request=None):
    workspace = workspace_paths(request)
    paths = (
        workspace["model"],
        workspace["labels"],
        MODEL_PATH,
        LABELS_PATH,
        os.path.join(ROOT_DIR, "model", "hand_landmarker.task"),
    )
    signature = []
    for path in paths:
        try:
            file_stat = os.stat(path)
        except FileNotFoundError:
            signature.append(None)
        else:
            signature.append((file_stat.st_mtime_ns, file_stat.st_size))
    return tuple(signature)


def process_frame(
    frame,
    confidence_threshold,
    speech_enabled,
    transcript,
    recognition_state,
    request: gr.Request = None,
):
    session_key = _session_key(request)
    recognition_state = recognition_state or {
        "candidate": None,
        "candidate_frames": 0,
        "last_committed": None,
    }
    transcript = transcript or ""

    if frame is None:
        return (
            None, "Waiting for camera", "Allow camera access, then click Record.",
            transcript, recognition_state,
        )

    image = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 1)

    with _engine_lock:
        cached_error = _engine_errors.get(session_key)
        if cached_error:
            if cached_error[0] == _model_files_signature(request):
                return (
                    frame,
                    "Model setup needed",
                    cached_error[1],
                    transcript,
                    recognition_state,
                )
            _engine_errors.pop(session_key, None)

        if session_key not in _engines:
            try:
                _engines[session_key] = load_engine(request)
            except (RuntimeError, OSError, ValueError, AttributeError) as error:
                if (
                    isinstance(error, RuntimeError)
                    and "gesture model is not ready yet" in str(error)
                ):
                    message = str(error)
                else:
                    message = (
                        "The saved gesture model could not be opened.\n"
                        "Open Training & progress and click Train gesture model to "
                        f"rebuild it.\n\nDetails: {error}"
                    )
                _engine_errors[session_key] = (
                    _model_files_signature(request),
                    message,
                )
                return (
                    frame,
                    "Model setup needed",
                    message,
                    transcript,
                    recognition_state,
                )

        model, labels = _engines[session_key]
        detector = _get_hand_detector()
        try:
            result = detector.detect(image)
            detector.draw_hands(image, result.hand_landmarks)
            features = detector.features_from_result(result)
            prediction = "Show your hand"
            status_message = (
                "I can't see a hand yet. Hold one hand fully in view with good lighting."
            )

            if features is not None:
                probabilities = model.predict(features.reshape(1, -1), verbose=0)[0]
                if len(probabilities) != len(labels):
                    raise ValueError(
                        "Model output does not match labels. Retrain the model."
                    )
                label_index = int(np.argmax(probabilities))
                confidence = float(probabilities[label_index])
                if confidence >= confidence_threshold:
                    candidate = labels[label_index]
                    if recognition_state["candidate"] == candidate:
                        recognition_state["candidate_frames"] += 1
                    else:
                        recognition_state["candidate"] = candidate
                        recognition_state["candidate_frames"] = 1

                    if recognition_state["candidate_frames"] >= 3:
                        prediction = f"{candidate} ({confidence:.0%})"
                        status_message = "Sign recognized."
                        if recognition_state["last_committed"] != candidate:
                            transcript = f"{transcript} {candidate}".strip()[-500:]
                            recognition_state["last_committed"] = candidate
                            if speech_enabled:
                                speak(candidate)
                    else:
                        prediction = f"Hold still… {candidate} ({confidence:.0%})"
                        status_message = "Checking the sign for stability."
                else:
                    prediction = f"Not sure ({confidence:.0%})"
                    status_message = "Try better light and keep the hand fully visible."
                    recognition_state["candidate"] = None
                    recognition_state["candidate_frames"] = 0
                    recognition_state["last_committed"] = None
            else:
                recognition_state["candidate"] = None
                recognition_state["candidate_frames"] = 0
                recognition_state["last_committed"] = None

            cv2.putText(
                image,
                prediction,
                (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (30, 220, 120),
                2,
            )
            return (
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                prediction,
                status_message,
                transcript,
                recognition_state,
            )
        except (RuntimeError, ValueError, OSError, AttributeError, IndexError) as error:
            return (
                frame, "Recognition error", f"Could not process camera frame: {error}",
                transcript, recognition_state,
            )


def save_sample(frame, sign_name, request: gr.Request = None):
    workspace = workspace_paths(request)
    if frame is None:
        return (
            "No image received yet. Start the camera or upload a photo first.",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )
    if not sign_name or not re.fullmatch(r"[A-Za-z0-9_-]+", sign_name.strip()):
        return (
            "Enter a label using letters, numbers, underscores, or hyphens.",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )

    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return (
            "Image format not recognized. Try another camera frame or photo.",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )
    if frame.shape[0] * frame.shape[1] > 4_000_000:
        return (
            "This photo is too large. Use an image under 4 megapixels.",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )

    image = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 1)
    try:
        if not capture_contains_hand(image):
            return (
                "No hand detected. Center your hand and keep it fully visible.",
                dataset_rows(request),
                dataset_status_message(request),
                gr.update(interactive=can_train_model(request)),
            )
    except (RuntimeError, ValueError, OSError, AttributeError) as error:
        return (
            f"Hand detection could not start: {error}",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )

    sign_name = sign_name.strip().lower()
    counts = dataset_sample_counts(request)
    if sign_name not in counts and len(counts) >= MAX_STATIC_LABELS:
        return (
            f"Your workspace supports up to {MAX_STATIC_LABELS} sign labels.",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )
    if counts.get(sign_name, 0) >= MAX_SAMPLES_PER_LABEL:
        return (
            f"Each sign can have up to {MAX_SAMPLES_PER_LABEL} photos.",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )
    if not _claim_workspace(request, workspace):
        return (
            "All 10 temporary workspaces are currently in use. Please try again later.",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )
    sign_dir = os.path.join(workspace["dataset"], sign_name)
    os.makedirs(sign_dir, exist_ok=True)
    count = sum(
        name.lower().endswith((".jpg", ".jpeg", ".png"))
        for name in os.listdir(sign_dir)
    )
    image_path = os.path.join(
        sign_dir, f"{sign_name}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    )
    if not cv2.imwrite(image_path, image):
        return (
            "Could not save this photo. Please try again.",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )
    if getattr(request, "session_hash", None) and _workspace_size(workspace) > MAX_WORKSPACE_BYTES:
        os.remove(image_path)
        return (
            "Your private workspace has reached its 50 MB limit. Download or remove "
            "some data before adding more.",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )

    counts = dataset_sample_counts(request)
    summary = ", ".join(f"{label}: {total}" for label, total in counts.items())
    return (
        f"Sample {count + 1} saved for '{sign_name}'. {summary}.",
        dataset_rows(request),
        dataset_status_message(request),
        gr.update(interactive=can_train_model(request)),
    )


def capture_contains_hand(image):
    with _engine_lock:
        return bool(_get_hand_detector().detect(image).hand_landmarks)


def dataset_sample_counts(request=None):
    workspace = workspace_paths(request)
    dataset_dir = workspace["dataset"]
    sentence_dir = os.path.abspath(workspace["sentences"])
    if not os.path.isdir(dataset_dir):
        return {}
    return {
        name: sum(
            filename.lower().endswith(IMAGE_EXTENSIONS)
            for filename in os.listdir(os.path.join(dataset_dir, name))
        )
        for name in sorted(os.listdir(dataset_dir))
        if os.path.isdir(os.path.join(dataset_dir, name))
        and os.path.abspath(os.path.join(dataset_dir, name)) != sentence_dir
    }


def dataset_status_message(request=None):
    counts = dataset_sample_counts(request)
    if not counts:
        return "Start by saving hand examples for two or more sign labels."
    summary = ", ".join(f"{label}: {count}" for label, count in counts.items())
    ready_labels = sum(count >= MINIMUM_SAMPLES_PER_LABEL for count in counts.values())
    return f"{summary}  •  {ready_labels} sign(s) have at least {MINIMUM_SAMPLES_PER_LABEL} photos."


def dataset_rows(request=None):
    rows = []
    for label, count in dataset_sample_counts(request).items():
        if count >= MINIMUM_SAMPLES_PER_LABEL:
            progress = "Ready to train"
        else:
            progress = f"Add {MINIMUM_SAMPLES_PER_LABEL - count} more"
        rows.append([label, count, MINIMUM_SAMPLES_PER_LABEL, progress])
    return rows


def can_train_model(request=None):
    counts = [count for count in dataset_sample_counts(request).values() if count > 0]
    return len(counts) >= 2 and all(count >= MINIMUM_SAMPLES_PER_LABEL for count in counts)


def refresh_dataset(request: gr.Request = None):
    return (
        dataset_status_message(request),
        dataset_rows(request),
        gr.update(interactive=can_train_model(request)),
    )


def clear_transcript():
    return ""


def _start_clip_recording(request, label_kind):
    global _active_clip_recording
    owner = (_session_key(request), label_kind)
    with _recording_lock:
        if _active_clip_recording not in (None, owner):
            return (
                {"recording": False, "frames": []},
                "Another visitor is recording a clip. Please try again shortly.",
            )
        _active_clip_recording = owner
    return {"recording": True, "frames": []}, "Recording video clip…"


def start_sentence_recording(request: gr.Request = None):
    return _start_clip_recording(request, "sentence")


def start_moving_sign_recording(request: gr.Request = None):
    return _start_clip_recording(request, "moving_sign")


def _release_clip_recording(request=None, label_kind=None):
    global _active_clip_recording
    session_key = _session_key(request)
    with _recording_lock:
        if label_kind is None:
            matches = (
                isinstance(_active_clip_recording, tuple)
                and _active_clip_recording[0] == session_key
            )
        else:
            matches = _active_clip_recording == (session_key, label_kind)
        if matches:
            _active_clip_recording = None


def _stream_clip_frame(frame, recording_state, request, label_kind):
    global _active_clip_recording
    recording_state = recording_state or {"recording": False, "frames": []}
    if not recording_state["recording"] or frame is None:
        return "Camera ready. Add a label, then start recording.", recording_state
    with _recording_lock:
        if _active_clip_recording != (_session_key(request), label_kind):
            recording_state["recording"] = False
            recording_state["frames"] = []
            return "Recording session expired. Start a new recording.", recording_state

    if len(recording_state["frames"]) >= MAX_SENTENCE_RECORDING_FRAMES:
        recording_state["recording"] = False
        return (
            f"Recording limit reached ({MAX_SENTENCE_RECORDING_FRAMES} frames). Stop and save this clip.",
            recording_state,
        )
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        recording_state["recording"] = False
        recording_state["frames"] = []
        with _recording_lock:
            if _active_clip_recording == (_session_key(request), label_kind):
                _active_clip_recording = None
        return "Camera frame format not recognized; recording stopped.", recording_state

    source_height, source_width = frame.shape[:2]
    if source_height < 1 or source_width < 1:
        recording_state["recording"] = False
        recording_state["frames"] = []
        with _recording_lock:
            if _active_clip_recording == (_session_key(request), label_kind):
                _active_clip_recording = None
        return "Camera frame is empty; recording stopped.", recording_state
    target_width, target_height = SENTENCE_CAMERA_SIZE
    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, int(source_width * scale))
    resized_height = max(1, int(source_height * scale))
    resized = cv2.resize(frame, (resized_width, resized_height))
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    left = (target_width - resized_width) // 2
    top = (target_height - resized_height) // 2
    canvas[top:top + resized_height, left:left + resized_width] = resized
    recording_state["frames"].append(canvas)
    duration = len(recording_state["frames"]) / CAPTURE_FPS
    return (
        f"Recording: {len(recording_state['frames'])}/{MAX_SENTENCE_RECORDING_FRAMES} frames "
        f"(about {duration:.1f} seconds).",
        recording_state,
    )


def stream_sentence_frame(frame, recording_state, request: gr.Request = None):
    return _stream_clip_frame(frame, recording_state, request, "sentence")


def stream_moving_sign_frame(frame, recording_state, request: gr.Request = None):
    return _stream_clip_frame(frame, recording_state, request, "moving_sign")


def _stop_clip_recording(recording_state):
    recording_state = recording_state or {"recording": False, "frames": []}
    recording_state["recording"] = False
    return (
        f"Recording stopped. {len(recording_state['frames'])} frames ready to save or test.",
        recording_state,
    )


def stop_sentence_recording(recording_state, request: gr.Request = None):
    return _stop_clip_recording(recording_state)


def stop_moving_sign_recording(recording_state, request: gr.Request = None):
    return _stop_clip_recording(recording_state)


def _save_labeled_video(recording_state, label, request, label_kind):
    workspace = workspace_paths(request)
    recording_state = recording_state or {"recording": False, "frames": []}
    if label_kind == "sentence":
        dataset_dir = workspace["sentences"]
        counts = sentence_clip_counts(dataset_dir)
        persist_clip = persist_sentence_clip
        label_limit = MAX_SENTENCE_LABELS
        label_max_length = 160
        label_type = "sentence"
        button_ready = can_train_sentence_model
        rows = sentence_dataset_rows
        status = sentence_dataset_status_message
        label_clip_limit = MAX_CLIPS_PER_SENTENCE
    else:
        dataset_dir = workspace["moving_signs"]
        counts = moving_sign_clip_counts(dataset_dir)
        persist_clip = persist_moving_sign_clip
        label_limit = MAX_MOVING_SIGN_LABELS
        label_max_length = 40
        label_type = "moving sign"
        button_ready = can_train_moving_sign_model
        rows = moving_sign_dataset_rows
        status = moving_sign_dataset_status_message
        label_clip_limit = MAX_CLIPS_PER_MOVING_SIGN

    def outputs(message, frames):
        return (
            message,
            rows(request),
            status(request),
            gr.update(interactive=button_ready(request)),
            {"recording": False, "frames": frames},
        )

    if recording_state["recording"]:
        return (
            "Stop the recording before saving it.",
            rows(request),
            status(request),
            gr.update(interactive=button_ready(request)),
            recording_state,
        )

    label = " ".join(label.split()) if isinstance(label, str) else ""
    if not label or len(label) > label_max_length:
        return outputs(
            f"Enter a {label_type} label between 1 and {label_max_length} characters.",
            recording_state["frames"],
        )
    if label not in counts and len(counts) >= label_limit:
        _release_clip_recording(request, label_kind)
        return outputs(
            f"Your workspace supports up to {label_limit} {label_type} labels.",
            [],
        )
    if counts.get(label, 0) >= label_clip_limit:
        _release_clip_recording(request, label_kind)
        return outputs(
            f"Each {label_type} can have up to {label_clip_limit} clips.",
            [],
        )
    if not _claim_workspace(request, workspace):
        _release_clip_recording(request, label_kind)
        return outputs("All 10 temporary workspaces are currently in use. Please try again later.", [])
    try:
        video_path = persist_clip(
            recording_state["frames"],
            label,
            dataset_dir=dataset_dir,
        )
    except (RuntimeError, OSError, ValueError, cv2.error) as error:
        return outputs(f"Could not save {label_type} clip: {error}", recording_state["frames"])
    if getattr(request, "session_hash", None) and _workspace_size(workspace) > MAX_WORKSPACE_BYTES:
        os.remove(video_path)
        annotation_path = os.path.splitext(video_path)[0] + ".json"
        if os.path.isfile(annotation_path):
            os.remove(annotation_path)
        _release_clip_recording(request, label_kind)
        return outputs(
            "Your private workspace has reached its 50 MB limit. Download or remove "
            "some data before adding more.",
            [],
        )

    _release_clip_recording(request, label_kind)
    return outputs(f"Saved this {label_type} clip in your private workspace.", [])


def save_sentence_video(recording_state, sentence, request: gr.Request = None):
    return _save_labeled_video(recording_state, sentence, request, "sentence")


def save_moving_sign_video(recording_state, sign, request: gr.Request = None):
    return _save_labeled_video(recording_state, sign, request, "moving_sign")


def discard_sentence_recording(request: gr.Request = None):
    _release_clip_recording(request, "sentence")
    return (
        {"recording": False, "frames": []},
        "Clip discarded. You can start a new recording.",
    )


def discard_moving_sign_recording(request: gr.Request = None):
    _release_clip_recording(request, "moving_sign")
    return (
        {"recording": False, "frames": []},
        "Clip discarded. You can start a new recording.",
    )


def sentence_dataset_status_message(request=None):
    counts = sentence_clip_counts(workspace_paths(request)["sentences"])
    if not counts:
        return "No sentence videos yet. Record and save clips with their exact transcripts."
    summary = "  \n".join(f"- {sentence}: {count} clips" for sentence, count in counts.items())
    return (
        f"{summary}\n\nEach transcript needs at least {MINIMUM_CLIPS_PER_SENTENCE} clips. "
        "This trains a closed set of recorded sentence labels, not arbitrary ISL."
    )


def sentence_dataset_rows(request=None):
    rows = []
    for sentence, count in sentence_clip_counts(
        workspace_paths(request)["sentences"]
    ).items():
        progress = (
            "Ready"
            if count >= MINIMUM_CLIPS_PER_SENTENCE
            else f"Add {MINIMUM_CLIPS_PER_SENTENCE - count} more"
        )
        rows.append([sentence, count, MINIMUM_CLIPS_PER_SENTENCE, progress])
    return rows


def can_train_sentence_model(request=None):
    counts = sentence_clip_counts(workspace_paths(request)["sentences"]).values()
    counts = [count for count in counts if count > 0]
    return (
        len(counts) >= 2
        and all(count >= MINIMUM_CLIPS_PER_SENTENCE for count in counts)
    )


def moving_sign_dataset_status_message(request=None):
    counts = moving_sign_clip_counts(workspace_paths(request)["moving_signs"])
    if not counts:
        return "No moving-sign clips yet. Record one full gesture per clip and reuse its label."
    summary = "  \n".join(f"- {sign}: {count} clips" for sign, count in counts.items())
    return (
        f"{summary}\n\nEach moving sign needs at least "
        f"{MINIMUM_CLIPS_PER_MOVING_SIGN} clips. The model learns only these labels."
    )


def moving_sign_dataset_rows(request=None):
    rows = []
    for sign, count in moving_sign_clip_counts(
        workspace_paths(request)["moving_signs"]
    ).items():
        progress = (
            "Ready"
            if count >= MINIMUM_CLIPS_PER_MOVING_SIGN
            else f"Add {MINIMUM_CLIPS_PER_MOVING_SIGN - count} more"
        )
        rows.append([sign, count, MINIMUM_CLIPS_PER_MOVING_SIGN, progress])
    return rows


def can_train_moving_sign_model(request=None):
    counts = moving_sign_clip_counts(
        workspace_paths(request)["moving_signs"]
    ).values()
    counts = [count for count in counts if count > 0]
    return (
        len(counts) >= 2
        and all(count >= MINIMUM_CLIPS_PER_MOVING_SIGN for count in counts)
    )


def refresh_sentence_dataset(request: gr.Request = None):
    return (
        sentence_dataset_status_message(request),
        sentence_dataset_rows(request),
        gr.update(interactive=can_train_sentence_model(request)),
    )


def refresh_moving_sign_dataset(request: gr.Request = None):
    return (
        moving_sign_dataset_status_message(request),
        moving_sign_dataset_rows(request),
        gr.update(interactive=can_train_moving_sign_model(request)),
    )


def train_dashboard_sentence_model(request: gr.Request = None):
    if not _training_lock.acquire(blocking=False):
        return (
            "Another visitor is training a model right now. Please try again shortly.",
            sentence_dataset_rows(request),
            sentence_dataset_status_message(request),
            gr.update(interactive=can_train_sentence_model(request)),
        )
    workspace = workspace_paths(request)
    try:
        labels, validation_accuracy = train_sentence_model(
            dataset_dir=workspace["sentences"],
            model_path=workspace["sentence_model"],
            labels_path=workspace["sentence_labels"],
        )
    except (RuntimeError, OSError, ValueError, cv2.error) as error:
        return (
            f"Sentence model not trained: {error}",
            sentence_dataset_rows(request),
            sentence_dataset_status_message(request),
            gr.update(interactive=can_train_sentence_model(request)),
        )
    finally:
        _training_lock.release()
    session_key = _session_key(request)
    with _engine_lock:
        _sentence_engines.pop(session_key, None)
    return (
        f"Sentence model trained for {len(labels)} labeled sentences. "
        f"Validation accuracy: {validation_accuracy:.0%}. Similarity scores are approximate; "
        "this experimental clip model does not translate unrestricted ISL.",
        sentence_dataset_rows(request),
        sentence_dataset_status_message(request),
        gr.update(interactive=can_train_sentence_model(request)),
    )


def train_dashboard_moving_sign_model(request: gr.Request = None):
    if not _training_lock.acquire(blocking=False):
        return (
            "Another visitor is training a model right now. Please try again shortly.",
            moving_sign_dataset_rows(request),
            moving_sign_dataset_status_message(request),
            gr.update(interactive=can_train_moving_sign_model(request)),
        )
    workspace = workspace_paths(request)
    try:
        labels, validation_accuracy = train_moving_sign_model(
            dataset_dir=workspace["moving_signs"],
            model_path=workspace["moving_sign_model"],
            labels_path=workspace["moving_sign_labels"],
        )
    except (RuntimeError, OSError, ValueError, cv2.error) as error:
        return (
            f"Moving-sign model not trained: {error}",
            moving_sign_dataset_rows(request),
            moving_sign_dataset_status_message(request),
            gr.update(interactive=can_train_moving_sign_model(request)),
        )
    finally:
        _training_lock.release()
    session_key = _session_key(request)
    with _engine_lock:
        _moving_sign_engines.pop(session_key, None)
    return (
        f"Moving-sign model trained for {len(labels)} labels. "
        f"Approximate validation accuracy: {validation_accuracy:.0%}. "
        "Similarity scores are approximate and the model recognizes only these trained signs.",
        moving_sign_dataset_rows(request),
        moving_sign_dataset_status_message(request),
        gr.update(interactive=can_train_moving_sign_model(request)),
    )


def load_sentence_engine(request=None):
    session_key = _session_key(request)
    workspace = workspace_paths(request)
    with _engine_lock:
        if session_key in _sentence_engines:
            return _sentence_engines[session_key]
        model_path = workspace["sentence_model"]
        labels_path = workspace["sentence_labels"]
        if not os.path.isfile(model_path) or os.path.getsize(model_path) == 0:
            raise RuntimeError("Train the sentence model first in the Training & progress tab.")
        if not os.path.isfile(labels_path):
            raise RuntimeError("Sentence labels are missing. Train the sentence model again.")

        with open(labels_path, "r", encoding="utf-8") as labels_file:
            labels = json.load(labels_file)
        if not isinstance(labels, list) or not labels or not all(
            isinstance(item, str) for item in labels
        ):
            raise RuntimeError("Sentence labels are invalid. Train the sentence model again.")
        model, model_labels = PrototypeClassifier.load(model_path)
        if model_labels != labels:
            raise RuntimeError("Sentence model output does not match labels. Train it again.")
        _sentence_engines[session_key] = model, labels
        return _sentence_engines[session_key]


def load_moving_sign_engine(request=None):
    session_key = _session_key(request)
    workspace = workspace_paths(request)
    with _engine_lock:
        if session_key in _moving_sign_engines:
            return _moving_sign_engines[session_key]
        model_path = workspace["moving_sign_model"]
        labels_path = workspace["moving_sign_labels"]
        if not os.path.isfile(model_path) or os.path.getsize(model_path) == 0:
            raise RuntimeError("Train the moving-sign model first in Training & progress.")
        if not os.path.isfile(labels_path):
            raise RuntimeError("Moving-sign labels are missing. Train the model again.")

        with open(labels_path, "r", encoding="utf-8") as labels_file:
            labels = json.load(labels_file)
        if not isinstance(labels, list) or not labels or not all(
            isinstance(item, str) for item in labels
        ):
            raise RuntimeError("Moving-sign labels are invalid. Train the model again.")
        model, model_labels = PrototypeClassifier.load(model_path)
        if model_labels != labels:
            raise RuntimeError("Moving-sign model output does not match labels.")
        _moving_sign_engines[session_key] = model, labels
        return _moving_sign_engines[session_key]


def _predict_sequence_clip(recording_state, speech_enabled, request, engine_loader, label_type):
    recording_state = recording_state or {"recording": False, "frames": []}
    if recording_state["recording"]:
        return "Stop the recording before testing this clip."
    if len(recording_state["frames"]) < 2:
        return f"Record a {label_type} clip first."

    try:
        model, labels = engine_loader(request)
        detector = HandDetector(max_hands=2, detection_confidence=0.5)
        try:
            sequence = []
            active_frames = 0
            for rgb_frame in recording_state["frames"]:
                frame = cv2.flip(cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR), 1)
                result = detector.detect(frame)
                features = detector.sentence_features_from_result(result)
                if features[126:].any():
                    active_frames += 1
                sequence.append(features)
        finally:
            detector.close()

        if active_frames < 2:
            return "Not enough hand landmarks found. Keep your signing hands visible and record again."
        probabilities = model.predict(
            resample_sequence(sequence, SEQUENCE_LENGTH)[np.newaxis, ...],
            verbose=0,
        )[0]
        if len(probabilities) != len(labels):
            raise RuntimeError(f"The {label_type} model output does not match its labels.")
        label_index = int(np.argmax(probabilities))
        confidence = float(probabilities[label_index])
        label = labels[label_index]
        if speech_enabled and confidence >= 0.6:
            speak(label)
        speech_status = (
            "Speech played." if speech_enabled and confidence >= 0.6
            else "Low confidence; speech skipped." if speech_enabled
            else "Speech is off."
        )
        return f"{label}\nConfidence: {confidence:.0%}\n{speech_status}"
    except (RuntimeError, OSError, ValueError, AttributeError, IndexError, cv2.error) as error:
        return f"Could not recognize this {label_type} clip: {error}"


def predict_sentence_clip(recording_state, speech_enabled, request: gr.Request = None):
    return _predict_sequence_clip(
        recording_state,
        speech_enabled,
        request,
        load_sentence_engine,
        "sentence",
    )


def predict_moving_sign_clip(recording_state, speech_enabled, request: gr.Request = None):
    return _predict_sequence_clip(
        recording_state,
        speech_enabled,
        request,
        load_moving_sign_engine,
        "moving sign",
    )


def train_dashboard_model(request: gr.Request = None):
    counts = dataset_sample_counts(request)
    trained_labels = {label: count for label, count in counts.items() if count > 0}
    if len(trained_labels) < 2:
        summary = ", ".join(
            f"{label}: {count}" for label, count in trained_labels.items()
        ) or "none"
        return (
            "You're almost ready! Save photos for at least two different signs, "
            f"then refresh the counts. Saved photos so far: {summary}.",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )

    insufficient = [
        f"{label}: {count}/{MINIMUM_SAMPLES_PER_LABEL}"
        for label, count in trained_labels.items()
        if count < MINIMUM_SAMPLES_PER_LABEL
    ]
    if insufficient:
        return (
            "Keep collecting examples. Each sign needs at least "
            f"{MINIMUM_SAMPLES_PER_LABEL} photos before training. Still needed: "
            + ", ".join(insufficient),
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )

    if not _training_lock.acquire(blocking=False):
        return (
            "Another visitor is training a model right now. Please try again shortly.",
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )
    workspace = workspace_paths(request)
    try:
        validation_accuracy = train(
            dataset_dir=workspace["dataset"],
            model_path=workspace["model"],
            labels_path=workspace["labels"],
        )
    except (RuntimeError, OSError, ValueError, AttributeError) as error:
        message = str(error)
        if isinstance(error, RuntimeError) and message.startswith(
            "Not enough usable hand images."
        ):
            message = (
                "Training could not use enough of your photos. Make sure each "
                "photo clearly shows the sign and a fully visible hand, then "
                f"capture more.\n\nDetails: {error}"
            )
        else:
            message = f"Training could not finish.\n\nDetails: {error}"
        return (
            message,
            dataset_rows(request),
            dataset_status_message(request),
            gr.update(interactive=can_train_model(request)),
        )
    finally:
        _training_lock.release()
    session_key = _session_key(request)
    with _engine_lock:
        _engines.pop(session_key, None)
        _engine_errors.pop(session_key, None)
    return (
        f"Your model is ready! Approximate validation accuracy: {validation_accuracy:.0%}. "
        "Similarity scores are not calibrated probabilities. Open Live camera to try your signs.",
        dataset_rows(request),
        dataset_status_message(request),
        gr.update(interactive=can_train_model(request)),
    )


def refresh_workspace(request: gr.Request = None):
    return (
        dataset_status_message(request),
        dataset_rows(request),
        gr.update(interactive=can_train_model(request)),
        moving_sign_dataset_status_message(request),
        moving_sign_dataset_rows(request),
        gr.update(interactive=can_train_moving_sign_model(request)),
        sentence_dataset_status_message(request),
        sentence_dataset_rows(request),
        gr.update(interactive=can_train_sentence_model(request)),
    )


def export_workspace(request: gr.Request = None):
    workspace = workspace_paths(request)
    session_key = _session_key(request)
    export_dir = os.path.join(tempfile.gettempdir(), "hand-gesture-studio-exports")
    os.makedirs(export_dir, exist_ok=True)
    export_path = os.path.join(export_dir, f"{session_key}.zip")
    temporary_path = f"{export_path}.tmp"
    try:
        with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(
                "WORKSPACE-INFO.txt",
                "This archive contains only the data and models from one browser "
                "workspace. Models use lightweight landmark-prototype similarity; "
                "scores are approximate and are not calibrated probabilities.\n",
            )
            for key, archive_root in (
                ("dataset", "dataset/signs"),
                ("moving_signs", "dataset/moving_signs"),
                ("sentences", "dataset/sentences"),
                ("model", "model/gesture_model.npz"),
                ("labels", "model/labels.txt"),
                ("moving_sign_model", "model/moving_sign_model.npz"),
                ("moving_sign_labels", "model/moving_sign_labels.json"),
                ("sentence_model", "model/sentence_model.npz"),
                ("sentence_labels", "model/sentence_labels.json"),
            ):
                source = workspace[key]
                if not os.path.isdir(source):
                    if os.path.isfile(source):
                        archive.write(source, archive_root)
                    continue
                for current_dir, _, filenames in os.walk(source):
                    for filename in filenames:
                        path = os.path.join(current_dir, filename)
                        relative_path = os.path.relpath(path, source)
                        archive.write(path, os.path.join(archive_root, relative_path))
        os.replace(temporary_path, export_path)
    finally:
        if os.path.isfile(temporary_path):
            os.remove(temporary_path)
    return export_path


def cleanup_workspace(request: gr.Request = None):
    global _active_clip_recording
    session_hash = getattr(request, "session_hash", None)
    if not session_hash:
        return
    session_key = _session_key(request)
    workspace = workspace_paths(request)
    with _engine_lock:
        _engines.pop(session_key, None)
        _engine_errors.pop(session_key, None)
        _sentence_engines.pop(session_key, None)
        _moving_sign_engines.pop(session_key, None)
    with _recording_lock:
        if (
            isinstance(_active_clip_recording, tuple)
            and _active_clip_recording[0] == session_key
        ):
            _active_clip_recording = None
    with _workspace_lock:
        if os.path.isdir(workspace["root"]):
            shutil.rmtree(workspace["root"])
    export_path = os.path.join(
        tempfile.gettempdir(),
        "hand-gesture-studio-exports",
        f"{session_key}.zip",
    )
    if os.path.isfile(export_path):
        os.remove(export_path)


def build_read_only_dashboard():
    with gr.Blocks(title="Hand Gesture Studio") as dashboard:
        gr.Markdown(
            """
            <div class="hero">
              <h1>Hand Gesture Studio</h1>
              <p>Try the trained gesture model with your camera.</p>
            </div>
            """,
            elem_classes=["hero-wrap"],
        )
        gr.Markdown(
            "Your camera frames are streamed to this app for live recognition. "
            "This public demo has no dataset collection or model-training controls."
        )
        with gr.Row():
            with gr.Column(scale=6):
                camera_input = gr.Image(
                    label="Camera · allow access, then click Record",
                    sources=["webcam"],
                    type="numpy",
                    streaming=True,
                    height=430,
                )
            with gr.Column(scale=5):
                camera_output = gr.Image(
                    label="Recognition preview",
                    streaming=True,
                    interactive=False,
                    height=340,
                )
                prediction = gr.Textbox(
                    label="Detected sign",
                    value="Waiting for camera",
                    interactive=False,
                )
                status = gr.Textbox(
                    label="What's happening / next step",
                    value="Allow camera access, then click Record.",
                    lines=3,
                    interactive=False,
                )
                confidence = gr.Slider(
                    minimum=0.3,
                    maximum=0.95,
                    value=0.6,
                    step=0.05,
                    label="Prediction confidence",
                )
                transcript = gr.Textbox(
                    label="Recognized text",
                    value="",
                    lines=2,
                    interactive=False,
                    placeholder="Recognized sign labels will appear here.",
                )
                clear_button = gr.Button("Clear text")
                recognition_state = gr.State(
                    {"candidate": None, "candidate_frames": 0, "last_committed": None}
                )
        camera_input.stream(
            process_frame,
            inputs=[
                camera_input,
                confidence,
                gr.State(False),
                transcript,
                recognition_state,
            ],
            outputs=[camera_output, prediction, status, transcript, recognition_state],
            stream_every=0.2,
            concurrency_limit=1,
        )
        clear_button.click(clear_transcript, outputs=transcript)
        dashboard.unload(cleanup_workspace)

    return dashboard


def build_dashboard():
    with gr.Blocks(title="Hand Gesture Studio") as dashboard:
        gr.Markdown(
            """
            <div class="hero">
              <h1>Hand Gesture Studio</h1>
              <p>Collect your signs, train a model, and try live recognition — all in one place.</p>
            </div>
            """,
            elem_classes=["hero-wrap"],
        )
        gr.Markdown(
            "Open this HTTPS page on Android or iPhone and allow camera access. Each "
            "browser session gets its own private, temporary dataset and models. Camera "
            "photos and clips are sent to this server for processing; they are deleted "
            "when your session ends or the service restarts. Download your workspace "
            "before leaving. Similarity scores are approximate, not calibrated "
            "confidence probabilities."
        )
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1 · Collect examples")
                gr.Markdown("Save clear photos for each sign. Use the same label every time.")
            with gr.Column(scale=1):
                gr.Markdown("### 2 · Train")
                gr.Markdown(f"At least {MINIMUM_SAMPLES_PER_LABEL} images per sign; use 20+ for better results.")
            with gr.Column(scale=1):
                gr.Markdown("### 3 · Try it")
                gr.Markdown("Start live camera recognition after training.")

        with gr.Tabs():
            with gr.Tab("Live camera"):
                with gr.Row():
                    with gr.Column(scale=6):
                        camera_input = gr.Image(
                            label="Your camera · click access, then Record",
                            sources=["webcam"],
                            type="numpy",
                            streaming=True,
                            height=430,
                        )
                    with gr.Column(scale=5):
                        camera_output = gr.Image(
                            label="Recognition preview",
                            streaming=True,
                            interactive=False,
                            height=340,
                        )
                        prediction = gr.Textbox(
                            label="Detected sign",
                            value="Waiting for camera",
                            interactive=False,
                        )
                        status = gr.Textbox(
                            label="What's happening / next step",
                            value="Allow camera access, then click Record.",
                            lines=6,
                            interactive=False,
                        )
                        speech_enabled = gr.Checkbox(
                            label="Speak each recognized sign aloud",
                            value=False,
                        )
                        confidence = gr.Slider(
                            minimum=0.3, maximum=0.95, value=0.6, step=0.05,
                            label="Prediction confidence",
                        )
                        transcript = gr.Textbox(
                            label="Recognized text",
                            value="",
                            lines=3,
                            interactive=False,
                            placeholder="Recognized sign labels will appear here.",
                        )
                        clear_button = gr.Button("Clear text")
                        gr.Markdown(
                            "This tab recognizes trained static hand poses. Use Moving signs "
                            "lab for one-word signs with motion, or Sentence video lab for "
                            "experimental sentence clips. Neither mode translates unrestricted ISL."
                        )
                        recognition_state = gr.State(
                            {"candidate": None, "candidate_frames": 0, "last_committed": None}
                        )
                camera_input.stream(
                    process_frame,
                    inputs=[camera_input, confidence, speech_enabled, transcript, recognition_state],
                    outputs=[camera_output, prediction, status, transcript, recognition_state],
                    stream_every=0.2,
                    concurrency_limit=1,
                )
                clear_button.click(clear_transcript, outputs=transcript)

            with gr.Tab("Sentence video lab"):
                gr.Markdown(
                    "## Collect and test sentence clips\n"
                    "Record one complete sentence per clip and enter the exact transcript. "
                    "The local model uses two-hand landmarks only. It can classify only the "
                    "sentence transcripts you train; it does not generate arbitrary sentences "
                    "or understand full ISL grammar. Collect data from consenting signers."
                )
                with gr.Row():
                    with gr.Column(scale=6):
                        sentence_camera = gr.Image(
                            label="Camera for sentence clips",
                            sources=["webcam"],
                            type="numpy",
                            streaming=True,
                            height=360,
                        )
                    with gr.Column(scale=5):
                        sentence_text = gr.Textbox(
                            label="Exact spoken-language transcript",
                            placeholder="Type the sentence shown by the signer",
                            lines=2,
                            max_lines=3,
                        )
                        with gr.Row():
                            start_sentence_button = gr.Button(
                                "Start recording", variant="primary"
                            )
                            stop_sentence_button = gr.Button("Stop recording")
                            discard_sentence_button = gr.Button("Discard clip")
                        save_sentence_button = gr.Button("Save labeled sentence clip")
                        sentence_speech_enabled = gr.Checkbox(
                            label="Speak a confident prediction",
                            value=False,
                        )
                        test_sentence_button = gr.Button("Test recorded clip")
                        sentence_prediction = gr.Textbox(
                            label="Sentence prediction",
                            lines=3,
                            interactive=False,
                            placeholder="Stop a clip, then test it after training.",
                        )
                sentence_capture_status = gr.Textbox(
                    label="Recording status",
                    value="Allow camera access to start recording.",
                    interactive=False,
                )
                sentence_recording_state = gr.State(
                    {"recording": False, "frames": []}
                )
                sentence_camera.stream(
                    stream_sentence_frame,
                    inputs=[sentence_camera, sentence_recording_state],
                    outputs=[sentence_capture_status, sentence_recording_state],
                    stream_every=0.1,
                    concurrency_limit=1,
                )
                start_sentence_button.click(
                    start_sentence_recording,
                    outputs=[sentence_recording_state, sentence_capture_status],
                    concurrency_limit=1,
                )
                stop_sentence_button.click(
                    stop_sentence_recording,
                    inputs=[sentence_recording_state],
                    outputs=[sentence_capture_status, sentence_recording_state],
                    concurrency_limit=1,
                )
                discard_sentence_button.click(
                    discard_sentence_recording,
                    outputs=[sentence_recording_state, sentence_capture_status],
                    concurrency_limit=1,
                )
                test_sentence_button.click(
                    predict_sentence_clip,
                    inputs=[sentence_recording_state, sentence_speech_enabled],
                    outputs=sentence_prediction,
                    concurrency_limit=1,
                )

            with gr.Tab("Moving signs lab"):
                gr.Markdown(
                    "## Train signs that move\n"
                    "Record one moving sign per clip, such as a wave or a gesture with a "
                    "clear hand path. Reuse the exact same label for every example and vary "
                    "the signer, speed, and starting position when possible. This is separate "
                    "from both static-pose training and complete-sentence clips."
                )
                with gr.Row():
                    with gr.Column(scale=6):
                        moving_sign_camera = gr.Image(
                            label="Camera for moving-sign clips",
                            sources=["webcam"],
                            type="numpy",
                            streaming=True,
                            height=360,
                        )
                    with gr.Column(scale=5):
                        moving_sign_label = gr.Textbox(
                            label="Moving-sign label",
                            placeholder="wave",
                            info="Enter a short word or phrase; use the same label for every clip.",
                        )
                        with gr.Row():
                            start_moving_sign_button = gr.Button(
                                "Start recording", variant="primary"
                            )
                            stop_moving_sign_button = gr.Button("Stop recording")
                            discard_moving_sign_button = gr.Button("Discard clip")
                        save_moving_sign_button = gr.Button("Save moving-sign clip")
                        moving_sign_speech_enabled = gr.Checkbox(
                            label="Speak the predicted label",
                            value=False,
                        )
                        test_moving_sign_button = gr.Button("Test recorded clip")
                        moving_sign_prediction = gr.Textbox(
                            label="Moving-sign prediction",
                            lines=3,
                            interactive=False,
                            placeholder="Stop a clip, then test it after training.",
                        )
                moving_sign_capture_status = gr.Textbox(
                    label="Recording status",
                    value="Allow camera access to record a moving sign.",
                    interactive=False,
                )
                moving_sign_recording_state = gr.State(
                    {"recording": False, "frames": []}
                )
                moving_sign_camera.stream(
                    stream_moving_sign_frame,
                    inputs=[moving_sign_camera, moving_sign_recording_state],
                    outputs=[moving_sign_capture_status, moving_sign_recording_state],
                    stream_every=0.1,
                    concurrency_limit=1,
                )
                start_moving_sign_button.click(
                    start_moving_sign_recording,
                    outputs=[moving_sign_recording_state, moving_sign_capture_status],
                    concurrency_limit=1,
                )
                stop_moving_sign_button.click(
                    stop_moving_sign_recording,
                    inputs=[moving_sign_recording_state],
                    outputs=[moving_sign_capture_status, moving_sign_recording_state],
                    concurrency_limit=1,
                )
                discard_moving_sign_button.click(
                    discard_moving_sign_recording,
                    outputs=[moving_sign_recording_state, moving_sign_capture_status],
                    concurrency_limit=1,
                )
                test_moving_sign_button.click(
                    predict_moving_sign_clip,
                    inputs=[moving_sign_recording_state, moving_sign_speech_enabled],
                    outputs=moving_sign_prediction,
                    concurrency_limit=1,
                )

            with gr.Tab("Build your dataset"):
                gr.Markdown("## Add labeled sign examples")
                gr.Markdown(
                    "Choose a sign name, start the webcam in the Live camera tab, "
                    "show the hand sign clearly, and save a frame. Or upload hand photos. "
                    "Add several angles, distances, and lighting conditions."
                )
                sign_name = gr.Textbox(
                    label="Sign name",
                    placeholder="hello",
                    info="Letters, numbers, underscores, or hyphens. Example: thumbs_up",
                )
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Capture from webcam")
                        save_button = gr.Button("Save current camera frame", variant="primary")
                    with gr.Column():
                        upload_input = gr.Image(
                            label="Upload a clear hand photo",
                            sources=["upload"],
                            type="numpy",
                            height=220,
                        )
                        upload_button = gr.Button("Save uploaded photo")
                collection_status = gr.Textbox(
                    label="Capture feedback",
                    value="No sample captured in this session yet.",
                    interactive=False,
                )

            with gr.Tab("Training & progress"):
                gr.Markdown("## Dataset progress")
                dataset_status = gr.Markdown("Your private sign dataset will appear here.")
                sample_table = gr.Dataframe(
                    headers=["Sign", "Photos saved", "Minimum", "Progress"],
                    datatype=["str", "number", "number", "str"],
                    value=[],
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    refresh_button = gr.Button("Refresh sample counts")
                    train_button = gr.Button(
                        "Train gesture model",
                        variant="primary",
                        interactive=False,
                    )
                training_status = gr.Textbox(
                    label="Training result",
                    value=(
                        "Start by saving at least 20 clear hand photos for each of "
                        "two or more signs in Build your dataset."
                    ),
                    lines=3,
                    interactive=False,
                )
                gr.Markdown("## Moving-sign video model")
                gr.Markdown(
                    f"Use the Moving signs lab to record complete gesture clips. "
                    f"Training needs {MINIMUM_CLIPS_PER_MOVING_SIGN} clips for each of at "
                    "least two moving-sign labels. This model is separate from the static "
                    "pose model and sentence clip model."
                )
                moving_sign_dataset_status = gr.Markdown(
                    "Your private moving-sign clips will appear here."
                )
                moving_sign_sample_table = gr.Dataframe(
                    headers=["Moving sign", "Clips", "Minimum", "Progress"],
                    datatype=["str", "number", "number", "str"],
                    value=[],
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    refresh_moving_sign_button = gr.Button("Refresh moving-sign clips")
                    moving_sign_train_button = gr.Button(
                        "Train moving-sign model",
                        variant="primary",
                        interactive=False,
                    )
                moving_sign_training_status = gr.Textbox(
                    label="Moving-sign training result",
                    value=(
                        f"Collect {MINIMUM_CLIPS_PER_MOVING_SIGN} clips for each of at "
                        "least two moving signs."
                    ),
                    lines=3,
                    interactive=False,
                )
                gr.Markdown("## Experimental sentence clip model")
                gr.Markdown(
                    f"Use the Sentence video lab to record complete clips with exact transcripts. "
                    f"Training needs {MINIMUM_CLIPS_PER_SENTENCE} clips for each of at least two "
                    "sentence labels. The held-out validation score is only a local dataset check."
                )
                sentence_dataset_status = gr.Markdown(
                    "Your private sentence clips will appear here."
                )
                sentence_sample_table = gr.Dataframe(
                    headers=["Sentence transcript", "Clips", "Minimum", "Progress"],
                    datatype=["str", "number", "number", "str"],
                    value=[],
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    refresh_sentence_button = gr.Button("Refresh sentence clips")
                    sentence_train_button = gr.Button(
                        "Train sentence clip model",
                        variant="primary",
                        interactive=False,
                    )
                sentence_training_status = gr.Textbox(
                    label="Sentence model training result",
                    value=(
                        f"Collect {MINIMUM_CLIPS_PER_SENTENCE} clips for each of at "
                        "least two sentence labels."
                    ),
                    interactive=False,
                )
                export_button = gr.Button("Download my private workspace")
                export_file = gr.File(
                    label="Your private workspace download",
                    interactive=False,
                )
                gr.Markdown(
                    "The ZIP contains only this session's saved examples and trained models. "
                    "Do not include other people's signing videos without their consent."
                )

        save_outputs = [collection_status, sample_table, dataset_status, train_button]
        save_button.click(
            save_sample,
            inputs=[camera_input, sign_name],
            outputs=save_outputs,
            concurrency_limit=1,
        )
        upload_button.click(
            save_sample,
            inputs=[upload_input, sign_name],
            outputs=save_outputs,
            concurrency_limit=1,
        )
        refresh_button.click(
            refresh_dataset,
            outputs=[dataset_status, sample_table, train_button],
        )
        train_button.click(
            train_dashboard_model,
            outputs=[training_status, sample_table, dataset_status, train_button],
            concurrency_limit=1,
        )
        save_sentence_button.click(
            save_sentence_video,
            inputs=[sentence_recording_state, sentence_text],
            outputs=[
                sentence_capture_status,
                sentence_sample_table,
                sentence_dataset_status,
                sentence_train_button,
                sentence_recording_state,
            ],
            concurrency_limit=1,
        )
        refresh_sentence_button.click(
            refresh_sentence_dataset,
            outputs=[
                sentence_dataset_status,
                sentence_sample_table,
                sentence_train_button,
            ],
        )
        sentence_train_button.click(
            train_dashboard_sentence_model,
            outputs=[
                sentence_training_status,
                sentence_sample_table,
                sentence_dataset_status,
                sentence_train_button,
            ],
            concurrency_limit=1,
        )
        save_moving_sign_button.click(
            save_moving_sign_video,
            inputs=[moving_sign_recording_state, moving_sign_label],
            outputs=[
                moving_sign_capture_status,
                moving_sign_sample_table,
                moving_sign_dataset_status,
                moving_sign_train_button,
                moving_sign_recording_state,
            ],
            concurrency_limit=1,
        )
        refresh_moving_sign_button.click(
            refresh_moving_sign_dataset,
            outputs=[
                moving_sign_dataset_status,
                moving_sign_sample_table,
                moving_sign_train_button,
            ],
        )
        moving_sign_train_button.click(
            train_dashboard_moving_sign_model,
            outputs=[
                moving_sign_training_status,
                moving_sign_sample_table,
                moving_sign_dataset_status,
                moving_sign_train_button,
            ],
            concurrency_limit=1,
        )
        export_button.click(
            export_workspace,
            outputs=export_file,
            concurrency_limit=1,
        )
        dashboard.load(
            refresh_workspace,
            outputs=[
                dataset_status,
                sample_table,
                train_button,
                moving_sign_dataset_status,
                moving_sign_sample_table,
                moving_sign_train_button,
                sentence_dataset_status,
                sentence_sample_table,
                sentence_train_button,
            ],
            show_progress="hidden",
        )
        dashboard.unload(cleanup_workspace)

    return dashboard


def launch():
    build_dashboard().launch(
        theme=gr.themes.Soft(),
        css=DASHBOARD_CSS,
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        max_threads=4,
        max_file_size="10mb",
    )


def launch_public_demo():
    port = int(os.environ.get("PORT", "7860"))
    build_read_only_dashboard().launch(
        theme=gr.themes.Soft(),
        css=DASHBOARD_CSS,
        server_name="0.0.0.0",
        server_port=port,
    )


if __name__ == "__main__":
    launch()
