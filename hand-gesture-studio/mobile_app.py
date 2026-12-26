import json
import os
import threading

import cv2
import gradio as gr
import h5py
import numpy as np

from hand_detection import HandDetector


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT_DIR, "model", "gesture_model.h5")
LABELS_PATH = os.path.join(ROOT_DIR, "model", "labels.txt")

_runtime = None
_runtime_error = None
_runtime_lock = threading.Lock()


class GestureClassifier:
    def __init__(self, layers):
        self.layers = layers

    @classmethod
    def load(cls, model_path, labels):
        with h5py.File(model_path, "r") as model_file:
            model_config = json.loads(model_file.attrs["model_config"])
            dense_layers = [
                layer["config"]
                for layer in model_config["config"]["layers"]
                if layer["class_name"] == "Dense"
            ]
            if len(dense_layers) < 2:
                raise RuntimeError("The saved gesture model has an unsupported layout.")

            layers = []
            weights_group = model_file["model_weights"]
            for index, layer_config in enumerate(dense_layers):
                activation = layer_config.get("activation")
                expected_activation = (
                    "softmax" if index == len(dense_layers) - 1 else "relu"
                )
                if activation != expected_activation:
                    raise RuntimeError(
                        "The saved gesture model uses an unsupported layer activation."
                    )

                layer_name = layer_config["name"]
                layer_weights = weights_group[layer_name]
                datasets = {}

                def find_weights(name, item):
                    if isinstance(item, h5py.Dataset) and name.rsplit("/", 1)[-1] in {
                        "kernel",
                        "bias",
                    }:
                        datasets[name.rsplit("/", 1)[-1]] = np.asarray(
                            item, dtype=np.float32
                        )

                layer_weights.visititems(find_weights)
                if set(datasets) != {"kernel", "bias"}:
                    raise RuntimeError(
                        f"The saved gesture model weights are incomplete for {layer_name}."
                    )
                kernel, bias = datasets["kernel"], datasets["bias"]
                if kernel.ndim != 2 or bias.shape != (kernel.shape[1],):
                    raise RuntimeError(
                        f"The saved gesture model weights are invalid for {layer_name}."
                    )
                if layers and layers[-1][0].shape[1] != kernel.shape[0]:
                    raise RuntimeError("The saved gesture model layer sizes do not match.")
                layers.append((kernel, bias, activation))

        if layers[0][0].shape[0] != 63 or layers[-1][0].shape[1] != len(labels):
            raise RuntimeError(
                "The saved gesture model does not match its hand features or labels."
            )
        return cls(layers)

    def predict(self, features):
        values = np.asarray(features, dtype=np.float32).reshape(1, -1)
        for kernel, bias, activation in self.layers:
            values = values @ kernel + bias
            if activation == "relu":
                values = np.maximum(values, 0)
            else:
                values = np.exp(values - np.max(values, axis=1, keepdims=True))
                values /= np.sum(values, axis=1, keepdims=True)
        return values[0]


def load_runtime():
    if not os.path.isfile(MODEL_PATH) or os.path.getsize(MODEL_PATH) == 0:
        raise RuntimeError("The trained gesture model file is missing or empty.")
    if not os.path.isfile(LABELS_PATH):
        raise RuntimeError("The trained model's labels file is missing.")

    with open(LABELS_PATH, "r", encoding="utf-8") as labels_file:
        labels = [line.strip() for line in labels_file if line.strip()]
    if not labels:
        raise RuntimeError("The trained model's labels file is empty.")

    classifier = GestureClassifier.load(MODEL_PATH, labels)
    detector = HandDetector()
    return classifier, labels, detector


def process_camera_frame(frame, confidence_threshold, transcript, state):
    global _runtime, _runtime_error

    state = state or {"candidate": None, "candidate_frames": 0, "last_committed": None}
    transcript = transcript or ""
    if frame is None:
        return None, "Waiting for camera", "Allow camera access, then click Record.", transcript, state

    image = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 1)
    with _runtime_lock:
        if _runtime_error:
            return frame, "Model setup needed", _runtime_error, transcript, state
        if _runtime is None:
            try:
                _runtime = load_runtime()
            except (RuntimeError, OSError, ValueError, KeyError) as error:
                _runtime_error = (
                    "The trained model could not be loaded. Please contact the app owner.\n\n"
                    f"Details: {error}"
                )
                return frame, "Model setup needed", _runtime_error, transcript, state

        classifier, labels, detector = _runtime
        try:
            result = detector.detect(image)
            detector.draw_hands(image, result.hand_landmarks)
            features = detector.features_from_result(result)
            prediction = "Show your hand"
            status_message = (
                "I can't see a hand yet. Hold one hand fully in view with good lighting."
            )

            if features is not None:
                probabilities = classifier.predict(features)
                index = int(np.argmax(probabilities))
                confidence = float(probabilities[index])
                if confidence >= confidence_threshold:
                    candidate = labels[index]
                    if state["candidate"] == candidate:
                        state["candidate_frames"] += 1
                    else:
                        state["candidate"] = candidate
                        state["candidate_frames"] = 1

                    if state["candidate_frames"] >= 3:
                        prediction = f"{candidate} ({confidence:.0%})"
                        status_message = "Sign recognized."
                        if state["last_committed"] != candidate:
                            transcript = f"{transcript} {candidate}".strip()[-500:]
                            state["last_committed"] = candidate
                    else:
                        prediction = f"Hold still… {candidate} ({confidence:.0%})"
                        status_message = "Hold the sign steady for a moment."
                else:
                    prediction = f"Not sure ({confidence:.0%})"
                    status_message = (
                        "Try better lighting and keep your hand fully visible."
                    )
                    state.update(
                        candidate=None, candidate_frames=0, last_committed=None
                    )
            else:
                state.update(candidate=None, candidate_frames=0, last_committed=None)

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
                state,
            )
        except (RuntimeError, ValueError, OSError, AttributeError, IndexError, cv2.error) as error:
            return (
                frame,
                "Recognition error",
                f"Could not process this camera frame: {error}",
                transcript,
                state,
            )


def build_mobile_demo():
    with gr.Blocks(title="Hand Gesture Studio") as app:
        gr.Markdown("# Hand Gesture Studio\nTry the trained signs with your camera.")
        gr.Markdown(
            "This is a read-only demo. Camera frames are processed for recognition; "
            "there are no dataset uploads or model-training controls."
        )
        with gr.Row():
            with gr.Column():
                camera = gr.Image(
                    label="Camera · allow access, then click Record",
                    sources=["webcam"],
                    type="numpy",
                    streaming=True,
                    height=420,
                )
            with gr.Column():
                preview = gr.Image(
                    label="Recognition preview",
                    streaming=True,
                    interactive=False,
                    height=320,
                )
                prediction = gr.Textbox(
                    label="Detected sign", value="Waiting for camera", interactive=False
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
                    lines=2,
                    interactive=False,
                    placeholder="Recognized sign labels appear here.",
                )
                clear_button = gr.Button("Clear text")
                state = gr.State(
                    {"candidate": None, "candidate_frames": 0, "last_committed": None}
                )
        camera.stream(
            process_camera_frame,
            inputs=[camera, confidence, transcript, state],
            outputs=[preview, prediction, status, transcript, state],
            stream_every=0.2,
            concurrency_limit=1,
        )
        clear_button.click(lambda: "", outputs=transcript)
    return app


def launch():
    build_mobile_demo().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "10000")),
    )


if __name__ == "__main__":
    launch()
