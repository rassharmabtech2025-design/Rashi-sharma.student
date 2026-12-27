import argparse
import os

import cv2
import numpy as np

from camera import open_camera
from hand_detection import HandDetector
from lightweight_classifier import PrototypeClassifier
from text_to_speech import speak


def load_labels(labels_path):
    with open(labels_path, "r", encoding="utf-8") as labels_file:
        return [line.strip() for line in labels_file if line.strip()]


def predict(model_path="model/gesture_model.npz",
            labels_path="model/gesture_model_labels.txt",
            camera_index=0, speak_predictions=False):
    if not os.path.isfile(model_path):
        raise RuntimeError(f"Model not found: {model_path}. Run train_model.py first.")

    if model_path.lower().endswith(".npz"):
        model, labels = PrototypeClassifier.load(model_path)
        if os.path.isfile(labels_path) and load_labels(labels_path) != labels:
            raise RuntimeError("The model and labels file do not match.")

        def predict_probabilities(features):
            return model.predict(features.reshape(1, -1))[0]
    else:
        if not os.path.isfile(labels_path):
            raise RuntimeError(f"Labels not found: {labels_path}. Run train_model.py first.")
        from mobile_app import GestureClassifier

        labels = load_labels(labels_path)
        model = GestureClassifier.load(model_path, labels)

        def predict_probabilities(features):
            return model.predict(features)

    camera = open_camera(camera_index)
    detector = None
    try:
        detector = HandDetector()
        last_prediction = None
        while True:
            success, frame = camera.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            result = detector.detect(frame)
            detector.draw_hands(frame, result.hand_landmarks)
            features = detector.features_from_result(result)
            prediction_text = "Show your hand"

            if features is not None:
                probabilities = predict_probabilities(features)
                index = int(np.argmax(probabilities))
                confidence = float(probabilities[index])
                if confidence >= 0.6:
                    prediction_text = f"{labels[index]} ({confidence:.0%})"
                    if speak_predictions and labels[index] != last_prediction:
                        speak(labels[index])
                        last_prediction = labels[index]

            cv2.putText(frame, prediction_text, (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Hand Gesture Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if detector is not None:
            detector.close()


def main():
    parser = argparse.ArgumentParser(description="Run hand gesture recognition")
    parser.add_argument("--model", default="model/gesture_model.npz")
    parser.add_argument("--labels", default="model/gesture_model_labels.txt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--speak", action="store_true")
    args = parser.parse_args()
    predict(args.model, args.labels, args.camera, args.speak)


if __name__ == "__main__":
    main()