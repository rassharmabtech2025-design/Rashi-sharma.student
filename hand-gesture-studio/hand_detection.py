import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandDetector:
    def __init__(self, max_hands=1, detection_confidence=0.7, model_path=None):
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), "model", "hand_landmarker.task")
        if not os.path.isfile(model_path):
            raise RuntimeError(f"Hand landmarker model not found: {model_path}")

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    def detect(self, frame):
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        )
        return self.landmarker.detect(mp_image)

    def find_hands(self, frame, draw=True):
        result = self.detect(frame)
        if draw:
            self.draw_hands(frame, result.hand_landmarks)
        return frame, result

    def extract_features(self, frame):
        result = self.detect(frame)
        return self.features_from_result(result)

    def features_from_result(self, result):
        if not result.hand_landmarks:
            return None

        points = np.array(
            [[point.x, point.y, point.z] for point in result.hand_landmarks[0]],
            dtype=np.float32,
        )
        points -= points[0]
        scale = np.max(np.linalg.norm(points[:, :2], axis=1))
        if scale > 0:
            points /= scale
        return points.flatten()

    def sentence_features_from_result(self, result):
        features = np.zeros(128, dtype=np.float32)
        used_slots = set()

        for index, hand in enumerate(result.hand_landmarks[:2]):
            handedness = ""
            if index < len(result.handedness) and result.handedness[index]:
                handedness = result.handedness[index][0].category_name.lower()

            if handedness == "left":
                slot = 0
            elif handedness == "right":
                slot = 1
            else:
                slot = next((candidate for candidate in (0, 1) if candidate not in used_slots), None)

            if slot is None or slot in used_slots:
                continue

            points = np.array(
                [[point.x, point.y, point.z] for point in hand],
                dtype=np.float32,
            )
            start = slot * 63
            features[start:start + 63] = points.flatten()
            features[126 + slot] = 1.0
            used_slots.add(slot)

        return features

    def draw_hands(self, frame, hands):
        height, width = frame.shape[:2]
        for hand in hands:
            points = [(int(point.x * width), int(point.y * height)) for point in hand]
            for start, end in self.connections:
                cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
            for point in points:
                cv2.circle(frame, point, 4, (255, 0, 0), -1)

    def close(self):
        self.landmarker.close()