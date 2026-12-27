import argparse
import os
import re
import time

import cv2

from camera import open_camera
from hand_detection import HandDetector
from sentence_model import CAPTURE_FPS, save_moving_sign_clip


def collect(gesture, output_dir, camera_index):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", gesture):
        raise ValueError("Static sign labels can use letters, numbers, underscores, and hyphens.")
    camera = open_camera(camera_index)
    detector = None
    try:
        detector = HandDetector()
        gesture_dir = os.path.join(output_dir, gesture)
        os.makedirs(gesture_dir, exist_ok=True)

        print(f"Collecting '{gesture}' images. Press C to capture, Q to quit.")
        while True:
            success, frame = camera.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            frame, _ = detector.find_hands(frame)
            cv2.putText(frame, f"Gesture: {gesture}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Collect Hand Gesture Data", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("c"):
                count = sum(
                    name.lower().endswith((".jpg", ".jpeg", ".png"))
                    for name in os.listdir(gesture_dir)
                )
                path = os.path.join(gesture_dir, f"{gesture}_{count:05d}.jpg")
                cv2.imwrite(path, frame)
                print(f"Saved {path}")
            elif key == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if detector is not None:
            detector.close()


def collect_moving_sign(sign, output_dir, camera_index):
    sign = " ".join(sign.split()) if isinstance(sign, str) else ""
    if not sign or len(sign) > 40:
        raise ValueError("Moving-sign labels must be between 1 and 40 characters.")

    camera = open_camera(camera_index)
    detector = None
    frames = []
    recording = False
    last_frame_at = 0.0
    max_frames = 60
    try:
        detector = HandDetector(max_hands=2, detection_confidence=0.5)
        print(
            f"Collecting moving sign '{sign}'. Press C to start/stop and save, "
            "Q to quit."
        )
        while True:
            success, frame = camera.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            raw_frame = frame.copy()
            result = detector.detect(frame)
            detector.draw_hands(frame, result.hand_landmarks)
            if recording:
                now = time.monotonic()
                if now - last_frame_at >= 1 / CAPTURE_FPS:
                    resized = cv2.resize(raw_frame, (320, 240))
                    frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
                    last_frame_at = now
                cv2.putText(
                    frame,
                    f"Recording {len(frames)}/{max_frames}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            cv2.putText(
                frame,
                f"Moving sign: {sign}  |  C start/stop  Q quit",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Collect Moving Sign Clips", frame)
            key = cv2.waitKey(1) & 0xFF

            if recording and len(frames) >= max_frames:
                recording = False
                _save_moving_sign_clip(frames, sign, output_dir)
                frames = []
            elif key == ord("c"):
                if recording:
                    recording = False
                    _save_moving_sign_clip(frames, sign, output_dir)
                    frames = []
                else:
                    recording = True
                    frames = []
                    last_frame_at = 0.0
                    print("Recording started. Perform the complete moving sign.")
            elif key == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if detector is not None:
            detector.close()


def _save_moving_sign_clip(frames, sign, output_dir):
    if len(frames) < 2:
        print("Clip discarded: capture at least two frames.")
        return
    video_path = save_moving_sign_clip(
        frames,
        sign,
        dataset_dir=output_dir,
    )
    print(f"Saved moving-sign clip: {video_path}")


def main():
    parser = argparse.ArgumentParser(description="Collect static or moving hand signs")
    parser.add_argument(
        "gesture",
        nargs="?",
        help="Gesture folder name, for example hello",
    )
    parser.add_argument("--output", default="dataset")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--moving",
        action="store_true",
        help="Record short video clips for a moving sign instead of still photos",
    )
    args = parser.parse_args()
    gesture = args.gesture
    if gesture is None:
        try:
            gesture = input("Enter a gesture name (for example, hello): ").strip()
        except EOFError:
            parser.error("provide a gesture name as an argument")
    if not gesture.strip():
        parser.error("gesture name cannot be empty")

    try:
        if args.moving:
            collect_moving_sign(
                gesture,
                os.path.join(args.output, "moving_signs"),
                args.camera,
            )
        else:
            collect(gesture, args.output, args.camera)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()