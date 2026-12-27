import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import dashboard


class DashboardMessageTests(unittest.TestCase):
    def test_public_demo_exposes_only_read_only_recognition_actions(self):
        config = dashboard.build_read_only_dashboard().get_config_file()

        self.assertEqual(
            {event.get("api_name") for event in config["dependencies"]},
            {"process_frame", "clear_transcript", "cleanup_workspace"},
        )
        config_text = str(config)
        self.assertNotIn("Build your dataset", config_text)
        self.assertNotIn("Train gesture model", config_text)
        self.assertNotIn("Save current camera frame", config_text)

    def test_training_dashboard_exposes_private_static_and_sentence_workflows(self):
        config_text = str(dashboard.build_dashboard().get_config_file())

        self.assertIn("save_sample", config_text)
        self.assertIn("train_dashboard_model", config_text)
        self.assertIn("save_sentence_video", config_text)
        self.assertIn("train_dashboard_sentence_model", config_text)
        self.assertIn("save_moving_sign_video", config_text)
        self.assertIn("train_dashboard_moving_sign_model", config_text)
        self.assertIn("Moving signs lab", config_text)
        self.assertIn("Download my private workspace", config_text)
        self.assertIn("temporary dataset and models", config_text)

    def test_missing_model_shows_actionable_dashboard_message(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset_dir = os.path.join(directory, "dataset")
            label_dir = os.path.join(dataset_dir, "hello")
            os.makedirs(label_dir)
            for index in range(2):
                with open(os.path.join(label_dir, f"hello-{index}.jpg"), "wb"):
                    pass

            with (
                patch.object(dashboard, "MODEL_PATH", os.path.join(directory, "missing.h5")),
                patch.object(dashboard, "DATASET_DIR", dataset_dir),
                patch.object(dashboard, "_engines", {}),
                patch.object(dashboard, "_engine_errors", {}),
            ):
                _, title, message, _, _ = dashboard.process_frame(
                    np.zeros((20, 20, 3), dtype=np.uint8),
                    0.6,
                    False,
                    "",
                    None,
                )

            self.assertEqual(title, "Model setup needed")
            self.assertIn("Next steps:", message)
            self.assertIn("Build your dataset", message)
            self.assertIn("Training & progress", message)
            self.assertIn("hello: 2", message)

    def test_cached_missing_model_error_clears_when_model_files_appear(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = os.path.join(directory, "gesture_model.h5")
            labels_path = os.path.join(directory, "labels.txt")
            detector = SimpleNamespace(
                detect=lambda _frame: SimpleNamespace(hand_landmarks=[]),
                draw_hands=lambda _frame, _hands: None,
                features_from_result=lambda _result: None,
            )
            initial_state = {
                "candidate": None,
                "candidate_frames": 0,
                "last_committed": None,
            }

            with (
                patch.object(dashboard, "MODEL_PATH", model_path),
                patch.object(dashboard, "LABELS_PATH", labels_path),
                patch.object(dashboard, "DATASET_DIR", os.path.join(directory, "dataset")),
                patch.object(dashboard, "SESSION_MODEL_PATH", os.path.join(directory, "gesture_model.npz")),
                patch.object(dashboard, "_engines", {}),
                patch.object(dashboard, "_engine_errors", {}),
            ):
                frame = np.zeros((20, 20, 3), dtype=np.uint8)
                _, first_title, _, _, _ = dashboard.process_frame(
                    frame, 0.6, False, "", initial_state.copy()
                )
                self.assertEqual(first_title, "Model setup needed")

                with open(model_path, "wb") as model_file:
                    model_file.write(b"trained model")
                with open(labels_path, "w", encoding="utf-8") as labels_file:
                    labels_file.write("hello")

                with (
                    patch.object(
                        dashboard,
                        "load_engine",
                        return_value=(object(), ["hello"]),
                    ),
                    patch.object(
                        dashboard,
                        "_get_hand_detector",
                        return_value=detector,
                    ),
                ):
                    _, title, status, _, _ = dashboard.process_frame(
                        frame, 0.6, False, "", initial_state.copy()
                    )

                self.assertEqual(title, "Show your hand")
                self.assertIn("Hold one hand fully in view", status)

    def test_browser_workspaces_do_not_share_samples_or_model_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            request_a = SimpleNamespace(session_hash="browser-a")
            request_b = SimpleNamespace(session_hash="browser-b")
            with patch.object(dashboard, "SESSION_ROOT", directory):
                workspace_a = dashboard.workspace_paths(request_a)
                workspace_b = dashboard.workspace_paths(request_b)
                label_dir = os.path.join(workspace_a["dataset"], "hello")
                os.makedirs(label_dir)
                with open(os.path.join(label_dir, "sample.jpg"), "wb"):
                    pass
                os.makedirs(workspace_b["root"])

                self.assertEqual(dashboard.dataset_sample_counts(request_a), {"hello": 1})
                self.assertEqual(dashboard.dataset_sample_counts(request_b), {})
                self.assertNotEqual(workspace_a["model"], workspace_b["model"])
                self.assertNotEqual(workspace_a["sentences"], workspace_b["sentences"])

                dashboard.cleanup_workspace(request_a)
                self.assertFalse(os.path.exists(workspace_a["root"]))
                self.assertTrue(os.path.isdir(workspace_b["root"]))

    def test_hosted_workspace_fails_closed_without_a_browser_session(self):
        with patch.dict(os.environ, {"PORT": "10000"}):
            with self.assertRaisesRegex(RuntimeError, "private browser session"):
                dashboard.workspace_paths()
            with self.assertRaisesRegex(RuntimeError, "private browser session"):
                dashboard.workspace_paths(SimpleNamespace(session_hash=None))

    def test_workspace_capacity_is_bounded_for_the_free_host(self):
        with tempfile.TemporaryDirectory() as directory:
            request_a = SimpleNamespace(session_hash="capacity-a")
            request_b = SimpleNamespace(session_hash="capacity-b")
            with (
                patch.object(dashboard, "SESSION_ROOT", directory),
                patch.object(dashboard, "MAX_ACTIVE_WORKSPACES", 1),
            ):
                workspace_a = dashboard.workspace_paths(request_a)
                workspace_b = dashboard.workspace_paths(request_b)

                self.assertTrue(dashboard._claim_workspace(request_a, workspace_a))
                self.assertTrue(dashboard._claim_workspace(request_a, workspace_a))
                self.assertFalse(dashboard._claim_workspace(request_b, workspace_b))
                dashboard.cleanup_workspace(request_a)

    def test_saving_and_exporting_stays_inside_the_requesting_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            request_a = SimpleNamespace(session_hash="browser-a")
            request_b = SimpleNamespace(session_hash="browser-b")
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            with (
                patch.object(dashboard, "SESSION_ROOT", directory),
                patch.object(dashboard, "capture_contains_hand", return_value=True),
            ):
                status, _, _, _ = dashboard.save_sample(frame, "hello", request_a)
                self.assertIn("saved", status.lower())
                workspace_a = dashboard.workspace_paths(request_a)
                workspace_b = dashboard.workspace_paths(request_b)
                self.assertEqual(dashboard.dataset_sample_counts(request_a), {"hello": 1})
                self.assertEqual(dashboard.dataset_sample_counts(request_b), {})

                os.makedirs(workspace_b["dataset"], exist_ok=True)
                with open(os.path.join(workspace_b["dataset"], "private.txt"), "w") as file:
                    file.write("not for browser A")
                export_path = dashboard.export_workspace(request_a)
                with ZipFile(export_path) as archive:
                    entries = archive.namelist()

                self.assertTrue(
                    any(name.startswith("dataset/signs/hello/") for name in entries)
                )
                self.assertFalse(any("private.txt" in name for name in entries))

                dashboard.cleanup_workspace(request_a)
                dashboard.cleanup_workspace(request_b)

    def test_sentence_clip_save_uses_the_requesting_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            request_a = SimpleNamespace(session_hash="sentence-a")
            request_b = SimpleNamespace(session_hash="sentence-b")
            frames = [
                np.full((32, 32, 3), value, dtype=np.uint8)
                for value in (0, 100, 200)
            ]
            with patch.object(dashboard, "SESSION_ROOT", directory):
                result = dashboard.save_sentence_video(
                    {"recording": False, "frames": frames},
                    "hello world",
                    request_a,
                )

                self.assertIn("Saved", result[0])
                self.assertEqual(
                    dashboard.sentence_clip_counts(
                        dashboard.workspace_paths(request_a)["sentences"]
                    ),
                    {"hello world": 1},
                )
                self.assertEqual(
                    dashboard.sentence_clip_counts(
                        dashboard.workspace_paths(request_b)["sentences"]
                    ),
                    {},
                )
                dashboard.cleanup_workspace(request_a)
                dashboard.cleanup_workspace(request_b)

    def test_moving_sign_clip_save_uses_a_separate_private_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            request_a = SimpleNamespace(session_hash="moving-a")
            request_b = SimpleNamespace(session_hash="moving-b")
            frames = [
                np.full((32, 32, 3), value, dtype=np.uint8)
                for value in (0, 100, 200)
            ]
            with patch.object(dashboard, "SESSION_ROOT", directory):
                result = dashboard.save_moving_sign_video(
                    {"recording": False, "frames": frames},
                    "wave",
                    request_a,
                )

                self.assertIn("moving sign", result[0])
                self.assertEqual(
                    dashboard.moving_sign_clip_counts(
                        dashboard.workspace_paths(request_a)["moving_signs"]
                    ),
                    {"wave": 1},
                )
                self.assertEqual(
                    dashboard.moving_sign_clip_counts(
                        dashboard.workspace_paths(request_b)["moving_signs"]
                    ),
                    {},
                )
                self.assertNotEqual(
                    dashboard.workspace_paths(request_a)["moving_sign_model"],
                    dashboard.workspace_paths(request_b)["moving_sign_model"],
                )
                dashboard.cleanup_workspace(request_a)
                dashboard.cleanup_workspace(request_b)

    def test_only_one_browser_can_hold_the_sentence_recording_buffer(self):
        request_a = SimpleNamespace(session_hash="recorder-a")
        request_b = SimpleNamespace(session_hash="recorder-b")
        try:
            first_state, _ = dashboard.start_sentence_recording(request_a)
            second_state, second_message = dashboard.start_sentence_recording(request_b)

            self.assertTrue(first_state["recording"])
            self.assertFalse(second_state["recording"])
            self.assertIn("Another visitor", second_message)

            dashboard.stop_sentence_recording(first_state, request_a)
            dashboard.cleanup_workspace(request_a)
            next_state, _ = dashboard.start_sentence_recording(request_b)
            self.assertTrue(next_state["recording"])
        finally:
            dashboard.cleanup_workspace(request_a)
            dashboard.cleanup_workspace(request_b)


if __name__ == "__main__":
    unittest.main()
