# Hand Gesture Studio

Hand Gesture Studio is a mobile-friendly Gradio dashboard for collecting static
hand-sign photos, training a personal classifier, and trying live recognition.
It also includes a moving-sign video lab and an experimental sentence-video
lab. Moving signs are word-level gestures that change over time; they have a
separate dataset and model from static poses and complete sentence clips.

## Deploy on Render

1. Keep the app files in `hand-gesture-studio/` and `render.yaml` at the
   repository root.
2. In Render, choose **New → Blueprint**, connect the GitHub repository, and
   apply the Blueprint.
3. Wait for the deploy to finish, then open the HTTPS service URL on a phone or
   computer and allow camera access.

The Blueprint uses Render's free web-service plan and starts `dashboard.py`.
Free services can sleep when idle and may take time to wake up. This project
uses lightweight NumPy landmark-prototype classifiers instead of TensorFlow to
reduce training memory. Static training needs at least 20 usable photos for
each of two or more signs. Moving-sign and sentence training each need at least
8 clips for each of two or more labels. Training is serialized so only one
visitor trains at a time; Render free-plan CPU or time limits may make larger
video datasets slow.

## Privacy and workspace behavior

- Each Gradio browser session gets a separate, opaque workspace for its photos,
  video clips, and model files. One visitor's dashboard does not show another
  visitor's workspace.
- Camera images and clips are sent to the hosted service for hand-landmark
  extraction and training. Do not record people without their consent.
- Workspaces are temporary. They are deleted when the browser session unloads
  or the hosted service restarts; they are not accounts or persistent cloud
  storage. Use **Download my private workspace** before leaving to keep your
  dataset and trained files.
- The service allows up to 10 active workspaces, with a 50 MB limit per
  workspace, 12 static labels (200 photos each), 12 moving-sign labels (40
  clips each), and 8 sentence labels (40 clips each). Only one video recording
  buffer is accepted at a time to limit memory use.
- Session isolation protects normal visitors from seeing each other's files;
  it is not user authentication, encrypted storage, or a guarantee against
  access by the hosting provider.

The lightweight classifier compares normalized hand-landmark features with
per-label prototypes. Its similarity score is approximate, not a calibrated
probability, and may be less accurate than the original neural-network model.
Moving-sign recognition and the sentence-video classifier test a recorded clip
after it stops; they only classify labels included in that model's training
clips. Sentence-video recognition is experimental. Neither video model
translates unrestricted Indian Sign Language (ISL) or understands full ISL
grammar.

## Collecting clips from a desktop

The web dashboard records clips from a phone or computer browser. For local
webcam capture, run `python collect_data.py wave --moving`; press **C** to
start/stop and save a clip, and **Q** to quit. Use the same label for repeated
examples. Without `--moving`, the collector keeps its static-photo behavior.

## Model files

The `model/` directory contains the public demo's existing static model,
hand-landmarker asset, and labels. It can be used as a starting demo before a
visitor trains a personal model. The personal models created in hosted
sessions are not written back to these shared repository files.

Do not upload captured `dataset/` photos or videos to a public repository.
