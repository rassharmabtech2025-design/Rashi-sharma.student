# Hand Gesture Studio

This project includes a read-only, mobile-friendly Gradio demo for the trained
static hand-gesture classifier. The hosted entry point (`mobile_app.py`) loads
the existing Keras `.h5` weights with NumPy and does not need TensorFlow at
runtime.

## Deploy on Render

1. Upload the app files into `hand-gesture-studio/` in a **public GitHub
   repository**, and put `render.yaml` at the repository root. The Blueprint
   configures the free Python web service to run from the app folder.
2. In Render, choose **New → Blueprint**, connect that GitHub repository, and
   apply the Blueprint.
3. Wait for the first deploy to finish. Render will show the public
   `https://<service-name>.onrender.com` URL. Open it in Android Chrome and
   allow camera access.
4. Share that HTTPS URL with others. On Render's free plan, an idle service
   sleeps and may take about a minute to wake for the next visitor.

Render's free web service has 512 MB of RAM. The lightweight demo avoids
TensorFlow, but if Render reports out-of-memory restarts, select a larger
compute plan in the Render dashboard.

Upload these files into `hand-gesture-studio/`:

- `.python-version`
- `README.md`
- `mobile_app.py`
- `hand_detection.py`
- `requirements-mobile.txt`

Also upload these files, preserving the `model/` folder:

- `model/gesture_model.h5`
- `model/labels.txt`
- `model/hand_landmarker.task`

Upload `render.yaml` to the repository root, alongside the existing site files.

Do **not** upload `dataset/`; the captured training photos are not required
for recognition. A public GitHub repository makes its source and model files
public as well.

The hosted demo only recognizes the signs saved in the trained model. It does
not offer dataset uploads or model-training controls.
