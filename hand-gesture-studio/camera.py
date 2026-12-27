import cv2


def open_camera(index=0):
    """Open and verify a webcam, trying Windows backends before OpenCV default."""
    backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)
    for backend in backends:
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            success, _ = camera.read()
            if success:
                return camera
        camera.release()

    raise RuntimeError(
        f"Could not read from camera {index}. Check Windows camera permissions, "
        "close other apps using the camera, or try another --camera index."
    )
