import cv2


def open_camera(index: int = 0, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """Open and configure the laptop camera.

    Args:
        index: Camera index (0 is default webcam).
        width: Desired capture width.
        height: Desired capture height.

    Returns:
        A configured cv2.VideoCapture instance.
    """
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def read_frame(cap: cv2.VideoCapture):
    ok, frame = cap.read()
    return ok, frame