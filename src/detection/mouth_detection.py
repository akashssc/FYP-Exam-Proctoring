import os
import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class MouthMonitor:
    """
    Mouth movement detection using MediaPipe Face Landmarker (Tasks API).

    - Detects mouth opening and width from lip landmarks.
    - Uses lower thresholds and short history to be more sensitive.
    """

    def __init__(self, config):
        self.mouth_threshold = config["detection"]["mouth"]["movement_threshold"]
        self.mouth_movement_count = 0
        self.last_mouth_time = None
        self.alert_logger = None  # Will be set externally

        # Prepare MediaPipe Face Landmarker
        BaseOptions = python.BaseOptions
        FaceLandmarkerOptions = vision.FaceLandmarkerOptions
        FaceLandmarker = vision.FaceLandmarker
        RunningMode = vision.RunningMode

        self.fps = float(config["video"].get("fps", 30))
        self.timestamp_ms = 0

        model_path = os.path.join("models", "face_landmarker.task")
        if not os.path.exists(model_path):
            print(
                "Warning: models/face_landmarker.task not found. "
                "Mouth monitoring will use fallback defaults."
            )
            self.landmarker = None
            return

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)

    def set_alert_logger(self, alert_logger):
        self.alert_logger = alert_logger

    def monitor_mouth(self, frame):
        """Return True if mouth movement is detected."""
        if self.landmarker is None:
            # Model not available; no mouth detection
            return False

        # Process frame with MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        self.timestamp_ms += int(1000.0 / self.fps)
        result = self.landmarker.detect_for_video(mp_image, self.timestamp_ms)
        if not result.face_landmarks:
            return False

        face_landmarks = result.face_landmarks[0]
        frame_h, frame_w = frame.shape[:2]

        def norm_xy(idx):
            lmk = face_landmarks[idx]
            return np.array([lmk.x * frame_w, lmk.y * frame_h])

        # Key mouth landmarks (compatible with 468-point topology)
        upper_inner = norm_xy(13)
        lower_inner = norm_xy(14)
        right_corner = norm_xy(78)
        left_corner = norm_xy(306)

        # Openness and width (normalized w.r.t. face size)
        mouth_open = np.linalg.norm(lower_inner - upper_inner) / frame_h
        mouth_width = np.linalg.norm(left_corner - right_corner) / frame_w

        # More sensitive thresholds than before
        open_threshold = 0.02  # was ~0.03
        width_threshold = 0.15  # was ~0.2

        moving = mouth_open > open_threshold or mouth_width > width_threshold

        if moving:
            self.mouth_movement_count += 1
            if (
                self.mouth_movement_count >= max(1, self.mouth_threshold - 1)
                and self.alert_logger
            ):
                self.alert_logger.log_alert(
                    "MOUTH_MOVEMENT",
                    "Frequent mouth movement detected (possible talking)",
                )
                # Keep some history but avoid spamming
                self.mouth_movement_count = max(0, self.mouth_movement_count - 2)
            return True
        else:
            self.mouth_movement_count = max(0, self.mouth_movement_count - 1)
            return False