from datetime import datetime
import os
import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class EyeTracker:
    """
    Eye tracking using MediaPipe Face Landmarker (Tasks API).

    - Computes Eye Aspect Ratio (EAR) to infer open/closed eyes.
    - Estimates horizontal gaze direction (left / center / right).
    - More sensitive than the original: lower thresholds and quicker response.
    """

    # Indices are compatible with the 468-point face mesh topology
    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

    def __init__(self, config):
        self.config = config
        self.eye_threshold = config["detection"]["eyes"]["gaze_threshold"]
        self.last_gaze_change = datetime.now()
        self.gaze_direction = "Center"
        self.eye_ratio = 0.3
        self.gaze_changes = 0
        self.alert_logger = None

        # Use video FPS to build timestamps for the landmarker
        self.fps = float(config["video"].get("fps", 30))
        self.timestamp_ms = 0

        # Prepare MediaPipe Face Landmarker
        BaseOptions = python.BaseOptions
        FaceLandmarkerOptions = vision.FaceLandmarkerOptions
        FaceLandmarker = vision.FaceLandmarker
        RunningMode = vision.RunningMode

        model_path = os.path.join("models", "face_landmarker.task")
        if not os.path.exists(model_path):
            print(
                "Warning: models/face_landmarker.task not found. "
                "Eye tracking will use fallback defaults."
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

    def _calculate_ear(self, eye_points: np.ndarray) -> float:
        """Calculate Eye Aspect Ratio (EAR) for an eye contour."""
        A = np.linalg.norm(eye_points[1] - eye_points[5])
        B = np.linalg.norm(eye_points[2] - eye_points[4])
        C = np.linalg.norm(eye_points[0] - eye_points[3])
        if C == 0:
            return self.eye_ratio
        return (A + B) / (2.0 * C)

    def _normalized_to_pixel(self, landmark, frame_w, frame_h):
        return np.array([landmark.x * frame_w, landmark.y * frame_h])

    def track_eyes(self, frame):
        """Return (gaze_direction, eye_ratio) for the current frame."""
        if self.landmarker is None:
            # Model not available; keep previous stable values
            return self.gaze_direction, self.eye_ratio

        try:
            # Prepare MediaPipe image
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Advance timestamp and run detector
            self.timestamp_ms += int(1000.0 / self.fps)
            result = self.landmarker.detect_for_video(mp_image, self.timestamp_ms)
            if not result.face_landmarks:
                return self.gaze_direction, self.eye_ratio

            face_landmarks = result.face_landmarks[0]
            frame_h, frame_w = frame.shape[:2]

            # Get eye landmarks in pixel coordinates
            left_eye_coords = np.array(
                [
                    self._normalized_to_pixel(face_landmarks[i], frame_w, frame_h)
                    for i in self.LEFT_EYE_INDICES
                ]
            )
            right_eye_coords = np.array(
                [
                    self._normalized_to_pixel(face_landmarks[i], frame_w, frame_h)
                    for i in self.RIGHT_EYE_INDICES
                ]
            )

            # EAR (more sensitive: treat smaller changes as movement)
            left_ear = self._calculate_ear(left_eye_coords)
            right_ear = self._calculate_ear(right_eye_coords)
            self.eye_ratio = (left_ear + right_ear) / 2.0

            # Gaze direction based on eye centers vs nose
            left_eye_center = left_eye_coords.mean(axis=0)
            right_eye_center = right_eye_coords.mean(axis=0)
            nose = self._normalized_to_pixel(face_landmarks[4], frame_w, frame_h)

            left_diff = left_eye_center[0] - nose[0]
            right_diff = right_eye_center[0] - nose[0]
            horiz_diff = (left_diff + right_diff) / 2.0

            # More sensitive thresholds (smaller offset to trigger)
            new_gaze = "Center"
            if horiz_diff < -10:
                new_gaze = "Left"
            elif horiz_diff > 10:
                new_gaze = "Right"

            current_time = datetime.now()
            if new_gaze != self.gaze_direction:
                self.gaze_changes += 1
                self.gaze_direction = new_gaze
                self.last_gaze_change = current_time

            # Sensitive eye-movement alerting
            if (
                self.gaze_changes >= 2
                and (current_time - self.last_gaze_change).total_seconds() < 1.5
                and self.alert_logger
            ):
                self.alert_logger.log_alert(
                    "EYE_MOVEMENT", "Frequent gaze changes detected"
                )
                self.gaze_changes = 0

            return self.gaze_direction, self.eye_ratio

        except Exception as e:
            if self.alert_logger:
                self.alert_logger.log_alert(
                    "EYE_TRACKING_ERROR", f"Error in eye tracking: {str(e)}"
                )
            return self.gaze_direction, self.eye_ratio