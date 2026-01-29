import time


class AlertSystem:
    """
    Simplified, non-audio alert system.

    The original implementation used gTTS + pygame to speak alerts.
    To avoid audio dependencies and issues on systems without audio,
    this version only rate-limits and prints alerts to the console.
    """

    def __init__(self, config):
        self.config = config
        self.alert_cooldown = config["logging"]["alert_cooldown"]
        self.last_alert_time = {}

        # Alert messages database (kept so messages are still meaningful)
        self.alerts = {
            "FACE_DISAPPEARED": "Please look at the screen",
            "FACE_REAPPEARED": "Thank you for looking at the screen",
            "MULTIPLE_FACES": "We detected multiple people",
            "OBJECT_DETECTED": "Unauthorized object detected",
            "GAZE_AWAY": "Please focus on your screen",
            "MOUTH_MOVING": "Please maintain silence during exam",
            "SPEECH_VIOLATION": "Speaking during exam is not allowed",
            "VOICE_DETECTED": "We detected voice, please maintain silence during the exam",
        }

    def _can_alert(self, alert_type: str) -> bool:
        """Check if enough time has passed since last alert of this type."""
        current_time = time.time()
        last_time = self.last_alert_time.get(alert_type, 0)
        return (current_time - last_time) >= self.alert_cooldown

    def speak_alert(self, alert_type: str) -> None:
        """
        Handle an alert.

        Instead of playing audio, we just print a clear message so the
        rest of the pipeline can run without audio libraries.
        """
        if not self._can_alert(alert_type):
            return

        self.last_alert_time[alert_type] = time.time()

        message = self.alerts.get(alert_type, "Alert triggered")
        print(f"[ALERT] {alert_type}: {message}")