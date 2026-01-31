import cv2
import pyautogui
import time
import urllib.request
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class GestureSteering:
    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task"
    )
    MODEL_FILENAME = "hand_landmarker.task"

    def __init__(self):
        pyautogui.FAILSAFE = False
        self.last_input_time = 0.0
        self.cooldown = 0.3
        self.model_path = self._ensure_model_file()
        base_options = python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def _ensure_model_file(self) -> Path:
        model_path = Path(__file__).resolve().parent / self.MODEL_FILENAME
        if model_path.exists():
            return model_path
        print("Downloading MediaPipe hand landmark model...")
        try:
            urllib.request.urlretrieve(self.MODEL_URL, str(model_path))
        except Exception as exc:
            raise RuntimeError(f"Failed to download hand model: {exc}") from exc
        return model_path

    @staticmethod
    def _finger_extended(landmarks, tip_idx: int, pip_idx: int) -> bool:
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        return tip.y < pip.y - 0.02

    def _classify_pointing(self, landmarks):
        if not self._finger_extended(landmarks, 8, 6):
            return None
        if self._finger_extended(landmarks, 12, 10):
            return None
        if self._finger_extended(landmarks, 16, 14):
            return None
        if self._finger_extended(landmarks, 20, 18):
            return None
        wrist = landmarks[0]
        index_tip = landmarks[8]
        delta_x = index_tip.x - wrist.x
        delta_y = abs(index_tip.y - wrist.y)
        if abs(delta_x) < 0.06 or delta_y > 0.25:
            return None
        if delta_x > 0.06:
            return "right"
        if delta_x < -0.06:
            return "left"
        return None

    @staticmethod
    def _landmarks_to_points(landmarks, width: int, height: int):
        points = []
        for landmark in landmarks:
            points.append((int(landmark.x * width), int(landmark.y * height)))
        return points

    def _process_frame(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.detector.detect(mp_image)
        if not result.hand_landmarks:
            return None
        landmarks = result.hand_landmarks[0]
        hand_label = "Unknown"
        try:
            hand_label = result.handedness[0][0].category_name
        except (IndexError, TypeError, AttributeError):
            pass
        return landmarks, hand_label

    def _draw_landmarks(self, frame, landmarks, hand_label, direction):
        height, width, _ = frame.shape
        points = self._landmarks_to_points(landmarks, width, height)
        for idx in [0, 5, 8, 12, 16, 20]:
            cv2.circle(frame, points[idx], 5, (0, 255, 0), -1)
        cv2.line(frame, points[0], points[8], (0, 255, 255), 2)
        cv2.putText(
            frame,
            f"Hand: {hand_label}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        if direction == "left":
            cv2.putText(
                frame,
                "POINTING LEFT",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
        elif direction == "right":
            cv2.putText(
                frame,
                "POINTING RIGHT",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Unable to access the camera")
        print("Hand Gesture Steering Active")
        print("Point right to steer right")
        print("Point left to steer left")
        print("Press 'q' to quit")
        print("Make a pointing gesture with your index finger.")
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue
            frame = cv2.flip(frame, 1)
            cv2.putText(
                frame,
                "Point left or right to steer",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            direction = None
            processed = self._process_frame(frame)
            if processed:
                landmarks, hand_label = processed
                direction = self._classify_pointing(landmarks)
                self._draw_landmarks(frame, landmarks, hand_label, direction)
            current_time = time.time()
            if direction and current_time - self.last_input_time >= self.cooldown:
                key = "left" if direction == "left" else "right"
                pyautogui.press(key)
                print(f"{key.upper()} arrow pressed at {time.asctime()}")
                self.last_input_time = current_time
            cv2.imshow("Gesture Steering", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    GestureSteering().run()


