"""
hands_processor.py
Extraccion de puntos clave de manos usando MediaPipe Tasks Vision
(HandLandmarker, compatible con Python 3.13 y MediaPipe 1.2+).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

DEFAULT_HAND_TASK = Path(__file__).resolve().parents[3] / "modelos" / "hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


class HandsInference:
    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self.landmarker = None
        if DEFAULT_HAND_TASK.exists():
            base_options = mp_python.BaseOptions(model_asset_path=str(DEFAULT_HAND_TASK))
            options = mp_vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self.landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def process(self, image: np.ndarray, rgb_image: Optional[np.ndarray] = None) -> Tuple[bool, Any]:
        if self.landmarker is None:
            return False, None
        if rgb_image is None:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_image))
        result = self.landmarker.detect(mp_image)
        return bool(result.hand_landmarks), result


class HandsExtractor:
    def count_hands(self, hands_info: Any) -> int:
        return len(hands_info.hand_landmarks)

    def extract_points(self, face_image: np.ndarray, hands_info: Any, hand_index: int = 0) -> List[List[int]]:
        h, w, _ = face_image.shape
        chosen = hands_info.hand_landmarks[hand_index]
        return [[i, int(pt.x * w), int(pt.y * h)] for i, pt in enumerate(chosen)]

    def get_hand_points(self, hands_points: List[List[int]]) -> Dict[str, List[List[int]]]:
        return {"distances": [hands_points[i][1:] for i in [4, 8, 12, 16, 20]]}


class HandsDrawer:
    def __init__(self, color: Tuple[int, int, int] = (255, 220, 0)):
        self.color = color

    def draw(self, sketch_image: np.ndarray, hands_info: Any) -> np.ndarray:
        h, w, _ = sketch_image.shape
        for hand in hands_info.hand_landmarks:
            pts = [(int(pt.x * w), int(pt.y * h)) for pt in hand]
            for a, b in HAND_CONNECTIONS:
                cv2.line(sketch_image, pts[a], pts[b], self.color, 1, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(sketch_image, (px, py), 2, (0, 255, 255), -1)
        return sketch_image


class HandsProcessor:
    def __init__(self):
        self.inference = HandsInference()
        self.extractor = HandsExtractor()
        self.drawer = HandsDrawer()

    def process(
        self,
        hand_image: np.ndarray,
        sketch_image: np.ndarray,
        draw: bool = False,
        rgb_image: Optional[np.ndarray] = None,
    ) -> Tuple[dict, bool, np.ndarray]:
        success, hands_info = self.inference.process(hand_image, rgb_image=rgb_image)
        if not success:
            return {}, False, sketch_image

        num_hands = self.extractor.count_hands(hands_info)
        points = {}
        first_pts = self.extractor.extract_points(hand_image, hands_info, hand_index=0)
        points["first_hand"] = self.extractor.get_hand_points(first_pts)
        if num_hands >= 2:
            second_pts = self.extractor.extract_points(hand_image, hands_info, hand_index=1)
            points["second_hand"] = self.extractor.get_hand_points(second_pts)

        if draw:
            sketch_image = self.drawer.draw(sketch_image, hands_info)
        return points, True, sketch_image
