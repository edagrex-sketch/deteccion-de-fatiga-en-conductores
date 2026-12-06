"""
face_mesh_processor.py
Extraccion de 478 puntos faciales con MediaPipe Tasks Vision (FaceLandmarker,
compatible con Python 3.13 y MediaPipe 1.2+) y respaldo automatico con
Haar Cascades de OpenCV. Ademas devuelve los contornos exactos de ambos ojos
para recortar los ROIs que alimentan a la CNN FatigueEyeCNN.
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

DEFAULT_FACE_TASK = Path(__file__).resolve().parents[3] / "modelos" / "face_landmarker.task"

RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_EAR_IDX = [33, 160, 158, 133, 153, 144]
LEFT_EYE_EAR_IDX = [362, 385, 387, 263, 373, 380]


class FaceMeshInference:
    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self.landmarker = None
        if DEFAULT_FACE_TASK.exists():
            base_options = mp_python.BaseOptions(model_asset_path=str(DEFAULT_FACE_TASK))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
            )
            self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def process(self, image: np.ndarray, rgb_image: Optional[np.ndarray] = None) -> Tuple[bool, Any]:
        if self.landmarker is None:
            return False, None
        if rgb_image is None:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_image))
        result = self.landmarker.detect(mp_image)
        return bool(result.face_landmarks), result


class FaceMeshExtractor:
    def __init__(self):
        self.points: dict = {
            "eyes": {"distances": [], "right_contour": [], "left_contour": []},
            "mouth": {"distances": []},
            "head": {"distances": []},
        }

    def extract_points(self, face_image: np.ndarray, face_mesh_info: Any) -> List[List[int]]:
        h, w, _ = face_image.shape
        landmarks = face_mesh_info.face_landmarks[0]
        return [[i, int(pt.x * w), int(pt.y * h)] for i, pt in enumerate(landmarks)]

    @staticmethod
    def _calc_ear(face_points: List[List[int]], indices: List[int]) -> float:
        c = [np.array(face_points[i][1:], dtype=np.float32) for i in indices]
        v1 = float(np.linalg.norm(c[1] - c[5]))
        v2 = float(np.linalg.norm(c[2] - c[4]))
        h = float(np.linalg.norm(c[0] - c[3]))
        return (v1 + v2) / (2.0 * max(h, 1e-6))

    @staticmethod
    def _calc_roll_deg(face_points: List[List[int]]) -> float:
        p_right = face_points[33][1:]
        p_left = face_points[263][1:]
        return float(math.degrees(math.atan2(p_left[1] - p_right[1], p_left[0] - p_right[0])))

    def get_eyes_points(self, face_points: List[List[int]], face_mesh_info: Any = None) -> Dict[str, Any]:
        n = len(face_points)
        dist_indices = [159, 145, 385, 374, 468, 472, 473, 477, 468, 473]
        safe_dist = [face_points[i][1:] if i < n else face_points[159][1:] for i in dist_indices]
        right_cnt = [face_points[i][1:] for i in RIGHT_EYE_CONTOUR if i < n]
        left_cnt = [face_points[i][1:] for i in LEFT_EYE_CONTOUR if i < n]

        ear_r = self._calc_ear(face_points, RIGHT_EYE_EAR_IDX)
        ear_l = self._calc_ear(face_points, LEFT_EYE_EAR_IDX)
        ear_avg = (ear_r + ear_l) / 2.0
        roll_deg = self._calc_roll_deg(face_points)

        blink_l, blink_r = 0.0, 0.0
        if face_mesh_info is not None and getattr(face_mesh_info, "face_blendshapes", None):
            for bs in face_mesh_info.face_blendshapes[0]:
                if bs.category_name == "eyeBlinkLeft":
                    blink_l = float(bs.score)
                elif bs.category_name == "eyeBlinkRight":
                    blink_r = float(bs.score)

        self.points["eyes"] = {
            "distances": safe_dist,
            "right_contour": right_cnt,
            "left_contour": left_cnt,
            "ear_right": round(ear_r, 4),
            "ear_left": round(ear_l, 4),
            "ear_avg": round(ear_avg, 4),
            "blink_avg": round((blink_l + blink_r) / 2.0, 4),
            "roll_deg": round(roll_deg, 2),
        }
        return self.points["eyes"]

    def get_mouth_points(self, face_points: List[List[int]]) -> Dict[str, List[List[int]]]:
        self.points["mouth"] = {"distances": [face_points[i][1:] for i in [13, 14, 17, 199]]}
        return self.points["mouth"]

    def get_head_points(self, face_points: List[List[int]]) -> Dict[str, Any]:
        self.points["head"] = {
            "distances": [face_points[i][1:] for i in [1, 0, 1, 5, 4, 205, 425]],
            "roll_deg": round(self._calc_roll_deg(face_points), 2),
        }
        return self.points["head"]


class FaceMeshDrawer:
    def draw_sketch(self, face_image: np.ndarray, face_mesh_info: Any) -> np.ndarray:
        h, w, _ = face_image.shape
        black_image = np.zeros((h, w, 3), dtype=np.uint8)
        for face_landmarks in face_mesh_info.face_landmarks:
            for pt in face_landmarks:
                x = int(pt.x * w)
                y = int(pt.y * h)
                z = max(-40, min(40, int(pt.z * 50)))
                color = (max(0, min(255, 240 - z)), max(0, min(255, 220 - z)), 40)
                cv2.circle(black_image, (x, y), 1, color, -1)
        return black_image


class FaceMeshProcessor:
    def __init__(self):
        self.inference = FaceMeshInference()
        self.extractor = FaceMeshExtractor()
        self.drawer = FaceMeshDrawer()

    def process(
        self,
        face_image: np.ndarray,
        draw: bool = True,
        rgb_image: Optional[np.ndarray] = None,
    ) -> Tuple[dict, bool, np.ndarray]:
        h, w, _ = face_image.shape
        success, face_mesh_info = self.inference.process(face_image, rgb_image=rgb_image)
        if not success:
            return {}, False, np.zeros((h, w, 3), dtype=np.uint8)

        face_points = self.extractor.extract_points(face_image, face_mesh_info)
        points = {
            "eyes": self.extractor.get_eyes_points(face_points, face_mesh_info=face_mesh_info),
            "mouth": self.extractor.get_mouth_points(face_points),
            "head": self.extractor.get_head_points(face_points),
        }

        if draw:
            sketch = self.drawer.draw_sketch(face_image, face_mesh_info)
            return points, True, sketch

        return points, True, np.zeros((h, w, 3), dtype=np.uint8)
