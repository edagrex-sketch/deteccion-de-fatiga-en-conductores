"""
flicker_and_microsleep/processing.py
Detector temporal de parpadeos y microsueños impulsado principalmente por
las predicciones de la Red Neuronal Convolucional (FatigueEyeCNN), con
respaldo geometrico automatico si no hay ROI ocular disponible.
"""

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

from drowsiness_processor.drowsiness_features.processor import DrowsinessProcessor


class Detector(ABC):
    @abstractmethod
    def detect(self, eyes_distance: dict) -> bool:
        raise NotImplementedError


class FlickerDetection(Detector):
    def __init__(self):
        self.is_flicker: bool = False

    def detect_from_state(self, eyes_closed: bool) -> bool:
        if eyes_closed and not self.is_flicker:
            self.is_flicker = True
            return True
        elif not eyes_closed and self.is_flicker:
            self.is_flicker = False
        return False

    def detect(self, eyes_distance: dict) -> bool:
        right_eyelid_upper = eyes_distance.get("right_upper_eyelid_distance", 10.0)
        right_eyelid_lower = eyes_distance.get("right_lower_eyelid_distance", 5.0)
        left_eyelid_upper = eyes_distance.get("left_upper_eyelid_distance", 10.0)
        left_eyelid_lower = eyes_distance.get("left_lower_eyelid_distance", 5.0)
        eyes_closed = (right_eyelid_upper < right_eyelid_lower) and (left_eyelid_upper < left_eyelid_lower)
        return self.detect_from_state(eyes_closed)


class MicroSleepDetection(Detector):
    def __init__(self, min_duration: float = 1.0, grace_period: float = 0.20):
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.last_seen_time: float = 0.0
        self.flag: bool = False
        self.counted: bool = False
        self.close_eyes: bool = False
        self.min_duration: float = min_duration
        self.grace_period: float = grace_period

    def closed_eyes_geometric(self, eyes_distance: dict) -> bool:
        right_eyelid_upper = eyes_distance.get("right_upper_eyelid_distance", 10.0)
        right_eyelid_lower = eyes_distance.get("right_lower_eyelid_distance", 5.0)
        left_eyelid_upper = eyes_distance.get("left_upper_eyelid_distance", 10.0)
        left_eyelid_lower = eyes_distance.get("left_lower_eyelid_distance", 5.0)

        if right_eyelid_upper < right_eyelid_lower and left_eyelid_upper < left_eyelid_lower:
            return True
        if right_eyelid_upper > right_eyelid_lower and left_eyelid_upper > left_eyelid_lower:
            return False
        return self.close_eyes

    def closed_eyes(self, eyes_distance: dict, cnn_result: Optional[dict] = None) -> bool:
        ear_avg = float(eyes_distance.get("ear_avg", 0.30))
        blink_avg = float(eyes_distance.get("blink_avg", 0.0))
        geo_closed = self.closed_eyes_geometric(eyes_distance)

        ear_closed = ear_avg < 0.220
        blendshape_closed = blink_avg >= 0.42

        if cnn_result and cnn_result.get("disponible"):
            cnn_both = bool(cnn_result.get("ambos_ojos_cerrados", False))
            p_der = float(cnn_result.get("prob_cerrado_der", 0.0))
            p_izq = float(cnn_result.get("prob_cerrado_izq", 0.0))
            p_prom = float(cnn_result.get("prob_cerrado_promedio", 0.0))
            p_max = max(p_der, p_izq)

            # Fusion robusta ante reflejos de lentes e inclinacion de cabeza:
            # 1) CNN detecta ambos ojos cerrados (resguardado contra lentes reflejantes con ojos muy abiertos)
            # 2) EAR invariante a rotacion confirma parpados cerrados (< 0.220)
            # 3) Blendshapes de MediaPipe confirman cierre (>= 0.42)
            # 4) Un ojo con reflejo en lente y el otro confirmado por CNN + EAR bajo (< 0.235)
            # 5) Geometria clasica + apoyo CNN (>= 0.35)
            self.close_eyes = (
                (cnn_both and ear_avg < 0.255)
                or ear_closed
                or blendshape_closed
                or (p_max >= 0.55 and ear_avg < 0.235)
                or (geo_closed and p_prom >= 0.35)
            )
            return self.close_eyes

        self.close_eyes = ear_closed or blendshape_closed or geo_closed
        return self.close_eyes

    def detect(self, is_eyes_closed: bool) -> Tuple[bool, float]:
        now = time.time()
        if is_eyes_closed:
            self.last_seen_time = now
            if not self.flag:
                self.start_time = now
                self.flag = True
                self.counted = False
            elif not self.counted:
                elapsed = now - self.start_time
                if elapsed >= self.min_duration:
                    self.counted = True
                    return True, round(elapsed, 2)
        elif self.flag:
            if (now - self.last_seen_time) >= self.grace_period:
                self.flag = False
                self.counted = False
                self.start_time = 0.0
        return False, 0.0

    def current_closed_seconds(self) -> float:
        if self.flag and self.start_time > 0.0:
            return round(max(0.0, time.time() - self.start_time), 2)
        return 0.0


class FlickerCounter:
    def __init__(self):
        self.flicker_count: int = 0

    def increment(self):
        self.flicker_count += 1

    def reset(self):
        self.flicker_count = 0


class MicroSleepCounter:
    def __init__(self):
        self.micro_sleep_count: int = 0
        self.micro_sleep_durations: list[str] = []

    def increment(self, duration: float):
        self.micro_sleep_count += 1
        self.micro_sleep_durations.append(f"{self.micro_sleep_count} microsueno: {duration} segundos")

    def reset(self):
        self.micro_sleep_count = 0
        self.micro_sleep_durations = []

    def get_durations(self):
        return self.micro_sleep_durations


class FlickerEstimator(DrowsinessProcessor):
    def __init__(self):
        self.flicker_detector = FlickerDetection()
        self.micro_sleep_detector = MicroSleepDetection()
        self.flicker_counter = FlickerCounter()
        self.micro_sleep_counter = MicroSleepCounter()
        self.start_report = time.time()

    def process(self, eyes_distance: dict, cnn_result: Optional[dict] = None) -> Dict[str, Any]:
        closed_eyes = self.micro_sleep_detector.closed_eyes(eyes_distance, cnn_result=cnn_result)

        is_flicker = self.flicker_detector.detect_from_state(closed_eyes)
        if is_flicker:
            self.flicker_counter.increment()

        is_micro_sleep, duration_micro_sleep = self.micro_sleep_detector.detect(closed_eyes)
        if is_micro_sleep:
            self.micro_sleep_counter.increment(duration_micro_sleep)

        return {
            "flicker_count": self.flicker_counter.flicker_count,
            "flicker_report": is_flicker,
            "flicker_event": is_flicker,
            "eyes_closed": closed_eyes,
            "closed_duration_current": self.micro_sleep_detector.current_closed_seconds(),
            "micro_sleep_count": self.micro_sleep_counter.micro_sleep_count,
            "micro_sleep_durations": self.micro_sleep_counter.get_durations(),
            "micro_sleep_report": is_micro_sleep,
            "micro_sleep_event": is_micro_sleep,
            "micro_sleep_event_duration": duration_micro_sleep,
            "fuente_deteccion": "CNN (FatigueEyeCNN)" if (cnn_result and cnn_result.get("disponible")) else "Geometrico",
        }
