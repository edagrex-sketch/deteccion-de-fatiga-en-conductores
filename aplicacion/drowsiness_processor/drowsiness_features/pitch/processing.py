import time
from typing import Tuple, Dict, Any
from abc import ABC, abstractmethod
from drowsiness_processor.drowsiness_features.processor import DrowsinessProcessor


class Detector(ABC):
    @abstractmethod
    def detect(self, head_distances: dict) -> Tuple[bool, str]:
        raise NotImplemented


class PitchDetection(Detector):
    def __init__(self):
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.last_seen_time: float = 0.0
        self.flag: bool = False
        self.counted: bool = False
        self.head_down: bool = False
        self.head_position: str = ''
        self.min_duration: float = 1.0
        self.grace_period: float = 0.20

    def check_head_down(self, head_distances: dict) -> Tuple[bool, str]:
        nose_mouth_distance = head_distances['nose_mouth_distance']
        nose_front_distance = head_distances['nose_head_distance']
        nose_point = head_distances['nose_point'][1]
        right_cheek_point = head_distances['right_cheek_point'][1]
        left_cheek_point = head_distances['left_cheek_point'][1]
        roll_deg = float(head_distances.get('roll_deg', 0.0))

        # Deteccion tanto de cabeceo hacia abajo (pitch) como inclinacion lateral al recostarse (roll >= 14 deg)
        if abs(roll_deg) >= 14.0:
            self.head_down = True
            self.head_position = 'head tilted right' if roll_deg > 0 else 'head tilted left'
        elif right_cheek_point > nose_point > left_cheek_point and nose_mouth_distance < nose_front_distance:
            self.head_down = True
            self.head_position = 'head down right'
        elif left_cheek_point > nose_point > right_cheek_point and nose_mouth_distance < nose_front_distance:
            self.head_down = True
            self.head_position = 'head down left'
        elif nose_mouth_distance < nose_front_distance * 0.85:
            self.head_down = True
            self.head_position = 'head down center'
        else:
            self.head_down = False
            self.head_position = 'head up'
        return self.head_down, self.head_position

    def detect(self, head_down: bool) -> Tuple[bool, float]:
        now = time.time()
        if head_down:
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

    def current_head_down_seconds(self) -> float:
        if self.flag and self.start_time > 0.0:
            return round(max(0.0, time.time() - self.start_time), 2)
        return 0.0


class PitchCounter:
    def __init__(self):
        self.pitch_count: int = 0
        self.pitch_durations = []

    def increment(self, duration: float):
        self.pitch_count += 1
        self.pitch_durations.append(f"{self.pitch_count} pitch: {duration} seconds")

    def reset(self):
        self.pitch_count = 0

    def get_durations(self):
        return self.pitch_durations


class ReportGenerator(ABC):
    @abstractmethod
    def generate_report(self, data: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplemented


class PitchReportGenerator(ReportGenerator):
    def generate_report(self, data: Dict[str, Any]) -> dict[str, Any]:
        pitch_count = data.get("pitch_count", 0)
        pitch_durations = data.get("pitch_durations", [])
        head_down = data.get("head_down", False)
        pitch_report = data.get("pitch_report", False)

        return {
            'pitch_count': pitch_count,
            'pitch_durations': pitch_durations,
            'head_down': head_down,
            'pitch_report': pitch_report
        }


class PitchEstimator(DrowsinessProcessor):
    def __init__(self):
        self.pitch_detection = PitchDetection()
        self.pitch_counter = PitchCounter()
        self.pitch_report_generator = PitchReportGenerator()

    def process(self, head_points: dict):
        head_down, head_position = self.pitch_detection.check_head_down(head_points)
        is_pitch, duration_pitch = self.pitch_detection.detect(head_down)
        if is_pitch:
            self.pitch_counter.increment(duration_pitch)

        return {
            'pitch_count': self.pitch_counter.pitch_count,
            'pitch_durations': self.pitch_counter.get_durations(),
            'pitch_report': is_pitch,
            'pitch_event': is_pitch,
            'pitch_event_duration': duration_pitch,
            'head_down': head_down,
            'head_down_duration_current': self.pitch_detection.current_head_down_seconds(),
            'head_position': head_position,
        }
