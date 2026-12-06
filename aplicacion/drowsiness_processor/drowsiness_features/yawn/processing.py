import time
from typing import Tuple, Dict, Any
from abc import ABC, abstractmethod
from drowsiness_processor.drowsiness_features.processor import DrowsinessProcessor


class Detector(ABC):
    @abstractmethod
    def detect(self, mouth_distance: dict) -> bool:
        raise NotImplemented


class YawnDetection(Detector):
    def __init__(self):
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.last_seen_time: float = 0.0
        self.flag: bool = False
        self.counted: bool = False
        self.open_mouth: bool = False
        self.min_duration: float = 1.5
        self.grace_period: float = 0.3

    def check_open_mouth(self, mouth_distances: dict) -> bool:
        lips_distance = mouth_distances['lips_distance']
        chin_distance = mouth_distances['chin_distance']

        if lips_distance > chin_distance:
            self.open_mouth = True
        elif lips_distance < chin_distance:
            self.open_mouth = False
        return self.open_mouth

    def detect(self, open_mouth: bool) -> Tuple[bool, float]:
        now = time.time()
        if open_mouth:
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


class YawnCounter:
    def __init__(self):
        self.yawn_count: int = 0
        self.yawn_durations = []

    def increment(self, duration: float):
        self.yawn_count += 1
        self.yawn_durations.append(f"{self.yawn_count} yawn: {duration} seconds")

    def reset(self):
        self.yawn_count = 0

    def get_durations(self):
        return self.yawn_durations


class ReportGenerator(ABC):
    @abstractmethod
    def generate_report(self, data: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplemented


class YawnReportGenerator(ReportGenerator):
    def generate_report(self, data: Dict[str, Any]) -> Dict[str, Any]:
        yawn_count = data.get("yawn_count", 0)
        yawn_durations = data.get("yawn_durations", [])
        elapsed_time = data.get("elapsed_time", 0)
        yawn_report = data.get("yawn_report", False)

        return {
            'yawn_count': yawn_count,
            'yawn_durations': yawn_durations,
            'report_message': f'Counting yawns... {180 - elapsed_time} seconds remaining.',
            'yawn_report': yawn_report
        }


class YawnEstimator(DrowsinessProcessor):
    def __init__(self):
        self.yawn_detection = YawnDetection()
        self.yawn_counter = YawnCounter()
        self.yawn_report_generator = YawnReportGenerator()
        self.start_report = time.time()

    def process(self, mouth_points: dict):
        open_mouth = self.yawn_detection.check_open_mouth(mouth_points)
        is_yawn, duration_yawn = self.yawn_detection.detect(open_mouth)
        if is_yawn:
            self.yawn_counter.increment(duration_yawn)

        return {
            'yawn_count': self.yawn_counter.yawn_count,
            'yawn_durations': self.yawn_counter.get_durations(),
            'yawn_report': is_yawn,
            'yawn_event': is_yawn,
            'yawn_event_duration': duration_yawn,
            'mouth_open': open_mouth,
        }
