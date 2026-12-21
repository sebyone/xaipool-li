# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

import logging

import cv2
from nudenet import NudeDetector
from ultralytics import YOLO

from xaipool_li.dispositivo import dispositivo
# The classes are pure constants in a lightweight module: whoever only wants the
# names (pipeline, tests) takes them from there without loading cv2/ultralytics/nudenet.
from xaipool_li.classi import TARGET_CLASSES, NUDITY_CLASSES

logger = logging.getLogger(__name__)


class YoloCV:

    def __init__(self, model_path="yolo11n.pt", extra_model_paths=None, conf=0.3,
                 nudity_conf=0.25, blur_strength=0.16, detect_nudity=True):
        self.model_path = model_path
        self.extra_model_paths = extra_model_paths or []
        self.conf = conf  # low threshold: a false positive only costs a blurred smudge
        self.nudity_conf = nudity_conf
        self.blur_strength = blur_strength  # blur kernel, as a fraction of the box
        self.detect_nudity = detect_nudity
        self.device = dispositivo()
        self.models = [self.load_model(path) for path in [model_path] + self.extra_model_paths]
        self.nudity_detector = NudeDetector() if detect_nudity else None

    def load_model(self, path):
        logger.info(f"Loading YOLO model from {path}")
        model = YOLO(path)
        names = {name.lower() for name in model.names.values()}
        if not names & TARGET_CLASSES:
            logger.warning(f"Model {path} has none of the target classes: {sorted(names)[:10]}")
        return model

    def copy(self):
        """Another instance, with its own weights."""
        return YoloCV(self.model_path, self.extra_model_paths, self.conf,
                      self.nudity_conf, self.blur_strength, self.detect_nudity)

    def detect(self, frame):
        """[(label, confidence, (x1, y1, x2, y2))] of the regions to hide."""
        detections = []
        for model in self.models:
            results = model.predict(frame, conf=self.conf, device=self.device, verbose=False)
            for result in results:
                for box in result.boxes:
                    label = result.names[int(box.cls[0])].lower()
                    if label not in TARGET_CLASSES:
                        continue
                    x1, y1, x2, y2 = (int(value) for value in box.xyxy[0])
                    detections.append((label, float(box.conf[0]), (x1, y1, x2, y2)))
        return detections + self.detect_nudity_regions(frame)

    def detect_nudity_regions(self, frame):
        if self.nudity_detector is None:
            return []
        detections = []
        for found in self.nudity_detector.detect(frame):
            if found["class"] not in NUDITY_CLASSES or found["score"] < self.nudity_conf:
                continue
            x, y, width, height = found["box"]  # NudeNet uses x, y, w, h
            detections.append((found["class"].lower(), found["score"], (x, y, x + width, y + height)))
        return detections

    def blur(self, frame, detections):
        for _, _, (x1, y1, x2, y2) in detections:
            region = frame[y1:y2, x1:x2]
            if region.size == 0:
                continue
            # odd and with a minimum: on small boxes everything would still be recognizable
            kernel = max(9, int(min(region.shape[:2]) * self.blur_strength) | 1) | 1
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(region, (kernel, kernel), 0)
        return frame
