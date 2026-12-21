# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

"""The classes (labels) of the image detectors, as pure constants.

Kept separate from `yolo_cv` on purpose: they are sets of strings, with no heavy
dependency (no cv2/ultralytics/nudenet). This way anyone who needs only the class
names — the pipeline, to decide what is explicit nudity, or a test without the
models — can import them without loading the vision stack.
"""

# To blur: people (YOLO does not know age) and vehicles.
TARGET_CLASSES = {
    "person",
    "car", "truck", "bus", "motorcycle", "motorbike",
}

# NudeNet exposed parts; the _COVERED ones and faces are not nudity.
NUDITY_CLASSES = {
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "ANUS_EXPOSED",
}
