"""Short, local visual checks triggered by audio detections. Never save frames."""
import logging
from pathlib import Path
import time

import numpy as np

MODELS = Path(__file__).parent / "vision_models"
COCO_BIRD = 15  # Zero-based index in Google Coral's coco_labels.txt.
LOG = logging.getLogger(__name__)


def load_model(filename):
    from ai_edge_litert.interpreter import Interpreter

    net = Interpreter(model_path=str(MODELS / filename), num_threads=2)
    net.allocate_tensors()
    return net


class VisualCheck:
    """Only the listening thread runs inference. Keep models, never camera data."""

    def __init__(self):
        self.labels = None
        self.detector = self.classifier = None

    def _identify(self, image, preview):
        if self.detector is None:
            self.detector = load_model("ssdlite_mobiledet_coco_qat_postprocess.tflite")
        self.detector.set_tensor(0, preview[None])
        self.detector.invoke()
        boxes, classes, scores, count = [
            self.detector.get_tensor(t["index"])[0] for t in self.detector.get_output_details()
        ]
        for i in range(int(count)):
            if classes[i] != COCO_BIRD or scores[i] < .60:
                continue
            top, left, bottom, right = np.clip(boxes[i], 0, 1)
            w, h = image.size
            box = (round(left*w), round(top*h), round(right*w), round(bottom*h))
            sides = box[2] - box[0], box[3] - box[1]
            if min(sides) < 32 or max(sides) < 64:
                continue
            # Only classify the strongest usable bird. Never search the output
            # for the species we hope to see.
            if self.classifier is None:
                self.classifier = load_model("mobilenet_v2_1.0_224_inat_bird_quant.tflite")
            crop = np.asarray(image.crop(box).resize((224, 224)))
            self.classifier.set_tensor(0, crop[None])
            self.classifier.invoke()
            output = self.classifier.get_output_details()[0]
            values = self.classifier.get_tensor(output["index"])[0]
            best = int(values.argmax())
            scale, zero = output["quantization"]
            if (int(values[best]) - zero) * scale >= .70:
                return self.labels[best]
            break
        return None

    def confirm(self, media, latin, stop):
        """Two different frames must independently agree with BirdNET."""
        try:
            if self.labels is None:
                rows = (MODELS / "inat_bird_labels.txt").read_text().splitlines()
                if len(rows) != 965 or rows[-1] != "background":
                    raise ValueError("Unexpected vision labels")
                self.labels = [s.partition(" (")[0] for s in rows[:-1]] + [None]
            if not latin or latin not in self.labels or not callable(getattr(media, "get_frame", None)):
                return False
            from PIL import Image

            deadline = time.monotonic() + 2
            first = None
            for _ in range(3):
                if stop.wait(.12) or time.monotonic() >= deadline:
                    break
                frame = media.get_frame()
                if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
                    continue
                if frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 32:
                    continue
                # Reachy's SDK supplies BGR. Both models expect RGB.
                image = Image.fromarray(frame[:, :, ::-1])
                preview = np.asarray(image.resize((320, 320)))
                if first is not None and np.array_equal(first, preview):
                    continue
                if self._identify(image, preview) == latin:
                    if first is not None:
                        return not stop.is_set() and time.monotonic() < deadline
                    first = preview
        except Exception:
            # A missing camera or broken vision model must not prevent speech.
            LOG.warning("Visual check unavailable. Keeping the audio identification.")
        return False
