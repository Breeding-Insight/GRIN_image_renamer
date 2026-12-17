"""Find and read the Aztec codes in an image, using the YOLO model exported to ONNX.

Replaces Ultralytics and PyTorch at run time. The resizing and box scaling copy what Ultralytics
does for this model, so detections match the original .pt model. README.md explains how to
export the model again after retraining.
"""
import ast
import os
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort
import pyrxing
from PIL import Image

CONFIDENCE = 0.7
CODE_CLASS = "aztec_code"
CROP_PADDING = 40  # pixels kept around each code when it's cut out to be read; usually more than enough
LETTERBOX_FILL = 114  # grey used by Ultralytics to pad images to the model's input shape

# Ignore EXIF orientation, as the model and crops always worked on the image as stored
IMREAD_FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION

# EXIF orientation value -> transpose that displays the image upright
EXIF_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}

# Images are processed in parallel threads, so OpenCV shouldn't start threads of its own
cv2.setNumThreads(1)


@dataclass
class ImageResult:
    width: int = 0
    height: int = 0
    codes_found: int = 0
    texts: list = field(default_factory=list)  # text of each code that could be read
    retries: int = 0
    timings_ms: dict = field(default_factory=dict)


def read_image(path):
    """Decode an image as a BGR array, the layout OpenCV and the model's preprocessing expect."""
    img = cv2.imread(path, IMREAD_FLAGS)
    if img is None:  # a format OpenCV can't read; Pillow may manage
        with Image.open(path) as pil_img:
            img = cv2.cvtColor(np.asarray(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


def save_preview(img, source_path, preview_path, max_size):
    """Save a downsized, upright JPEG copy of an already decoded image."""
    h, w = img.shape[:2]
    scale = min(1.0, max_size / max(h, w))
    small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    preview = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    with Image.open(source_path) as original:  # reads only the file header
        orientation = original.getexif().get(0x0112, 1)
    if orientation in EXIF_TRANSPOSE:
        preview = preview.transpose(EXIF_TRANSPOSE[orientation])
    # Write then rename, so the app never serves a half-written preview
    partial_path = f"{preview_path}.{threading.get_ident()}.partial"
    preview.save(partial_path, "JPEG", quality=85)
    os.replace(partial_path, preview_path)


class Detector:
    def __init__(self, model_path, threads=1):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        # Several images run at once and each uses few threads, so idle threads shouldn't spin
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map  # written by the Ultralytics export
        self.names = ast.literal_eval(metadata["names"])
        self.stride = int(metadata["stride"])
        self.imgsz = ast.literal_eval(metadata["imgsz"])  # [height, width]

    def _letterbox(self, img):
        """Shrink to fit the model's input size and pad to a multiple of its stride, as Ultralytics does."""
        h, w = img.shape[:2]
        target_h, target_w = self.imgsz
        r = min(target_h / h, target_w / w)
        new_w, new_h = round(w * r), round(h * r)
        dw = (target_w - new_w) % self.stride / 2
        dh = (target_h - new_h) % self.stride / 2
        if (w, h) != (new_w, new_h):
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        img = cv2.copyMakeBorder(img, round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1),
                                 cv2.BORDER_CONSTANT, value=(LETTERBOX_FILL,) * 3)
        # BGR -> RGB, HWC -> CHW, 0-255 -> 0-1
        blob = np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        return blob

    def detect(self, img):
        """Return boxes as rows of (x1, y1, x2, y2, confidence, class index) in the image's pixels."""
        blob = self._letterbox(img)
        preds = self.session.run(None, {self.input_name: blob})[0][0]  # (300, 6): the model needs no NMS
        boxes = preds[preds[:, 4] > CONFIDENCE].copy()
        # Undo the letterbox: remove the padding, then the scaling
        h0, w0 = img.shape[:2]
        h1, w1 = blob.shape[2:]
        gain = min(h1 / h0, w1 / w0)
        pad_x = round((w1 - round(w0 * gain)) / 2 - 0.1)
        pad_y = round((h1 - round(h0 * gain)) / 2 - 0.1)
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x) / gain).clip(0, w0)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y) / gain).clip(0, h0)
        return boxes

    @staticmethod
    def _crop(img, box):
        """Cut out a box plus padding as an RGB image; parts past the edge are black, as with Pillow's crop."""
        x1, y1, x2, y2 = (round(v) for v in (box[0] - CROP_PADDING, box[1] - CROP_PADDING,
                                             box[2] + CROP_PADDING, box[3] + CROP_PADDING))
        h, w = img.shape[:2]
        crop = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
        sx1, sy1, sx2, sy2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
        crop[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = img[sy1:sy2, sx1:sx2]
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    def process(self, path, preview_path=None, preview_size=1280):
        """Find and read the codes in one image file. Optionally save a preview while it's decoded."""
        result = ImageResult()
        t0 = time.perf_counter()
        img = read_image(path)
        result.height, result.width = img.shape[:2]
        result.timings_ms["open"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        boxes = self.detect(img)
        result.timings_ms["model"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        for box in boxes:
            if self.names[int(box[5])] != CODE_CLASS:
                continue
            result.codes_found += 1
            crop = self._crop(img, box)
            decoded = pyrxing.read_barcode(crop)
            if not decoded:
                result.retries += 1
                # retry on a 2x upscale in case the code is small or blurry
                crop = crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS)
                decoded = pyrxing.read_barcode(crop)
            if decoded and decoded.text:
                result.texts.append(decoded.text)
        result.timings_ms["decode"] = (time.perf_counter() - t0) * 1000

        if preview_path and not os.path.exists(preview_path):
            t0 = time.perf_counter()
            save_preview(img, path, preview_path, preview_size)
            result.timings_ms["preview"] = (time.perf_counter() - t0) * 1000
        return result
