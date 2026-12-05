#!/usr/bin/env python3
"""Coral Vision: local object detection REST server for the Coral USB Accelerator.

Deepstack-compatible API:
    POST /v1/vision/detection   multipart form, field "image" (also accepts
                                "inputs[0]"), optional "min_confidence"
    -> {"success": true, "matches": [{"label", "confidence", "x_min",
        "y_min", "x_max", "y_max"}]}   coordinates in original-image pixels

    GET  /                       health/status JSON
    GET  /v1/vision/detection    plain-text server info

Runs on the Edge TPU when a Coral device is present, otherwise falls back
to CPU (with a loud warning in the log).
"""

import argparse
import logging
import os
import threading

import numpy as np
from PIL import Image
from flask import Flask, jsonify, request

log = logging.getLogger("coral-vision")


def ensure_file(path: str, url: str) -> str:
    """Download url to path once (cached across restarts)."""
    if os.path.isfile(path) and os.path.getsize(path) > 1024:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    log.info("downloading %s -> %s", url, path)
    import urllib.request

    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=300) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(tmp, path)
    log.info("downloaded %s (%d bytes)", path, os.path.getsize(path))
    return path


def load_labels(path: str) -> list:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return [line.strip() for line in fh if line.strip()]


class Detector:
    def __init__(self, model_path: str, labels: list):
        from ai_edge_litert.interpreter import Interpreter, load_delegate

        self.labels = labels
        self.lock = threading.Lock()
        device = "cpu"
        delegate_error = None
        for candidate in (
            "libedgetpu.so.1.0",
            "/lib/x86_64-linux-gnu/libedgetpu.so.1.0",
            "/usr/lib/libedgetpu.so.1.0",
        ):
            try:
                self.itp = Interpreter(
                    model_path=model_path,
                    experimental_delegates=[load_delegate(candidate)],
                )
                device = "edgetpu"
                break
            except Exception as exc:  # noqa: BLE001
                delegate_error = exc
        if device != "edgetpu":
            log.warning(
                "Edge TPU delegate unavailable (%s) — trying CPU. If this is "
                "unexpected, check that the Coral USB device is passed through "
                "to the VM.",
                delegate_error,
            )
            self.itp = Interpreter(model_path=model_path)
            try:
                self.itp.allocate_tensors()
            except Exception:
                raise SystemExit(
                    "Coral Vision: no Edge TPU device found, and this model "
                    "requires the Edge TPU runtime (custom op not resolvable "
                    "on CPU). Pass the Coral through to the VM and restart "
                    "the add-on, or set model_url to a plain CPU tflite model."
                )
        self.device = device
        self.model_path = model_path

        if device == "edgetpu":
            self.itp.allocate_tensors()
        self.in_detail = self.itp.get_input_details()[0]
        shape = self.in_detail["shape"]
        if shape[-1] in (1, 3):
            self.height, self.width = int(shape[1]), int(shape[2])
            self.channel_last = True
        else:
            self.height, self.width = int(shape[2]), int(shape[3])
            self.channel_last = False
        self.input_dtype = self.in_detail["dtype"]

        names = [d["name"].lower() for d in self.itp.get_output_details()]
        self.out_map = {}
        for key in ("boxes", "scores", "classes", "num_detections"):
            for d, name in zip(self.itp.get_output_details(), names):
                if key in name:
                    self.out_map[key] = d
                    break
        if {"boxes", "scores", "classes"} <= set(self.out_map):
            self.mode = "tfd4"
        elif len(self.itp.get_output_details()) == 1:
            self.mode = "single7"
        else:
            raise RuntimeError(
                "unsupported model output layout: " + ", ".join(names)
            )
        log.info(
            "model ready: device=%s input=%dx%d %s outputs=%s mode=%s",
            device,
            self.width,
            self.height,
            self.input_dtype.__name__,
            names,
            self.mode,
        )

    def detect(self, img: Image.Image, threshold: float) -> list:
        orig_w, orig_h = img.size
        resized = img.convert("RGB").resize(
            (self.width, self.height), Image.LANCZOS
        )
        arr = np.asarray(resized, dtype=np.uint8)
        if not self.channel_last:
            arr = np.transpose(arr, (2, 0, 1))
        if self.input_dtype == np.uint8:
            data = arr[np.newaxis, ...].astype(np.uint8)
        else:
            data = arr[np.newaxis, ...].astype(self.input_dtype)

        with self.lock:
            self.itp.set_tensor(self.in_detail["index"], data)
            self.itp.invoke()

            if self.mode == "tfd4":
                scores = np.reshape(
                    self.itp.get_tensor(self.out_map["scores"]), (-1,)
                )
                boxes = np.reshape(
                    self.itp.get_tensor(self.out_map["boxes"]), (-1, 4)
                )
                classes = np.reshape(
                    self.itp.get_tensor(self.out_map["classes"]), (-1,)
                )
                count = int(
                    np.reshape(
                        self.itp.get_tensor(self.out_map.get("num_detections",
                                                             self.out_map["scores"])),
                        (-1,),
                    )[0]
                )
                rows = [
                    (float(s), boxes[i][1], boxes[i][0], boxes[i][3], boxes[i][2],
                     int(classes[i]))
                    for i, s in enumerate(scores[:count])
                    if float(s) >= threshold
                ]
            else:
                # single tensor [1, N, 7]: image_id, score, yMin, xMin, yMax, xMax
                out = np.reshape(
                    self.itp.get_tensor(self.itp.get_output_details()[0]["index"]),
                    (-1, 7),
                )
                rows = [
                    (float(r[1]), float(r[2]), float(r[3]), float(r[5]), float(r[4]), -1)
                    for r in out
                    if float(r[1]) >= threshold
                ]

        matches = []
        for score, y_min, x_min, y_max, x_max, cls in rows:
            label = (
                self.labels[cls]
                if 0 <= cls < len(self.labels)
                else "class_%d" % cls
            )
            matches.append(
                {
                    "label": label,
                    "confidence": round(score, 4),
                    "x_min": max(0, int(round(float(x_min) * orig_w))),
                    "y_min": max(0, int(round(float(y_min) * orig_h))),
                    "x_max": min(orig_w, int(round(float(x_max) * orig_w))),
                    "y_max": min(orig_h, int(round(float(y_max) * orig_h))),
                }
            )
        return matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", default=os.environ.get("MODEL_DIR", "/data")
    )
    parser.add_argument(
        "--model-url",
        default=os.environ.get(
            "MODEL_URL",
            "https://github.com/google-coral/edgetpu/raw/master/test_data/"
            "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite",
        ),
    )
    parser.add_argument(
        "--labels-url",
        default=os.environ.get(
            "LABELS_URL",
            "https://raw.githubusercontent.com/google-coral/test_data/master/"
            "coco_labels.txt",
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=float(os.environ.get("THRESHOLD", "0.5")),
    )
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "5000")))
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    model_path = ensure_file(
        os.path.join(args.model_dir, "model.tflite"), args.model_url
    )
    labels_path = ensure_file(
        os.path.join(args.model_dir, "labels.txt"), args.labels_url
    )
    labels = load_labels(labels_path)
    detector = Detector(model_path, labels)

    app = Flask(__name__)

    @app.get("/")
    def health():
        return jsonify(
            {
                "ok": True,
                "device": detector.device,
                "model": os.path.basename(detector.model_path),
                "labels": len(labels),
            }
        )

    @app.get("/v1/vision/detection")
    def info():
        return "Coral Vision object-detection server (%s)\n" % detector.device

    @app.post("/v1/vision/detection")
    def detection():
        file = request.files.get("image") or request.files.get("inputs[0]")
        if file is None:
            return jsonify(success=False, error="missing 'image' form field"), 400
        threshold = request.values.get("min_confidence", type=float)
        if threshold is None:
            threshold = args.threshold
        try:
            img = Image.open(file.stream)
            from PIL import ImageOps

            img = ImageOps.exif_transpose(img)
        except Exception:  # noqa: BLE001
            return jsonify(success=False, error="invalid image"), 400
        try:
            matches = detector.detect(img, threshold)
        except Exception as exc:  # noqa: BLE001
            log.exception("detection failed")
            return jsonify(success=False, error=str(exc)), 500
        return jsonify(success=True, matches=matches)

    log.info("listening on 0.0.0.0:%d", args.port)
    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
