"""Self-hosted HTTP endpoint for explicit-image-classifier. Makes no outbound network calls.

Copyright 2026 Navendu Pottekkat. Licensed under the Apache License, Version 2.0.

POST /classify   body: raw image bytes, or multipart/form-data with a "file" field
                 ?threshold=-3.70  override the block threshold (logit z)
                 ?format=labels    return [{"label":"explicit","score"},{"label":"not_explicit","score"}]
GET  /healthz
"""
import io, json, math, os, socket, sys
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import BoundedSemaphore, Lock, Timer
from urllib.parse import parse_qs, urlparse

import numpy as np
import onnxruntime as ort

ort.disable_telemetry_events()  # ORT telemetry is on by default; our promise is zero outbound traffic
from PIL import Image, ImageOps

# A bare model.onnx, or the Hugging Face layout with onnx/model.onnx under the mounted folder.
MODEL = os.environ.get("MODEL_PATH") or next(
    (p for p in ("/model/model.onnx", "/model/onnx/model.onnx") if os.path.exists(p)), "/model/model.onnx")
# HF exports bake the model's default threshold t0 into the head (P(explicit) = sigmoid(z - t0)); give it here to recover z.
MODEL_T0 = float(os.environ.get("MODEL_T0", "-3.704980492591858"))
THRESHOLD = float(os.environ.get("THRESHOLD", MODEL_T0))
MAX_BYTES = int(os.environ.get("MAX_BYTES", str(20 * 1024 * 1024)))
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", "50000000"))
TIMEOUT = float(os.environ.get("TIMEOUT", "60"))
MAX_CONNECTIONS = int(os.environ.get("MAX_CONNECTIONS", "64"))
MAX_DECODES = int(os.environ.get("MAX_DECODES", "2"))
if not (math.isfinite(MODEL_T0) and math.isfinite(THRESHOLD)):
    raise SystemExit("MODEL_T0 and THRESHOLD must be finite numbers")

opts = ort.SessionOptions()
opts.intra_op_num_threads = int(os.environ.get("THREADS", "0"))
session = ort.InferenceSession(MODEL, opts, providers=["CPUExecutionProvider"])
run_lock = Lock()  # one session, many request threads; ORT already parallelizes inside a run
decode_slots = BoundedSemaphore(MAX_DECODES)  # a MAX_PIXELS image decodes to ~750 MiB, so cap how many decode at once
INPUT = session.get_inputs()[0]
SIZE = INPUT.shape[-1]
MEAN, STD = 0.5, 0.5
_here = os.path.dirname(MODEL)
_pre = next((p for p in (os.path.join(d, "preprocessor_config.json") for d in (_here, os.path.dirname(_here))) if os.path.exists(p)), "")  # HF puts onnx/ one level down
if _pre:  # HF export: trust its own preprocessing over our defaults
    _c = json.load(open(_pre))
    SIZE = _c.get("size", {}).get("height", SIZE)
    MEAN, STD = np.float32(_c.get("image_mean", MEAN)), np.float32(_c.get("image_std", STD))
if not isinstance(SIZE, int):
    raise SystemExit(f"model input {INPUT.shape} has no fixed size and no preprocessor_config.json")


def preprocess(data: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(data))
    if img.width * img.height > MAX_PIXELS:  # checked before decode: a few KB of PNG can expand to GBs
        raise ValueError(f"image over {MAX_PIXELS} pixels")
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P") or "transparency" in img.info:  # RGB and L PNGs can carry a color key
        # transparent pixels composite on white, as a browser shows them
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    a = np.asarray(img.convert("RGB"))
    x = (resize_bilinear(a, SIZE) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def _axis(n_in: int, n_out: int):
    src = np.maximum((np.arange(n_out, dtype=np.float64) + 0.5) * (n_in / n_out) - 0.5, 0)
    lo = np.minimum(src.astype(np.int64), n_in - 1)
    return lo, np.minimum(lo + 1, n_in - 1), (src - lo).astype(np.float32)


def resize_bilinear(a: np.ndarray, size: int) -> np.ndarray:
    """Squash HxWx3 to size x size like torch interpolate(bilinear, align_corners=False, antialias=False).
    The thresholds and published numbers were measured this way; PIL's resize antialiases on downscale
    and shifts scores."""
    y0, y1, wy = _axis(a.shape[0], size)
    x0, x1, wx = _axis(a.shape[1], size)
    # Gather at output resolution so a 1,000,000x1 image can't allocate size x width floats.
    # Same float32 ops in the same order as interpolating whole rows first, so results are bit-identical.
    y0, y1, wy = y0[:, None], y1[:, None], wy[:, None, None]
    left = a[y0, x0] * (1 - wy) + a[y1, x0] * wy
    right = a[y0, x1] * (1 - wy) + a[y1, x1] * wy
    return left * (1 - wx)[None, :, None] + right * wx[None, :, None]


def classify(data: bytes) -> float:
    return infer(preprocess(data))


def infer(x: np.ndarray) -> float:
    with run_lock:
        l = session.run(None, {INPUT.name: x})[0][0]
    if len(l) == 1:
        return float(l[0])
    if INPUT.name == "pixel_values":  # HF export: [not_explicit, explicit] = [-(z-t0)/2, (z-t0)/2]
        return float(l[1] - l[0]) + MODEL_T0
    return float(l[0] - l[1])  # extension export: [z, 0], so softmax(...)[0] == sigmoid(z)


def multipart_file(content_type: str, body: bytes) -> bytes:
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body)
    for part in msg.iter_parts():
        if part.get_param("name", header="content-disposition") == "file":
            return part.get_payload(decode=True)
    raise ValueError('multipart body has no "file" field')


class Handler(BaseHTTPRequestHandler):
    server_version = "explicit-image-classifier"
    timeout = TIMEOUT  # idle limit on every socket op, including writes to a client that stops reading

    def setup(self):
        super().setup()
        # One deadline for request line, headers and body: a client sending a byte at a time never trips the idle limit.
        self.expired = False
        self.deadline = Timer(TIMEOUT, self._expire)
        self.deadline.daemon = True
        self.deadline.start()

    def _expire(self):
        self.expired = True
        try:
            self.connection.shutdown(socket.SHUT_RD)  # wakes the blocked read with EOF
        except OSError:
            pass

    def parse_request(self):
        return super().parse_request() and not self.expired

    def finish(self):
        self.deadline.cancel()
        super().finish()

    def _send(self, code: int, obj) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlparse(self.path).path == "/healthz":
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/classify":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._send(400, {"error": "invalid Content-Length"})
        if n <= 0:
            return self._send(400, {"error": "empty body"})
        if n > MAX_BYTES:
            return self._send(413, {"error": f"body over {MAX_BYTES} bytes"})
        try:
            body = self.rfile.read(n)
        except OSError:
            body = b""
        self.deadline.cancel()
        if self.expired or len(body) < n:
            self.close_connection = True
            return
        q = parse_qs(url.query)
        try:
            ctype = self.headers.get("Content-Type", "")
            data = multipart_file(ctype, body) if ctype.startswith("multipart/") else body
            threshold = float(q.get("threshold", [THRESHOLD])[0])
            if not math.isfinite(threshold):
                raise ValueError("threshold must be a finite number")
            with decode_slots:
                x = preprocess(data)
        except Exception as e:  # unreadable image or bad query: the caller's input, not a server fault
            return self._send(400, {"error": str(e)})
        try:
            z = infer(x)
        except Exception:
            return self._send(500, {"error": "inference failed"})
        # relative to the threshold, so score >= 0.5 or the top label blocks exactly what `explicit` blocks
        explicit = z >= threshold
        d = max(-60.0, min(60.0, z - threshold))
        p = 1 / (1 + math.exp(-d))
        if q.get("format", [""])[0] == "labels":  # the shape of a transformers image-classification pipeline
            labels = [{"label": "explicit", "score": p}, {"label": "not_explicit", "score": 1 - p}]
            return self._send(200, labels if explicit else labels[::-1])  # order by the decision: p rounds to 0.5 right at the threshold
        self._send(200, {"explicit": explicit, "z": round(z, 4), "threshold": threshold})

    def log_message(self, fmt, *args):  # no request logging: image endpoints shouldn't leave traces by default
        pass


class Server(ThreadingHTTPServer):
    """Caps live connections; past the cap, new ones wait in the listen backlog instead of spawning threads."""
    slots = BoundedSemaphore(MAX_CONNECTIONS)

    def process_request(self, request, client_address):
        self.slots.acquire()
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    print(f"explicit-image-classifier on :{port} (model {MODEL}, threshold {THRESHOLD})", file=sys.stderr, flush=True)
    Server(("0.0.0.0", port), Handler).serve_forever()
