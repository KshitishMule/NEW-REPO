"""
=============================================================================
 Pi Face Recognition + Motor Follow  —  MERGED with NURO Agent Vision
=============================================================================
 Combines:
   • Live MJPEG stream (port 5001) with face boxes + confidence labels
   • Motor control (L298N, BOARD pins 11/13/16/18) — follows known faces
   • NURO-style face database via FastAPI backend (port 8000)
   • Pending-face sync from Flask dashboard (port 5000)
   • Motor override from either dashboard or NURO voice agent

 Run alongside:
   python backend_merged.py   ← unified backend (port 5000 + 8000)
   python agent.py            ← NURO voice agent (optional)

 Requirements:
   pip install face_recognition opencv-python picamera2 numpy requests
=============================================================================
"""

import cv2
import numpy as np
import face_recognition
import pickle
import os
import time
import threading
import requests
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

# ── Camera import ─────────────────────────────────────────────────────────────
try:
    from picamera2 import Picamera2
    USE_PICAMERA2 = True
except ImportError:
    try:
        import picamera
        import picamera.array
        USE_PICAMERA2 = False
    except ImportError:
        raise RuntimeError("Neither picamera2 nor picamera found.")

# =============================================================================
# CONFIGURATION
# =============================================================================

FLASK_BACKEND_URL = "http://localhost:5000"   # Face-recognition dashboard
NURO_BACKEND_URL  = "http://localhost:8000"   # NURO FastAPI backend

KNOWN_FACES_DB    = "known_faces.pkl"
UNKNOWN_SAVE_DIR  = "unknown_faces"
CAPTURE_WIDTH     = 640
CAPTURE_HEIGHT    = 480
RECOGNITION_FREQ  = 10         # run recognition every N frames
CONFIDENCE_THRESH = 0.40      # min confidence to accept a face match
STREAM_PORT       = 5001

os.makedirs(UNKNOWN_SAVE_DIR, exist_ok=True)

# =============================================================================
# MOTOR CONTROL  (L298N — BOARD numbering, plain HIGH/LOW, no PWM)
# =============================================================================
#  Wiring:
#    IN1 = pin 11  →  Left  motor forward
#    IN2 = pin 13  →  Left  motor backward
#    IN3 = pin 16  →  Right motor forward
#    IN4 = pin 18  →  Right motor backward

IN1 = 11
IN2 = 13
IN3 = 16
IN4 = 18

# ── Follow tuning ─────────────────────────────────────────────────────────────
DEAD_ZONE       = 0.15   # ±15 % of frame width = "centred" (no turn needed)
FOLLOW_CONF_MIN = 0.45   # ignore faces below this confidence for following
FOLLOW_NAME     = None   # None = follow any known person; "Alice" = only Alice
FACE_SIZE_STOP  = 0.40   # stop when face fills >40 % of frame height (close enough)
MOTOR_TIMEOUT   = 1.5    # seconds of no face before issuing STOP

try:
    import RPi.GPIO as GPIO
    GPIO.setmode(GPIO.BOARD)
    for _pin in (IN1, IN2, IN3, IN4):
        GPIO.setup(_pin, GPIO.OUT)
        GPIO.output(_pin, GPIO.LOW)
    MOTORS_AVAILABLE = True
    print("[MOTOR] GPIO initialised — BOARD mode, pins 11/13/16/18.")
except Exception as _gpio_err:
    MOTORS_AVAILABLE = False
    print(f"[MOTOR] GPIO not available ({_gpio_err}). Simulation mode.")

_motor_state    = "STOP"
_motor_lock     = threading.Lock()
_last_face_time = 0.0


def _set_pins(lf: bool, lb: bool, rf: bool, rb: bool):
    """Drive IN1-IN4 HIGH/LOW.  No-op if GPIO unavailable."""
    if not MOTORS_AVAILABLE:
        return
    GPIO.output(IN1, GPIO.HIGH if lf else GPIO.LOW)
    GPIO.output(IN2, GPIO.HIGH if lb else GPIO.LOW)
    GPIO.output(IN3, GPIO.HIGH if rf else GPIO.LOW)
    GPIO.output(IN4, GPIO.HIGH if rb else GPIO.LOW)


def motor_command(cmd: str):
    """
    Apply a motor command.
    cmd ∈ {FORWARD, BACKWARD, LEFT, RIGHT, STOP}
    Skips if the command hasn't changed (avoids GPIO chatter).
    Reports state to both backends.
    """
    global _motor_state
    cmd = cmd.upper()
    with _motor_lock:
        if _motor_state == cmd:
            return
        _motor_state = cmd

    PIN_MAP = {
        #            LF     LB     RF     RB
        "FORWARD":  (True,  False, True,  False),
        "BACKWARD": (False, True,  False, True),
        "LEFT":     (False, False, True,  False),   # pivot left
        "RIGHT":    (True,  False, False, False),   # pivot right
        "STOP":     (False, False, False, False),
    }
    _set_pins(*PIN_MAP.get(cmd, (False, False, False, False)))
    print(f"[MOTOR] → {cmd}")

    # Best-effort report to both backends
    for url in (FLASK_BACKEND_URL, NURO_BACKEND_URL):
        try:
            requests.post(f"{url}/api/motor_status",
                          json={"command": cmd}, timeout=1)
        except Exception:
            pass


def motor_cleanup():
    motor_command("STOP")
    if MOTORS_AVAILABLE:
        GPIO.cleanup()


def decide_motor(results: list, frame_w: int):
    """
    Choose motor direction based on target-face position in the frame.

    results  : list of (top, right, bottom, left, name, confidence)
    frame_w  : frame width in pixels
    """
    global _last_face_time

    targets = [
        r for r in results
        if r[4] != "Unknown"
        and r[5] >= FOLLOW_CONF_MIN
        and (FOLLOW_NAME is None or r[4] == FOLLOW_NAME)
    ]

    if not targets:
        if time.time() - _last_face_time > MOTOR_TIMEOUT:
            motor_command("STOP")
        return

    # Track the largest (closest) face
    targets.sort(key=lambda r: (r[1] - r[3]) * (r[2] - r[0]), reverse=True)
    top, right, bottom, left, name, conf = targets[0]
    _last_face_time = time.time()

    face_cx   = (left + right) / 2.0
    frame_cx  = frame_w / 2.0
    offset    = (face_cx - frame_cx) / frame_w      # –0.5 … +0.5
    face_frac = (bottom - top) / CAPTURE_HEIGHT     # fraction of frame height

    if abs(offset) > DEAD_ZONE:
        motor_command("LEFT" if offset < 0 else "RIGHT")
    elif face_frac >= FACE_SIZE_STOP:
        motor_command("STOP")      # person is close enough — hold position
    else:
        motor_command("FORWARD")


# =============================================================================
# MJPEG STREAM SERVER
# =============================================================================

_stream_lock = threading.Lock()
_jpeg_frame  = b""


def set_frame(jpg: bytes):
    global _jpeg_frame
    with _stream_lock:
        _jpeg_frame = jpg


def get_frame() -> bytes:
    with _stream_lock:
        return _jpeg_frame


class StreamHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                while True:
                    jpg = get_frame()
                    if jpg:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                    time.sleep(0.05)
            except Exception:
                pass

        elif self.path == "/snapshot":
            jpg = get_frame()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(jpg)

        else:
            self.send_response(404)
            self.end_headers()


def start_stream_server():
    server = HTTPServer(("0.0.0.0", STREAM_PORT), StreamHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f"[STREAM] MJPEG server → http://0.0.0.0:{STREAM_PORT}/stream")


# =============================================================================
# FACE DATABASE  (dual-source: NURO FastAPI + local pickle fallback)
# =============================================================================

class FaceDatabase:
    """
    Loads faces from the NURO FastAPI backend first.
    Falls back to the local pickle file if the backend is unreachable.
    """

    def __init__(self, db_path: str = KNOWN_FACES_DB):
        self.db_path   = db_path
        self.encodings = []
        self.names     = []
        self.load()

    def load(self):
        if not self._load_from_nuro():
            self._load_from_pickle()

    def _load_from_nuro(self) -> bool:
        try:
            r = requests.get(f"{NURO_BACKEND_URL}/faces/known/encodings",
                             timeout=3)
            if r.status_code == 200:
                faces = r.json().get("known_faces", [])
                self.encodings = [np.array(f["encoding"]) for f in faces]
                self.names     = [f["name"] for f in faces]
                print(f"[DB] Loaded {len(self.names)} face(s) from NURO backend.")
                return True
        except Exception as e:
            print(f"[DB] NURO backend unreachable ({e}), falling back to pickle.")
        return False

    def _load_from_pickle(self):
        if os.path.exists(self.db_path):
            with open(self.db_path, "rb") as f:
                data = pickle.load(f)
            self.encodings = data.get("encodings", [])
            self.names     = data.get("names", [])
            print(f"[DB] Loaded {len(self.names)} face(s) from pickle.")
        else:
            print("[DB] No database found — starting empty.")

    def _save_pickle(self):
        with open(self.db_path, "wb") as f:
            pickle.dump({"encodings": self.encodings,
                         "names":     self.names}, f)

    def add_face(self, name: str, encoding: np.ndarray):
        self.encodings.append(encoding)
        self.names.append(name)
        self._save_pickle()
        print(f"[DB] Added face for '{name}'.")

    def identify(self, encoding: np.ndarray):
        if not self.encodings:
            return "Unknown", 0.0
        distances  = face_recognition.face_distance(self.encodings, encoding)
        best_idx   = int(np.argmin(distances))
        confidence = 1.0 - float(distances[best_idx])
        if confidence >= CONFIDENCE_THRESH:
            return self.names[best_idx], confidence
        return "Unknown", confidence

    def reload(self):
        self.load()


# =============================================================================
# CAMERA HELPERS
# =============================================================================

def init_camera():
    if USE_PICAMERA2:
        cam = Picamera2()
        cfg = cam.create_preview_configuration(
            main={"size": (CAPTURE_WIDTH, CAPTURE_HEIGHT), "format": "RGB888"}
        )
        cam.configure(cfg)
        cam.start()
        time.sleep(0.5)
        return cam
    else:
        cam = picamera.PiCamera()
        cam.resolution = (CAPTURE_WIDTH, CAPTURE_HEIGHT)
        cam.framerate  = 24
        time.sleep(0.5)
        return cam


def capture_frame(cam):
    if USE_PICAMERA2:
        return cam.capture_array()
    else:
        raw = picamera.array.PiRGBArray(cam)
        cam.capture(raw, format="bgr", use_video_port=True)
        frame_bgr = raw.array
        raw.truncate(0)
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


# =============================================================================
# DRAWING
# =============================================================================

def draw_results(frame_rgb, results):
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    for (top, right, bottom, left, name, conf) in results:
        colour = (0, 200, 80) if name != "Unknown" else (0, 50, 255)
        cv2.rectangle(frame_bgr, (left, top), (right, bottom), colour, 2)
        label = f"{name}  {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame_bgr,
                      (left, bottom),
                      (left + tw + 8, bottom + th + 10),
                      colour, cv2.FILLED)
        cv2.putText(frame_bgr, label,
                    (left + 4, bottom + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # Show motor direction top-left
    with _motor_lock:
        cur_cmd = _motor_state
    dir_colour = {
        "FORWARD":  (0, 200, 80),
        "BACKWARD": (0, 140, 255),
        "LEFT":     (0, 200, 255),
        "RIGHT":    (0, 200, 255),
        "STOP":     (180, 180, 180),
    }.get(cur_cmd, (180, 180, 180))
    cv2.putText(frame_bgr, f"Motor: {cur_cmd}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, dir_colour, 2, cv2.LINE_AA)

    return frame_bgr


# =============================================================================
# BACKEND COMMUNICATION
# =============================================================================

def notify_flask(event: str, payload: dict):
    try:
        requests.post(f"{FLASK_BACKEND_URL}/api/event",
                      json={"event": event, **payload}, timeout=2)
    except Exception:
        pass


def notify_nuro(name: str, confidence: float, image_path: str = ""):
    try:
        requests.post(f"{NURO_BACKEND_URL}/faces/event",
                      json={"name": name,
                            "confidence": confidence,
                            "image_path": image_path},
                      timeout=2)
    except Exception:
        pass


def fetch_pending_faces() -> list:
    """
    Poll Flask backend for new faces or motor overrides queued by the dashboard.
    """
    try:
        r = requests.get(f"{FLASK_BACKEND_URL}/api/pending_faces", timeout=2)
        if r.status_code == 200:
            return r.json().get("faces", [])
    except Exception:
        pass
    return []


def upload_unknown_face(image_path: str):
    try:
        with open(image_path, "rb") as f:
            requests.post(f"{FLASK_BACKEND_URL}/api/unknown_face",
                          files={"image": f}, timeout=5)
    except Exception:
        pass


# =============================================================================
# MAIN LOOP
# =============================================================================

def main():
    db  = FaceDatabase(KNOWN_FACES_DB)
    cam = init_camera()
    start_stream_server()

    frame_count      = 0
    last_db_sync     = time.time()
    last_results     = []
    unknown_cooldown = {}

    print(f"[INFO] FOLLOW_NAME    = {FOLLOW_NAME!r}  (None = any known person)")
    print(f"[INFO] MOTORS_AVAIL   = {MOTORS_AVAILABLE}")
    print("[INFO] Press Ctrl+C to quit.\n")

    try:
        while True:
            frame_rgb = capture_frame(cam)
            frame_count += 1
            # Save latest frame to disk for agent.py to use
            try:
                cv2.imwrite("/tmp/latest_frame.jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
            except Exception:
                pass
            time.sleep(0.1)  # limit to ~10 FPS

            # ── Sync with Flask dashboard every 10 s ──────────────────────────
            if time.time() - last_db_sync > 10:
                pending = fetch_pending_faces()
                for item in pending:
                    if item.get("__motor_override__"):
                        motor_command(item["command"])
                        continue
                    name = item.get("name")
                    enc  = item.get("encoding")
                    if name and enc is not None:
                        db.add_face(name, np.array(enc))
                        notify_flask("face_added_to_pi", {"name": name})
                db.reload()   # re-sync with NURO backend too
                last_db_sync = time.time()

            # ── Face recognition ─────────────────────────────────────────────
            if frame_count % RECOGNITION_FREQ == 0:
                small = cv2.resize(frame_rgb, (0, 0), fx=0.5, fy=0.5)
                locs  = face_recognition.face_locations(small, model="hog")
                encs  = face_recognition.face_encodings(small, locs)

                last_results = []
                for (top, right, bottom, left), enc in zip(locs, encs):
                    top, right, bottom, left = (
                        top * 2, right * 2, bottom * 2, left * 2)
                    name, conf = db.identify(enc)

                    if name == "Unknown":
                        loc_key = (top // 50, left // 50)
                        now     = time.time()
                        if now - unknown_cooldown.get(loc_key, 0) > 120:
                            unknown_cooldown[loc_key] = now
                            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                            path = os.path.join(UNKNOWN_SAVE_DIR,
                                                f"unknown_{ts}.jpg")
                            crop = frame_rgb[top:bottom, left:right]
                            cv2.imwrite(path,
                                        cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                            upload_unknown_face(path)
                            notify_flask("unknown_face_detected",
                                        {"timestamp": ts, "snapshot": path})
                            print(f"[ALERT] Unknown face → {path}")
                    else:
                        iso_ts = datetime.now().isoformat()
                        notify_flask("face_recognised",
                                     {"name":      name,
                                      "confidence": round(conf, 3),
                                      "timestamp":  iso_ts})
                        notify_nuro(name, round(conf, 3))
                        print(f"[MATCH] {name} ({conf:.1%})")

                    last_results.append(
                        (top, right, bottom, left, name, conf))

                # ── Motor follow decision ─────────────────────────────────────
                decide_motor(last_results, CAPTURE_WIDTH)

            # ── Push MJPEG frame ─────────────────────────────────────────────
            annotated = draw_results(frame_rgb, last_results)
            _, jpg    = cv2.imencode(
                ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
            set_frame(jpg.tobytes())

    finally:
        motor_cleanup()
        if USE_PICAMERA2:
            cam.stop()
        else:
            cam.close()
        print("[INFO] Camera closed and motors stopped.")


if __name__ == "__main__":
    main()
