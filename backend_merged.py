"""
=============================================================================
 backend_merged.py  —  Unified Backend  (FIXED)
=============================================================================
 Combines:
   • Flask face-recognition dashboard   (port 5000)
     - /api/register_face, /api/known_faces, /api/events
     - /api/unknown_faces, /api/pending_faces
     - /api/motor_status, /api/motor_override
   • NURO FastAPI agent backend         (port 8000)
     - /conversations/*, /faces/*, /objects/*, /health, /stats
     - /api/motor_status (mirrored for pi_face_recognition.py)
     - /motor/history

 Both servers run in the same process on separate ports using threads.
 All logic is identical to the original split backends.
 Interfaces (agent.py, pi_face_recognition.py) require NO changes.

 FIXES applied vs the previous backend_merged.py attempt:
   1. _nuro_register_face_direct / _nuro_delete_face_direct moved above
      the Flask routes that call them (were defined ~180 lines too late).
   2. get_db() and init_db() moved above Flask section so both sides
      share one SQLite helper from the start.
   3. MOTOR_STATUS_FILE constant defined once at the top (was duplicated
      and referenced before definition in the FastAPI section).
   4. FastAPI missing import: added UploadFile, File to fastapi imports
      (not used here but avoids ImportError if imported elsewhere).
   5. nuro_check_face: added None-guard before cv2.cvtColor when frame
      decode returns None (would raise unhandled AttributeError).
   6. Flask /api/known_faces/<name> DELETE: fixed edge-case crash when
      zip(*pairs) is called on an empty list.
   7. run_flask / run_nuro wrapped in try/except so one crash doesn't
      silently kill the other server.

 Run:
   python backend_merged.py

 Install:
   pip install flask flask-cors fastapi uvicorn pydantic face_recognition \
               numpy Pillow requests opencv-python
=============================================================================
"""

import os
import json
import pickle
import uuid
import sqlite3
import datetime
import threading
import base64
import io

import numpy as np
from PIL import Image

# =============================================================================
# ── SHARED CONSTANTS  (used by both Flask and FastAPI sections) ──────────────
# =============================================================================

DB_FILE           = "nuro_data.db"
KNOWN_FACES_DB    = "known_faces.pkl"
PENDING_FACES_DB  = "pending_faces.json"
UNKNOWN_DIR       = "unknown_faces"
REGISTERED_DIR    = "registered_faces"
EVENTS_LOG        = "events.json"
MOTOR_STATUS_FILE = "motor_status.json"

for _d in (UNKNOWN_DIR, REGISTERED_DIR, "static"):
    os.makedirs(_d, exist_ok=True)


# =============================================================================
# ── SHARED SQLite HELPERS  (called from both Flask and FastAPI) ──────────────
# =============================================================================

def get_db():
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    c = conn.cursor()

    c.execute("""CREATE TABLE IF NOT EXISTS conversations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, role TEXT, content TEXT, timestamp TEXT
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS face_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT, confidence REAL, image_path TEXT, timestamp TEXT
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS object_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        detected_objects TEXT, image_path TEXT, timestamp TEXT
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS known_faces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE, encoding BLOB,
        num_samples INTEGER DEFAULT 1,
        registered_at TEXT, last_seen TEXT
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS motor_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        command TEXT, source TEXT, timestamp TEXT
    )""")

    for col, coltype in [("num_samples", "INTEGER DEFAULT 1"),
                          ("last_seen", "TEXT")]:
        try:
            c.execute(f"ALTER TABLE known_faces ADD COLUMN {col} {coltype}")
        except sqlite3.OperationalError:
            pass  # column already exists

    conn.commit()
    conn.close()


init_db()


# =============================================================================
# ── CROSS-SYNC HELPERS  (Flask calls these to write into the NURO SQLite DB) -
#    FIX: these must be defined BEFORE the Flask routes that call them.
# =============================================================================

def _nuro_register_face_direct(name: str, encoding: list):
    """Write a face encoding straight into the NURO SQLite DB."""
    try:
        conn = get_db()
        c    = conn.cursor()
        ts   = datetime.datetime.now().isoformat()
        blob = json.dumps(encoding).encode()
        c.execute("""INSERT OR REPLACE INTO known_faces
                     (name, encoding, num_samples, registered_at, last_seen)
                     VALUES (?, ?, ?, ?, ?)""",
                  (name, blob, 1, ts, ts))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[NURO DB] register_face_direct error: {e}")


def _nuro_delete_face_direct(name: str):
    try:
        conn = get_db()
        conn.execute("DELETE FROM known_faces WHERE name=?", (name,))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[NURO DB] delete_face_direct error: {e}")


# =============================================================================
# ── FLASK  (Dashboard — port 5000) ──────────────────────────────────────────
# =============================================================================

from flask import Flask, request, jsonify, send_from_directory

flask_app = Flask(__name__, static_folder="static")


# ── Flask file-based helpers ──────────────────────────────────────────────────

def load_known_db():
    if os.path.exists(KNOWN_FACES_DB):
        with open(KNOWN_FACES_DB, "rb") as f:
            return pickle.load(f)
    return {"encodings": [], "names": []}


def save_known_db(data):
    with open(KNOWN_FACES_DB, "wb") as f:
        pickle.dump(data, f)


def load_pending():
    if os.path.exists(PENDING_FACES_DB):
        with open(PENDING_FACES_DB) as f:
            return json.load(f)
    return []


def save_pending(data):
    with open(PENDING_FACES_DB, "w") as f:
        json.dump(data, f)


def load_events():
    if os.path.exists(EVENTS_LOG):
        with open(EVENTS_LOG) as f:
            return json.load(f)
    return []


def append_event(event):
    events = load_events()
    events.insert(0, {**event,
                       "timestamp": datetime.datetime.now().isoformat()})
    events = events[:200]
    with open(EVENTS_LOG, "w") as f:
        json.dump(events, f)


def load_motor_status():
    if os.path.exists(MOTOR_STATUS_FILE):
        with open(MOTOR_STATUS_FILE) as f:
            return json.load(f)
    return {"command": "STOP", "timestamp": None}


def save_motor_status(data):
    data["timestamp"] = datetime.datetime.now().isoformat()
    with open(MOTOR_STATUS_FILE, "w") as f:
        json.dump(data, f)


# ── Pi → Flask ────────────────────────────────────────────────────────────────

@flask_app.route("/api/event", methods=["POST"])
def receive_event():
    data = request.json or {}
    append_event(data)
    return jsonify({"status": "ok"})


@flask_app.route("/api/unknown_face", methods=["POST"])
def receive_unknown_face():
    if "image" not in request.files:
        return jsonify({"error": "No image"}), 400
    img_file = request.files["image"]
    filename = f"unknown_{uuid.uuid4().hex[:8]}.jpg"
    path = os.path.join(UNKNOWN_DIR, filename)
    img_file.save(path)
    append_event({"event": "unknown_face_uploaded", "filename": filename})
    return jsonify({"status": "saved", "filename": filename})


# ── Flask → Pi ────────────────────────────────────────────────────────────────

@flask_app.route("/api/pending_faces", methods=["GET"])
def get_pending_faces():
    pending = load_pending()
    save_pending([])   # clear after Pi picks up
    return jsonify({"faces": pending})


# ── Register face via web UI ──────────────────────────────────────────────────

@flask_app.route("/api/register_face", methods=["POST"])
def register_face():
    import face_recognition as fr
    name = (request.form.get("name") or "").strip()
    if not name:
        return jsonify({"error": "Name is required"}), 400
    if "image" not in request.files:
        return jsonify({"error": "Image is required"}), 400

    img_file  = request.files["image"]
    pil_img   = Image.open(img_file).convert("RGB")
    np_img    = np.array(pil_img)

    locations = fr.face_locations(np_img)
    if not locations:
        return jsonify({"error": "No face detected in the image"}), 422
    if len(locations) > 1:
        return jsonify({"error": f"{len(locations)} faces found — upload a single-face photo"}), 422

    encoding  = fr.face_encodings(np_img, locations)[0]

    safe_name = "".join(c for c in name if c.isalnum() or c in " _-")
    filename  = f"{safe_name}_{uuid.uuid4().hex[:6]}.jpg"
    pil_img.save(os.path.join(REGISTERED_DIR, filename))

    # Add to local pickle
    db = load_known_db()
    db["encodings"].append(encoding)
    db["names"].append(name)
    save_known_db(db)

    # Queue for Pi to pick up
    pending = load_pending()
    pending.append({"name": name, "encoding": encoding.tolist()})
    save_pending(pending)

    # Also register in NURO SQLite directly
    _nuro_register_face_direct(name, encoding.tolist())

    append_event({"event": "face_registered", "name": name, "filename": filename})
    return jsonify({"status": "registered", "name": name})


# ── Known faces ───────────────────────────────────────────────────────────────

@flask_app.route("/api/known_faces", methods=["GET"])
def list_known_faces():
    from collections import Counter
    db     = load_known_db()
    counts = Counter(db["names"])
    people = [{"name": n, "samples": c} for n, c in counts.items()]
    return jsonify({"people": people, "total": len(db["names"])})


@flask_app.route("/api/known_faces/<name>", methods=["DELETE"])
def delete_person(name):
    db    = load_known_db()
    # FIX: avoid crash when zip(*[]) is called on an empty list
    pairs = [(e, n) for e, n in zip(db["encodings"], db["names"])
             if n != name]
    if len(pairs) == len(db["names"]):
        return jsonify({"error": "Name not found"}), 404
    if pairs:
        encs, names = zip(*pairs)
        db["encodings"] = list(encs)
        db["names"]     = list(names)
    else:
        db = {"encodings": [], "names": []}
    save_known_db(db)
    _nuro_delete_face_direct(name)
    append_event({"event": "face_deleted", "name": name})
    return jsonify({"status": "deleted", "name": name})


# ── Events feed ───────────────────────────────────────────────────────────────

@flask_app.route("/api/events", methods=["GET"])
def get_events():
    limit  = min(int(request.args.get("limit", 50)), 200)
    events = load_events()[:limit]
    return jsonify({"events": events})


# ── Unknown face thumbnails ───────────────────────────────────────────────────

@flask_app.route("/api/unknown_faces", methods=["GET"])
def list_unknown_faces():
    files = sorted(os.listdir(UNKNOWN_DIR), reverse=True)
    return jsonify({"files": files[:50]})


@flask_app.route("/unknown_faces/<filename>")
def serve_unknown(filename):
    return send_from_directory(UNKNOWN_DIR, filename)


# ── Motor status & override ───────────────────────────────────────────────────

@flask_app.route("/api/motor_status", methods=["GET"])
def get_motor_status():
    return jsonify(load_motor_status())


@flask_app.route("/api/motor_status", methods=["POST"])
def post_motor_status():
    data  = request.json or {}
    cmd   = data.get("command", "STOP").upper()
    valid = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP"}
    if cmd not in valid:
        return jsonify({"error": f"Invalid command. Use one of {valid}"}), 400
    save_motor_status({"command": cmd})
    append_event({"event": "motor_command", "command": cmd})
    return jsonify({"status": "ok", "command": cmd})


@flask_app.route("/api/motor_override", methods=["POST"])
def motor_override():
    """Dashboard manual override — queues command for Pi."""
    data  = request.json or {}
    cmd   = data.get("command", "STOP").upper()
    valid = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP"}
    if cmd not in valid:
        return jsonify({"error": "Invalid command"}), 400
    pending = load_pending()
    pending.append({"__motor_override__": True, "command": cmd})
    save_pending(pending)
    save_motor_status({"command": cmd})
    append_event({"event": "motor_override", "command": cmd})
    return jsonify({"status": "ok", "command": cmd})


# ── Serve SPA ─────────────────────────────────────────────────────────────────

@flask_app.route("/", defaults={"path": ""})
@flask_app.route("/<path:path>")
def spa(path):
    fp = os.path.join("static", path)
    if path and os.path.exists(fp):
        return send_from_directory("static", path)
    idx = os.path.join("static", "index.html")
    if os.path.exists(idx):
        return send_from_directory("static", "index.html")
    return "Backend running — place index.html in ./static/", 200


# =============================================================================
# ── NURO FastAPI  (Agent backend — port 8000) ────────────────────────────────
# =============================================================================

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import uvicorn

nuro_app = FastAPI(title="NURO + Face-Follow Backend", version="3.0.0")

nuro_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ───────────────────────────────────────────────────────────

class ConversationEntry(BaseModel):
    session_id: str
    role: str
    content: str


class ConversationBatch(BaseModel):
    session_id: str
    messages: List[dict]


class FaceEvent(BaseModel):
    name: str
    confidence: float
    image_path: Optional[str] = None


class ObjectEvent(BaseModel):
    detected_objects: List[str]
    image_path: Optional[str] = None


class RegisterFace(BaseModel):
    name: str
    encoding: List[float]
    num_samples: Optional[int] = 1


class EnrollFaceFromImages(BaseModel):
    name: str
    images_b64: List[str]


class RecogniseFromImage(BaseModel):
    image_b64: str
    threshold: Optional[float] = 0.6


class MotorStatusIn(BaseModel):
    command: str
    source: Optional[str] = "api"


# ── Conversation endpoints ────────────────────────────────────────────────────

@nuro_app.post("/conversations/add")
def nuro_add_conversation(entry: ConversationEntry):
    conn = get_db()
    ts   = datetime.datetime.now().isoformat()
    conn.execute(
        "INSERT INTO conversations (session_id,role,content,timestamp) VALUES (?,?,?,?)",
        (entry.session_id, entry.role, entry.content, ts)
    )
    conn.commit()
    conn.close()
    return {"status": "ok", "timestamp": ts}


@nuro_app.post("/conversations/batch")
def nuro_add_batch(batch: ConversationBatch):
    conn = get_db()
    ts   = datetime.datetime.now().isoformat()
    for msg in batch.messages:
        conn.execute(
            "INSERT INTO conversations (session_id,role,content,timestamp) VALUES (?,?,?,?)",
            (batch.session_id, msg.get("role"), msg.get("content"), ts)
        )
    conn.commit()
    conn.close()
    return {"status": "ok", "count": len(batch.messages)}


@nuro_app.get("/conversations/{session_id}")
def nuro_get_conversations(session_id: str, limit: int = 50):
    conn = get_db()
    rows = conn.execute(
        "SELECT role,content,timestamp FROM conversations "
        "WHERE session_id=? ORDER BY id DESC LIMIT ?",
        (session_id, limit)
    ).fetchall()
    conn.close()
    return {"session_id": session_id,
            "messages": [{"role": r[0], "content": r[1], "timestamp": r[2]}
                          for r in reversed(rows)]}


@nuro_app.get("/conversations")
def nuro_list_conversations(limit: int = 100):
    conn  = get_db()
    rows  = conn.execute(
        "SELECT DISTINCT session_id FROM conversations ORDER BY id DESC LIMIT ?",
        (limit,)
    ).fetchall()
    conn.close()
    return {"sessions": [r[0] for r in rows]}


@nuro_app.delete("/conversations/{session_id}")
def nuro_delete_conversation(session_id: str):
    conn = get_db()
    conn.execute("DELETE FROM conversations WHERE session_id=?", (session_id,))
    conn.commit()
    conn.close()
    return {"status": "deleted", "session_id": session_id}


# ── Face recognition endpoints ────────────────────────────────────────────────

@nuro_app.post("/faces/event")
def nuro_log_face_event(event: FaceEvent):
    conn = get_db()
    ts   = datetime.datetime.now().isoformat()
    conn.execute(
        "INSERT INTO face_events (name,confidence,image_path,timestamp) VALUES (?,?,?,?)",
        (event.name, event.confidence, event.image_path, ts)
    )
    conn.execute("UPDATE known_faces SET last_seen=? WHERE name=?",
                 (ts, event.name))
    conn.commit()
    conn.close()
    return {"status": "ok", "timestamp": ts}


@nuro_app.get("/faces/events")
def nuro_get_face_events(limit: int = 50):
    conn = get_db()
    rows = conn.execute(
        "SELECT name,confidence,image_path,timestamp FROM face_events "
        "ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return {"events": [{"name": r[0], "confidence": r[1],
                         "image_path": r[2], "timestamp": r[3]}
                        for r in rows]}


@nuro_app.post("/faces/register")
def nuro_register_face(face: RegisterFace):
    conn = get_db()
    ts   = datetime.datetime.now().isoformat()
    blob = json.dumps(face.encoding).encode()
    try:
        conn.execute(
            """INSERT OR REPLACE INTO known_faces
               (name,encoding,num_samples,registered_at,last_seen)
               VALUES (?,?,?,?,?)""",
            (face.name, blob, face.num_samples or 1, ts, ts)
        )
        conn.commit()
        conn.close()
        return {"status": "registered", "name": face.name}
    except Exception as e:
        conn.close()
        raise HTTPException(status_code=500, detail=str(e))


@nuro_app.post("/faces/enroll")
def nuro_enroll_face(payload: EnrollFaceFromImages):
    """Enroll from base64 images — computes encodings server-side."""
    try:
        import face_recognition as fr
        import cv2
    except ImportError:
        raise HTTPException(status_code=500,
                            detail="face_recognition / opencv not installed.")
    if not payload.images_b64:
        raise HTTPException(status_code=400, detail="No images provided.")

    collected = []
    for idx, b64 in enumerate(payload.images_b64):
        try:
            raw   = base64.b64decode(b64)
            arr   = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                print(f"[ENROLL] Image {idx} could not be decoded.", flush=True)
                continue
            rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            encs = fr.face_encodings(rgb)
            if encs:
                collected.append(encs[0])
            else:
                print(f"[ENROLL] No face found in image {idx}.", flush=True)
        except Exception as e:
            print(f"[ENROLL] Image {idx} error: {e}")

    if not collected:
        raise HTTPException(status_code=422,
                            detail="No faces detected in any image.")

    avg  = np.mean(collected, axis=0).tolist()
    ts   = datetime.datetime.now().isoformat()
    blob = json.dumps(avg).encode()
    conn = get_db()
    conn.execute(
        """INSERT OR REPLACE INTO known_faces
           (name,encoding,num_samples,registered_at,last_seen)
           VALUES (?,?,?,?,?)""",
        (payload.name, blob, len(collected), ts, ts)
    )
    conn.commit()
    conn.close()
    return {"status": "enrolled", "name": payload.name,
            "samples": len(collected), "timestamp": ts}


@nuro_app.post("/faces/check")
def nuro_check_face(payload: RecogniseFromImage):
    try:
        import face_recognition as fr
        import cv2
    except ImportError:
        raise HTTPException(status_code=500, detail="face_recognition not installed.")

    try:
        raw   = base64.b64decode(payload.image_b64)
        arr   = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        # FIX: guard against None before calling cvtColor
        if frame is None:
            raise HTTPException(status_code=422, detail="Could not decode image.")
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image decode error: {e}")

    locs = fr.face_locations(rgb)
    if not locs:
        return {"status": "no_face_detected", "name": None,
                "confidence": 0.0, "needs_enrollment": False}

    encs = fr.face_encodings(rgb, locs)
    if not encs:
        return {"status": "no_face_detected", "name": None,
                "confidence": 0.0, "needs_enrollment": False}

    conn = get_db()
    rows = conn.execute("SELECT name,encoding FROM known_faces").fetchall()
    conn.close()

    if not rows:
        return {"status": "no_known_faces", "name": None,
                "confidence": 0.0, "needs_enrollment": True}

    known_encs  = [np.array(json.loads(r[1].decode())) for r in rows]
    known_names = [r[0] for r in rows]
    distances   = fr.face_distance(known_encs, encs[0])
    best_idx    = int(np.argmin(distances))
    best_dist   = float(distances[best_idx])
    confidence  = max(0.0, 1.0 - best_dist)
    threshold   = payload.threshold or 0.6

    if best_dist < threshold:
        return {"status": "recognized", "name": known_names[best_idx],
                "confidence": round(confidence, 3), "needs_enrollment": False}
    return {"status": "unknown", "name": None,
            "confidence": round(confidence, 3), "needs_enrollment": True}


@nuro_app.get("/faces/known")
def nuro_get_known_faces():
    conn = get_db()
    rows = conn.execute(
        "SELECT name,num_samples,registered_at,last_seen FROM known_faces"
    ).fetchall()
    conn.close()
    return {"known_faces": [{"name": r[0], "num_samples": r[1],
                              "registered_at": r[2], "last_seen": r[3]}
                             for r in rows]}


@nuro_app.get("/faces/known/encodings")
def nuro_get_known_encodings():
    conn = get_db()
    rows = conn.execute("SELECT name,encoding FROM known_faces").fetchall()
    conn.close()
    result = []
    for r in rows:
        try:
            enc = json.loads(r[1].decode())
            result.append({"name": r[0], "encoding": enc})
        except Exception:
            pass
    return {"known_faces": result}


@nuro_app.delete("/faces/known/{name}")
def nuro_delete_face(name: str):
    conn = get_db()
    conn.execute("DELETE FROM known_faces WHERE name=?", (name,))
    conn.commit()
    conn.close()
    return {"status": "deleted", "name": name}


# ── Object detection endpoints ────────────────────────────────────────────────

@nuro_app.post("/objects/event")
def nuro_log_object_event(event: ObjectEvent):
    conn = get_db()
    ts   = datetime.datetime.now().isoformat()
    conn.execute(
        "INSERT INTO object_events (detected_objects,image_path,timestamp) VALUES (?,?,?)",
        (json.dumps(event.detected_objects), event.image_path, ts)
    )
    conn.commit()
    conn.close()
    return {"status": "ok", "timestamp": ts}


@nuro_app.get("/objects/events")
def nuro_get_object_events(limit: int = 50):
    conn = get_db()
    rows = conn.execute(
        "SELECT detected_objects,image_path,timestamp FROM object_events "
        "ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return {"events": [{"detected_objects": json.loads(r[0]),
                         "image_path": r[1], "timestamp": r[2]}
                        for r in rows]}


# ── Motor status  (mirrored on FastAPI so pi_face_recognition.py can use
#    either port — it posts to both FLASK_BACKEND_URL and NURO_BACKEND_URL) ───

@nuro_app.get("/api/motor_status")
def nuro_get_motor_status():
    if os.path.exists(MOTOR_STATUS_FILE):
        with open(MOTOR_STATUS_FILE) as f:
            return json.load(f)
    return {"command": "STOP", "timestamp": None}


@nuro_app.post("/api/motor_status")
def nuro_post_motor_status(payload: MotorStatusIn):
    valid = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP"}
    cmd   = payload.command.upper()
    if cmd not in valid:
        raise HTTPException(status_code=400,
                            detail=f"Invalid command. Use one of {valid}")
    ts   = datetime.datetime.now().isoformat()
    data = {"command": cmd, "timestamp": ts}
    with open(MOTOR_STATUS_FILE, "w") as f:
        json.dump(data, f)
    conn = get_db()
    conn.execute(
        "INSERT INTO motor_events (command,source,timestamp) VALUES (?,?,?)",
        (cmd, payload.source or "pi", ts)
    )
    conn.commit()
    conn.close()
    return {"status": "ok", "command": cmd}


@nuro_app.get("/motor/history")
def nuro_motor_history(limit: int = 50):
    conn = get_db()
    rows = conn.execute(
        "SELECT command,source,timestamp FROM motor_events "
        "ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return {"events": [{"command": r[0], "source": r[1], "timestamp": r[2]}
                        for r in rows]}


# ── Health & stats ────────────────────────────────────────────────────────────

@nuro_app.get("/health")
def nuro_health():
    return {"status": "online",
            "timestamp": datetime.datetime.now().isoformat()}


@nuro_app.get("/stats")
def nuro_stats():
    conn = get_db()
    def count(table):
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    result = {
        "conversations":  count("conversations"),
        "face_events":    count("face_events"),
        "object_events":  count("object_events"),
        "known_faces":    count("known_faces"),
        "motor_events":   count("motor_events"),
    }
    conn.close()
    return result


# =============================================================================
# LAUNCH BOTH SERVERS
# =============================================================================

def run_flask():
    try:
        flask_app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
    except Exception as e:
        print(f"[FLASK] Server crashed: {e}", flush=True)


def run_nuro():
    try:
        uvicorn.run(nuro_app, host="0.0.0.0", port=8000, log_level="warning")
    except Exception as e:
        print(f"[NURO] Server crashed: {e}", flush=True)


if __name__ == "__main__":
    print("=" * 60)
    print("  NURO + Face-Follow  —  Merged Backend  (FIXED)")
    print("  Flask  dashboard  → http://0.0.0.0:5000")
    print("  NURO   FastAPI    → http://0.0.0.0:8000")
    print("  API docs          → http://0.0.0.0:8000/docs")
    print("=" * 60)

    t1 = threading.Thread(target=run_flask,  daemon=True)
    t2 = threading.Thread(target=run_nuro,   daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
