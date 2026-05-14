# =========================================================================
#  Be More Agent 🤖  (NURO - Online Edition)
#  A Groq-Powered Online AI Agent for Raspberry Pi
#
#  Copyright (c) 2026 brenpoly
#  Licensed under the MIT License
#  Source: https://github.com/brenpoly/be-more-agent
#
#  CHANGES FROM OFFLINE VERSION:
#  - LLM: Ollama (local) → Groq API (online, ultra-fast)
#  - Backend: FastAPI backend for conversation, face & object event storage
#  - Vision: face_recognition + YOLOv8 object detection via PiCamera
#  - Transcription: whisper.cpp unchanged
#  - TTS: Piper unchanged
#  - All other UI, audio, wakeword logic unchanged
# =========================================================================

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading
import time
import json
import os
import subprocess
import random
import re
import sys
import select
import traceback
import atexit
import datetime
import warnings
import wave
import struct

# Suppress harmless library warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="duckduckgo_search")

# Core dependencies
import sounddevice as sd
import numpy as np
import scipy.signal
import requests

# --- WAKE WORD ---
import openwakeword
from openwakeword.model import Model

# --- GROQ (replaces ollama) ---
from groq import Groq

# --- WEB SEARCH ---
from duckduckgo_search import DDGS

# --- VISION MODULE (face + object recognition with backend) ---
from vision import get_vision_pipeline, smart_capture, FaceEnroller

# =========================================================================
# 1. CONFIGURATION & CONSTANTS
# =========================================================================

CONFIG_FILE = "config.json"
MEMORY_FILE = "memory.json"
BMO_IMAGE_FILE = "current_image.jpg"
WAKE_WORD_MODEL = "./wakeword.onnx"
WAKE_WORD_THRESHOLD = 0.5
BACKEND_URL       = "http://localhost:8000"   # NURO FastAPI
FLASK_BACKEND_URL = "http://localhost:5000"   # face-recognition dashboard

INPUT_DEVICE_NAME = None

DEFAULT_CONFIG = {
    # --- GROQ CONFIG ---
    "groq_api_key": "YOUR_GROQ_API_KEY_HERE",
    "groq_model": "llama-3.1-8b-instant",
    "groq_vision_model": "llama-3.2-11b-vision-preview",

    # --- UNCHANGED ---
    "voice_model": "piper/en_GB-semaine-medium.onnx",
    "chat_memory": True,
    "camera_rotation": 0,
    "system_prompt_extras": "",
    "input_device": None,
    "input_sample_rate": None
}


def load_config():
    config = DEFAULT_CONFIG.copy()
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                user_config = json.load(f)
                config.update(user_config)
        except Exception as e:
            print(f"Config Error: {e}. Using defaults.")
    return config


CURRENT_CONFIG = load_config()

GROQ_API_KEY = CURRENT_CONFIG.get("groq_api_key", os.environ.get("GROQ_API_KEY", ""))
GROQ_MODEL = CURRENT_CONFIG.get("groq_model", "llama-3.1-8b-instant")
GROQ_VISION_MODEL = CURRENT_CONFIG.get("groq_vision_model", "llama-3.2-11b-vision-preview")

groq_client = Groq(api_key=GROQ_API_KEY)

SESSION_ID = datetime.datetime.now().strftime("session_%Y%m%d_%H%M%S")


def resolve_input_device(config):
    requested = config.get("input_device")
    if requested in (None, "", "default"):
        return None
    try:
        devices = sd.query_devices()
    except Exception as e:
        print(f"[AUDIO] Device query failed: {e}", flush=True)
        return None
    if isinstance(requested, int) or (isinstance(requested, str) and requested.isdigit()):
        index = int(requested)
        if 0 <= index < len(devices):
            return index
        print(f"[AUDIO] Input device index not found: {index}", flush=True)
        return None
    requested_lower = str(requested).lower()
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) > 0 and requested_lower in dev.get("name", "").lower():
            return idx
    print(f"[AUDIO] Input device name not found: {requested}", flush=True)
    return None


INPUT_DEVICE_NAME = resolve_input_device(CURRENT_CONFIG)


def choose_input_samplerate(device, preferred=None):
    candidates = []
    if preferred:
        candidates.append(preferred)
    try:
        device_info = sd.query_devices(device)
        if "default_samplerate" in device_info:
            candidates.append(int(device_info["default_samplerate"]))
    except Exception:
        pass
    candidates.extend([48000, 44100, 32000, 16000])
    seen = set()
    for rate in candidates:
        if not rate or rate in seen:
            continue
        seen.add(rate)
        try:
            sd.check_input_settings(device=device, samplerate=rate, channels=2, dtype="int16")
            return rate
        except Exception:
            continue
    return int(candidates[0]) if candidates else 44100


class BotStates:
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ERROR = "error"
    CAPTURING = "capturing"
    WARMUP = "warmup"


BASE_SYSTEM_PROMPT = """You are a helpful robot assistant running on a Raspberry Pi that can also drive a motor car.
Personality: Cute, helpful, robot.
Style: Short sentences. Enthusiastic.

INSTRUCTIONS:
- If the user asks for a physical action (time, search, photo, motor), output JSON.
- If the user just wants to chat, reply with NORMAL TEXT.

### EXAMPLES ###

User: What time is it?
You: {"action": "get_time", "value": "now"}

User: Hello!
You: Hi! I am ready to help!

User: Search for news about robots.
You: {"action": "search_web", "value": "robots news"}

User: What do you see right now?
You: {"action": "capture_image", "value": "environment"}

User: Who is in front of you?
You: {"action": "capture_image", "value": "face"}

User: Follow me.
You: {"action": "motor", "value": "follow"}

User: Stop the car.
You: {"action": "motor", "value": "stop"}

User: Go forward.
You: {"action": "motor", "value": "forward"}

User: Go backward.
You: {"action": "motor", "value": "backward"}

User: Turn left.
You: {"action": "motor", "value": "left"}

User: Turn right.
You: {"action": "motor", "value": "right"}

### END EXAMPLES ###

"""

SYSTEM_PROMPT = BASE_SYSTEM_PROMPT + "\n\n" + CURRENT_CONFIG.get("system_prompt_extras", "")

greeting_sounds_dir = "sounds/greeting_sounds"
ack_sounds_dir = "sounds/ack_sounds"
thinking_sounds_dir = "sounds/thinking_sounds"
error_sounds_dir = "sounds/error_sounds"


# =========================================================================
# BACKEND HELPERS
# =========================================================================

def backend_log_message(role: str, content: str):
    try:
        requests.post(
            f"{BACKEND_URL}/conversations/add",
            json={"session_id": SESSION_ID, "role": role, "content": content},
            timeout=3
        )
    except Exception as e:
        print(f"[BACKEND] Log failed: {e}", flush=True)


def backend_ping():
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=3)
        return resp.status_code == 200
    except:
        return False


# =========================================================================
# 2. GUI CLASS
# =========================================================================

class BotGUI:
    BG_WIDTH, BG_HEIGHT = 800, 480
    OVERLAY_WIDTH, OVERLAY_HEIGHT = 400, 300

    def __init__(self, master):
        self.master = master
        master.title("Pi Assistant")
        master.attributes('-fullscreen', True)
        master.bind('<Escape>', self.exit_fullscreen)

        master.bind('<Return>', self.handle_ptt_toggle)
        master.bind('<space>', self.handle_speaking_interrupt)
        atexit.register(self.safe_exit)

        self.current_state = BotStates.WARMUP
        self.current_volume = 0
        self.animations = {}
        self.current_frame_index = 0
        self.current_overlay_image = None

        self.permanent_memory = self.load_chat_history()
        self.session_memory = []
        self.thinking_sound_active = threading.Event()

        self.last_ptt_time = 0
        self.ptt_event = threading.Event()
        self.recording_active = threading.Event()
        self.interrupted = threading.Event()

        self.tts_queue = []
        self.tts_queue_lock = threading.Lock()
        self.tts_thread = None
        self.tts_active = threading.Event()
        self.current_audio_process = None
        self.exiting = False
        self._last_vision_analysis = None

        # Vision pipeline
        self.vision = get_vision_pipeline(
            camera_rotation=CURRENT_CONFIG.get("camera_rotation", 0),
            speak_fn=self.speak
        )

        # Wake Word
        print("[INIT] Loading Wake Word...", flush=True)
        self.oww_model = None
        if os.path.exists(WAKE_WORD_MODEL):
            try:
                self.oww_model = Model(wakeword_model_paths=[WAKE_WORD_MODEL])
                print("[INIT] Wake Word Loaded.", flush=True)
            except TypeError:
                try:
                    self.oww_model = Model(wakeword_models=[WAKE_WORD_MODEL])
                    print("[INIT] Wake Word Loaded (New API).", flush=True)
                except Exception as e:
                    print(f"[CRITICAL] Failed to load model: {e}")
            except Exception as e:
                print(f"[CRITICAL] Failed to load model: {e}")
        else:
            print(f"[CRITICAL] Model not found: {WAKE_WORD_MODEL}")

        self.background_label = tk.Label(master)
        self.background_label.place(x=0, y=0, width=1024, height=600)
        self.background_label.bind('<Button-1>', self.toggle_hud_visibility)

        self.overlay_label = tk.Label(master, bg='black')
        self.overlay_label.bind('<Button-1>', self.toggle_hud_visibility)

        self.response_text = tk.Text(master, height=6, width=60, wrap=tk.WORD,
                                     state=tk.DISABLED, bg="#ffffff", fg="#000000", font=('Arial', 12))

        self.status_var = tk.StringVar(value="Initializing...")
        self.status_label = ttk.Label(master, textvariable=self.status_var, background="#2e2e2e", foreground="white")
        self.exit_button = ttk.Button(master, text="Exit & Save", command=self.safe_exit)

        self.load_animations()
        self.update_animation()

        threading.Thread(target=self.safe_main_execution, daemon=True).start()

    # -------------------------------------------------------------------------
    # HELPERS
    # -------------------------------------------------------------------------

    def extract_json_from_text(self, text):
        try:
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            return None
        except:
            return None

    def safe_exit(self):
        if self.exiting:
            return
        self.exiting = True
        print("\n--- SHUTDOWN SEQUENCE ---", flush=True)
        if self.current_audio_process:
            try:
                self.current_audio_process.terminate()
                self.current_audio_process.wait(timeout=1)
            except:
                pass
        self.recording_active.clear()
        self.thinking_sound_active.clear()
        self.tts_active.clear()
        self.save_chat_history()
        try:
            sd.stop()
        except:
            pass
        try:
            self.master.quit()
        except Exception:
            pass

    def exit_fullscreen(self, event=None):
        self.master.attributes('-fullscreen', False)
        self.safe_exit()

    def toggle_hud_visibility(self, event=None):
        try:
            if self.response_text.winfo_ismapped():
                self.response_text.place_forget()
                self.status_label.place_forget()
                self.exit_button.place_forget()
            else:
                self.response_text.place(relx=0.5, rely=0.82, anchor=tk.S)
                self.status_label.place(relx=0.5, rely=1.0, anchor=tk.S, relwidth=1)
                self.exit_button.place(x=10, y=10)
        except tk.TclError:
            pass

    def handle_ptt_toggle(self, event=None):
        current_time = time.time()
        if current_time - self.last_ptt_time < 0.5:
            return
        self.last_ptt_time = current_time
        if self.recording_active.is_set():
            print("[PTT] Toggle OFF", flush=True)
            self.recording_active.clear()
        else:
            if self.current_state == BotStates.IDLE or "Wait" in self.status_var.get():
                print("[PTT] Toggle ON", flush=True)
                self.recording_active.set()
                self.ptt_event.set()

    def handle_speaking_interrupt(self, event=None):
        if self.current_state == BotStates.SPEAKING or self.current_state == BotStates.THINKING:
            self.interrupted.set()
            self.thinking_sound_active.clear()
            with self.tts_queue_lock:
                self.tts_queue.clear()
            if self.current_audio_process:
                try:
                    self.current_audio_process.terminate()
                except:
                    pass
            self.set_state(BotStates.IDLE, "Interrupted.")

    def load_animations(self):
        base_path = "faces"
        states = ["idle", "listening", "thinking", "speaking", "error", "capturing", "warmup"]
        for state in states:
            folder = os.path.join(base_path, state)
            self.animations[state] = []
            if os.path.exists(folder):
                files = sorted([f for f in os.listdir(folder) if f.lower().endswith('.png')])
                for f in files:
                    img = Image.open(os.path.join(folder, f)).resize((1024, 600))
                    self.animations[state].append(ImageTk.PhotoImage(img))
            if not self.animations[state]:
                blank = Image.new('RGB', (1024, 600), color='#0000FF')
                self.animations[state].append(ImageTk.PhotoImage(blank))

    def update_animation(self):
        frames = self.animations.get(self.current_state, []) or self.animations.get(BotStates.IDLE, [])
        if not frames:
            self.master.after(500, self.update_animation)
            return
        if self.current_state == BotStates.SPEAKING:
            self.current_frame_index = random.randint(1, len(frames) - 1) if len(frames) > 1 else 0
        else:
            self.current_frame_index = (self.current_frame_index + 1) % len(frames)
        self.background_label.config(image=frames[self.current_frame_index])
        speed = 300 if self.current_state == BotStates.SPEAKING else 500
        self.master.after(speed, self.update_animation)

    def set_state(self, state, msg="", cam_path=None):
        def _update():
            if msg:
                print(f"[STATE] {state.upper()}: {msg}", flush=True)
            if self.current_state != state:
                self.current_state = state
                self.current_frame_index = 0
            if msg:
                self.status_var.set(msg)
            if cam_path and os.path.exists(cam_path) and state in [BotStates.THINKING, BotStates.SPEAKING]:
                try:
                    img = Image.open(cam_path).resize((self.OVERLAY_WIDTH, self.OVERLAY_HEIGHT))
                    self.current_overlay_image = ImageTk.PhotoImage(img)
                    self.overlay_label.config(image=self.current_overlay_image)
                    self.overlay_label.place(x=200, y=90)
                except:
                    pass
            else:
                self.overlay_label.place_forget()
        self.master.after(0, _update)

    def append_to_text(self, text, newline=True):
        def _update():
            self.response_text.config(state=tk.NORMAL)
            if newline:
                self.response_text.insert(tk.END, text + "\n")
            else:
                self.response_text.insert(tk.END, text)
            self.response_text.see(tk.END)
            self.response_text.config(state=tk.DISABLED)
        self.master.after(0, _update)

    def _stream_to_text(self, chunk):
        def update_text_stream():
            self.response_text.config(state=tk.NORMAL)
            self.response_text.insert(tk.END, chunk)
            self.response_text.see(tk.END)
            self.response_text.config(state=tk.DISABLED)
        self.master.after(0, update_text_stream)

    # =========================================================================
    # 3. ACTION ROUTER
    # =========================================================================

    def execute_action_and_get_result(self, action_data):
        raw_action = action_data.get("action", "").lower().strip()
        value = action_data.get("value") or action_data.get("query")

        VALID_TOOLS = {"get_time", "search_web", "capture_image", "motor"}
        ALIASES = {
            "google": "search_web", "browser": "search_web", "news": "search_web",
            "search_news": "search_web", "look": "capture_image", "see": "capture_image",
            "check_time": "get_time",
            "drive": "motor", "move": "motor", "car": "motor",
        }

        action = ALIASES.get(raw_action, raw_action)
        print(f"ACTION: {raw_action} -> {action}", flush=True)

        if action not in VALID_TOOLS:
            if value and isinstance(value, str) and len(value.split()) > 1:
                return f"CHAT_FALLBACK::{value}"
            return "INVALID_ACTION"

        if action == "get_time":
            now = datetime.datetime.now().strftime("%I:%M %p")
            return f"The current time is {now}."

        elif action == "search_web":
            print(f"Searching web for: {value}...", flush=True)
            try:
                with DDGS() as ddgs:
                    results = []
                    try:
                        results = list(ddgs.news(value, region='us-en', max_results=1))
                    except Exception as e:
                        print(f"[DEBUG] News Search Error: {e}", flush=True)
                    if not results:
                        try:
                            results = list(ddgs.text(value, region='us-en', max_results=1))
                        except Exception as e:
                            print(f"[DEBUG] Text Search Error: {e}", flush=True)
                    if results:
                        r = results[0]
                        title = r.get('title', 'No Title')
                        body = r.get('body', r.get('snippet', 'No Body'))
                        return f"SEARCH RESULTS for '{value}':\nTitle: {title}\nSnippet: {body[:300]}"
                    return "SEARCH_EMPTY"
            except Exception as e:
                print(f"[DEBUG] Search error: {e}", flush=True)
                return "SEARCH_ERROR"

        elif action == "capture_image":
            return "IMAGE_CAPTURE_TRIGGERED"

        elif action == "motor":
            return self._handle_motor_action(value)

        return None

    # =========================================================================
    # MOTOR CONTROL  (voice → Flask dashboard → Pi)
    # =========================================================================

    def _handle_motor_action(self, value: str) -> str:
        """
        Translate a voice value into a motor command and send it to both
        the Flask dashboard (which queues it for Pi) and the NURO backend.

        value examples: "follow", "stop", "forward", "backward", "left", "right"
        """
        value = (value or "").lower().strip()

        # Map natural-language values to pin commands
        CMD_MAP = {
            "follow":   "FOLLOW",    # special: tells Pi to re-enable auto-follow
            "stop":     "STOP",
            "forward":  "FORWARD",
            "backward": "BACKWARD",
            "back":     "BACKWARD",
            "left":     "LEFT",
            "right":    "RIGHT",
        }
        cmd = CMD_MAP.get(value)
        if cmd is None:
            return "I don't know that motor command."

        if cmd == "FOLLOW":
            # Re-enable auto-follow on the Pi by posting an override then clearing it
            # The Pi interprets "FOLLOW" as "resume auto-follow mode"
            try:
                requests.post(f"{FLASK_BACKEND_URL}/api/motor_override",
                              json={"command": "FOLLOW"}, timeout=2)
            except Exception:
                pass
            return "Okay! I will follow you again."

        # Send override to Flask dashboard (queued for Pi)
        try:
            r = requests.post(f"{FLASK_BACKEND_URL}/api/motor_override",
                              json={"command": cmd}, timeout=2)
            if r.ok:
                friendly = {
                    "STOP":     "Stopping the car.",
                    "FORWARD":  "Going forward.",
                    "BACKWARD": "Going backward.",
                    "LEFT":     "Turning left.",
                    "RIGHT":    "Turning right.",
                }.get(cmd, f"Motor command: {cmd}.")
                return friendly
        except Exception as e:
            print(f"[MOTOR] Backend unreachable: {e}", flush=True)

        return "I could not reach the motor controller right now."

    # =========================================================================
    # 4. CORE LOGIC
    # =========================================================================

    def safe_main_execution(self):
        try:
            self.warm_up_logic()
            self.tts_active.set()
            self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
            self.tts_thread.start()

            while True:
                trigger_source = self.detect_wake_word_or_ptt()
                if self.interrupted.is_set():
                    self.interrupted.clear()
                    self.set_state(BotStates.IDLE, "Resetting...")
                    continue

                self.set_state(BotStates.LISTENING, "I'm listening!")

                audio_file = None
                if trigger_source == "PTT":
                    audio_file = self.record_voice_ptt()
                else:
                    audio_file = self.record_voice_adaptive()

                if not audio_file:
                    self.set_state(BotStates.IDLE, "Heard nothing.")
                    continue

                user_text = self.transcribe_audio(audio_file)
                if not user_text:
                    self.set_state(BotStates.IDLE, "Transcription empty.")
                    continue

                self.append_to_text(f"YOU: {user_text}")
                backend_log_message("user", user_text)
                self.interrupted.clear()
                self.chat_and_respond(user_text, img_path=None)

        except Exception as e:
            traceback.print_exc()
            self.set_state(BotStates.ERROR, f"Fatal Error: {str(e)[:40]}")

    def warm_up_logic(self):
        self.set_state(BotStates.WARMUP, "Warming up brains...")

        if backend_ping():
            print("[INIT] Backend is online.", flush=True)
        else:
            print("[WARN] Backend not reachable. Start backend.py separately.", flush=True)

        try:
            groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5
            )
            print("[INIT] Groq API connected.", flush=True)
        except Exception as e:
            print(f"[WARN] Groq warmup failed: {e}", flush=True)

        self.play_sound(self.get_random_sound(greeting_sounds_dir))

        # ----------------------------------------------------------------
        # FACE ENROLLMENT CHECK
        # Try to recognise whoever is in front of the camera.
        # If not recognised, guide them through enrollment, then proceed.
        # ----------------------------------------------------------------
        try:
            self.set_state(BotStates.CAPTURING, "Checking who's there...")
            recognised_name = self.vision.check_and_maybe_enroll(
                speak_fn=self.speak,
                listen_fn=self._quick_listen_for_enrollment
            )
            if recognised_name:
                self._enrolled_user = recognised_name
                print(f"[INIT] User identified as: {recognised_name}", flush=True)
            else:
                self._enrolled_user = None
        except Exception as e:
            print(f"[WARN] Face enrollment check failed: {e}", flush=True)
            self._enrolled_user = None

        print("Ready.", flush=True)

    # ------------------------------------------------------------------
    def _quick_listen_for_enrollment(self, timeout: float = 6.0) -> str:
        """
        Short blocking record + transcribe used during enrollment prompts.
        """
        self.set_state(BotStates.LISTENING, "Listening...")
        try:
            audio_file = self.record_voice_adaptive(filename="enroll_input.wav")
            if audio_file and os.path.exists(audio_file):
                text = self.transcribe_audio(audio_file)
                self.set_state(BotStates.WARMUP, "Processing...")
                return text or ""
        except Exception as e:
            print(f"[ENROLL-LISTEN] Error: {e}", flush=True)
        self.set_state(BotStates.WARMUP, "Processing...")
        return ""

    def detect_wake_word_or_ptt(self):
        self.set_state(BotStates.IDLE, "Waiting...")
        self.ptt_event.clear()

        if self.oww_model:
            self.oww_model.reset()

        if self.oww_model is None:
            self.ptt_event.wait()
            self.ptt_event.clear()
            return "PTT"

        CHUNK_SIZE = 1280
        OWW_SAMPLE_RATE = 16000

        input_rate = choose_input_samplerate(INPUT_DEVICE_NAME, CURRENT_CONFIG.get("input_sample_rate"))
        use_resampling = (input_rate != OWW_SAMPLE_RATE)
        input_chunk_size = int(CHUNK_SIZE * (input_rate / OWW_SAMPLE_RATE)) if use_resampling else CHUNK_SIZE

        stream_args = {
            "samplerate": input_rate,
            "channels": 2,
            "dtype": 'int16',
            "blocksize": input_chunk_size,
            "device": INPUT_DEVICE_NAME
        }

        try:
            self._listen_loop(stream_args, input_chunk_size, CHUNK_SIZE, use_resampling)
        except StopIteration as si:
            return str(si)
        except Exception as e:
            print(f"[AUDIO] Stream failed: {e}. Retrying...", flush=True)
            try:
                stream_args["blocksize"] = 1024
                use_resampling = True
                self._listen_loop(stream_args, 1024, CHUNK_SIZE, use_resampling)
            except StopIteration as si:
                return str(si)
            except Exception as e2:
                print(f"[CRITICAL] Wake Word Stream Error: {e2}")
                self.ptt_event.wait()
                return "PTT"

        return "WAKE"

    def _listen_loop(self, stream_args, input_chunk_size, target_chunk_size, use_resampling):
        with sd.InputStream(**stream_args) as stream:
            print(f"[AUDIO] Listening with rate {stream_args['samplerate']} and block {stream_args['blocksize']}", flush=True)
            while True:
                if self.ptt_event.is_set():
                    self.ptt_event.clear()
                    raise StopIteration("PTT")

                rlist, _, _ = select.select([sys.stdin], [], [], 0.001)
                if rlist:
                    sys.stdin.readline()
                    raise StopIteration("CLI")

                read_size = input_chunk_size
                if stream_args.get('blocksize') == 0:
                    read_size = 1024

                try:
                    data, overflow = stream.read(read_size)
                    if overflow:
                        raise RuntimeError("Audio Buffer Overflow - Triggering Safe Mode")
                except Exception as e:
                    raise RuntimeError(f"Audio read failed: {e}")

                audio_data = np.frombuffer(data, dtype=np.int16)
                if audio_data.ndim > 1:
                    audio_data = audio_data.flatten()
                # Mix stereo to mono
                if len(audio_data) % 2 == 0:
                    audio_data = audio_data.reshape(-1, 2).mean(axis=1).astype(np.int16)

                if use_resampling:
                    step = len(audio_data) / target_chunk_size
                    indices = np.arange(0, len(audio_data), step)[:target_chunk_size].astype(int)
                    audio_data = audio_data[indices]

                current_max = np.max(np.abs(audio_data))
                if current_max > 200:
                    prediction = self.oww_model.predict(audio_data)
                    for mdl in self.oww_model.prediction_buffer.keys():
                        score = list(self.oww_model.prediction_buffer[mdl])[-1]
                        if score > 0.1:
                            print(f"\r[Oww] Score: {score:.3f} | Vol: {current_max}   ", end="", flush=True)
                        if score > WAKE_WORD_THRESHOLD:
                            print(f"\n[WAKE] Triggered on '{mdl}' with score: {score:.2f}", flush=True)
                            self.oww_model.reset()
                            return

    def record_voice_adaptive(self, filename="input.wav"):
        print("Recording (Adaptive)...", flush=True)
        time.sleep(0.5)
        samplerate = choose_input_samplerate(INPUT_DEVICE_NAME, CURRENT_CONFIG.get("input_sample_rate"))

        silence_threshold = 0.08
        silence_duration = 1.5
        max_record_time = 10.0
        buffer = []
        silent_chunks = 0
        chunk_duration = 0.05
        chunk_size = int(samplerate * chunk_duration)
        num_silent_chunks = int(silence_duration / chunk_duration)
        max_chunks = int(max_record_time / chunk_duration)
        recorded_chunks = 0
        silence_started = False

        def callback(indata, frames, time_info, status):
            nonlocal silent_chunks, recorded_chunks, silence_started
            volume_norm = np.linalg.norm(indata) / np.sqrt(len(indata))
            buffer.append(indata.copy())
            recorded_chunks += 1
            if recorded_chunks < 5:
                return
            if volume_norm < silence_threshold:
                silent_chunks += 1
                if silent_chunks >= num_silent_chunks:
                    silence_started = True
            else:
                silent_chunks = 0

        try:
            sd.stop()
            time.sleep(0.2)
            with sd.InputStream(samplerate=samplerate, channels=2, callback=callback,
                                device=INPUT_DEVICE_NAME, blocksize=chunk_size):
                while not silence_started and recorded_chunks < max_chunks:
                    sd.sleep(int(chunk_duration * 1000))
        except Exception as e:
            print(f"[AUDIO ERROR] Adaptive Recording Failed: {e}", flush=True)
            return None

        return self.save_audio_buffer(buffer, filename, samplerate)

    def record_voice_ptt(self, filename="input.wav"):
        print("Recording (PTT)...", flush=True)
        time.sleep(0.5)
        samplerate = choose_input_samplerate(INPUT_DEVICE_NAME, CURRENT_CONFIG.get("input_sample_rate"))

        buffer = []

        def callback(indata, frames, time_info, status):
            buffer.append(indata.copy())

        try:
            sd.stop()
            time.sleep(0.2)
            with sd.InputStream(samplerate=samplerate, channels=2, callback=callback, device=INPUT_DEVICE_NAME):
                while self.recording_active.is_set():
                    sd.sleep(50)
        except Exception as e:
            print(f"[AUDIO ERROR] PTT Recording Failed: {e}", flush=True)
            return None

        return self.save_audio_buffer(buffer, filename, samplerate)

    def save_audio_buffer(self, buffer, filename, samplerate=16000):
        if not buffer:
            return None
        audio_data = np.concatenate(buffer, axis=0)
        if audio_data.ndim == 1 and len(audio_data) % 2 == 0:
            audio_data = audio_data.reshape(-1, 2).mean(axis=1)
        elif audio_data.ndim == 2:
            audio_data = audio_data.mean(axis=1)
        audio_data = np.nan_to_num(audio_data, nan=0.0, posinf=0.0, neginf=0.0)
        audio_data = (audio_data * 32767).astype(np.int16)
        with wave.open(filename, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(samplerate)
            wf.writeframes(audio_data.tobytes())
        self.play_sound(self.get_random_sound(ack_sounds_dir))
        return filename

    def transcribe_audio(self, filename):
        print("Transcribing...", flush=True)
        try:
            resampled = filename + ".16k.wav"
            subprocess.run(
                ["ffmpeg", "-i", filename, "-ac", "1", "-ar", "16000", resampled, "-y"],
                capture_output=True
            )
            whisper_input = resampled if os.path.exists(resampled) else filename
            result = subprocess.run(
                ["./whisper.cpp/build/bin/whisper-cli", "-m", "./whisper.cpp/models/ggml-base.en.bin",
                 "-l", "en", "-t", "4", "-f", whisper_input],
                capture_output=True, text=True
            )
            transcription_lines = result.stdout.strip().split('\n')
            if transcription_lines and transcription_lines[-1].strip():
                last_line = transcription_lines[-1].strip()
                if ']' in last_line:
                    transcription = last_line.split("]")[1].strip()
                else:
                    transcription = last_line
            else:
                transcription = ""
            print(f"Heard: '{transcription}'", flush=True)
            # Filter whisper hallucinations
            hallucinations = ["(wind", "[blank", "(music", "(noise", "(silence", 
                            "(applause", "(laughing", "(coughing", "(whisper",
                            "[ blank", "[ music", "subtitles", "transcribed by"]
            if any(h in transcription.lower() for h in hallucinations):
                print("[AUDIO] Hallucination filtered.", flush=True)
                return ""
            return transcription.strip()
        except Exception as e:
            print(f"Transcription Error: {e}")
            return ""

    def capture_image(self):
        """Capture image and run face + object recognition via vision module."""
        self.set_state(BotStates.CAPTURING, "Watching...")
        try:
            rotation = CURRENT_CONFIG.get("camera_rotation", 0)
            success = smart_capture(BMO_IMAGE_FILE, rotation=rotation)
            if not success:
                return None
            analysis = self.vision.analyze_scene(image_path=BMO_IMAGE_FILE)
            self._last_vision_analysis = analysis
            return BMO_IMAGE_FILE
        except Exception as e:
            print(f"Camera/Vision Error: {e}")
            return None

    # =========================================================================
    # 5. CHAT & RESPOND (Groq replaces Ollama)
    # =========================================================================

    def groq_chat(self, messages: list, stream: bool = True):
        return groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_tokens=512,
            temperature=0.7,
            stream=stream
        )

    def groq_summarize(self, tool_result: str, user_text: str) -> str:
        resp = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": "Summarize this result in one short sentence."},
                {"role": "user", "content": f"RESULT: {tool_result}\nUser Question: {user_text}"}
            ],
            max_tokens=100,
            temperature=0.5,
            stream=False
        )
        return resp.choices[0].message.content

    def chat_and_respond(self, text, img_path=None):
        if "forget everything" in text.lower() or "reset memory" in text.lower():
            self.session_memory = []
            self.permanent_memory = [{"role": "system", "content": SYSTEM_PROMPT}]
            self.save_chat_history()
            with self.tts_queue_lock:
                self.tts_queue.append("Okay. Memory wiped.")
            self.set_state(BotStates.IDLE, "Memory Wiped")
            return

        self.set_state(BotStates.THINKING, "Thinking...", cam_path=img_path)

        user_msg = {"role": "user", "content": text}
        messages = self.permanent_memory + self.session_memory + [user_msg]

        self.thinking_sound_active.set()
        threading.Thread(target=self._run_thinking_sound_loop, daemon=True).start()

        full_response_buffer = ""
        sentence_buffer = ""

        try:
            stream = self.groq_chat(messages, stream=True)
            is_action_mode = False

            for chunk in stream:
                if self.interrupted.is_set():
                    break
                content = chunk.choices[0].delta.content or ""
                full_response_buffer += content

                if '{\"' in content or "action:" in content.lower():
                    is_action_mode = True
                    self.thinking_sound_active.clear()
                    continue

                if is_action_mode:
                    continue

                self.thinking_sound_active.clear()
                if self.current_state != BotStates.SPEAKING:
                    self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                    self.append_to_text("BOT: ", newline=False)

                self._stream_to_text(content)

                sentence_buffer += content
                if any(punct in content for punct in ".!?\n"):
                    clean_sentence = sentence_buffer.strip()
                    if clean_sentence and re.search(r'[a-zA-Z0-9]', clean_sentence):
                        with self.tts_queue_lock:
                            self.tts_queue.append(clean_sentence)
                    sentence_buffer = ""

            if is_action_mode:
                print(f"[DEBUG] Action buffer: {full_response_buffer[:200]}", flush=True)
                action_data = self.extract_json_from_text(full_response_buffer)
                if action_data:
                    tool_result = self.execute_action_and_get_result(action_data)

                    if tool_result and tool_result.startswith("CHAT_FALLBACK::"):
                        chat_text = tool_result.split("::", 1)[1]
                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(chat_text, newline=True)
                        with self.tts_queue_lock:
                            self.tts_queue.append(chat_text)
                        self.session_memory.append({"role": "assistant", "content": chat_text})
                        backend_log_message("assistant", chat_text)
                        self.wait_for_tts()
                        self.set_state(BotStates.IDLE, "Ready")
                        return

                    if tool_result == "IMAGE_CAPTURE_TRIGGERED":
                        new_img_path = self.capture_image()
                        if new_img_path:
                            analysis = self._last_vision_analysis
                            if analysis:
                                vision_desc = self.vision.build_description(analysis)
                                enriched_text = f"{text}\n\n[VISION CONTEXT]: {vision_desc}"
                            else:
                                enriched_text = text
                            self.chat_and_respond(enriched_text, img_path=new_img_path)
                            return

                    elif tool_result == "INVALID_ACTION":
                        self._speak_fallback("I am not sure how to do that.", img_path)
                    elif tool_result == "SEARCH_EMPTY":
                        self._speak_fallback("I searched, but I couldn't find any news about that.", img_path)
                    elif tool_result == "SEARCH_ERROR":
                        self._speak_fallback("I cannot reach the internet right now.", img_path)
                    elif tool_result:
                        self.set_state(BotStates.THINKING, "Reading...")
                        self.thinking_sound_active.set()
                        final_text = self.groq_summarize(tool_result, text)
                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(final_text, newline=True)
                        with self.tts_queue_lock:
                            self.tts_queue.append(final_text)
                        self.session_memory.append({"role": "assistant", "content": final_text})
                        backend_log_message("assistant", final_text)
            else:
                self.append_to_text("")
                self.session_memory.append({"role": "assistant", "content": full_response_buffer})
                backend_log_message("assistant", full_response_buffer)

            self.wait_for_tts()
            self.set_state(BotStates.IDLE, "Ready")

        except Exception as e:
            print(f"Groq LLM Error: {e}")
            self.set_state(BotStates.ERROR, "Brain Freeze!")

    def _speak_fallback(self, text: str, img_path=None):
        self.thinking_sound_active.clear()
        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
        self.append_to_text("BOT: ", newline=False)
        self.append_to_text(text, newline=True)
        with self.tts_queue_lock:
            self.tts_queue.append(text)

    def wait_for_tts(self):
        while self.tts_queue or self.tts_active.is_set():
            if self.interrupted.is_set():
                break
            time.sleep(0.1)

    def _tts_worker(self):
        while True:
            text = None
            with self.tts_queue_lock:
                if self.tts_queue:
                    text = self.tts_queue.pop(0)
                    self.tts_active.set()
            if text:
                self.speak(text)
                self.tts_active.clear()
            else:
                time.sleep(0.05)

    def speak(self, text):
        clean = re.sub(r"[^\w\s,.!?:-]", "", text)
        if not clean.strip():
            return
        print(f"[PIPER SPEAKING] '{clean}'", flush=True)
        voice_model = CURRENT_CONFIG.get("voice_model", "piper/en_GB-semaine-medium.onnx")
        tmp_wav = "/tmp/piper_out.wav"
        try:
            subprocess.run(
                ["./piper/piper", "--model", voice_model, "--output-file", tmp_wav],
                input=clean.encode() + b'\n',
                stderr=subprocess.DEVNULL
            )
            self.current_audio_process = subprocess.Popen(
                ["aplay", "-D", "plughw:2,0", "--period-size=2048", "--buffer-size=8192", tmp_wav],
                stderr=subprocess.DEVNULL
            )
            self.current_audio_process.wait()
        except Exception as e:
            print(f"Audio Error: {e}")
        finally:
            self.current_audio_process = None

    def _run_thinking_sound_loop(self):
        time.sleep(0.5)
        while self.thinking_sound_active.is_set():
            sound = self.get_random_sound(thinking_sounds_dir)
            if sound:
                self.play_sound(sound)
            for _ in range(50):
                if not self.thinking_sound_active.is_set():
                    return
                time.sleep(0.1)

    def get_random_sound(self, directory):
        if os.path.exists(directory):
            files = [f for f in os.listdir(directory) if f.endswith(".wav")]
            return os.path.join(directory, random.choice(files)) if files else None
        return None

    def play_sound(self, file_path):
        if not file_path or not os.path.exists(file_path):
            return
        try:
            with wave.open(file_path, 'rb') as wf:
                file_sr = wf.getframerate()
                data = wf.readframes(wf.getnframes())
                audio = np.frombuffer(data, dtype=np.int16)
            try:
                device_info = sd.query_devices(kind='output')
                native_rate = int(device_info['default_samplerate'])
            except:
                native_rate = 48000

            playback_rate = file_sr
            try:
                sd.check_output_settings(device=None, samplerate=file_sr)
            except:
                playback_rate = native_rate
                num_samples = int(len(audio) * (native_rate / file_sr))
                audio = scipy.signal.resample(audio, num_samples).astype(np.int16)

            sd.play(audio, playback_rate)
            sd.wait()
        except:
            pass

    def load_chat_history(self):
        if os.path.exists(MEMORY_FILE):
            try:
                with open(MEMORY_FILE, "r") as f:
                    return json.load(f)
            except:
                pass
        return [{"role": "system", "content": SYSTEM_PROMPT}]

    def save_chat_history(self):
        full = self.permanent_memory + self.session_memory
        conv = full[1:]
        if len(conv) > 10:
            conv = conv[-10:]
        with open(MEMORY_FILE, "w") as f:
            json.dump([full[0]] + conv, f, indent=4)


if __name__ == "__main__":
    print("--- SYSTEM STARTING (NURO Online Edition) ---", flush=True)
    print(f"[INFO] Groq Model: {GROQ_MODEL}", flush=True)
    print(f"[INFO] Backend URL: {BACKEND_URL}", flush=True)
    print(f"[INFO] Session ID: {SESSION_ID}", flush=True)
    root = tk.Tk()
    app = BotGUI(root)
    root.mainloop()
