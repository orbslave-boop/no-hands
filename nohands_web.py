"""No-Hands: Web-based voice dictation GUI.

Serves a modern dark-themed web interface on localhost:8765.
Core engine runs in background threads; UI updates via WebSocket.

Usage:
    .venv/bin/python nohands-web.py [--port 8765]
"""

import argparse
import asyncio
import difflib
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from contextlib import asynccontextmanager

import uvicorn
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Core Engine
# ---------------------------------------------------------------------------

YDOTOOL_SOCKET_PATH = "/tmp/.ydotool_socket"
SAMPLE_RATE = 16000
BLOCK = 4800
KEY_BACKSPACE = 14


class NoHandsEngine:
    """Voice-to-keystroke engine running in background threads."""

    def __init__(self, model_path, whisper_size="base.en", engine="whisper",
                 do_type=True, on_message=None, mic_gain=1.0, on_state_change=None):
        self.mic_gain = mic_gain
        self.model_path = Path(model_path)
        self.whisper_size = whisper_size
        self.engine = engine
        self.do_type = do_type
        self.on_message = on_message  # callback(text, segments, printable)
        self.on_state_change = on_state_change  # callback(action)
        self._running = False
        self._paused = False
        self._audio_queue = queue.Queue()
        self._model = None
        self._wmodel = None
        self._audio_thread = None
        self._transcribe_thread = None
        self._last_typed_word = ""
        self._recent_words = []  # rolling window for control detection

    def _norm_words(self, s):
        """Lowercase words, punctuation stripped."""
        return "".join(c if c.isalnum() else " " for c in s.lower()).split()

    def _find_control(self, words):
        """Match control phrase inside word list; returns action or None."""
        joined = " ".join(words)
        if "no hands pause" in joined or "no hands pass" in joined or "pause hands" in joined:
            return "pause"
        if "no hands resume" in joined or "resume hands" in joined:
            return "resume"
        if "no hands stop" in joined or "stop hands" in joined:
            return "stop"
        for i in range(len(words) - 2):
            if words[i] == "no" and words[i + 1] == "hands":
                matches = difflib.get_close_matches(words[i + 2], {"pause", "resume", "stop"}, n=1, cutoff=0.7)
                if matches:
                    return matches[0]
        return None

    def render(self, text):
        """Recognized words -> list of segments."""
        pairs = {
            "new line": "enter", "press enter": "enter",
            "question mark": "?", "exclamation point": "!",
            "full stop": ".", "delete that": "delword",
            "erase that": "delword", "double quote": '"',
            "single quote": "'", "select all": "combo:ctrl+a"
        }
        singles = {
            "enter": "enter", "return": "enter", "comma": ",",
            "period": ".", "dot": ".", "apostrophe": "'",
            "hyphen": "-", "dash": "-", "space": " ",
            "oops": "delword", "undo": "delword", "colon": ":"
        }
        singles.update({"semicolon": ";", "slash": "/", "delete": "delword"})

        words = text.lower().split()
        segments = []
        buf = ""

        def flush():
            nonlocal buf
            if buf:
                segments.append(("type", buf))
                buf = ""

        i = 0
        while i < len(words):
            word = words[i]
            clean = word.strip(".,!?;:'\"")
            nxt = words[i + 1].strip(".,!?;:'\"") if i + 1 < len(words) else None
            pair = f"{clean} {nxt}" if nxt else None

            action = None
            consumed = 1
            if pair in pairs:
                action, consumed = pairs[pair], 2
            elif clean in singles:
                action, consumed = singles[clean], 1

            if action is None:
                if buf and not buf.endswith(" "):
                    buf += " "
                buf += word.replace(" ", "")
                i += consumed
                continue

            if action == "enter":
                flush()
                segments.append(("key", "28:1 28:0"))
            elif action == "delword":
                if buf:
                    stripped = buf.rstrip()
                    cut = stripped.rfind(" ")
                    buf = stripped[:cut + 1] if cut >= 0 else ""
                elif self._last_typed_word:
                    segments.extend([("key", KEY_BACKSPACE)] * min(len(self._last_typed_word), 30))
            elif action.startswith("combo:") and action[6:] == "ctrl+a":
                flush()
                segments.append(("key", "29:1 30:1 30:0 29:0"))
            else:
                buf += action

            i += consumed

        flush()
        return segments

    def execute(self, segments):
        """Send segments through ydotool."""
        if not self.do_type or not segments:
            return
        env = dict(os.environ, YDOTOOL_SOCKET=YDOTOOL_SOCKET_PATH)
        for kind, payload in segments:
            if kind == "type":
                if payload and payload[-1] in ".,;:!?":
                    payload = payload + " "
                subprocess.run(["ydotool", "type", payload], check=True, env=env)
                tokens = payload.split()
                self._last_typed_word = tokens[-1] if tokens else ""
            else:
                subprocess.run(["ydotool", "key", str(payload)], check=True, env=env)

    def _transcribe_with_whisper(self, pcm_bytes):
        import numpy as np
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype("float32") / 32768.0
        segments, _info = self._wmodel.transcribe(audio, language="en", vad_filter=True)
        return " ".join(seg.text.strip() for seg in segments).strip()

    def start(self):
        if self._running:
            return
        self._running = True
        self._last_typed_word = ""

        from vosk import Model, KaldiRecognizer
        print(f"loading model from {self.model_path} ...")
        self._model = Model(str(self.model_path))
        recognizer = KaldiRecognizer(self._model, SAMPLE_RATE)

        if self.engine == "whisper":
            from faster_whisper import WhisperModel
            print(f"loading whisper '{self.whisper_size}' ...")
            self._wmodel = WhisperModel(self.whisper_size, device="cpu", compute_type="int8")
        else:
            self._wmodel = None

        audio_queue = self._audio_queue
        recognizer_ref = [recognizer]

        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"[audio status: {status}]")
            if self.mic_gain != 1.0:
                data = (np.frombuffer(indata, dtype=np.int16).astype(np.float32) * self.mic_gain)
                data = np.clip(data, -32768, 32767).astype(np.int16)
                indata = data.tobytes()
            audio_queue.put(bytes(indata))

        self._audio_thread = threading.Thread(
            target=self._audio_loop,
            args=(audio_queue, recognizer_ref, audio_callback),
            daemon=True
        )
        self._audio_thread.start()

        self._transcribe_thread = threading.Thread(
            target=self._transcribe_loop,
            args=(audio_queue, recognizer_ref,),
            daemon=True
        )
        self._transcribe_thread.start()

        print("listening - speak; use UI to stop")

    def _audio_loop(self, audio_queue, recognizer_ref, callback):
        import numpy as np
        import sounddevice as sd
        try:
            with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK,
                                   dtype="int16", channels=1, callback=callback):
                while self._running:
                    import time
                    time.sleep(0.1)
        except Exception as e:
            print(f"[audio error: {e}]")
        finally:
            self._running = False

    def _transcribe_loop(self, audio_queue, recognizer_ref):
        import json
        import time
        recognizer = recognizer_ref[0]
        pcm_parts = []

        while self._running:
            try:
                chunk = audio_queue.get(timeout=1)
            except queue.Empty:
                continue

            pcm_parts.append(chunk)
            if recognizer.AcceptWaveform(chunk):
                text = json.loads(recognizer.Result()).get("text", "").strip()

                if not text:
                    continue

                raw_pcm = b"".join(pcm_parts)
                pcm_parts.clear()

                # Filter short/noisy results (likely ambient noise)
                word_count = len(text.split())
                if word_count <= 1:
                    continue

                # Blacklist common filler/phantom words (strip punctuation for matching)
                filler = {"huh", "uh", "um", "ha", "er", "hmm", "ah", "oh", "eh", "ugh", "erm", "excuse me"}
                clean_text = "".join(c if c.isalnum() or c == " " else " " for c in text.lower())
                if clean_text.strip() in filler:
                    print(f"[filler filtered] '{text}' -> clean='{clean_text.strip()}'")
                    continue

                # ---- Control phrase detection (always run, even when paused) ----
                words = self._norm_words(text)
                self._recent_words.extend(words)
                if len(self._recent_words) > 8:
                    self._recent_words = self._recent_words[-8:]
                print(f"[debug] text='{text}' words={words} recent={self._recent_words}")
                control = self._find_control(self._recent_words)
                if control:
                    print(f"[voice command] detected: '{control}' from recent_words={self._recent_words}")
                    self._recent_words.clear()
                    if self.on_state_change:
                        self.on_state_change(control)
                    if control == "pause":
                        self.pause()
                        return
                    elif control == "resume":
                        self.resume()
                        return
                    elif control == "stop":
                        self.stop()
                        return

                # When paused, skip Whisper/typing but keep listening for commands
                if self._paused:
                    continue

                if self._wmodel is not None and raw_pcm:
                    try:
                        accurate = self._transcribe_with_whisper(raw_pcm)
                        if accurate:
                            # Re-check for filler words after Whisper replacement
                            clean_accurate = "".join(
                                c if c.isalnum() or c == " " else " " for c in accurate.lower()
                            ).strip()
                            if clean_accurate in filler:
                                print(f"[filler filtered by whisper] '{accurate}'")
                                continue
                            print(f"[whisper] vosk='{text}' -> accurate='{accurate}'")
                            text = accurate
                    except Exception as exc:
                        print(f"[whisper failed: {exc}; using vosk]")

                segments = self.render(text)
                printable = "".join(p for _, p in segments if _ == "type")

                if self.on_message:
                    self.on_message(text, segments, printable)

                self.execute(segments)

    def stop(self):
        self._running = False
        self._paused = False
        if self._audio_thread:
            self._audio_thread.join(timeout=3)
        if self._transcribe_thread:
            self._transcribe_thread.join(timeout=3)

    def is_running(self):
        return self._running

    def pause(self):
        """Pause transcription while keeping audio capture running."""
        if self._running and not self._paused:
            self._paused = True
            print("-- PAUSED - say 'no hands resume'")

    def resume(self):
        """Resume transcription."""
        if self._running and self._paused:
            self._paused = False
            print("listening")


# ---------------------------------------------------------------------------
# WebSocket Manager
# ---------------------------------------------------------------------------

class WebSocketManager:
    """Manages WebSocket connections for real-time updates."""

    def __init__(self):
        self.connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.connections:
            self.connections.remove(websocket)

    async def send_json(self, data: dict):
        disconnected = []
        for ws in self.connections:
            try:
                await ws.send_json(data)
            except Exception:
                disconnected.append(ws)
        for ws in disconnected:
            self.disconnect(ws)

    @property
    def has_connections(self):
        return len(self.connections) > 0


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global loop
    loop = asyncio.get_running_loop()
    # Startup
    yield
    # Shutdown
    if hasattr(app.state, 'engine_obj') and app.state.engine_obj:
        app.state.engine_obj.stop()


app = FastAPI(title="No-Hands", lifespan=lifespan)
ws_manager = WebSocketManager()
loop = None  # Event loop captured at startup for thread-safe async calls

# State
state = {
    "listening": False,
    "status": "ready",  # ready, listening, transcribing
}

# Default config (set by main() when run directly; here as fallback for uvicorn)
_DEFAULT_MODEL = str(Path(__file__).parent / "vosk-model-small-en-us-0.15")
app.state.model_path = getattr(app.state, 'model_path', _DEFAULT_MODEL)
app.state.whisper_size = getattr(app.state, 'whisper_size', 'base.en')
app.state.engine_config = getattr(app.state, 'engine_config', 'whisper')
app.state.mic_gain = getattr(app.state, 'mic_gain', 1.0)


class Command(BaseModel):
    action: str  # "start", "stop", "toggle", "pause", "resume"


class SettingsCommand(BaseModel):
    mic_gain: float = 1.0


@app.post("/settings")
async def handle_settings(cmd: SettingsCommand):
    app.state.mic_gain = cmd.mic_gain
    return {"status": "settings_saved"}


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_RESPONSE


@app.post("/command")
async def handle_command(cmd: Command):
    if cmd.action in ("toggle", "start"):
        if not state["listening"]:
            if hasattr(app.state, 'engine_obj') and app.state.engine_obj:
                app.state.engine_obj.stop()
            app.state.engine_obj = NoHandsEngine(
                model_path=app.state.model_path,
                whisper_size=app.state.whisper_size,
                engine=app.state.engine_config,
                do_type=True,
                on_message=on_transcript,
                on_state_change=on_engine_state_change,
                mic_gain=getattr(app.state, 'mic_gain', 1.0)
            )
            app.state.engine_obj.start()
            state["listening"] = True
            state["status"] = "listening"
            await ws_manager.send_json({"type": "status", "status": "listening"})
            return {"status": "started"}
    elif cmd.action == "stop":
        if state["listening"] and hasattr(app.state, 'engine_obj') and app.state.engine_obj:
            app.state.engine_obj.stop()
            state["listening"] = False
            state["status"] = "ready"
            await ws_manager.send_json({"type": "status", "status": "ready"})
            return {"status": "stopped"}
    elif cmd.action == "pause":
        if state["listening"] and hasattr(app.state, 'engine_obj') and app.state.engine_obj:
            app.state.engine_obj.pause()
            state["paused"] = True
            state["status"] = "paused"
            await ws_manager.send_json({"type": "status", "status": "paused"})
            return {"status": "paused"}
    elif cmd.action == "resume":
        if state["listening"] and hasattr(app.state, 'engine_obj') and app.state.engine_obj:
            app.state.engine_obj.resume()
            state["paused"] = False
            state["status"] = "listening"
            await ws_manager.send_json({"type": "status", "status": "listening"})
            return {"status": "resumed"}
    return {"status": "idle"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        # Send initial state
        await websocket.send_json({
            "type": "state",
            "listening": state["listening"],
            "paused": state.get("paused", False),
            "status": state["status"]
        })
        while True:
            # Keep connection alive
            data = await websocket.receive_text()
            msg = json.loads(data) if data else {}
            if msg.get("action") in ("start", "stop", "toggle", "pause", "resume"):
                await handle_command(Command(action=msg["action"]))
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)


def _send_ws(data):
    """Send JSON over WebSocket from a background thread."""
    if loop is None:
        print("[ERROR] loop is None, cannot send")
        return
    future = asyncio.run_coroutine_threadsafe(ws_manager.send_json(data), loop)
    def _on_done(f):
        try:
            f.result()
        except Exception as e:
            print(f"[WS send error: {e}]")
    future.add_done_callback(_on_done)


def on_transcript(heard, segments, printable):
    """Callback from engine -> push to all connected clients."""
    _send_ws({
        "type": "transcript",
        "heard": heard,
        "typed": printable,
        "segments": [(k, p) for k, p in segments]
    })


def on_engine_state_change(action):
    """Callback when voice command triggers engine state change."""
    print(f"[state_change] sending '{action}' via WebSocket, conns={len(ws_manager.connections)}")

    # Update backend state
    if action == "pause":
        state["paused"] = True
        state["status"] = "paused"
    elif action == "resume":
        state["paused"] = False
        state["status"] = "listening"
    elif action == "stop":
        state["paused"] = False
        state["status"] = "ready"
        state["listening"] = False

    # Send full state update so frontend UI refreshes properly
    _send_ws({
        "type": "state",
        "listening": state["listening"],
        "paused": state.get("paused", False),
        "status": state["status"]
    })


@app.get("/status")
async def get_status():
    return state


# ---------------------------------------------------------------------------
# HTML Response (embedded)
# ---------------------------------------------------------------------------

HTML_RESPONSE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>No-Hands</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }

  :root {
    --bg: #0f172a;
    --surface: #1e293b;
    --surface-hover: #334155;
    --border: #334155;
    --text: #e2e8f0;
    --text-muted: #94a3b8;
    --green: #22c55e;
    --green-hover: #16a34a;
    --red: #ef4444;
    --red-hover: #dc2626;
    --blue: #3b82f6;
    --blue-hover: #2563eb;
    --yellow: #eab308;
  }

  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
  }

  .container {
    max-width: 480px;
    width: 100%;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  /* Header */
  .header {
    text-align: center;
    padding: 20px 0 10px;
  }
  .header h1 {
    font-size: 28px;
    font-weight: 700;
    letter-spacing: -0.5px;
  }
  .header p {
    color: var(--text-muted);
    font-size: 13px;
    margin-top: 4px;
  }

  /* Button Row */
  .btn-row {
    display: flex;
    gap: 8px;
    padding: 0 24px;
  }
  .ctrl-btn {
    flex: 1;
    height: 52px;
    border: none;
    border-radius: 12px;
    font-size: 20px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.2s ease;
    color: white;
  }
  .ctrl-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }
  .start-btn {
    background: var(--green);
  }
  .start-btn:hover:not(:disabled) {
    background: var(--green-hover);
    transform: scale(1.02);
  }
  .pause-btn {
    background: var(--yellow);
  }
  .pause-btn:hover:not(:disabled) {
    background: var(--yellow-hover);
    transform: scale(1.02);
  }
  .stop-btn {
    background: var(--red);
  }
  .stop-btn:hover:not(:disabled) {
    background: var(--red-hover);
    transform: scale(1.02);
  }

  /* Status */
  .status-bar {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    padding: 10px;
    background: var(--surface);
    border-radius: 10px;
    font-size: 13px;
  }
  .status-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--text-muted);
    transition: background 0.3s;
  }
  .status-dot.listening { background: var(--red); box-shadow: 0 0 8px var(--red); }
  .status-dot.ready { background: var(--text-muted); }
  .status-dot.transcribing { background: var(--yellow); }

  /* Transcript Log */
  .transcript-section {
    flex: 1;
    min-height: 200px;
    display: flex;
    flex-direction: column;
  }
  .transcript-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
  }
  .transcript-header h3 {
    font-size: 14px;
    font-weight: 600;
    color: var(--text-muted);
  }
  .clear-btn {
    background: transparent;
    border: none;
    color: var(--text-muted);
    font-size: 12px;
    cursor: pointer;
    padding: 4px 8px;
    border-radius: 6px;
  }
  .clear-btn:hover {
    background: var(--surface-hover);
    color: var(--text);
  }
  .transcript-log {
    flex: 1;
    background: var(--surface);
    border-radius: 10px;
    padding: 12px;
    overflow-y: auto;
    max-height: 320px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .transcript-entry {
    padding: 6px 8px;
    border-radius: 6px;
    background: var(--bg);
  }
  .transcript-entry .heard {
    font-size: 11px;
    color: var(--text-muted);
    font-family: 'SF Mono', 'Fira Code', monospace;
    margin-bottom: 2px;
  }
  .transcript-entry .typed {
    font-size: 12px;
    color: var(--text);
    font-family: 'SF Mono', 'Fira Code', monospace;
    font-weight: 600;
  }

  /* Settings */
  .settings-toggle {
    width: 100%;
    background: transparent;
    border: none;
    color: var(--text-muted);
    font-size: 13px;
    cursor: pointer;
    padding: 8px;
    text-align: left;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .settings-toggle:hover { color: var(--text); }
  .settings-panel {
    display: none;
    background: var(--surface);
    border-radius: 10px;
    padding: 16px;
    gap: 12px;
    flex-direction: column;
  }
  .settings-panel.open { display: flex; }
  .settings-panel label {
    font-size: 12px;
    color: var(--text-muted);
    margin-bottom: 4px;
  }
  .settings-panel select,
  .settings-panel input {
    width: 100%;
    padding: 8px 12px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    font-size: 13px;
    outline: none;
  }
  .settings-panel select:focus,
  .settings-panel input:focus {
    border-color: var(--blue);
  }
  .save-btn {
    width: 100%;
    padding: 10px;
    background: var(--blue);
    color: white;
    border: none;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
  }
  .save-btn:hover { background: var(--blue-hover); }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
  ::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

  /* Keyboard hint */
  .hint {
    text-align: center;
    font-size: 11px;
    color: var(--text-muted);
    opacity: 0.6;
    padding: 8px 0;
  }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>No-Hands</h1>
    <p>Voice Dictation</p>
  </div>

  <div class="btn-row">
    <button id="startBtn" class="ctrl-btn start-btn" onclick="startListening()">▶</button>
    <button id="pauseBtn" class="ctrl-btn pause-btn" onclick="pauseListening()" disabled>⏸</button>
    <button id="stopBtn" class="ctrl-btn stop-btn" onclick="stopListening()" disabled>■</button>
  </div>

  <div class="status-bar">
    <div id="statusDot" class="status-dot ready"></div>
    <span id="statusText">Ready</span>
  </div>

  <div class="transcript-section">
    <div class="transcript-header">
      <h3>Transcript</h3>
      <button class="clear-btn" onclick="clearTranscript()">Clear</button>
    </div>
    <div id="transcriptLog" class="transcript-log"></div>
  </div>

  <button class="settings-toggle" onclick="toggleSettings()">
    ⚙ <span>Settings</span>
  </button>
  <div id="settingsPanel" class="settings-panel">
    <div>
      <label>Whisper Model Size</label>
      <select id="modelSize">
        <option value="tiny.en">tiny.en (fastest)</option>
        <option value="base.en" selected>base.en (balanced)</option>
        <option value="small.en">small.en (accurate)</option>
        <option value="medium.en">medium.en (most accurate)</option>
      </select>
    </div>
    <div>
      <label>Engine</label>
      <select id="engine">
        <option value="whisper" selected>Whisper (accurate)</option>
        <option value="vosk">Vosk (fast)</option>
      </select>
    </div>
    <div>
      <label>Microphone Gain: <span id="gainLabel">1.0x</span></label>
      <input type="range" id="micGain" min="1" max="5" step="0.5" value="1" oninput="document.getElementById('gainLabel').textContent=this.value+'x'">
    </div>
    <button class="save-btn" onclick="saveSettings()">Save & Restart</button>
  </div>

  <div class="hint">Ctrl+Shift+H to start/stop</div>
</div>

<script>
  let ws = null;
  let isListening = false;
  const MAX_ENTRIES = 200;

  function connectWS() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${proto}//${location.host}/ws`);

    ws.onopen = () => {
      console.log('WebSocket connected');
    };

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      console.log('[WS recv]', msg);
      if (msg.type === 'state') {
        updateState(msg.listening, msg.paused, msg.status);
      } else if (msg.type === 'status') {
        updateState(isListening, msg.status === 'paused', msg.status);
      } else if (msg.type === 'state_change') {
        handleStateChange(msg.action);
      } else if (msg.type === 'transcript') {
        addTranscriptEntry(msg.heard, msg.typed);
      }
    };

    ws.onclose = () => {
      console.log('WebSocket disconnected, reconnecting...');
      setTimeout(connectWS, 2000);
    };
  }

  function updateState(listening, paused, status) {
    isListening = listening;
    const startBtn = document.getElementById('startBtn');
    const pauseBtn = document.getElementById('pauseBtn');
    const stopBtn = document.getElementById('stopBtn');
    const dot = document.getElementById('statusDot');
    const text = document.getElementById('statusText');

    if (!listening) {
      startBtn.disabled = false;
      pauseBtn.disabled = true;
      stopBtn.disabled = true;
      dot.className = 'status-dot ready';
      text.textContent = 'Ready';
    } else if (paused) {
      startBtn.disabled = true;
      pauseBtn.disabled = false;
      stopBtn.disabled = false;
      pauseBtn.textContent = '▶';
      dot.className = 'status-dot paused';
      text.textContent = 'Paused';
    } else {
      startBtn.disabled = true;
      pauseBtn.disabled = false;
      stopBtn.disabled = false;
      pauseBtn.textContent = '⏸';
      dot.className = 'status-dot listening';
      text.textContent = 'Listening...';
    }
  }

  function handleStateChange(action) {
    if (action === 'pause') {
      updateState(true, true, 'paused');
    } else if (action === 'resume') {
      updateState(true, false, 'listening');
    } else if (action === 'stop') {
      updateState(false, false, 'ready');
    }
  }

  function startListening() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ action: 'start' }));
  }

  function stopListening() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ action: 'stop' }));
  }

  function pauseListening() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const msg = document.getElementById('statusText').textContent;
    ws.send(JSON.stringify({ action: msg === 'Paused' ? 'resume' : 'pause' }));
  }

  function addTranscriptEntry(heard, typed) {
    const log = document.getElementById('transcriptLog');
    const entry = document.createElement('div');
    entry.className = 'transcript-entry';
    entry.innerHTML = `
      <div class="heard">[heard] ${escapeHtml(heard)}</div>
      <div class="typed">[typed] ${escapeHtml(typed)}</div>
    `;
    log.appendChild(entry);

    // Remove oldest if too many
    while (log.children.length > MAX_ENTRIES) {
      log.removeChild(log.firstChild);
    }
    log.scrollTop = log.scrollHeight;
  }

  function clearTranscript() {
    document.getElementById('transcriptLog').innerHTML = '';
  }

  function toggleSettings() {
    document.getElementById('settingsPanel').classList.toggle('open');
  }

  function saveSettings() {
    const gain = parseFloat(document.getElementById('micGain').value);
    localStorage.setItem('nohands_model', document.getElementById('modelSize').value);
    localStorage.setItem('nohands_engine', document.getElementById('engine').value);
    localStorage.setItem('nohands_mic_gain', gain);
    // Send settings to backend
    fetch('/settings', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({mic_gain: gain})
    });
    // Restart if listening
    if (isListening) {
      ws.send(JSON.stringify({ action: 'stop' }));
      setTimeout(() => {
        ws.send(JSON.stringify({ action: 'start' }));
      }, 500);
    }
    toggleSettings();
  }

  function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }

  // Keyboard shortcut
  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.shiftKey && e.key === 'h') {
      e.preventDefault();
      if (isListening) {
        stopListening();
      } else {
        startListening();
      }
    }
  });

  // Load saved settings
  window.addEventListener('load', () => {
    const model = localStorage.getItem('nohands_model');
    const engine = localStorage.getItem('nohands_engine');
    const gain = localStorage.getItem('nohands_mic_gain');
    if (model) document.getElementById('modelSize').value = model;
    if (engine) document.getElementById('engine').value = engine;
    if (gain) {
      document.getElementById('micGain').value = gain;
      document.getElementById('gainLabel').textContent = gain + 'x';
    }
    connectWS();
  });
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="No-Hands Web GUI")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on")
    parser.add_argument("--model", default=str(Path(__file__).parent / "vosk-model-small-en-us-0.15"),
                        help="Vosk model path")
    parser.add_argument("--engine", choices=["whisper", "vosk"], default="whisper")
    parser.add_argument("--size", default="base.en", help="Whisper model size")
    args = parser.parse_args()

    # Store config on app state
    app.state.model_path = args.model
    app.state.whisper_size = args.size
    app.state.engine_config = args.engine

    print(f"No-Hands Web GUI")
    print(f"  Model: {args.model}")
    print(f"  Whisper size: {args.size}")
    print(f"  Engine: {args.engine}")
    print(f"  Opening http://localhost:{args.port}")
    print(f"  Ctrl+Shift+H to toggle listening")
    print()

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
