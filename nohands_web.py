"""No-Hands: Web-based voice dictation GUI.

Serves a modern dark-themed web interface on localhost:8765.
Core engine runs in background threads; UI updates via WebSocket.

Usage:
    .venv/bin/python nohands-web.py [--port 8765]
"""

import argparse
import asyncio
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from contextlib import asynccontextmanager

import uvicorn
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
                 do_type=True, on_message=None):
        self.model_path = Path(model_path)
        self.whisper_size = whisper_size
        self.engine = engine
        self.do_type = do_type
        self.on_message = on_message  # callback(text, segments, printable)
        self._running = False
        self._audio_queue = queue.Queue()
        self._model = None
        self._wmodel = None
        self._audio_thread = None
        self._transcribe_thread = None
        self._last_typed_word = ""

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
                segments.append(("type", "\n"))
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

        from vosk import Model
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
                raw_pcm = b"".join(pcm_parts)
                pcm_parts.clear()

                if not text:
                    continue

                if self._wmodel is not None and raw_pcm:
                    try:
                        accurate = self._transcribe_with_whisper(raw_pcm)
                        if accurate:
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
        if self._audio_thread:
            self._audio_thread.join(timeout=3)
        if self._transcribe_thread:
            self._transcribe_thread.join(timeout=3)

    def is_running(self):
        return self._running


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
    # Startup
    yield
    # Shutdown
    if hasattr(app.state, 'engine_obj') and app.state.engine_obj:
        app.state.engine_obj.stop()


app = FastAPI(title="No-Hands", lifespan=lifespan)
ws_manager = WebSocketManager()

# State
state = {
    "listening": False,
    "status": "ready",  # ready, listening, transcribing
}


class Command(BaseModel):
    action: str  # "start", "stop", "toggle"


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_RESPONSE


@app.post("/command")
async def handle_command(cmd: Command):
    if cmd.action == "toggle" or cmd.action == "start":
        if not state["listening"]:
            if hasattr(app.state, 'engine_obj') and app.state.engine_obj:
                app.state.engine_obj.stop()
            app.state.engine_obj = NoHandsEngine(
                model_path=app.state.model_path,
                whisper_size=app.state.whisper_size,
                engine=app.state.engine_config,
                do_type=True,
                on_message=on_transcript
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
    return {"status": "idle"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        # Send initial state
        await websocket.send_json({
            "type": "state",
            "listening": state["listening"],
            "status": state["status"]
        })
        while True:
            # Keep connection alive
            data = await websocket.receive_text()
            msg = json.loads(data) if data else {}
            if msg.get("action") in ("start", "stop", "toggle"):
                await handle_command(Command(action=msg["action"]))
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)


def on_transcript(heard, segments, printable):
    """Callback from engine -> push to all connected clients."""
    asyncio.create_task(ws_manager.send_json({
        "type": "transcript",
        "heard": heard,
        "typed": printable,
        "segments": [(k, p) for k, p in segments]
    }))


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

  /* Toggle Button */
  .toggle-btn {
    width: 100%;
    height: 64px;
    border: none;
    border-radius: 16px;
    font-size: 20px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.2s ease;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    letter-spacing: 0.5px;
  }
  .toggle-btn.listening {
    background: var(--red);
    color: white;
  }
  .toggle-btn.listening:hover {
    background: var(--red-hover);
    transform: scale(1.02);
  }
  .toggle-btn.stopped {
    background: var(--green);
    color: white;
  }
  .toggle-btn.stopped:hover {
    background: var(--green-hover);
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

  <button id="toggleBtn" class="toggle-btn stopped" onclick="toggleListening()">
    <span id="btnIcon">▶</span>
    <span id="btnText">LISTEN</span>
  </button>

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
    <button class="save-btn" onclick="saveSettings()">Save & Restart</button>
  </div>

  <div class="hint">Ctrl+Shift+H to toggle</div>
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
      if (msg.type === 'state') {
        updateState(msg.listening, msg.status);
      } else if (msg.type === 'status') {
        updateState(isListening, msg.status);
      } else if (msg.type === 'transcript') {
        addTranscriptEntry(msg.heard, msg.typed);
      }
    };

    ws.onclose = () => {
      console.log('WebSocket disconnected, reconnecting...');
      setTimeout(connectWS, 2000);
    };
  }

  function updateState(listening, status) {
    isListening = listening;
    const btn = document.getElementById('toggleBtn');
    const dot = document.getElementById('statusDot');
    const text = document.getElementById('statusText');
    const btnText = document.getElementById('btnText');
    const btnIcon = document.getElementById('btnIcon');

    if (listening) {
      btn.className = 'toggle-btn listening';
      btnText.textContent = 'STOP';
      btnIcon.textContent = '■';
      dot.className = 'status-dot listening';
      text.textContent = 'Listening...';
    } else {
      btn.className = 'toggle-btn stopped';
      btnText.textContent = 'LISTEN';
      btnIcon.textContent = '▶';
      dot.className = 'status-dot ready';
      text.textContent = 'Ready';
    }
  }

  function toggleListening() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ action: isListening ? 'stop' : 'start' }));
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
    localStorage.setItem('nohands_model', document.getElementById('modelSize').value);
    localStorage.setItem('nohands_engine', document.getElementById('engine').value);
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
      toggleListening();
    }
  });

  // Load saved settings
  window.addEventListener('load', () => {
    const model = localStorage.getItem('nohands_model');
    const engine = localStorage.getItem('nohands_engine');
    if (model) document.getElementById('modelSize').value = model;
    if (engine) document.getElementById('engine').value = engine;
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
