"""Voice dictation with commands: microphone -> Vosk/Whisper -> keystrokes via ydotool.

Polish features (tier 3):
  1. Low-latency streaming — sliding window, whisper every 0.5s with 3s buffer
  2. Custom wake phrases — config file for "hey GAIA pause" style triggers
  3. Per-app behavior — detects active window, applies different rules per-app

Requires the ydotoold daemon running:
    sudo ydotoold -p /tmp/.ydotool_socket -o 1000:1000

Config file: ~/.config/nohands/config.json
  {
    "wake_phrases": {
      "pause": ["hey gaia pause", "no hands pause", "stop listening"],
      "resume": ["hey gaia resume", "no hands resume", "start listening"],
      "stop": ["hey gaia stop", "no hands stop", "quit"],
      "mute": ["hey gaia mute", "no hands mute"],
      "unmute": ["hey gaia unmute", "no hands unmute", "start listening"]
    },
    "per_app": {
      "kate": {"enter": "shift_enter"},
      "plasma": {"enter": "shift_enter"},
      "firefox": {"enter": "shift_enter"},
      "chromium": {"enter": "shift_enter"},
      "vscode": {"enter": "shift_enter"},
      "code": {"enter": "shift_enter"},
      "kwrite": {"enter": "shift_enter"},
      "default": {"enter": "enter"}
    }
  }

Usage:
    .venv/bin/python dictate.py            # listen continuously, type into focused window
    .venv/bin/python dictate.py --no-type  # print transcript only (safe first test)
    .venv/bin/python dictate.py --no-streaming  # use old Vosk-endpoint mode
    .venv/bin/python dictate.py --size small.en  # better accuracy, more latency

Spoken commands — ALL gated behind the wake prefix ("no hands <command>"). A bare command word in normal speech always types as text:

    Text commands:  no hands enter / return / new line     -> Enter (Shift+Enter in chat apps)
                    no hands comma ... single quote        -> punctuation words type their character
                    no hands delete that / oops / undo     -> remove the previous word

    Keyboard chords: any modifier + key name fires through ydotool evdev codes. Modifiers are
                    ctrl/control, shift, alt/option, super/win/windows. Keys include letters, digits,
                    F1-F24, tab, escape, caps lock, backspace, arrows up/down/left/right, home, end,
                    page up/down, insert, forward delete (del), menu/context menu. Examples:
                        no hands ctrl c          -> copy chord      no hands ctrl v   -> paste chord
                        no hands ctrl z          -> undo            no hands ctrl a   -> select all
                        no hands ctrl shift tab  -> previous tab    no hands alt tab  -> window switcher
                        no hands super           -> app launcher    no hands f5       -> browser refresh / Excel calc dialog etc.

    Bare keys (fire alone after "no hands"): tab, escape/esc, caps lock/capslock, backspace, arrows
                    up/down/left/right/home/end/page up/pagedown/insert/del/menu — plus every F-key ("f3").

Custom commands in ~/.config/nohands/config.json under "commands": phrase mapped to "+"-joined key names:
    "commands": { "tab switch": "ctrl+shift+tab", "save file": "ctrl+s" }

Typed output keeps whisper/vosk's original capitalization (matching is case-insensitive). Text spoken BEFORE the wake prefix still types normally.
"""

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sounddevice as sd                                    # noqa: E402
from vosk import KaldiRecognizer, Model                     # noqa: E402


YDOTOOL_SOCKET_PATH = "/tmp/.ydotool_socket"
SAMPLE_RATE = 16000
BLOCK = 4800                                                # 300 ms chunks; Vosk endpointing granularity

KEY_BACKSPACE = 14                                          # evdev keycode for Backspace
LAST_TYPED_WORD = ""                                        # trailing word of what execute() last sent

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CONFIG_PATH = Path.home() / ".config" / "nohands" / "config.json"

DEFAULT_WAKE_PHRASES = {
    "pause": ["hey gaia pause", "no hands pause", "stop listening"],
    "resume": ["hey gaia resume", "no hands resume", "start listening"],
    "stop": ["hey gaia stop", "no hands stop", "quit"],
    "mute": ["hey gaia mute", "no hands mute"],
    "unmute": ["hey gaia unmute", "no hands unmute", "start listening"],
}

DEFAULT_PER_APP = {
    "default": {"enter": "enter"},
}


def load_config():
    """Load user config, falling back to defaults."""
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH) as f:
                cfg = json.load(f)
            return cfg
        except (json.JSONDecodeError, IOError):
            pass
    return {}


def save_config(cfg):
    """Save user config."""
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


def get_wake_phrases():
    cfg = load_config()
    wake = cfg.get("wake_phrases", {})
    # Merge with defaults: user config overrides
    result = {}
    for key in DEFAULT_WAKE_PHRASES:
        result[key] = wake.get(key, DEFAULT_WAKE_PHRASES[key])
    return result


def get_per_app_rules():
    cfg = load_config()
    return cfg.get("per_app", DEFAULT_PER_APP)


# ---------------------------------------------------------------------------
# Wake phrase detection (lightweight, runs on Vosk text)
# ---------------------------------------------------------------------------

def detect_wake_phrase(text, wake_phrases):
    """Check if the recognized text matches any wake phrase.
    
    Returns the action (pause/resume/stop/mute/unmute) or None.
    
    Matching rules:
    - The recognized text (after stripping punctuation) must exactly match
      a wake phrase, OR start with one and be followed by a word boundary.
    - This prevents "I had no hands pause in the game" from triggering
      the pause command when "no hands pause" is a wake phrase.
    """
    text_lower = text.lower().strip()
    # Remove trailing punctuation
    text_lower = text_lower.rstrip(".,!?;:'\"")
    
    for action, phrases in wake_phrases.items():
        for phrase in phrases:
            if text_lower == phrase:
                return action
            # Partial match: phrase is a prefix, followed by word boundary
            if text_lower.startswith(phrase + " "):
                return action
            # Also handle phrase at end of longer text (e.g., "hey gaia, pause")
            # Strip leading/trailing filler words
            cleaned = re.sub(r'^(hey|yo|um|uh|like|so)\s+', '', text_lower)
            if cleaned == phrase or cleaned.startswith(phrase + " "):
                return action
    return None


# ---------------------------------------------------------------------------
# Window detection for per-app behavior
# ---------------------------------------------------------------------------

def get_active_window_info():
    """Detect the currently focused window.
    
    Tries multiple methods in order of reliability:
    1. KWin D-Bus API (python-dbus)
    2. kreadconfig6 + kwin activity
    3. xdotool (X11 compatibility)
    4. Manual fallback
    
    Note: On KDE Plasma 6 Wayland, window detection may not work
    without python-dbus + KWin D-Bus access. The per-app rules
    in ~/.config/nohands/config.json will still apply to the apps
    you configure, but the active app won't be auto-detected.
    """
    # Method 1: KWin D-Bus via python-dbus
    try:
        import dbus
        bus = dbus.SessionBus()
        kwin = bus.get_object('org.kde.KWin', '/KWin')
        iface = dbus.Interface(kwin, 'org.kde.KWin')
        
        # Get active window ID
        win_id = iface.activeWindow()
        if win_id:
            # Get window properties
            props = iface.windowInfo(int(win_id), 255)  # all info flags
            if props:
                class_name = props.get('windowClass', '')
                role = props.get('windowRole', '')
                desktop = props.get('desktop', -1)
                return {
                    'class': class_name,
                    'role': role,
                    'desktop': desktop,
                    'method': 'kwin-dbus'
                }
    except ImportError:
        pass  # python-dbus not available
    except Exception:
        pass  # D-Bus not available or KWin not responding
    
    # Method 2: kreadconfig6 (limited, may not have active window)
    try:
        result = subprocess.run(
            ['kreadconfig6', '--file', 'kwinrc', '--group', 'Windows', '--key', 'ActiveWindow'],
            capture_output=True, text=True, timeout=2
        )
        if result.stdout.strip():
            return {
                'class': result.stdout.strip(),
                'method': 'kreadconfig6'
            }
    except Exception:
        pass
    
    # Method 3: xdotool (X11 only, but might work on some Wayland setups)
    try:
        result = subprocess.run(
            ['xdotool', 'getwindowfocus', 'getwindowname'],
            capture_output=True, text=True, timeout=2
        )
        if result.returncode == 0 and result.stdout.strip():
            return {
                'class': result.stdout.strip(),
                'method': 'xdotool'
            }
    except Exception:
        pass
    
    # Method 4: Fallback - return None
    return None


def get_active_app_class():
    """Get the class name of the currently focused app."""
    info = get_active_window_info()
    if info and 'class' in info:
        return info['class'].lower()
    return None


def get_enter_action():
    """Get the appropriate Enter action based on the active app."""
    per_app = get_per_app_rules()
    app_class = get_active_app_class()
    
    if app_class:
        # Check for exact match first
        for key, rules in per_app.items():
            if key == app_class:
                return rules.get('enter', 'enter')
        
        # Check for partial match (substring)
        for key, rules in per_app.items():
            if key in app_class or app_class in key:
                return rules.get('enter', 'enter')
    
    # Default
    return per_app.get('default', {}).get('enter', 'enter')


# ---------------------------------------------------------------------------
# Low-latency streaming engine
# ---------------------------------------------------------------------------

class StreamingEngine:
    """Low-latency streaming with sliding window.
    
    Instead of waiting for Vosk endpoints, we feed whisper every 0.5s
    with a rolling 3s buffer. Whisper's vad_filter detects speech boundaries.
    New text is put into a queue for the main loop to consume.
    """
    
    def __init__(self, whisper_model, sample_rate=SAMPLE_RATE, window_size=3.0, check_interval=0.5):
        self.whisper_model = whisper_model
        self.sample_rate = sample_rate
        self.window_size = window_size  # seconds of audio to keep in buffer
        self.check_interval = check_interval  # seconds between whisper checks
        self.audio_buffer = queue.Queue(maxsize=int(sample_rate * window_size))
        self.new_text_queue = queue.Queue(maxsize=10)  # queue for new transcripts
        self.last_transcript = ""
        self.is_muted = False
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
    
    def start(self):
        """Start the streaming background thread."""
        self._running = True
        self._thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._thread.start()
    
    def stop(self):
        """Stop the streaming background thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
    
    def push_audio(self, pcm_bytes):
        """Push audio chunks to the buffer."""
        try:
            self.audio_buffer.put_nowait(pcm_bytes)
        except queue.Full:
            pass  # drop oldest if buffer full
    
    def check_muted(self):
        with self._lock:
            return self.is_muted
    
    def set_muted(self, muted):
        with self._lock:
            self.is_muted = muted
    
    def get_new_text(self):
        """Non-blocking check for new text from whisper."""
        try:
            return self.new_text_queue.get_nowait()
        except queue.Empty:
            return None
    
    def _get_buffer_pcm(self):
        """Get the last window_size seconds of audio as PCM bytes."""
        # Collect all available chunks
        chunks = []
        while not self.audio_buffer.empty():
            try:
                chunks.append(self.audio_buffer.get_nowait())
            except queue.Empty:
                break
        
        # Keep only the last window_size seconds
        total_samples = sum(len(c) // 2 for c in chunks)  # int16 = 2 bytes
        max_samples = int(self.sample_rate * self.window_size)
        
        trimmed = []
        if total_samples > max_samples:
            # Trim from the front
            samples_to_keep = max_samples
            for chunk in chunks:
                chunk_samples = len(chunk) // 2
                if samples_to_keep >= chunk_samples:
                    trimmed.append(chunk)
                    samples_to_keep -= chunk_samples
                else:
                    trimmed.append(chunk[:samples_to_keep * 2])
                    break
        else:
            trimmed = chunks
        
        return b''.join(trimmed)
    
    def _stream_loop(self):
        """Main streaming loop."""
        last_check = time.time()
        
        while self._running:
            now = time.time()
            
            # Check every check_interval seconds
            if now - last_check < self.check_interval:
                time.sleep(0.05)
                continue
            
            last_check = now
            
            # Skip if muted
            if self.is_muted:
                time.sleep(0.05)
                continue
            
            # Get recent audio
            pcm_bytes = self._get_buffer_pcm()
            if not pcm_bytes:
                time.sleep(0.05)
                continue
            
            # Transcribe with whisper
            try:
                import numpy as np
                audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype("float32") / 32768.0
                
                segments, _info = self.whisper_model.transcribe(
                    audio, language="en", vad_filter=True
                )
                
                text = " ".join(seg.text.strip() for seg in segments).strip()
                
                if text and text != self.last_transcript:
                    self.last_transcript = text
                    # Put new text in queue for main loop
                    try:
                        self.new_text_queue.put_nowait(text)
                    except queue.Full:
                        pass  # drop if queue full
                    
            except Exception:
                pass  # whisper failed, skip this chunk
            
            time.sleep(0.05)  # small delay to avoid busy-looping


# ---------------------------------------------------------------------------
# Keyboard map — spoken names -> evdev keycodes (Linux input-event-codes)
# ---------------------------------------------------------------------------

MODIFIER_KEYS = {"ctrl": 29, "control": 29, "shift": 42, "alt": 56,
                 "super": 125, "win": 125, "windows": 125}

KEY_CODES = {}
KEY_CODES.update(dict(zip("qwertyuiop", range(16, 26))))   # KEY_Q=16 .. KEY_P=25
KEY_CODES.update(dict(zip("asdfghjkl", range(30, 39))))    # KEY_A=30 .. KEY_L=38
KEY_CODES.update(dict(zip("zxcvbnm", range(44, 51))))      # KEY_Z=44 .. KEY_M=50
KEY_CODES.update({str(d): d + 1 for d in range(1, 10)})    # '1'..'9' -> KEY_1..KEY_9 (code = digit+1)
KEY_CODES["0"] = 11                                        # KEY_0
KEY_CODES.update({f"f{n}": 58 + n for n in range(1, 25)})  # F1..F24 -> keycode 59..82
KEY_CODES.update({"escape": 1, "backspace": 14, "tab": 15, "enter": 28, "return": 28,
                  "capslock": 58, "insert": 110, "forwarddelete": 111, "home": 102,
                  "end": 107, "pageup": 104, "pagedown": 109})

# Spoken-name aliases applied after number-word normalization.
_KEY_ALIASES = {"control": "ctrl", "option": "alt", "meta": "super",
                "cmd": "super", "command": "super", "esc": "escape"}

_NUMBER_WORDS = {n: str(i) for i, n in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight"])}

# Multi-word spoken names joined into one canonical token before lookup.
_PHRASE_JOINER = [("caps lock", "capslock"), ("page up", "pageup"), ("page down", "pagedown"),
                  ("forward delete", "forwarddelete"), ("delete forward", "forwarddelete"),
                  ("context menu", "menu")]


def _normalize_tokens(tokens):
    """Lowercase tokens -> join known multi-word names, map number words and aliases."""
    out, i = [], 0
    while i < len(tokens):
        pair = f"{tokens[i]} {tokens[i + 1]}" if i + 1 < len(tokens) else None
        canon = next((c for phrase, c in _PHRASE_JOINER if pair == phrase), None)
        if canon is not None:
            out.append(canon)
            i += 2
            continue
        tok = _NUMBER_WORDS.get(tokens[i], tokens[i])
        out.append(_KEY_ALIASES.get(tok, tok))
        i += 1
    return out


# Keys that may fire alone (no modifier) right after the wake prefix; F-keys too. Everything else needs a modifier so stray words can't misfire as bare keys. Bare letters/digits are excluded on purpose.
_BARE_KEY_NAMES = {"escape", "backspace", "tab", "capslock", "up", "down", "left", "right",
                   "home", "end", "pageup", "pagedown", "insert"}


def _bare_ok(token):
    """True when this single token may fire as a bare key right after the wake prefix."""
    return token in _BARE_KEY_NAMES or (token[0] == "f" and token[1:].isdigit())


def _chord_spec(tokens):
    """Normalized key-name tokens -> evdev press/release spec ('code:1 ... code:0'), or None.

    Rules: every token must be a known modifier/key name; at least one target key required; chords need >=1 modifier unless the lone token is bare-capable."""
    mods, key_code = [], None
    for t in tokens:
        if t in MODIFIER_KEYS:
            if MODIFIER_KEYS[t] not in mods:
                mods.append(MODIFIER_KEYS[t])
        elif t in KEY_CODES and key_code is None:
            key_code = KEY_CODES[t]
        else:
            return None                                # unknown token -> not a chord at all
    if key_code is None:                               # modifiers only, no target key -> reject
        return None
    if not mods and len(tokens) > 1:                   # multi-word without modifier -> stray words, reject
        return None
    if not mods and not _bare_ok(tokens[0]):           # single word, no modifier -> must be bare-capable... 
        return None                                    # ...or it's just text like 'no hands enter' (handled by tables)

    seq = mods + [key_code]                            # press modifiers then key; release reversed
    events = [f"{c}:1" for c in seq] + [f"{c}:0" for c in reversed(seq)]
    return " ".join(events)


def _spec_from_plus_string(s):
    """'ctrl+shift+tab' (config custom commands) -> evdev spec string, or None."""
    toks = _normalize_tokens([t.strip() for t in str(s).lower().split("+")])
    return _chord_spec(toks) if toks else None


# ---------------------------------------------------------------------------
# render() — command parsing (unchanged from before)
# ---------------------------------------------------------------------------

def render(text):
    """Recognized words -> list of segments: ("type", str) or ("key", keycode).

    Command gating (2026-12-16): a command word only fires as a command when the whole utterance IS that command ("enter" alone) or it follows the wake prefix ("no hands enter"). A stray mention inside normal speech — "we're going to enter" — now types as plain text instead of pressing Enter. Original casing from whisper/vosk is preserved for typing; matching stays case-insensitive."""
    pairs = {"new line": "enter", "press enter": "enter", "question mark": "?",
             "exclamation point": "!", "full stop": ".", "delete that": "delword",
             "erase that": "delword", "double quote": "\"", "single quote": "'",
             "select all": "combo:ctrl+a"}
    singles = {"enter": "enter", "return": "enter", "comma": ",", "period": ".",
               "dot": ".", "apostrophe": "'", "hyphen": "-", "dash": "-",
               "space": " ", "oops": "delword", "undo": "delword",
               "colon": ":"}
    singles.update({"semicolon": ";", "slash": "/", "delete": "delword"})

    # Spoken phrases that count as standalone commands (utterance == just this).
    standalone_phrases = set(pairs.keys()) | set(singles.keys())

    raw_words = text.split()                       # original casing, kept for typing
    words = [w.strip(".,!?;:'\"").lower() for w in raw_words]   # match copy

    # Wake prefix: every 'no hands' pair disarms the following words from being typed.
    skip = set()                                   # indices of wake words themselves (never typed)
    armed_from = -1                                # first index allowed to fire bare commands via prefix
    for i in range(len(words) - 1):
        if words[i] == "no" and words[i + 1] == "hands":
            skip.update({i, i + 1})                # accumulate across multiple occurrences in one utterance
            armed_from = i + 2                     # latest wake governs what follows it

    standalone_ok = bool(words) and " ".join(words) in standalone_phrases

    segments = []
    buf = ""

    def flush():
        nonlocal buf
        if buf:
            segments.append(("type", buf))
            buf = ""

    i = 0
    while i < len(raw_words):
        clean = words[i]
        nxt = words[i + 1] if i + 1 < len(words) else None
        pair = f"{clean} {nxt}" if nxt else None

        action = None
        consumed = 1
        if pair in pairs:
            action, consumed = pairs[pair], 2
        elif clean in singles:
            action, consumed = singles[clean], 1

        # Gate: fire only when spoken alone or behind the wake prefix. A gated-off match becomes plain text (advance one word).
        step = consumed if action is not None else 1
        if action is not None and not ((armed_from > -1 and i >= armed_from) or standalone_ok):
            action = None                          # armed_from == -1 means NO wake seen; bare mention -> text

        if i in skip:                              # 'no hands' wake words are never typed
            i += 1
            continue

        if action is None:
            if buf and not buf.endswith(" "):
                buf += " "
            buf += raw_words[i]                    # original casing preserved for typing
            i += step
            continue

        if action == "enter":
            flush()
            segments.append(("type", "\n"))
        elif action == "delword":
            if buf:
                stripped = buf.rstrip()
                cut = stripped.rfind(" ")
                buf = stripped[:cut + 1] if cut >= 0 else ""
            elif LAST_TYPED_WORD:
                segments.extend([("key", KEY_BACKSPACE)] * min(len(LAST_TYPED_WORD), 30))
        elif action.startswith("combo:") and action[6:] == "ctrl+a":
            flush()
            segments.append(("key", "29:1 30:1 30:0 29:0"))
        else:
            buf += action

        i += consumed

    flush()
    return segments


# ---------------------------------------------------------------------------
# execute() — send through ydotool
# ---------------------------------------------------------------------------

def _send_keys(spec, env):
    """Send evdev key events one per ydotool call. A single batch like '28:1 28:0' can be swallowed by Wayland compositors; separate calls with a gap make each press/release land on its own."""
    for tok in spec.split():
        subprocess.run(["ydotool", "key", tok], check=True, env=env)
        time.sleep(0.03)


def execute(segments, do_type=True):
    """Send segments through ydotool; needs ydotoold running."""
    global LAST_TYPED_WORD
    if not do_type or not segments:
        return
    env = dict(os.environ, YDOTOOL_SOCKET=YDOTOOL_SOCKET_PATH)
    for kind, payload in segments:
        if kind == "type":
            # Handle special enter actions for per-app behavior
            if payload == "\n":
                enter_action = get_enter_action()   # shift_enter for chat apps (no send), else plain Enter
                spec = "42:1 28:1 28:0 42:0" if enter_action == "shift_enter" else "28:1 28:0"
                _send_keys(spec, env)               # delay between key events to prevent Wayland drops
                continue

            # Append a trailing space after punctuation
            if payload and payload[-1] in ".,;:!?":
                payload = payload + " "
            subprocess.run(["ydotool", "type", payload], check=True, env=env)
            tokens = payload.split()
            LAST_TYPED_WORD = tokens[-1] if tokens else ""
        else:
            _send_keys(str(payload), env)           # backspaces / chords, one event per call with gaps


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(HERE / "vosk-model-small-en-us-0.15"))
    parser.add_argument("--no-type", action="store_true", help="print transcript only")
    parser.add_argument("--engine", choices=["whisper", "vosk"], default="whisper")
    parser.add_argument("--size", default="base.en", help="faster-whisper model size")
    parser.add_argument("--file", metavar="PATH", help="transcribe a wav/audio file")
    parser.add_argument("--no-streaming", action="store_true", help="disable low-latency streaming (use old Vosk endpoints)")
    args = parser.parse_args()

    # -----------------------------------------------------------------------
    # File mode (unchanged)
    # -----------------------------------------------------------------------
    if args.file:
        import wave
        import numpy as np

        with wave.open(args.file, "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())

        samples = np.frombuffer(raw, dtype=np.int16).astype("float32") / 32768.0
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        if rate != SAMPLE_RATE:
            n_out = int(len(samples) * SAMPLE_RATE / rate)
            idx = np.linspace(0.0, len(samples) - 1.0, n_out, dtype="float64")
            lo = np.floor(idx).astype(np.int64)
            hi = np.minimum(lo + 1, len(samples) - 1)
            frac = (idx - lo).astype("float32")
            samples = samples[lo] * (1.0 - frac) + samples[hi] * frac

        from faster_whisper import WhisperModel
        wmodel = WhisperModel(args.size, device="cpu", compute_type="int8")
        segments_whisper, _info = wmodel.transcribe(samples, language="en", vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments_whisper).strip()
        print(f"[file] {args.file}")
        print(f"[heard] {text}")
        return

    # -----------------------------------------------------------------------
    # Live dictation mode
    # -----------------------------------------------------------------------
    print(f"loading model from {args.model} ...")
    model = Model(args.model)
    recognizer = KaldiRecognizer(model, SAMPLE_RATE)

    # Load whisper
    wmodel = None
    if args.engine == "whisper":
        from faster_whisper import WhisperModel
        print(f"loading whisper '{args.size}' ...")
        wmodel = WhisperModel(args.size, device="cpu", compute_type="int8")

    # Get wake phrases
    wake_phrases = get_wake_phrases()

    audio = queue.Queue()
    muted = False

    def callback(indata, frames, time_info, status):
        audio.put(bytes(indata))

    # -----------------------------------------------------------------------
    # Low-latency streaming mode (tier 3 feature #1)
    # -----------------------------------------------------------------------
    if not args.no_streaming and wmodel is not None:
        print("starting low-latency streaming engine...")
        streaming = StreamingEngine(wmodel)
        streaming.start()

        print("listening - speak; use wake phrases to control\n")
        print(f"  Wake phrases: pause={wake_phrases.get('pause', [])}, stop={wake_phrases.get('stop', [])}")
        print(f"  Per-app rules: {len(get_per_app_rules())} apps configured\n")

        try:
            with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK, dtype="int16",
                                   channels=1, callback=callback):
                while True:
                    chunk = audio.get()
                    streaming.push_audio(chunk)
                    
                    # Check for wake phrases from Vosk (lightweight keyword spotting)
                    if recognizer.AcceptWaveform(chunk):
                        text = json.loads(recognizer.Result()).get("text", "").strip()
                        
                        # Check wake phrases first
                        action = detect_wake_phrase(text, wake_phrases)
                        if action:
                            if action == "pause":
                                streaming.set_muted(True)
                                muted = True
                                print("[muted - paused]")
                            elif action == "resume":
                                streaming.set_muted(False)
                                muted = False
                                print("[unmuted - resumed]")
                            elif action == "stop":
                                streaming.set_muted(False)
                                muted = False
                                print("\nstopped.")
                                break
                            elif action == "mute":
                                streaming.set_muted(True)
                                muted = True
                                print("[muted]")
                            elif action == "unmute":
                                streaming.set_muted(False)
                                muted = False
                                print("[unmuted]")
                            continue
                        
                        # Check for regular commands in Vosk text
                        if text:
                            segments = render(text)
                            printable = "".join(p for kind, p in segments if kind == "type")
                            print(f"[heard] {text}")
                            print(f"[typed] {printable!r}")
                            execute(segments, do_type=not args.no_type)
                    
                    # Check for new text from streaming engine (non-blocking)
                    new_text = streaming.get_new_text()
                    if new_text:
                        # Check wake phrases in streaming text too
                        action = detect_wake_phrase(new_text, wake_phrases)
                        if action:
                            if action == "pause":
                                streaming.set_muted(True)
                                muted = True
                                print("[muted - paused]")
                            elif action == "resume":
                                streaming.set_muted(False)
                                muted = False
                                print("[unmuted - resumed]")
                            elif action == "stop":
                                streaming.set_muted(False)
                                muted = False
                                print("\nstopped.")
                                break
                            elif action == "mute":
                                streaming.set_muted(True)
                                muted = True
                                print("[muted]")
                            elif action == "unmute":
                                streaming.set_muted(False)
                                muted = False
                                print("[unmuted]")
                            continue
                        
                        # Process as regular text
                        segments = render(new_text)
                        printable = "".join(p for kind, p in segments if kind == "type")
                        print(f"[heard] {new_text}")
                        print(f"[typed] {printable!r}")
                        execute(segments, do_type=not args.no_type)
                    
        except KeyboardInterrupt:
            streaming.set_muted(False)
            streaming.stop()
            print("\nstopped.")
    
    # -----------------------------------------------------------------------
    # Old Vosk-endpoint mode (fallback)
    # -----------------------------------------------------------------------
    else:
        print("listening - speak; Ctrl-C to quit\n")
        try:
            with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK, dtype="int16",
                                   channels=1, callback=callback):
                pcm_parts = []
                while True:
                    chunk = audio.get()
                    pcm_parts.append(chunk)
                    if recognizer.AcceptWaveform(chunk):
                        text = json.loads(recognizer.Result()).get("text", "").strip()
                        raw_pcm = b"".join(pcm_parts)
                        pcm_parts.clear()
                        
                        if wmodel is not None and raw_pcm:
                            try:
                                import numpy as np
                                audio_np = np.frombuffer(raw_pcm, dtype=np.int16).astype("float32") / 32768.0
                                segments, _info = wmodel.transcribe(audio_np, language="en", vad_filter=True)
                                accurate = " ".join(seg.text.strip() for seg in segments).strip()
                                if accurate:
                                    text = accurate
                            except Exception as exc:
                                print(f"[whisper failed: {exc}; using vosk]")
                        
                        if not text:
                            continue
                        
                        # Check wake phrases
                        action = detect_wake_phrase(text, wake_phrases)
                        if action:
                            if action == "pause":
                                muted = True
                                print("[muted - paused]")
                            elif action == "resume":
                                muted = False
                                print("[unmuted - resumed]")
                            elif action == "stop":
                                muted = False
                                print("\nstopped.")
                                break
                            continue
                        
                        segments = render(text)
                        printable = "".join(p for kind, p in segments if kind == "type")
                        print(f"[heard] {text}")
                        print(f"[typed] {printable!r}")
                        execute(segments, do_type=not args.no_type)
        except KeyboardInterrupt:
            print("\nstopped.")


if __name__ == "__main__":
    main()
