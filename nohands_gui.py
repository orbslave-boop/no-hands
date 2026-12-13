"""No-Hands: Voice dictation with a modern GUI.

Wraps the core engine (Whisper transcription + ydotool keystroke injection)
in a CustomTkinter interface. Runs the audio capture and transcription in
background threads so the UI stays responsive.

Usage:
    .venv/bin/python nohands-gui.py
"""

import argparse
import difflib
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path

import customtkinter as ctk
import sounddevice as sd
from vosk import KaldiRecognizer, Model

# ---------------------------------------------------------------------------
# Core Engine – runs in background threads
# ---------------------------------------------------------------------------

YDOTOOL_SOCKET_PATH = "/tmp/.ydotool_socket"
SAMPLE_RATE = 16000
BLOCK = 4800
KEY_BACKSPACE = 14  # evdev keycode for Backspace


class NoHandsEngine:
    """Voice-to-keystroke engine. Runs in background threads."""

    def __init__(self, model_path, whisper_size="base.en", engine="whisper",
                 do_type=True, on_transcript=None):
        self.model_path = Path(model_path)
        self.whisper_size = whisper_size
        self.engine = engine
        self.do_type = do_type
        self.on_transcript = on_transcript  # callback(text, segments)
        self._running = False
        self._paused = False
        self._audio_queue = queue.Queue()
        self._transcript_queue = queue.Queue()
        self._audio_thread = None
        self._transcribe_thread = None
        self._model = None
        self._wmodel = None
        self._last_typed_word = ""
        self._recent_words = []  # rolling window for control detection

    def _norm_words(self, s):
        """Lowercase words, punctuation stripped."""
        return "".join(c if c.isalnum() else " " for c in s.lower()).split()

    def _find_control(self, words):
        """Match control phrase inside word list; returns action or None."""
        joined = " ".join(words)
        if "no hands pause" in joined:
            return "pause"
        if "no hands resume" in joined:
            return "resume"
        if "no hands stop" in joined:
            return "stop"
        for i in range(len(words) - 2):
            if words[i] == "no" and words[i + 1] == "hands":
                matches = difflib.get_close_matches(words[i + 2], {"pause", "resume", "stop"}, n=1, cutoff=0.7)
                if matches:
                    return matches[0]
        return None

    # ---- command / rendering logic (from dictate.py) ----

    def render(self, text):
        """Recognized words -> list of segments."""
        pairs = {"new line": "enter", "press enter": "enter",
                 "question mark": "?", "exclamation point": "!",
                 "full stop": ".", "delete that": "delword",
                 "erase that": "delword", "double quote": '"',
                 "single quote": "'", "select all": "combo:ctrl+a"}
        singles = {"enter": "enter", "return": "enter", "comma": ",",
                   "period": ".", "dot": ".", "apostrophe": "'",
                   "hyphen": "-", "dash": "-", "space": " ",
                   "oops": "delword", "undo": "delword", "colon": ":"}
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
                # Append trailing space after punctuation
                if payload and payload[-1] in ".,;:!?":
                    payload = payload + " "
                subprocess.run(["ydotool", "type", payload], check=True, env=env)
                tokens = payload.split()
                self._last_typed_word = tokens[-1] if tokens else ""
            else:
                subprocess.run(["ydotool", "key", str(payload)], check=True, env=env)

    def _transcribe_with_whisper(self, pcm_bytes):
        """Run whisper on a PCM buffer."""
        import numpy as np
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype("float32") / 32768.0
        segments, _info = self._wmodel.transcribe(audio, language="en", vad_filter=True)
        return " ".join(seg.text.strip() for seg in segments).strip()

    # ---- thread management ----

    def start(self):
        """Start the engine (audio capture + transcription)."""
        if self._running:
            return
        self._running = True
        self._last_typed_word = ""

        # Load models
        print(f"loading model from {self.model_path} ...")
        self._model = Model(str(self.model_path))
        recognizer = KaldiRecognizer(self._model, SAMPLE_RATE)

        if self.engine == "whisper":
            from faster_whisper import WhisperModel
            print(f"loading whisper '{self.whisper_size}' ...")
            self._wmodel = WhisperModel(self.whisper_size, device="cpu",
                                        compute_type="int8")
        else:
            self._wmodel = None

        # Audio callback
        audio_queue = self._audio_queue
        recognizer_ref = [recognizer]  # mutable container for closure

        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"[audio status: {status}]")
            audio_queue.put(bytes(indata))

        # Start audio thread
        self._audio_thread = threading.Thread(
            target=self._audio_loop,
            args=(audio_queue, recognizer_ref, audio_callback),
            daemon=True,
            name="nohands-audio"
        )
        self._audio_thread.start()

        # Start transcription thread
        self._transcribe_thread = threading.Thread(
            target=self._transcribe_loop,
            args=(audio_queue, recognizer_ref,),
            daemon=True,
            name="nohands-transcribe"
        )
        self._transcribe_thread.start()

        print("listening - speak; use GUI to stop")

    def _audio_loop(self, audio_queue, recognizer_ref, callback):
        """Run sounddevice stream in a thread."""
        try:
            with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK,
                                   dtype="int16", channels=1,
                                   callback=callback):
                while self._running:
                    # Keep the thread alive; callback pushes to queue
                    import time
                    time.sleep(0.1)
        except Exception as e:
            print(f"[audio error: {e}]")
        finally:
            self._running = False

    def _transcribe_loop(self, audio_queue, recognizer_ref):
        """Process audio chunks and transcribe. Skips transcription when paused."""
        recognizer = recognizer_ref[0]
        pcm_parts = []

        while self._running:
            try:
                chunk = audio_queue.get(timeout=1)
            except queue.Empty:
                continue

            # When paused, just drain audio into the queue but don't transcribe
            if self._paused:
                continue

            pcm_parts.append(chunk)
            if recognizer.AcceptWaveform(chunk):
                text = json.loads(recognizer.Result()).get("text", "").strip()
                raw_pcm = b"".join(pcm_parts)
                pcm_parts.clear()

                if not text:
                    continue

                # Whisper refinement
                if self._wmodel is not None and raw_pcm:
                    try:
                        accurate = self._transcribe_with_whisper(raw_pcm)
                        if accurate:
                            text = accurate
                    except Exception as exc:
                        print(f"[whisper failed: {exc}; using vosk]")

                segments = self.render(text)
                printable = "".join(p for _, p in segments if _ == "type")

                # ---- Control phrase detection ----
                words = self._norm_words(text)
                self._recent_words.extend(words)
                if len(self._recent_words) > 8:
                    self._recent_words = self._recent_words[-8:]
                control = self._find_control(self._recent_words)
                if control:
                    self._recent_words.clear()
                    if control == "pause":
                        self.pause()
                        return
                    elif control == "resume":
                        self.resume()
                        return
                    elif control == "stop":
                        self.stop()
                        return

                # Notify GUI
                if self.on_transcript:
                    self.on_transcript(text, segments, printable)

                # Type to window
                self.execute(segments)

    def stop(self):
        """Stop the engine."""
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
# GUI
# ---------------------------------------------------------------------------

class NoHandsGUI:
    """Modern dark-themed GUI for No-Hands."""

    def __init__(self, args):
        self.args = args
        self.engine = None
        self.listening = False
        self.transcripts = []  # list of (heard, typed) tuples
        self.max_transcripts = 200

        # --- Theme ---
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # --- Main window ---
        self.root = ctk.CTk()
        self.root.title("No-Hands")
        self.root.geometry("420x580")
        self.root.minsize(380, 500)
        self.root.resizable(False, False)

        # Always-on-top option
        self.always_on_top = tk.BooleanVar(value=False)
        self.root.attributes("-topmost", False)

        # --- Build UI ---
        self._build_header()
        self._build_toggle()
        self._build_status()
        self._build_transcript_log()
        self._build_settings()
        self._build_tray_icon()

        # --- Keyboard shortcut ---
        self.root.bind("<Control-Shift-h>", self._toggle_listening)
        self.root.bind("<Control-Shift-H>", self._toggle_listening)

        # --- Tray ---
        self._setup_tray()

    def _build_header(self):
        """Title bar."""
        header = ctk.CTkFrame(self.root, height=60, corner_radius=0)
        header.pack(fill="x", padx=0, pady=0)
        header.pack_propagate(False)

        title = ctk.CTkLabel(header, text="No-Hands", font=ctk.CTkFont(
            size=24, weight="bold", family="system"))
        title.pack(side="left", padx=16, pady=12)

        subtitle = ctk.CTkLabel(header, text="Voice Dictation", font=ctk.CTkFont(
            size=12, family="system"))
        subtitle.pack(side="left", padx=0, pady=14)

    def _build_toggle(self):
        """Start, Pause, and Stop buttons."""
        btn_frame = ctk.CTkFrame(self.root)
        btn_frame.pack(padx=24, pady=(16, 8), fill="x")

        # Start button
        self.start_btn = ctk.CTkButton(
            btn_frame,
            text="▶ LISTEN",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=44,
            corner_radius=12,
            fg_color="#22c55e",
            hover_color="#16a34a",
            text_color="white",
            command=self._start,
            width=120
        )
        self.start_btn.pack(side="left", padx=(0, 6), expand=True, fill="x")

        # Pause button
        self.pause_btn = ctk.CTkButton(
            btn_frame,
            text="⏸ PAUSE",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=44,
            corner_radius=12,
            fg_color="#f59e0b",
            hover_color="#d97706",
            text_color="white",
            command=self._pause,
            width=120,
            state="disabled"
        )
        self.pause_btn.pack(side="left", padx=6, expand=True, fill="x")

        # Stop button
        self.stop_btn = ctk.CTkButton(
            btn_frame,
            text="■ STOP",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=44,
            corner_radius=12,
            fg_color="#ef4444",
            hover_color="#dc2626",
            text_color="white",
            command=self._stop,
            width=120,
            state="disabled"
        )
        self.stop_btn.pack(side="right", padx=(6, 0), expand=True, fill="x")

    def _update_button_states(self):
        """Update button visibility and states based on current mode."""
        if not self.listening:
            self.start_btn.configure(state="normal")
            self.pause_btn.configure(state="disabled")
            self.stop_btn.configure(state="disabled")
        elif self.engine and self.engine._paused:
            self.start_btn.configure(state="disabled")
            self.pause_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
            self.pause_btn.configure(text="▶ RESUME", fg_color="#22c55e", hover_color="#16a34a")
        else:
            self.start_btn.configure(state="disabled")
            self.pause_btn.configure(state="normal")
            self.stop_btn.configure(state="normal")
            self.pause_btn.configure(text="⏸ PAUSE", fg_color="#f59e0b", hover_color="#d97706")

    def _build_status(self):
        """Status indicator."""
        self.status_frame = ctk.CTkFrame(self.root, height=36, corner_radius=8)
        self.status_frame.pack(padx=24, pady=(0, 8))
        self.status_frame.pack_propagate(False)

        self.status_dot = ctk.CTkLabel(
            self.status_frame, text="●", font=ctk.CTkFont(size=14),
            text_color="#94a3b8")
        self.status_dot.pack(side="left", padx=(12, 6))

        self.status_text = ctk.CTkLabel(
            self.status_frame, text="Ready", font=ctk.CTkFont(size=13),
            text_color="#94a3b8")
        self.status_text.pack(side="left", padx=0)

    def _build_transcript_log(self):
        """Scrollable transcript log."""
        log_header = ctk.CTkLabel(self.root, text="Transcript",
                                   font=ctk.CTkFont(size=13, weight="bold"))
        log_header.pack(padx=24, pady=(8, 4), anchor="w")

        self.transcript_frame = ctk.CTkFrame(self.root, corner_radius=8)
        self.transcript_frame.pack(padx=24, fill="both", expand=True)

        # Canvas + scrollbar
        self.transcript_canvas = ctk.CTkScrollableFrame(
            self.transcript_frame, height=240)
        self.transcript_canvas.pack(fill="both", expand=True, padx=4, pady=4)

        # Container for transcript entries
        self.transcript_container = ctk.CTkFrame(self.transcript_canvas)
        self.transcript_container.pack(fill="both", expand=True, padx=4, pady=4)

        # Clear button
        self.clear_btn = ctk.CTkButton(
            self.root, text="Clear", font=ctk.CTkFont(size=11),
            height=28, corner_radius=8, fg_color="transparent",
            text_color="#94a3b8", hover_color="#334155",
            command=self._clear_transcript)
        self.clear_btn.pack(padx=24, pady=(4, 0))

    def _build_settings(self):
        """Collapsible settings panel."""
        settings_header = ctk.CTkFrame(self.root, height=44, corner_radius=0)
        settings_header.pack(fill="x", padx=0, pady=(8, 0))
        settings_header.pack_propagate(False)

        self.settings_toggle = ctk.CTkButton(
            settings_header, text="⚙ Settings", font=ctk.CTkFont(size=12),
            height=36, corner_radius=0, fg_color="transparent",
            text_color="#94a3b8", hover_color="#334155",
            command=self._toggle_settings,
            anchor="w")
        self.settings_toggle.pack(side="left", padx=16)

        # Settings panel (initially hidden)
        self.settings_panel = ctk.CTkFrame(self.root, corner_radius=12)
        self.settings_panel.pack(padx=24, fill="x", pady=(4, 16))
        self.settings_panel.pack_forget()

        # Model size
        model_frame = ctk.CTkFrame(self.settings_panel)
        model_frame.pack(fill="x", pady=(8, 4))

        ctk.CTkLabel(model_frame, text="Whisper Model:",
                      font=ctk.CTkFont(size=12)).pack(anchor="w", padx=12, pady=4)

        self.model_var = ctk.StringVar(value=self.args.size or "base.en")
        self.model_dropdown = ctk.CTkOptionMenu(
            model_frame,
            values=["tiny.en", "base.en", "small.en", "medium.en"],
            variable=self.model_var,
            font=ctk.CTkFont(size=12),
            height=32)
        self.model_dropdown.pack(fill="x", padx=12, pady=(0, 4))

        # Engine
        engine_frame = ctk.CTkFrame(self.settings_panel)
        engine_frame.pack(fill="x", pady=4)

        ctk.CTkLabel(engine_frame, text="Engine:",
                      font=ctk.CTkFont(size=12)).pack(anchor="w", padx=12, pady=4)

        self.engine_var = ctk.StringVar(value=self.args.engine or "whisper")
        self.engine_dropdown = ctk.CTkOptionMenu(
            engine_frame,
            values=["whisper", "vosk"],
            variable=self.engine_var,
            font=ctk.CTkFont(size=12),
            height=32)
        self.engine_dropdown.pack(fill="x", padx=12, pady=(0, 4))

        # Always on top
        self.topmost_check = ctk.CTkCheckBox(
            self.settings_panel, text="Always on top",
            font=ctk.CTkFont(size=12),
            variable=self.always_on_top,
            command=self._update_topmost)
        self.topmost_check.pack(pady=(8, 4))

        # Model path
        path_frame = ctk.CTkFrame(self.settings_panel)
        path_frame.pack(fill="x", pady=4)

        ctk.CTkLabel(path_frame, text="Model Path:",
                      font=ctk.CTkFont(size=12)).pack(anchor="w", padx=12, pady=4)

        self.path_var = ctk.StringVar(value=str(self.args.model))
        self.path_entry = ctk.CTkEntry(
            path_frame, textvariable=self.path_var,
            font=ctk.CTkFont(size=11),
            height=32, corner_radius=8)
        self.path_entry.pack(fill="x", padx=12, pady=(0, 4))

        # Start button in settings
        self.start_btn = ctk.CTkButton(
            self.settings_panel, text="Save & Restart",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36, corner_radius=8,
            fg_color="#3b82f6", hover_color="#2563eb",
            command=self._save_and_restart)
        self.start_btn.pack(pady=(8, 8))

    def _build_tray_icon(self):
        """Create a minimal tray icon using a hidden window."""
        self._tray_visible = True

    def _setup_tray(self):
        """Set up system tray functionality."""
        # We'll use a simple approach: right-click on the window title bar
        # For a full tray icon, we'd need pystray, but let's keep deps minimal
        pass

    def _toggle_settings(self):
        """Show/hide settings panel."""
        if self.settings_panel.winfo_ismapped():
            self.settings_panel.pack_forget()
        else:
            self.settings_panel.pack(padx=24, fill="x", pady=(4, 16))

    def _update_topmost(self):
        """Toggle always-on-top."""
        self.root.attributes("-topmost", self.always_on_top.get())

    def _clear_transcript(self):
        """Clear the transcript log."""
        self.transcripts.clear()
        for widget in self.transcript_container.winfo_children():
            widget.destroy()

    def _toggle_listening(self, event=None):
        """Start or stop listening (legacy, kept for compatibility)."""
        if self.listening:
            self._stop()
        else:
            self._start()

    def _pause(self):
        """Pause or resume listening."""
        if self.engine and self.engine._paused:
            self.engine.resume()
        else:
            self.engine.pause()
        self._update_button_states()
        # Update status text
        if self.engine and self.engine._paused:
            self.status_text.configure(text="Paused")
        else:
            self.status_text.configure(text="Listening...")

    def _start(self):
        """Start the engine and update UI."""
        # Stop existing engine if any
        if self.engine:
            self.engine.stop()

        # Create new engine
        self.engine = NoHandsEngine(
            model_path=self.path_var.get(),
            whisper_size=self.model_var.get(),
            engine=self.engine_var.get(),
            do_type=True,
            on_transcript=self._on_transcript
        )
        self.engine.start()
        self.listening = True

        # Update UI
        self.status_dot.configure(text_color="#ef4444")
        self.status_text.configure(text="Listening...")
        self._update_button_states()

    def _stop(self):
        """Stop the engine and update UI."""
        if self.engine:
            self.engine.stop()
            self.engine = None
        self.listening = False

        # Update UI
        self.status_dot.configure(text_color="#94a3b8")
        self.status_text.configure(text="Ready")
        self._update_button_states()

    def _save_and_restart(self):
        """Save settings and restart the engine."""
        self._stop()
        self._start()
        self._toggle_settings()

    def _on_transcript(self, heard, segments, printable):
        """Callback when a new transcript is ready. Runs in transcribe thread."""
        # Add to transcript log (schedule on main thread)
        self.root.after(0, self._add_transcript_entry, heard, printable)

    def _add_transcript_entry(self, heard, typed):
        """Add a transcript entry to the log."""
        self.transcripts.append((heard, typed))

        # Remove oldest if too many
        if len(self.transcripts) > self.max_transcripts:
            self.transcripts.pop(0)
            # Remove oldest widget
            children = self.transcript_container.winfo_children()
            if children:
                children[0].destroy()

        # Create entry
        entry = ctk.CTkFrame(self.transcript_container, corner_radius=6)
        entry.pack(fill="x", pady=1)

        # Heard text
        heard_label = ctk.CTkLabel(
            entry, text=f"[heard] {heard}",
            font=ctk.CTkFont(size=10, family="monospace"),
            text_color="#64748b", anchor="w")
        heard_label.pack(side="top", fill="x", padx=8, pady=(4, 0))

        # Typed text
        typed_label = ctk.CTkLabel(
            entry, text=f"[typed] {typed!r}",
            font=ctk.CTkFont(size=10, weight="bold", family="monospace"),
            text_color="#e2e8f0", anchor="w")
        typed_label.pack(side="top", fill="x", padx=8, pady=(0, 4))

    def run(self):
        """Run the GUI main loop."""
        self.root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="No-Hands: Voice dictation GUI")
    parser.add_argument("--model", default=str(Path(__file__).parent / "vosk-model-small-en-us-0.15"),
                        help="Vosk model path")
    parser.add_argument("--engine", choices=["whisper", "vosk"], default="whisper")
    parser.add_argument("--size", default="base.en",
                        help="Whisper model size")
    args = parser.parse_args()

    app = NoHandsGUI(args)
    app.run()


if __name__ == "__main__":
    main()
