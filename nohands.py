"""No-Hands: voice dictation app with GUI control.

Start -> speak; text types into focused window.
Spoken controls (never typed): "no hands pause", "no hands resume", "no hands stop".
Pause keeps mic open but only listens for controls (mic stays hot - by design).
Auto-starts ydotoold if its socket is dead. Quit button exits cleanly.
"""

import difflib
import json
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SOCKET_PATH = "/tmp/.ydotool_socket"
SAMPLE_RATE = 16000
BLOCK = 4800

CONTROLS = {                      # spoken phrase -> action while listening/paused
    "no hands stop": "stop",      # end session, mic off, back to idle state
    "no hands quit": "stop",      # alias for now; real exit is the Quit button
    "no hands pause": "pause",    # stop typing, keep listening for controls only
    "no hands resume": "resume",  # back to dictation from paused state
}


def norm_words(s):
    """Lowercase words, punctuation stripped."""
    return "".join(c if c.isalnum() else " " for c in s.lower()).split()


CONTROL_KEYWORDS = {"pause", "resume", "stop"}


def find_control(words):
    """Match control phrase inside word list; None if absent."""
    joined = " ".join(words)
    for phrase, act in CONTROLS.items():
        if phrase in joined:
            return act
    for i in range(len(words) - 2):
        if words[i] == "no" and words[i + 1] == "hands":
            matches = difflib.get_close_matches(words[i + 2], CONTROL_KEYWORDS, n=1, cutoff=0.7)
            if matches:
                return matches[0]
    return None


def daemon_alive():
    """True if ydotoold listens on our socket. It binds DGRAM; try that first."""
    for kind in (socket.SOCK_DGRAM, socket.SOCK_STREAM):   # dgram = current ydotoold; stream = fallback
        s = socket.socket(socket.AF_UNIX, kind)
        s.settimeout(1.0)
        try:
            s.connect(SOCKET_PATH)
            return True                            # listener exists for this type
        except OSError:
            continue                               # wrong type or nothing there; try next
        finally:
            s.close()
    return False                                   # neither type connected -> daemon down


def ensure_daemon(log):
    """Start ydotoold detached if not running. No sudo needed (uinput ACL)."""
    if daemon_alive():
        log("ydotoold already running")
        return True
    Path(SOCKET_PATH).unlink(missing_ok=True)     # stale file blocks bind
    subprocess.Popen(["ydotoold", "-p", SOCKET_PATH, "--umask", "177"],
                     start_new_session=True,      # own session; survives app exit
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(20):                           # wait up to 2s for socket
        time.sleep(0.1)
        if daemon_alive():
            log("ydotoold started")
            return True
    log("ERROR: ydotoold did not come up; is it installed?")
    return False


class NoHands:
    def __init__(self, ui_q):
        self.ui_q = ui_q                  # worker -> UI messages via queue only
        self.cmd_q = queue.Queue()       # UI -> worker commands
        self.state = "idle"              # idle | listening | paused
        self.models_ready = threading.Event()

    def preload(self):
        """Load vosk + whisper and start daemon in background at launch."""
        from vosk import KaldiRecognizer, Model

        import sounddevice as sd

        log = lambda m: self.ui_q.put(("status", m))     # noqa: E731 short helper
        try:
            if not ensure_daemon(log):
                return
            log("loading vosk ...")
            model = Model(str(HERE / "vosk-model-small-en-us-0.15"))
            self.recognizer = KaldiRecognizer(model, SAMPLE_RATE)
            log("loading whisper base.en ...")
            from faster_whisper import WhisperModel

            self.whisper = WhisperModel("base.en", device="cpu", compute_type="int8")
            self.sd = sd
            self.models_ready.set()
            self.ui_q.put(("status", "ready - press Start"))
        except Exception as exc:
            self.ui_q.put(("error", str(exc)))

    def run(self):
        """Worker loop: one session per 'start' until stop/quit."""
        import numpy as np

        while True:                                   # outer: wait for start or quit
            cmd = self.cmd_q.get()
            if cmd == "quit":
                break
            if cmd != "start" or not self.models_ready.wait(timeout=60):
                continue                              # models still loading; skip stale starts
            self.state = "listening"
            audio = queue.Queue()

            def callback(indata, frames, t_info, status):
                audio.put(bytes(indata))

            try:
                with self.sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK,
                                            dtype="int16", channels=1, callback=callback):
                    pcm_parts = []
                    recent = []                     # word window spanning utterances
                    while True:                      # inner: utterance loop for this session
                        pending = None
                        try:
                            pending = self.cmd_q.get_nowait()
                        except queue.Empty:
                            pass

                        if pending == "start":
                            continue

                        if pending in ("stop", "quit"):
                            self.state = "idle"
                            recent.clear()
                            self.ui_q.put(("status", "stopped - mic off"))
                            break
                        chunk = audio.get()
                        pcm_parts.append(chunk)
                        if not self.recognizer.AcceptWaveform(chunk):
                            continue                 # wait for vosk endpoint
                        text = json.loads(self.recognizer.Result()).get("text", "").strip()
                        raw_pcm = b"".join(pcm_parts)
                        pcm_parts.clear()

                        if raw_pcm:                  # whisper pass; controls see its output too
                            try:
                                arr = np.frombuffer(raw_pcm, dtype=np.int16).astype("float32") / 32768.0
                                segs, _info = self.whisper.transcribe(arr, language="en", vad_filter=True)
                                accurate = " ".join(s.text.strip() for s in segs).strip()
                                if accurate:
                                    text = accurate
                            except Exception as exc:
                                self.ui_q.put(("status", f"[whisper failed: {exc}; using vosk]"))

                        # Filler filter: whisper/vosk hallucinate "huh"/"um" on silence;
                        # drop an utterance whose words are ALL fillers before typing it.
                        FILLERS = {"huh", "uh", "um", "mm", "mhm", "hmm", "ah", "oh", "eh", "ugh", "erm"}
                        clean_words = [w.strip(".,!?;:'\"") for w in text.lower().split()]
                        if clean_words and all(w in FILLERS for w in clean_words):
                            self.ui_q.put(("status", f"[filler filtered] '{text}'"))
                            continue

                        recent = (recent + norm_words(text))[-8:]   # rolling window across utterances
                        action = find_control(recent)              # match controls on accurate words
                        if action == "stop":
                            self.state = "idle"
                            recent.clear()           # avoid re-trigger from leftover window
                            self.ui_q.put(("status", "stopped - mic off"))
                            break                    # exits stream context; outer loop awaits start/quit
                        if action == "pause":
                            self.state = "paused"    # typing stops below; controls keep working
                            recent.clear()           # same reason as stop above
                            self.ui_q.put(("status", "PAUSED - say 'no hands resume'"))
                            continue
                        if action == "resume" and self.state == "paused":
                            self.state = "listening"
                            recent.clear()           # fresh window after resuming dictation
                            self.ui_q.put(("status", "listening"))
                            continue

                        if self.state != "listening" or not text:
                            continue                 # paused ignores dictation

                        import dictate               # reuse render/execute from CLI tool
                        try:                         # one bad utterance must not kill the session
                            segments = dictate.render(text)
                            printable = "".join(p for kind, p in segments if kind == "type")   # enter arrives as a "\n" type segment; key segments (backspace/chords) carry no display text
                            self.ui_q.put(("heard", text))
                            self.ui_q.put(("typed", repr(printable)))
                            dictate.execute(segments, do_type=True)
                        except subprocess.CalledProcessError as exc:
                            self.ui_q.put(("error", f"typing failed (daemon down?): {exc}"))
            except Exception as exc:                 # stream errors must not kill app
                self.state = "idle"
                self.ui_q.put(("error", str(exc)))

    def command(self, name):
        """UI thread entry point. Pause/resume flip state directly; stop/quit queue."""
        if name == "start":
            if self.state in ("listening", "paused"):
                return                              # ignore double-starts
            self.cmd_q.put("start")
        elif name == "pause" and self.state == "listening":
            self.state = "paused"                   # worker gates dictation on this flag
        elif name == "resume" and self.state == "paused":
            self.state = "listening"
        elif name in ("stop", "quit"):
            if self.state != "idle":                # stop also flips state so UI reacts instantly
                self.state = "idle"
            self.cmd_q.put(name)


def main():
    import tkinter as tk

    root = tk.Tk()
    root.title("No-Hands")
    root.geometry("440x380")

    ui_q = queue.Queue()
    app = NoHands(ui_q)

    status_var = tk.StringVar(value="starting up ...")
    tk.Label(root, textvariable=status_var, font=("Sans", 13, "bold")).pack(pady=(12, 4))

    btn_row = tk.Frame(root)
    btn_row.pack(pady=4)
    for i, (label, cmd_name) in enumerate([("Start", "start"), ("Pause", "pause"),
                                           ("Resume", "resume"), ("Stop", "stop"), ("Quit", "quit")]):
        tk.Button(btn_row, text=label, width=7, command=lambda c=cmd_name: app.command(c)).grid(row=0, column=i, padx=3)

    hint = ('Spoken controls (never typed):\n'
            '"no hands pause" / "no hands resume" / "no hands stop"\n'
            'Dictation commands fire when spoken alone or after\n'
            '"no hands": e.g. just say "enter", or say\n'
            '"no hands enter". Stray mentions in speech are safe.')
    tk.Label(root, text=hint, justify="left", fg="#555").pack(pady=(8, 4), padx=12)

    logbox = tk.Text(root, height=8, state="disabled", wrap="word")
    logbox.pack(fill="both", expand=True, padx=12, pady=(0, 8))

    def append_log(line):
        logbox.configure(state="normal")
        logbox.insert("end", line + "\n")
        logbox.see("end")
        logbox.configure(state="disabled")
        try:                                        # mirror events to disk for later audit
            with open(HERE / "nohands-events.log", "a") as fh:   # project-local event trail
                fh.write(f"{time.strftime('%H:%M:%S')} {line}\n")
        except OSError:
            pass                                    # logging must never break dictation

    def pump():                                     # drain worker events into UI every 100ms
        try:
            while True:
                kind, payload = ui_q.get_nowait()
                if kind == "status":
                    status_var.set(payload)
                    append_log(f"-- {payload}")
                elif kind == "heard":
                    append_log(f"[heard] {payload}")
                elif kind == "typed":
                    append_log(f"[typed] {payload}")
                elif kind == "error":
                    status_var.set("ERROR - see log")
                    append_log(f"!! {payload}")
        except queue.Empty:
            pass
        root.after(100, pump)

    def on_close():
        app.command("quit")                         # let worker exit before destroy
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    threading.Thread(target=app.preload, daemon=True).start()   # models + daemon at launch
    threading.Thread(target=app.run, daemon=True).start()       # dictation worker
    pump()
    root.mainloop()


if __name__ == "__main__":
    main()