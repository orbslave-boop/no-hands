"""Virtual keyboard via /dev/uinput - types into the focused window."""

import fcntl
import os
import struct
import time

UINPUT = "/dev/uinput"

UI_SET_EVBIT = 0x40045564    # _IOW('U', 100, int)
UI_SET_KEYBIT = 0x40045565   # _IOW('U', 101, int)
UI_DEV_SETUP = 0x405C5503    # _IOW('U', 3, struct uinput_setup), sizeof == 92 bytes
UI_DEV_CREATE = 0x5501       # _IO('U', 1)
UI_DEV_DESTROY = 0x5502      # _IO('U', 2)

EV_SYN = 0x00
EV_KEY = 0x01

KEY_BACKSPACE = 14
KEY_TAB = 15
KEY_ENTER = 28        # main Return key on the AT set (not keypad enter)
KEY_LSHIFT = 42


def build_keymap():
    """char -> [keycode, needs_shift], US layout. Explicit tables; letter codes are not sequential."""
    m = {}

    lower_codes = {
        "a":30,"b":48,"c":46,"d":32,"e":18,"f":33,"g":34,"h":35,"i":23,
        "j":36,"k":37,"l":38,"m":50,"n":49,"o":24,"p":25,"q":16,"r":19,
        "s":31,"t":20,"u":22,"v":47,"w":17,"x":45,"y":21,"z":44,
    }
    for ch in lower_codes:
        code = lower_codes[ch]
        m[ch] = [code, False]
        m[ch.upper()] = [code, True]

    symbols = {
        "`" : [41, False], "~" : [41, True],
        "-" : [12, False], "_" : [12, True], "=" : [13, False], "+" : [13, True],
        "[" : [26, False], "{" : [26, True], "]" : [27, False], "}" : [27, True],
        "\\" : [43, False], "|" : [43, True], ";" : [39, False], ":" : [39, True],
        "'"  : [40, False], '"'  : [40, True], ","  : [51, False], "<"  : [51, True],
        "."  : [52, False], ">"  : [52, True], "/"  : [53, False],"?"  : [53,True ],
        "!"  : [2 , True ], "@"  : [3 , True ], "#"  : [4 , True ], "$"  : [5 ,True ],
        "%"  : [6 , True ], "^"  : [7 , True ], "&"  : [8 , True ], "*"  : [9 ,True ],
        "("  : [10, True ], ")"  : [11, True ],
    }
    m.update(symbols)

    digit_codes = {"0": 11, "1": 2, "2": 3, "3": 4, "4": 5,
                   "5": 6, "6": 7, "7": 8, "8": 9, "9": 10}
    for ch in digit_codes:
        m[ch] = [digit_codes[ch], False]

    return m


KEYMAP = build_keymap()


class VirtualKeyboard:
    """Throwaway uinput keyboard device; types into whatever window has focus."""

    def __init__(self):
        self._fd = None

    def open(self):
        fd = os.open(UINPUT, os.O_WRONLY)
        fcntl.ioctl(fd, UI_SET_EVBIT, EV_KEY)
        codes = {KEY_LSHIFT, KEY_ENTER, KEY_BACKSPACE} | {e[0] for e in KEYMAP.values()}
        for code in sorted(codes):
            fcntl.ioctl(fd, UI_SET_KEYBIT, code)

        name = b"gaia-dictate-kb"
        ident = struct.pack("HHHH", 0x06, 0x0001, 0x0001, 0x0100)       # BUS_VIRTUAL + vendor/product/version
        setup = ident + struct.pack("I", 0) + name.ljust(80, bytes([0]))   # id(8) + ff_effects_max(4) + name[80] == exactly 92 bytes
        fcntl.ioctl(fd, UI_DEV_SETUP, setup)
        fcntl.ioctl(fd, UI_DEV_CREATE)
        time.sleep(0.15)          # let the kernel register the device before events flow
        self._fd = fd

    def _send(self, code, value):
        now = time.time()
        sec = int(now)
        usec = int((now - sec) * 1_000_000)
        ev = struct.pack("llHHi", sec, usec, EV_KEY, code, value)
        syn = struct.pack("llHHi", sec, usec, EV_SYN, 0, 0)
        os.write(self._fd, ev + syn)

    def press(self, code):
        self._send(code, 1)
        self._send(code, 0)

    def type_text(self, text):
        for ch in text:
            entry = KEYMAP.get(ch)
            if entry is None:
                continue                       # skip unmappable chars instead of failing mid-sentence
            code, shift = entry
            if shift:
                self._send(KEY_LSHIFT, 1)
                self.press(code)
                self._send(KEY_LSHIFT, 0)
            else:
                self.press(code)

    def backspace(self, count=1):
        for _ in range(count):
            self.press(KEY_BACKSPACE)

    def close(self):
        if self._fd is not None:
            try:
                fcntl.ioctl(self._fd, UI_DEV_DESTROY)
            finally:
                os.close(self._fd)
                self._fd = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


if __name__ == "__main__":
    import sys

    message = " ".join(sys.argv[1:]) or "gaia dictation keyboard test"
    with VirtualKeyboard() as kb:
        kb.type_text(message)
