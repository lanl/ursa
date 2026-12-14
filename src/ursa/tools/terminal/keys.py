"""Named keys accepted by the terminal tools."""

from typing import Literal

TerminalKey = Literal[
    "enter",
    "tab",
    "escape",
    "backspace",
    "up",
    "down",
    "right",
    "left",
    "home",
    "end",
    "pageup",
    "pagedown",
    "ctrl-c",
    "ctrl-d",
]

_CURSOR_KEYS = {
    "up": b"A",
    "down": b"B",
    "right": b"C",
    "left": b"D",
    "home": b"H",
    "end": b"F",
}
_KEYS = {
    "tab": b"\t",
    "escape": b"\x1b",
    "backspace": b"\x7f",
    "pageup": b"\x1b[5~",
    "pagedown": b"\x1b[6~",
    "ctrl-c": b"\x03",
    "ctrl-d": b"\x04",
}


def key_payload(
    key: TerminalKey, *, enter: bytes, application_cursor: bool = False
) -> bytes:
    if key == "enter":
        return enter
    if key in _CURSOR_KEYS:
        return (b"\x1bO" if application_cursor else b"\x1b[") + _CURSOR_KEYS[
            key
        ]
    return _KEYS[key]
