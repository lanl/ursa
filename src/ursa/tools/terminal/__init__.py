"""Persistent Ghostty and pipe-backed terminal sessions."""

from .base import TERM_MAX_BYTES, TERM_MAX_LINES, TERM_TIMEOUT
from .manager import TermManager, term_manager

__all__ = [
    "TERM_MAX_BYTES",
    "TERM_MAX_LINES",
    "TERM_TIMEOUT",
    "TermManager",
    "term_manager",
]
