"""Load tool implementations only when requested."""

from importlib import import_module

_LAZY_TOOLS = {
    "load_dsi_tool": ".dsi_search_tools",
    "query_dsi_tool": ".dsi_search_tools",
    "edit_experience": ".experience_tools",
    "list_experiences": ".experience_tools",
    "read_experience": ".experience_tools",
    "write_experience": ".experience_tools",
    "download_file_tool": ".read_file_tool",
    "read_file": ".read_file_tool",
    "run_command": ".run_command_tool",
    "TERM_TOOLS": ".term_tool",
    "encode_term_key": ".term_tool",
    "get_supported_term_tools": ".term_tool",
    "term": ".term_tool",
    "term_click": ".term_tool",
    "term_cursor": ".term_tool",
    "term_hover": ".term_tool",
    "term_is_alive": ".term_tool",
    "term_mouse_down": ".term_tool",
    "term_mouse_up": ".term_tool",
    "term_paste_text": ".term_tool",
    "term_read": ".term_tool",
    "term_resize": ".term_tool",
    "term_screenshot": ".term_tool",
    "term_scroll": ".term_tool",
    "term_send_bytes": ".term_tool",
    "term_send_key": ".term_tool",
    "term_send_line": ".term_tool",
    "term_send_text": ".term_tool",
    "term_size": ".term_tool",
    "term_wait_for": ".term_tool",
    "term_wait_screen": ".term_tool",
    "list_workspace_files": ".workspace_tools",
    "edit_code": ".write_code_tool",
    "write_code": ".write_code_tool",
    "write_code_with_repo": ".write_code_tool",
}

__all__ = list(_LAZY_TOOLS)


def __getattr__(name):
    if name not in _LAZY_TOOLS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_LAZY_TOOLS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
