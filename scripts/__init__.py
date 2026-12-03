"""Command-line tools. Run them as modules from the project folder, e.g. python -m scripts.search."""

import sys


def use_utf8_output() -> None:
    """Print UTF-8 on Windows consoles, which default to an old encoding (cp1252).

    LLM answers often contain characters such as curly quotes or non-breaking hyphens that
    cp1252 cannot print. Anything still unprintable is replaced instead of crashing.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
