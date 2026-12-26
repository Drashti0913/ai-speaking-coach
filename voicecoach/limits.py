"""Usage limits so a public link can't drain the free API quotas.

Two limits:
- per visitor session (resets when they reload the page; stops casual overuse)
- per day for the whole app (best effort; stored in a small file on the server)
"""

import json
import os
import tempfile
import threading
from datetime import date

_LOCK = threading.Lock()
_FILE = os.path.join(tempfile.gettempdir(), "speaking_coach_usage.json")


def _read() -> dict:
    try:
        with open(_FILE) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def daily_count() -> int:
    return _read().get(date.today().isoformat(), 0)


def try_consume(daily_limit: int) -> bool:
    """Count one analysis for today. Returns False if the daily limit is reached."""
    today = date.today().isoformat()
    with _LOCK:
        data = _read()
        used = data.get(today, 0)
        if used >= daily_limit:
            return False
        with open(_FILE, "w") as f:
            json.dump({today: used + 1}, f)  # keep only today
        return True
