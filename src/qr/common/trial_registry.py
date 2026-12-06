import csv
import json
from datetime import date
from pathlib import Path

COLUMNS = ["id", "date", "signal", "parameters", "data_window", "result"]
DEFAULT_PATH = Path(__file__).resolve().parents[3] / "trial_registry" / "trials.csv"


def _as_text(value):
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True)


def _window_text(data_window):
    if isinstance(data_window, str):
        return data_window
    if len(data_window) != 2:
        raise ValueError("data_window must be a string or a (start, end) pair")
    return f"{data_window[0]}/{data_window[1]}"


def count_trials(path=DEFAULT_PATH):
    path = Path(path)
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def log_trial(signal, parameters, data_window, result, *, path=DEFAULT_PATH, trial_date=None):
    """Append one trial to the registry and return its id. Every run counts, including failures."""
    if not str(signal).strip():
        raise ValueError("signal must not be empty")
    if not isinstance(parameters, dict):
        raise TypeError("parameters must be a dict")
    window = _window_text(data_window)

    path = Path(path)
    trial_id = count_trials(path) + 1
    new_file = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(COLUMNS)
        writer.writerow([
            trial_id,
            (trial_date or date.today()).isoformat(),
            signal,
            _as_text(parameters),
            window,
            _as_text(result),
        ])
    return trial_id
