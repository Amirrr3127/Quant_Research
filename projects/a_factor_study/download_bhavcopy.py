"""Download raw NSE cash-market bhavcopy zips into data/raw/bhavcopy/, untouched.

Resumable: dates already in manifest.csv (downloaded or confirmed missing) are skipped.
Old format ends in mid-2024, UDiFF starts in early 2024, so the overlap window tries both.
"""
import csv
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

START = date(2012, 1, 2)
END = date.today()
DELAY_SECONDS = 2.0
MAX_CONSECUTIVE_ERRORS = 5
UDIFF_FROM = date(2024, 1, 1)
OLD_UNTIL = date(2024, 7, 31)
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "bhavcopy"
MANIFEST = ROOT / "manifest.csv"


def old_url(d):
    mon = MONTHS[d.month - 1]
    name = f"cm{d.day:02d}{mon}{d.year}bhav.csv.zip"
    return f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{d.year}/{mon}/{name}", name


def udiff_url(d):
    name = f"BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    return f"https://nsearchives.nseindia.com/content/cm/{name}", name


def formats_for(d):
    if d < UDIFF_FROM:
        return [("old", old_url)]
    if d <= OLD_UNTIL:
        return [("udiff", udiff_url), ("old", old_url)]
    return [("udiff", udiff_url)]


def fetch(url):
    """Return (status, bytes). status is 'ok', '404' or 'error'."""
    for wait in (0, 10, 30, 90):
        time.sleep(wait)
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read()
            if body[:2] == b"PK" and len(body) > 1000:
                return "ok", body
            return "error", b""
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "404", b""
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
    return "error", b""


def load_done():
    if not MANIFEST.exists():
        return set()
    with MANIFEST.open(newline="") as f:
        return {r["date"] for r in csv.DictReader(f) if r["status"] in ("ok", "404")}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    done = load_done()
    new_file = not MANIFEST.exists()
    consecutive_errors = 0
    d = START
    count = 0
    with MANIFEST.open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["date", "format", "status", "bytes", "file"])
        while d <= END:
            if d.weekday() < 5 and d.isoformat() not in done:
                status, fmt, body, fname = "404", "", b"", ""
                for fmt_name, builder in formats_for(d):
                    url, name = builder(d)
                    target = ROOT / fmt_name / name
                    if target.exists():
                        status, fmt, body, fname = "ok", fmt_name, target.read_bytes(), name
                        break
                    status, body = fetch(url)
                    time.sleep(DELAY_SECONDS)
                    if status == "ok":
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(body)
                        fmt, fname = fmt_name, name
                        break
                    if status == "error":
                        break
                w.writerow([d.isoformat(), fmt, status, len(body), fname])
                f.flush()
                consecutive_errors = consecutive_errors + 1 if status == "error" else 0
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    print(f"Stopping at {d}: {MAX_CONSECUTIVE_ERRORS} consecutive errors, "
                          "likely blocked or offline. Re-run to resume.")
                    sys.exit(1)
                count += 1
                if count % 50 == 0:
                    print(f"{d} done ({count} dates this run)", flush=True)
            d += timedelta(days=1)
    print("Finished.")


if __name__ == "__main__":
    main()
