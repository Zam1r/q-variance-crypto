import hashlib
import sys
from pathlib import Path
import pandas as pd
import requests

BASE = "https://data.binance.vision/data"
RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, name):
    dest = RAW / name
    ck = requests.get(url + ".CHECKSUM", timeout=60)
    ck.raise_for_status()
    want = ck.text.split()[0].lower()
    if not (dest.exists() and sha256(dest) == want):
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for b in r.iter_content(1 << 20):
                    f.write(b)
    got = sha256(dest)
    print(name, dest.stat().st_size, "OK" if got == want else "MISMATCH", flush=True)
    if got != want:
        sys.exit(1)


days = pd.read_csv("chosen_days.csv")
for d in days.date:
    fetch(f"{BASE}/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{d}.zip", f"spot-aggTrades-{d}.zip")
for d in ["2023-10-12", "2023-11-21"]:
    fetch(f"{BASE}/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{d}.zip", f"um-aggTrades-{d}.zip")
    fetch(f"{BASE}/futures/um/daily/bookTicker/BTCUSDT/BTCUSDT-bookTicker-{d}.zip", f"um-bookTicker-{d}.zip")
