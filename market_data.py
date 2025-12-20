"""Small, checksum-verified Binance download and hourly replay loader."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
MONTHS = ("2024-01", "2024-02", "2024-03")
BASE = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/"
COLUMNS = ["timestamp", "open", "high", "low", "close", "volume",
           "close_time", "quote_volume", "trades", "buy_volume", "buy_quote", "ignore"]


def download(data_dir=ROOT / "data"):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for month in MONTHS:
        name = f"BTCUSDT-1h-{month}.zip"
        path = data_dir / name
        check_path = data_dir / f"{name}.CHECKSUM"
        if not path.exists() or not check_path.exists():
            response = requests.get(BASE + name, timeout=60)
            response.raise_for_status()
            checksum = requests.get(BASE + name + ".CHECKSUM", timeout=60)
            checksum.raise_for_status()
            digest = sha256(response.content).hexdigest()
            if digest != checksum.text.split()[0]:
                raise ValueError(f"Source checksum mismatch: {name}")
            path.write_bytes(response.content)
            check_path.write_text(checksum.text)
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != check_path.read_text().split()[0]:
            raise ValueError(f"Cached checksum mismatch: {name}")
        manifest.append({"file": name, "url": BASE + name, "sha256": digest})
    (data_dir / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return load(data_dir)


def load(data_dir=ROOT / "data"):
    frames = []
    for month in MONTHS:
        path = Path(data_dir) / f"BTCUSDT-1h-{month}.zip"
        with ZipFile(BytesIO(path.read_bytes())) as archive:
            frames.append(pd.read_csv(archive.open(path.stem + ".csv"), names=COLUMNS))
    frame = pd.concat(frames, ignore_index=True)
    frame["time"] = pd.to_datetime(frame.timestamp, unit="ms", utc=True)
    frame = frame.set_index("time").sort_index()
    if frame.index.has_duplicates or not (frame.volume > 0).all():
        raise ValueError("Duplicate times or nonpositive volume")
    if not np.all(np.diff(frame.timestamp) == 3_600_000):
        raise ValueError("Replay must contain consecutive hourly bars")
    frame["vwap"] = frame.quote_volume / frame.volume
    if not ((frame.vwap >= frame.low - 1e-5) & (frame.vwap <= frame.high + 1e-5)).all():
        raise ValueError("Invalid volume-weighted bar prices")
    return frame


def days(frame):
    """Each UTC day gets 24 past bars and 24 execution bars."""
    result = []
    for start in range(24, len(frame) - 23, 24):
        block = frame.iloc[start - 24:start + 24].copy()
        result.append(block)
    return result


if __name__ == "__main__":
    frame = download()
    print(f"{len(frame)} hourly bars, {frame.index[0]} to {frame.index[-1]}")
