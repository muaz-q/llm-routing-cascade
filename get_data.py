"""Download RouterBench (0-shot, ~100 MB).

    python get_data.py

A .pkl file can run code when it is loaded, so the project never uses plain
pickle on it: rbcascade.data.safe_read_pickle only lets pandas/numpy objects in.
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from rbcascade.data import safe_read_pickle  # noqa: E402

URL = "https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl"
DEST = Path(__file__).resolve().parent / "data_raw" / "routerbench_0shot.pkl"


def main():
    DEST.parent.mkdir(exist_ok=True)
    if not DEST.exists():
        print("downloading", URL)
        urllib.request.urlretrieve(URL, DEST)
    df = safe_read_pickle(DEST)
    print(f"ok: {DEST} ({DEST.stat().st_size / 1e6:.0f} MB), {len(df)} queries, loaded with pandas/numpy objects only")


if __name__ == "__main__":
    main()
