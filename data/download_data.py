"""Download the three public credit-scoring datasets used in this audit.

All three are standard, widely-used public ML benchmarks (anonymized, no
personal data):
  1. UCI "Give Me Some Credit" (via OpenML, 150k rows)
  2. UCI Taiwan Credit Card Default (30k rows)
  3. UCI South German Credit (1k rows)
"""
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).parent / "raw"

SOURCES = {
    "givemecredit/dataset_46929.pq": (
        "https://data.openml.org/datasets/0004/46929/dataset_46929.pq"
    ),
    "taiwan/taiwan.zip": (
        "https://archive.ics.uci.edu/static/public/350/"
        "default+of+credit+card+clients.zip"
    ),
    "german/german.zip": (
        "https://archive.ics.uci.edu/static/public/573/"
        "south+german+credit+update.zip"
    ),
}


def main():
    for rel_path, url in SOURCES.items():
        dest = RAW / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        if dest.suffix == ".zip":
            with zipfile.ZipFile(dest) as z:
                z.extractall(dest.parent)
    print("Done.")


if __name__ == "__main__":
    main()
