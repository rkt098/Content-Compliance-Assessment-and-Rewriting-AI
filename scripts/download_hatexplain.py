"""Download the HateXplain files used in this project from the official source and verify them.

The dataset was obtained from the official HateXplain GitHub repository identified in the Research Proposal. The raw dataset file was downloaded from the repository's raw file URL.
    https://raw.githubusercontent.com/hate-alert/HateXplain/refs/heads/master/Data/dataset.json
Official split file from the same repository (https://github.com/hate-alert/HateXplain, MIT License):
    https://raw.githubusercontent.com/hate-alert/HateXplain/refs/heads/master/Data/post_id_divisions.json

The data are not redistributed in this repository because the posts contain hateful and offensive language collected
from Twitter and Gab. Existing files are never overwritten; they are only verified.

Usage (from the repository root):
    python scripts/download_hatexplain.py              # saves into data/
    python scripts/download_hatexplain.py --dest DIR   # saves into another folder
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

FILES = {  # file name: (exact source URL, SHA-256 of the version used in the dissertation)
    "dataset.json": ("https://raw.githubusercontent.com/hate-alert/HateXplain/refs/heads/master/Data/dataset.json",
                     "63BB3340FEE0EC469B09690D04CB68F7C187787DD8B83807F071892C084967FB"),
    "post_id_divisions.json": ("https://raw.githubusercontent.com/hate-alert/HateXplain/refs/heads/master/Data/post_id_divisions.json",
                               "C2FB0D89862E7897B11EA3E9380753F15A793482B4B70AD0532DFB1212212835"),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest().upper()


def main():
    parser = argparse.ArgumentParser(description="Download and verify the HateXplain files.")
    parser.add_argument("--dest", default="data", help="target folder (default: data)")
    out = Path(parser.parse_args().dest)
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, (url, expected) in FILES.items():
        path = out / name
        if path.exists():
            print(f"{path}: already present (not overwritten)")
        else:
            print(f"Downloading {url}")
            tmp = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
        actual = sha256_file(path)
        match = actual == expected
        ok &= match
        print(f"{path}: SHA-256 {actual[:16]}... {'matches the dissertation version' if match else 'DIFFERS from the dissertation version'}")
    if not ok:
        sys.exit("At least one file differs from the version used in the dissertation; results may not be reproducible.")


if __name__ == "__main__":
    main()
