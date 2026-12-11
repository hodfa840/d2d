"""Shared helpers for the scripts: make the repo importable and parse the common options."""
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parser(doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="dataset directory (default: $D2D_DATA_DIR or ./data)")
    ap.add_argument("--out-dir", default=None, help="output directory (default: $D2D_OUT_DIR or ./outputs)")
    return ap


def dump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))
    print("wrote", path)
