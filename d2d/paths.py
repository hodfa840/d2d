"""Locations of the data and of the outputs.

The data directory holds the Hugging Face dataset ``Hodfa71/d2d``::

    huggingface-cli download Hodfa71/d2d --repo-type dataset --local-dir data

Resolution order: explicit argument, then the environment variable, then the default
(``./data`` and ``./outputs``, relative to the current working directory).
"""
import os
from pathlib import Path

DATA_ENV = "D2D_DATA_DIR"
OUT_ENV = "D2D_OUT_DIR"


def data_dir(path=None) -> Path:
    """Directory of the released dataset (``trajectories/``, ``primary/``, ``actionability_bench/``)."""
    return Path(path or os.environ.get(DATA_ENV) or "data").expanduser()


def out_dir(path=None, sub=None) -> Path:
    """Directory for results (JSON, LaTeX snippets, figures); created on demand."""
    p = Path(path or os.environ.get(OUT_ENV) or "outputs").expanduser()
    if sub:
        p = p / sub
    p.mkdir(parents=True, exist_ok=True)
    return p
