"""Shared helpers: where results live, hashing, and JSON input and output."""
import hashlib
import json
import os
from pathlib import Path


def results(name):
    """Folder holding one experiment's records and tables.

    The root is FAULTLINE_RESULTS (default ./results). Point it at the bundled data folder to
    re-run every analysis on the published records.
    """
    return Path(os.environ.get("FAULTLINE_RESULTS", "results")).resolve() / name


def willow_archive():
    """Google's public Willow archive (Zenodo record 17566522), read in place."""
    return Path(os.environ.get("FAULTLINE_WILLOW", "google_reinforcement_learning_qec.zip")).resolve()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj, mode="wb"):
    with Path(path).open(mode) as f:
        f.write((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode())


def encode(obj):
    """Compact, key-sorted JSON bytes; record checksums are taken over this form."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read(path):
    return json.loads(Path(path).read_bytes())
