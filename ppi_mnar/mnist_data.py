"""Local MNIST readers. No torchvision, downloads, or sklearn are required."""
from __future__ import annotations

import gzip
import hashlib
import struct
from pathlib import Path

import numpy as np


def read_idx(path: Path) -> np.ndarray:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rb") as stream:
        raw = stream.read()
    if len(raw) < 4:
        raise ValueError(f"Incomplete IDX header: {path}")
    zero, kind, ndim = struct.unpack(">HBB", raw[:4])
    if zero != 0 or kind != 8 or ndim not in (1, 3):
        raise ValueError(f"Expected unsigned-byte MNIST IDX: {path}")
    offset = 4 + 4 * ndim
    if len(raw) < offset:
        raise ValueError(f"Incomplete IDX shape: {path}")
    shape = struct.unpack(">" + "I" * ndim, raw[4:offset])
    if len(raw) - offset != int(np.prod(shape)):
        raise ValueError(f"IDX length does not match its header: {path}")
    return np.frombuffer(raw, dtype=np.uint8, offset=offset).reshape(shape).copy()


def _images(a: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 2 and a.shape[1] == 784:
        a = a.reshape(-1, 28, 28)
    if a.ndim == 4 and a.shape[1:] == (1, 28, 28):
        a = a[:, 0]
    if a.ndim != 3 or a.shape[1:] != (28, 28) or len(a) == 0:
        raise ValueError(f"{name}: expected (n, 28, 28), got {a.shape}")
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 255:
        raise ValueError(f"{name}: pixels must be finite and in [0,255].")
    if np.issubdtype(a.dtype, np.floating) and a.max() <= 1:
        a = np.rint(a * 255)
    if not np.equal(a, np.rint(a)).all():
        raise ValueError(f"{name}: expected raw byte pixels or byte pixels / 255.")
    return np.ascontiguousarray(a, dtype=np.uint8)


def _labels(a: np.ndarray, n: int, name: str) -> np.ndarray:
    a = np.asarray(a).reshape(-1)
    if len(a) != n or not np.isfinite(a).all() or not np.equal(a, np.rint(a)).all():
        raise ValueError(f"{name}: expected {n} integer labels.")
    if np.any((a < 0) | (a > 9)):
        raise ValueError(f"{name}: expected digit labels 0,...,9.")
    return np.ascontiguousarray(a, dtype=np.int64)


def _csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        first = stream.readline().strip().split(",")
    try:
        [float(value) for value in first]
        skip = 0
    except ValueError:
        skip = 1
    values = np.loadtxt(path, delimiter=",", skiprows=skip, dtype=np.float32,
                        encoding="utf-8-sig", ndmin=2)
    if values.shape[1] != 785:
        raise ValueError(f"{path}: need 785 columns (label, then 784 pixels). "
                         "Kaggle Digit Recognizer test.csv has no labels and is not the official MNIST test set.")
    if skip and first[0].lower().strip('"') != "label":
        raise ValueError(f"{path}: the first CSV column must be named label.")
    return values[:, 1:], values[:, 0]


def _pick(files: list[Path], names: tuple[str, ...]) -> Path | None:
    matches = [p for p in files if p.name.lower() in names]
    return min(matches, key=lambda p: (len(p.parts), str(p))) if matches else None


def load_mnist(location: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Read IDX[.gz], Keras mnist.npz, paired CSV, or torchvision processed .pt."""
    root = Path(location).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"MNIST path does not exist: {root}")
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    sources: list[Path] = []
    npz = _pick(files, ("mnist.npz",))
    if root.is_file() and root.suffix.lower() == ".npz":
        npz = root
    groups = (
        ("train-images-idx3-ubyte", "train-images.idx3-ubyte"),
        ("train-labels-idx1-ubyte", "train-labels.idx1-ubyte"),
        ("t10k-images-idx3-ubyte", "t10k-images.idx3-ubyte"),
        ("t10k-labels-idx1-ubyte", "t10k-labels.idx1-ubyte"),
    )
    idx = [_pick(files, tuple(n for stem in stems for n in (stem, stem + ".gz")))
           for stems in groups]
    if all(p is not None for p in idx):
        sources = idx
        x_train, y_train, x_test, y_test = [read_idx(p) for p in sources]
        fmt = "IDX"
    elif npz is not None:
        sources = [npz]
        with np.load(npz, allow_pickle=False) as archive:
            keys = ("x_train", "y_train", "x_test", "y_test")
            if not all(k in archive for k in keys):
                raise ValueError(f"{npz}: expected NPZ keys {keys}")
            x_train, y_train, x_test, y_test = [archive[k] for k in keys]
        fmt = "Keras NPZ"
    else:
        train_csv = _pick(files, ("mnist_train.csv", "mnist_train.csv.gz"))
        test_csv = _pick(files, ("mnist_test.csv", "mnist_test.csv.gz"))
        train_pt, test_pt = _pick(files, ("training.pt",)), _pick(files, ("test.pt",))
        if train_csv is not None and test_csv is not None:
            sources = [train_csv, test_csv]
            x_train, y_train = _csv(train_csv)
            x_test, y_test = _csv(test_csv)
            fmt = "label-first CSV"
        elif train_pt is not None and test_pt is not None:
            import torch
            sources = [train_pt, test_pt]
            train, test = [torch.load(p, map_location="cpu", weights_only=True) for p in sources]
            x_train, y_train, x_test, y_test = [v.numpy() for v in (*train, *test)]
            fmt = "torchvision processed PT"
        else:
            raise FileNotFoundError(
                "No complete MNIST found. Point --data-dir at a folder containing the four "
                "train/t10k IDX files (optionally .gz), mnist.npz, mnist_train.csv + mnist_test.csv, "
                "or training.pt + test.pt. Subfolders are searched automatically. "
                "Kaggle's 42,000-image Digit Recognizer train.csv is not the paper's 60,000-image MNIST.")
    x_train, x_test = _images(x_train, "train images"), _images(x_test, "test images")
    y_train, y_test = _labels(y_train, len(x_train), "train labels"), _labels(y_test, len(x_test), "test labels")
    digest = hashlib.sha256()
    for a in (x_train, y_train, x_test, y_test):
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(memoryview(a).cast("B"))
    metadata = {"format": fmt, "sources": [str(p) for p in sources],
                "train_size": len(x_train), "test_size": len(x_test),
                "array_sha256": digest.hexdigest(),
                "pixel_transform": "raw byte / 255; no normalization or augmentation"}
    return x_train, y_train, x_test, y_test, metadata
