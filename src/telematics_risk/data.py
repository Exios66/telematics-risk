"""Download, validate, load and split the synthetic telematics dataset."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import __version__
from . import config as C


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Some hosts (Mendeley Data) refuse urllib's default "Python-urllib/3.x" agent with a 403.
USER_AGENT = f"telematics-risk/{__version__} (+python-urllib)"


def fetch(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest``, sending a named User-Agent."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)


def download(dest_dir: Path = C.DATA_RAW, force: bool = False) -> Path:
    """Fetch the CSV from the authors' host and verify its checksum."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / C.DATA_FILE
    if path.exists() and not force:
        digest = sha256(path)
        if digest != C.DATA_SHA256:
            raise ValueError(f"Checksum mismatch for cached {path}: got {digest}, "
                             f"expected {C.DATA_SHA256}; delete it and run `make data` again")
        return path
    tmp = path.with_suffix(".part")
    fetch(C.DATA_URL, tmp)
    digest = sha256(tmp)
    if digest != C.DATA_SHA256:
        tmp.unlink()
        raise ValueError(f"Checksum mismatch: got {digest}, expected {C.DATA_SHA256}")
    tmp.rename(path)
    return path


def read_csv_exact(path: Path) -> pd.DataFrame:
    """Read a CSV with every float parsed to the nearest double.

    Before 3.1, pandas' default parser was off by one unit in the last place on some values:
    enough to flip a tree split and move a Gini by 0.003 between versions. From 3.1 the default
    is exact and the argument that asked for it is deprecated."""
    exact_by_default = tuple(int(v) for v in pd.__version__.split(".")[:2]) >= (3, 1)
    return pd.read_csv(path, **({} if exact_by_default else {"float_precision": "round_trip"}))


def validate(df: pd.DataFrame) -> None:
    """Fail loudly if the file is not the one the analysis was built on."""
    missing = set(C.EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[C.EXPECTED_COLUMNS].isna().any().any():
        raise ValueError("Unexpected missing values")
    if (df[C.DURATION] <= 0).any():
        raise ValueError("Non-positive exposure")
    if ((df[C.CLAIM_AMOUNT] > 0) & (df[C.CLAIM_COUNT] == 0)).any():
        raise ValueError("Claim amount without a claim count")


def load(path: Path | None = None) -> pd.DataFrame:
    path = path or (C.DATA_RAW / C.DATA_FILE)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `make data` first.")
    df = read_csv_exact(path)
    validate(df)
    df["exposure"] = df[C.DURATION] / C.DAYS_PER_YEAR
    df["policy_id"] = np.arange(len(df))
    return df


def split(
    df: pd.DataFrame, seed: int = C.SEED, sizes: tuple[float, float, float] = (0.70, 0.15, 0.15)
) -> dict[str, pd.DataFrame]:
    """70/15/15 train/validation/test, stratified on having any claim."""
    has_claim = (df[C.CLAIM_COUNT] > 0).astype(int)
    train, rest = train_test_split(
        df, train_size=sizes[0], stratify=has_claim, random_state=seed
    )
    val_share = sizes[1] / (sizes[1] + sizes[2])
    val, test = train_test_split(
        rest,
        train_size=val_share,
        stratify=(rest[C.CLAIM_COUNT] > 0).astype(int),
        random_state=seed,
    )
    return {"train": train.copy(), "val": val.copy(), "test": test.copy()}


if __name__ == "__main__":
    path = download()
    df = load(path)
    print(f"{path}: {len(df):,} rows, sha256 verified, schema valid")
