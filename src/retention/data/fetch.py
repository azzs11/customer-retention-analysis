"""Download Online Retail II, verify its checksum and convert it to Parquet."""

from __future__ import annotations

import hashlib
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import polars as pl

from retention.config import DataConfig
from retention.data.schema import RAW_SCHEMA

_CHUNK = 1 << 20

# fastexcel infers column types from the first rows; without overrides the "C123456"
# cancellation invoices are silently read as null integers.
_RAW_TYPES: dict[str, pl.DataType] = {
    "Invoice": pl.String(),
    "StockCode": pl.String(),
    "Description": pl.String(),
    "Quantity": pl.Int64(),
    "Price": pl.Float64(),
    "Customer ID": pl.Int64(),
    "Country": pl.String(),
}


class ChecksumError(RuntimeError):
    """Raised when a downloaded or supplied file does not match the pinned SHA-256."""


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: Path, expected: str) -> None:
    """Fail loudly if ``path`` does not hash to ``expected``."""
    actual = sha256_file(path)
    if actual != expected:
        msg = f"checksum mismatch for {path}: expected {expected}, got {actual}"
        raise ChecksumError(msg)


def download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest`` via a temporary file so a failed download leaves nothing."""
    if not url.startswith(("https://", "file://")):
        msg = f"refusing to download from non-https URL: {url}"
        raise ValueError(msg)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:  # noqa: S310 - scheme checked above
        shutil.copyfileobj(resp, out, _CHUNK)
    tmp.replace(dest)


def read_workbook(zip_path: Path, member: str) -> pl.DataFrame:
    """Read every sheet of the workbook inside ``zip_path`` into one validated frame."""
    with zipfile.ZipFile(zip_path) as zf:
        payload = zf.read(member)
    sheets = list(
        pl.read_excel(io.BytesIO(payload), sheet_id=0, schema_overrides=_RAW_TYPES).values()
    )
    # The yearly sheets overlap (1-9 Dec 2010 appears in both). Keep each invoice from the
    # latest sheet that contains it, so the overlap is not mistaken for duplicate lines.
    kept: list[pl.DataFrame] = []
    seen = pl.Series("Invoice", [], dtype=pl.String)
    for sheet in reversed(sheets):
        kept.append(sheet.filter(~pl.col("Invoice").is_in(seen.implode())))
        seen = pl.concat([seen, sheet["Invoice"].unique()])
    frame = pl.concat(list(reversed(kept)), how="vertical")
    frame = frame.with_columns(pl.col("InvoiceDate").cast(pl.Datetime("ms")))
    return RAW_SCHEMA.validate(frame)


def fetch(
    cfg: DataConfig, zip_path: Path, parquet_path: Path, from_file: Path | None = None
) -> str:
    """Obtain the raw zip (download or copy), verify it and write raw Parquet.

    Returns the verified SHA-256 so callers can record it.
    """
    if from_file is not None:
        verify_checksum(from_file, cfg.sha256)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        if from_file.resolve() != zip_path.resolve():
            shutil.copyfile(from_file, zip_path)
    elif not zip_path.exists() or sha256_file(zip_path) != cfg.sha256:
        download(cfg.url, zip_path)
    verify_checksum(zip_path, cfg.sha256)
    frame = read_workbook(zip_path, cfg.member)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(parquet_path)
    return cfg.sha256
