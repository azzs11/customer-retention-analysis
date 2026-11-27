import zipfile
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from retention.config import DataConfig, load_data_config
from retention.data.fetch import ChecksumError, download, fetch, read_workbook, sha256_file
from tests.factories import raw


@pytest.fixture
def workbook_zip(tmp_path: Path) -> Path:
    """A two-sheet workbook whose first rows look numeric, like the real file."""
    xlsx = tmp_path / "online_retail_II.xlsx"
    df = raw(
        [
            ("489434", "85048", 12, "2009-12-01 07:45", 6.95, 13085),
            ("C489449", "22087", -12, "2009-12-01 10:33", 0.85, 16321),
        ]
    ).with_columns(pl.col("Customer ID").cast(pl.Float64))
    import xlsxwriter  # pyright: ignore[reportMissingTypeStubs]

    with xlsxwriter.Workbook(xlsx) as wb:
        for sheet in ("Year 2009-2010", "Year 2010-2011"):
            df.write_excel(wb, worksheet=sheet)
    out = tmp_path / "orii.zip"
    with zipfile.ZipFile(out, "w") as zf:
        zf.write(xlsx, "online_retail_II.xlsx")
    return out


def cfg_for(path: Path) -> DataConfig:
    return replace(load_data_config(), sha256=sha256_file(path), url=path.as_uri())


def test_read_workbook_keeps_cancellation_invoices_as_strings(workbook_zip: Path) -> None:
    df = read_workbook(workbook_zip, "online_retail_II.xlsx")
    assert df.height == 4
    assert df["Invoice"].to_list().count("C489449") == 2
    assert df.schema["Customer ID"] == pl.Int64


def test_fetch_from_file_verifies_and_writes_parquet(workbook_zip: Path, tmp_path: Path) -> None:
    zip_dest, pq = tmp_path / "raw" / "a.zip", tmp_path / "raw" / "a.parquet"
    digest = fetch(cfg_for(workbook_zip), zip_dest, pq, from_file=workbook_zip)
    assert digest == sha256_file(zip_dest)
    assert pl.read_parquet(pq).height == 4


def test_fetch_downloads_when_missing(workbook_zip: Path, tmp_path: Path) -> None:
    zip_dest, pq = tmp_path / "dl" / "a.zip", tmp_path / "dl" / "a.parquet"
    fetch(cfg_for(workbook_zip), zip_dest, pq)
    assert zip_dest.exists()
    assert not zip_dest.with_suffix(".zip.part").exists()


def test_bad_checksum_fails_loudly(workbook_zip: Path, tmp_path: Path) -> None:
    cfg = replace(cfg_for(workbook_zip), sha256="0" * 64)
    with pytest.raises(ChecksumError, match="checksum mismatch"):
        fetch(cfg, tmp_path / "a.zip", tmp_path / "a.parquet", from_file=workbook_zip)


def test_download_refuses_plain_http(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-https"):
        download("http://example.com/x.zip", tmp_path / "x.zip")
