from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
ZIP_PATH = RAW_DATA_DIR / "online-retail.zip"
EXCEL_PATH = RAW_DATA_DIR / "Online Retail.xlsx"

DATASET_URL = "https://archive.ics.uci.edu/static/public/352/online%2Bretail.zip"


def calculate_sha256(path: Path) -> str:
    """Calculate a checksum so the downloaded file can be identified."""

    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def download_dataset() -> None:
    """Download the official UCI Online Retail ZIP file."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if ZIP_PATH.exists():
        print(f"ZIP already exists: {ZIP_PATH}")
        return

    print("Downloading UCI Online Retail dataset...")
    print(f"Source: {DATASET_URL}")

    with requests.get(
        DATASET_URL,
        stream=True,
        timeout=120,
    ) as response:
        response.raise_for_status()

        with ZIP_PATH.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

    print(f"Downloaded: {ZIP_PATH}")
    print(f"Size: {ZIP_PATH.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"SHA-256: {calculate_sha256(ZIP_PATH)}")


def extract_dataset() -> None:
    """Extract the Excel dataset from the downloaded archive."""

    if EXCEL_PATH.exists():
        print(f"Excel file already exists: {EXCEL_PATH}")
        return

    print("Extracting dataset...")

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        excel_files = [
            filename for filename in archive.namelist() if filename.lower().endswith(".xlsx")
        ]

        if not excel_files:
            raise FileNotFoundError("No .xlsx file was found inside the downloaded archive.")

        source_name = excel_files[0]

        with archive.open(source_name) as source:
            EXCEL_PATH.write_bytes(source.read())

    print(f"Extracted: {EXCEL_PATH}")


def inspect_dataset() -> None:
    """Read the source data and print a factual profile."""

    print("\nReading Excel dataset...")
    frame = pd.read_excel(EXCEL_PATH, engine="openpyxl")

    frame["InvoiceNo"] = frame["InvoiceNo"].astype(str)

    frame["is_cancellation"] = frame["InvoiceNo"].str.strip().str.upper().str.startswith("C")

    missing_customer_ids = int(frame["CustomerID"].isna().sum())
    cancellation_count = int(frame["is_cancellation"].sum())
    cancellation_rate = float(frame["is_cancellation"].mean())

    print("\nDATASET PROFILE")
    print("=" * 60)
    print(f"Rows:                 {len(frame):,}")
    print(f"Columns:              {len(frame.columns):,}")
    print(f"Unique invoices:      {frame['InvoiceNo'].nunique():,}")
    print(f"Unique products:      {frame['StockCode'].nunique():,}")
    print(f"Unique customers:     {frame['CustomerID'].nunique():,}")
    print(f"Countries:            {frame['Country'].nunique():,}")
    print(f"Cancellations:        {cancellation_count:,}")
    print(f"Cancellation rate:    {cancellation_rate:.2%}")
    print(f"Missing Customer IDs: {missing_customer_ids:,}")

    print("\nCOLUMNS")
    print("=" * 60)

    for column in frame.columns:
        print(f"{column:<20} {frame[column].dtype!s}")

    print("\nSAMPLE TRANSACTIONS")
    print("=" * 60)

    sample_columns = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country",
        "is_cancellation",
    ]

    print(frame[sample_columns].head(10).to_string(index=False))

    print("\nSAMPLE CANCELLATIONS")
    print("=" * 60)

    cancellations = frame.loc[
        frame["is_cancellation"],
        sample_columns,
    ]

    print(cancellations.head(10).to_string(index=False))

    print("\nIMPORTANT")
    print("=" * 60)
    print("is_cancellation is an observed field derived from InvoiceNo.")
    print("It is NOT a confirmed fraud label.")


def main() -> None:
    download_dataset()
    extract_dataset()
    inspect_dataset()


if __name__ == "__main__":
    main()
