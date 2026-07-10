"""
Pulls the dataset straight from Kaggle using the API, authenticated purely
from environment variables (KAGGLE_USERNAME / KAGGLE_KEY) — no kaggle.json
file needed, which matters for containers/CI where you can't drop a file
into ~/.kaggle/.
"""
import sys
import zipfile
from pathlib import Path

from src import config


def _authenticated_api():
    if not config.KAGGLE_USERNAME or not config.KAGGLE_KEY:
        raise RuntimeError(
            "KAGGLE_USERNAME and KAGGLE_KEY must be set (in .env or real env vars). "
            "Get them from https://www.kaggle.com/settings -> API -> Create New Token."
        )
    # The kaggle package reads credentials from env vars at import time of this
    # submodule, so we import it lazily here (after config has loaded .env)
    # rather than at module load time.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def download_dataset(force: bool = False) -> Path:
    """Download + unzip the Kaggle dataset into DATA_DIR. Returns the CSV path."""
    if config.RAW_CSV_PATH.exists() and not force:
        print(f"Dataset already present at {config.RAW_CSV_PATH}, skipping download.")
        return config.RAW_CSV_PATH

    api = _authenticated_api()
    print(f"Downloading '{config.KAGGLE_DATASET}' from Kaggle ...")
    api.dataset_download_files(
        config.KAGGLE_DATASET, path=str(config.DATA_DIR), quiet=False
    )

    zip_path = config.DATA_DIR / (config.KAGGLE_DATASET.split("/")[-1] + ".zip")
    if not zip_path.exists():
        # some datasets zip under a different name; fall back to "any zip we just got"
        zips = sorted(config.DATA_DIR.glob("*.zip"), key=lambda p: p.stat().st_mtime)
        if not zips:
            raise RuntimeError("Kaggle download finished but no zip file was found.")
        zip_path = zips[-1]

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(config.DATA_DIR)
    zip_path.unlink()

    if not config.RAW_CSV_PATH.exists():
        csvs = list(config.DATA_DIR.glob("*.csv"))
        if not csvs:
            raise RuntimeError("No CSV found after extracting the Kaggle dataset.")
        csvs[0].rename(config.RAW_CSV_PATH)

    print(f"Dataset ready at {config.RAW_CSV_PATH}")
    return config.RAW_CSV_PATH


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    download_dataset(force=force_flag)
