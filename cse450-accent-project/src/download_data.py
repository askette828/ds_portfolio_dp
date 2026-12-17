"""Download and save the UCI Speaker Accent Recognition tabular dataset."""

from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT = DATA_DIR / "speaker_accent_recognition.csv"
URL = "https://archive.ics.uci.edu/static/public/518/speaker+accent+recognition.zip"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    archive = DATA_DIR / "speaker_accent_recognition.zip"
    print(f"Downloading {URL}")
    urlretrieve(URL, archive)
    with ZipFile(archive) as zipped:
        csv_name = next(name for name in zipped.namelist() if name.endswith(".csv"))
        OUTPUT.write_bytes(zipped.read(csv_name))
    archive.unlink()
    print(f"Saved the UCI CSV to {OUTPUT}")


if __name__ == "__main__":
    main()
