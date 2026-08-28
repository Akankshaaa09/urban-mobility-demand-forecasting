import urllib.request
from pathlib import Path

URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet"
DEST = Path(__file__).resolve().parent.parent / "data" / "raw" / "yellow_tripdata_2025-01.parquet"

def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading NYC TLC Jan 2025 data to {DEST} ...")
    urllib.request.urlretrieve(URL, DEST)
    print("Done.")

if __name__ == "__main__":
    main()