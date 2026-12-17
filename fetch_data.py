"""Download daily Nifty 50 and India VIX history into data/.

Source: github.com/BennyThadikaran/eod2_data, built from NSE daily reports.
The files are downloaded rather than stored in this repository.
"""
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://raw.githubusercontent.com/BennyThadikaran/eod2_data/main/daily/"

if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    for remote, local in (("nifty%2050.csv", "nifty50.csv"), ("india%20vix.csv", "indiavix.csv")):
        urlretrieve(BASE + remote, Path("data") / local)
        print("saved", local)
