"""
Download the AR-LSAT test set: 40 real LSAT logic games (230 questions), each question with
its options and official answer letter.

    python download_lsat.py

Saves ar_lsat_test.json next to this file. It is gitignored: LSAT questions are copyrighted,
so the text stays out of this repo.
Source: https://github.com/zhongwanjun/AR-LSAT
"""

import hashlib
import json
from pathlib import Path

import requests

# A fixed commit and checksum, so everyone gets the same file even if the source repo changes.
COMMIT = "41f78ca7be3e24602b694b9d6b78105fc0c8bfc6"
SHA256 = "6ff12b54b65a7d06102cf86170264ff6369742477694ca1b192d4feddc103bbe"
URL = f"https://raw.githubusercontent.com/zhongwanjun/AR-LSAT/{COMMIT}/data/AR_TestData.json"

OUT_PATH = Path(__file__).parent / "ar_lsat_test.json"


def run():
    response = requests.get(URL, timeout=60)
    response.raise_for_status()

    if hashlib.sha256(response.content).hexdigest() != SHA256:
        raise SystemExit("The downloaded file doesn't match the expected checksum. Nothing was saved.")

    OUT_PATH.write_bytes(response.content)
    games = json.loads(response.content)
    questions = sum(len(game["questions"]) for game in games)
    print(f"Saved {len(games)} games ({questions} questions) to {OUT_PATH}")


if __name__ == "__main__":
    run()
