from __future__ import annotations

import re
from pathlib import Path

from sec_edgar_downloader import Downloader


_DEFAULT_CACHE = Path("./data/filings")
_TICKER_RE = re.compile(r"^[A-Z]{1,5}$")


def download_10k(
    ticker: str,
    year: int,
    cache_dir: Path = _DEFAULT_CACHE,
    email: str = "agent@example.com",
) -> list[Path]:
    """Download 10-K filing for ticker/year if not already cached.

    Returns list of PDF paths found under cache_dir/ticker/.
    Raises ValueError for invalid tickers (guards against path traversal).
    """
    if not _TICKER_RE.match(ticker.upper()):
        raise ValueError(f"Invalid ticker {ticker!r}: must be 1-5 uppercase letters")

    ticker_dir = cache_dir / ticker.upper()
    ticker_dir.mkdir(parents=True, exist_ok=True)

    # Check cache first
    existing = list(ticker_dir.rglob("*.pdf"))
    if existing:
        return existing

    dl = Downloader(company_name="RAGAgent", email_address=email,
                    download_folder=str(cache_dir))
    dl.get("10-K", ticker, after=f"{year}-01-01", before=f"{year}-12-31",
           download_details=True)

    return list(ticker_dir.rglob("*.pdf"))
