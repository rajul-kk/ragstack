from __future__ import annotations

import re
from pathlib import Path

from sec_edgar_downloader import Downloader
from shared.config import settings

_DEFAULT_CACHE = Path("./data/filings")
_TICKER_RE = re.compile(r"^[A-Z]{1,5}$")


def download_10k(
    ticker: str,
    year: int,
    cache_dir: Path = _DEFAULT_CACHE,
) -> list[Path]:
    """Download 10-K filing for ticker/year if not already cached.

    Returns list of PDF paths found under cache_dir/ticker/.
    Raises ValueError for invalid tickers (guards against path traversal).
    """
    if not _TICKER_RE.match(ticker.upper()):
        raise ValueError(f"Invalid ticker {ticker!r}: must be 1-5 uppercase letters")

    # EDGAR downloader saves to: {cache_dir}/sec-edgar-filings/{TICKER}/10-K/...
    edgar_dir = cache_dir / "sec-edgar-filings" / ticker.upper()

    def _find_filings(base: Path) -> list[Path]:
        if not base.exists():
            return []
        return list(base.rglob("*.pdf")) or list(base.rglob("primary-document.html"))

    existing = _find_filings(edgar_dir)
    if existing:
        return existing

    dl = Downloader(company_name="RAGAgent", email_address=settings.edgar_email,
                    download_folder=str(cache_dir))
    dl.get("10-K", ticker, after=f"{year}-01-01", before=f"{year}-12-31",
           download_details=True)

    return _find_filings(edgar_dir)
