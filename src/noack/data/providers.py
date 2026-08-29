"""Orbital data providers — live public sources with an offline cache.

CONSTRAINT (brief §21): no paid APIs, no API keys, and the system must run
without internet access. Every live fetch is written to a local cache, and the
cache is a first-class provider rather than a fallback hack.

SOURCES
    CelesTrak GP (OMM/JSON)  orbital elements. Free, no key, updated several
                             times daily. OMM carries the elements but NOT the
                             object type.
    CelesTrak SATCAT (CSV)   object type, ops status, launch/decay dates, RCS.
                             Joined on NORAD id to supply what OMM omits.

Nothing here fabricates a field. Where a source omits something the normalised
record stores ``None`` and the provenance says why.
"""
from __future__ import annotations

import csv
import io
import json
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

CACHE_DIR = Path(__file__).resolve().parents[3] / "outputs" / "catalog_cache"
USER_AGENT = "NOACK/0.4 (research; contact via repository)"
DEFAULT_TIMEOUT = 60

#: CelesTrak GP groups. Chosen to span the operational regimes plus the debris
#: and rocket-body populations Phase 4 must explicitly support (brief §16).
GP_GROUPS = ("stations", "active", "starlink", "oneweb", "gps-ops",
             "galileo", "glo-ops", "geo", "iridium-NEXT", "cosmos-1408-debris",
             "fengyun-1c-debris", "iridium-33-debris", "cosmos-2251-debris",
             "last-30-days")


class ProviderError(RuntimeError):
    """Raised when a source is unreachable and no cache can substitute."""


@dataclass(frozen=True, slots=True)
class FetchResult:
    """Raw records plus everything needed to trace where they came from."""

    records: list[dict]
    source: str
    source_url: str
    fetched_utc: datetime
    from_cache: bool
    data_format: str

    def __len__(self) -> int:
        return len(self.records)


class OrbitalDataProvider(ABC):
    """Contract every catalogue source must satisfy."""

    name: str = "abstract"

    @abstractmethod
    def fetch(self, group: str) -> FetchResult: ...

    @abstractmethod
    def available_groups(self) -> tuple[str, ...]: ...


def _http_get(url: str, timeout: int = DEFAULT_TIMEOUT) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{name}.json"


def _write_cache(name: str, payload: dict) -> None:
    _cache_path(name).write_text(json.dumps(payload), encoding="utf-8")


def _read_cache(name: str) -> Optional[dict]:
    p = _cache_path(name)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:                                        # noqa: BLE001
        return None


@dataclass
class CelesTrakProvider(OrbitalDataProvider):
    """CelesTrak GP (OMM/JSON) with transparent disk caching.

    ``offline`` forces cache-only operation, which is also how the test suite
    runs — no test should depend on network reachability.
    """

    offline: bool = False
    timeout: int = DEFAULT_TIMEOUT
    name: str = "celestrak-gp"

    BASE = "https://celestrak.org/NORAD/elements/gp.php?GROUP={g}&FORMAT=json"

    def available_groups(self) -> tuple[str, ...]:
        return GP_GROUPS

    def fetch(self, group: str) -> FetchResult:
        url = self.BASE.format(g=group)
        key = f"gp_{group}"

        if not self.offline:
            try:
                raw = _http_get(url, self.timeout)
                records = json.loads(raw)
                if not isinstance(records, list):
                    raise ProviderError(f"unexpected payload for group {group!r}")
                now = datetime.now(timezone.utc)
                _write_cache(key, {"records": records, "url": url,
                                   "fetched_utc": now.isoformat()})
                return FetchResult(records, self.name, url, now, False, "OMM/JSON")
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                pass                       # fall through to cache

        cached = _read_cache(key)
        if cached is None:
            raise ProviderError(
                f"group {group!r} unavailable: no network and no cached copy")
        return FetchResult(cached["records"], self.name, cached["url"],
                           datetime.fromisoformat(cached["fetched_utc"]),
                           True, "OMM/JSON")

    def fetch_many(self, groups: Iterable[str]) -> dict[str, FetchResult]:
        """Fetch several groups, skipping any that fail rather than aborting."""
        out: dict[str, FetchResult] = {}
        for g in groups:
            try:
                out[g] = self.fetch(g)
            except ProviderError:
                continue
        return out


@dataclass
class SatcatProvider:
    """CelesTrak SATCAT — supplies the object type OMM does not carry."""

    offline: bool = False
    timeout: int = 120
    name: str = "celestrak-satcat"
    URL = "https://celestrak.org/pub/satcat.csv"

    def fetch(self) -> FetchResult:
        key = "satcat"
        if not self.offline:
            try:
                raw = _http_get(self.URL, self.timeout).decode("utf-8", "replace")
                rows = list(csv.DictReader(io.StringIO(raw)))
                now = datetime.now(timezone.utc)
                _write_cache(key, {"records": rows, "url": self.URL,
                                   "fetched_utc": now.isoformat()})
                return FetchResult(rows, self.name, self.URL, now, False, "SATCAT/CSV")
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                pass

        cached = _read_cache(key)
        if cached is None:
            raise ProviderError("SATCAT unavailable: no network and no cached copy")
        return FetchResult(cached["records"], self.name, cached["url"],
                           datetime.fromisoformat(cached["fetched_utc"]),
                           True, "SATCAT/CSV")


@dataclass
class LocalTleProvider(OrbitalDataProvider):
    """A three-line-element file on disk, presented through the same contract.

    Lets the Phase 1/2/3 corpus be screened by the Phase 4 pipeline without a
    special code path, and gives the test suite a network-free source.
    """

    path: Path
    name: str = "local-tle"

    def available_groups(self) -> tuple[str, ...]:
        return ("local",)

    def fetch(self, group: str = "local") -> FetchResult:
        from noack.data.tle import load
        records, _report = load(self.path)
        out = [{"NORAD_CAT_ID": r.norad_id, "TLE_LINE1": r.line1,
                "TLE_LINE2": r.line2, "OBJECT_ID": r.intl_designator,
                "EPOCH": r.epoch.isoformat()} for r in records]
        mtime = datetime.fromtimestamp(Path(self.path).stat().st_mtime, timezone.utc)
        return FetchResult(out, self.name, str(self.path), mtime, True, "TLE")


def cache_status() -> list[tuple[str, int, str]]:
    """What the offline cache currently holds — name, records, fetch time."""
    if not CACHE_DIR.exists():
        return []
    out = []
    for p in sorted(CACHE_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append((p.stem, len(d.get("records", [])), d.get("fetched_utc", "?")))
        except Exception:                                    # noqa: BLE001
            out.append((p.stem, -1, "unreadable"))
    return out
