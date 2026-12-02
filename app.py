import os
import json
import logging
import hmac
import re
import copy
import html
import hashlib
import secrets
import itertools
from typing import Iterable
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from email.utils import format_datetime
from functools import wraps
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode, quote_plus, urljoin, ParseResult
try:
    from pymongo import UpdateOne
except Exception:  # pragma: no cover - used only when pymongo isn't available in tests
    class UpdateOne:  # minimal stub for tests
        def __init__(self, *args, **kwargs):
            self._args = args
            self._kwargs = kwargs
import socket
import ipaddress

import bcrypt
import jwt
from dotenv import load_dotenv
from flask import Flask, request, jsonify, url_for
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from pymongo import MongoClient, errors
from pymongo.collection import Collection
from bson.objectid import ObjectId
import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, ValidationError
from flask_apscheduler import APScheduler
from flask_compress import Compress
import threading
from concurrent.futures import ThreadPoolExecutor
import time

import promo
import wa_facts
import listings
import export_data

# --- App setup ---
load_dotenv()
app = Flask(__name__)
app.config["RATELIMIT_HEADERS_ENABLED"] = True
app.config["SCHEDULER_API_ENABLED"] = True
# Public API reads (GET /api/parties etc.) are intentionally open to anyone,
# but browser CORS should only be granted to our own frontends — not left
# wide open to any origin.
CORS(app, origins=[
    "https://www.parties247.co.il",
    "https://parties247.co.il",
    "https://admin.parties247.co.il",
    r"https://.*\.vercel\.app",  # Vercel preview deployments of either app
])
# Compresses every JSON response (gzip/br via Accept-Encoding). /api/parties
# is ~1MB uncompressed and was being sent in full on every request; the
# Render<->Atlas Mongo link is also very slow (~140KB/s, see the module note
# below), so shrinking what actually goes out over HTTP matters independently
# of the DB-side caching below.
Compress(app)
limiter = Limiter(get_remote_address, app=app)
scheduler = APScheduler()
scheduler.init_app(app)
scheduler.start()
logging.basicConfig(level=logging.INFO)

# --- Go-Out / VM scraper config ---
# The scraper VM calls back with this token; backend verifies it.
SERVICE_TOKEN: str = os.environ.get("SERVICE_TOKEN", "")

# --- WhatsApp engine config ---
# Shared with the whatsapp-engine (writes waGroups/waMembers/waSettings and
# campaign outcomes directly to Mongo — see WHATSAPP-PROMO-PLAN.md). Used here
# only to hash click-tracking IPs the same way the engine hashes member ids;
# the engine never sends this API a request, so there's no service-token
# check for it.
WA_HASH_SALT: str = os.environ.get("WA_HASH_SALT", "")
JERUSALEM_TZ = ZoneInfo("Asia/Jerusalem")

goout_sessions_collection = None
goout_pending_collection = None
goout_sales_collection = None
goout_sales_log_collection = None

CANONICAL_BASE_URL = (os.environ.get("CANONICAL_BASE_URL") or "https://parties247-website.vercel.app").rstrip("/")
# IndexNow (Bing, Yandex, Naver, Seznam...). The key is public by design: it is served
# as a plain-text file at {INDEXNOW_SITE}/{key}.txt from parties247-website/public, so a
# default lives here and the env var only overrides it. URLs are always reported on
# INDEXNOW_SITE's host (the public site), whatever CANONICAL_BASE_URL is set to.
INDEXNOW_KEY = os.environ.get("INDEXNOW_KEY", "3fa5ac6c61880a6376d29e01f6e06bff")
INDEXNOW_SITE = (os.environ.get("INDEXNOW_SITE") or "https://www.parties247.co.il").rstrip("/")
INDEXNOW_ENDPOINT = os.environ.get("INDEXNOW_ENDPOINT", "https://api.indexnow.org/indexnow")
INDEXNOW_KEY_LOCATION = os.environ.get("INDEXNOW_KEY_LOCATION")
REVALIDATE_ENDPOINT = os.environ.get("REVALIDATE_ENDPOINT")
REVALIDATE_SECRET = os.environ.get("REVALIDATE_SECRET")

EVENT_CACHE_SECONDS = 300
LIST_CACHE_SECONDS = 600
FEED_CACHE_SECONDS = 900
ICS_CACHE_SECONDS = 3600
SITEMAP_CACHE_SECONDS = 900
EVENT_SITEMAP_CHUNK = 500

# --- URL canonicalization ---
TRACKING_PREFIXES = ("utm_",)
TRACKING_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "aff"}

REFERRAL_KEY = "referral"
# settings doc mapping each GoOut account to its referral code. Only the admin's
# "which account is this ref" labels read it; the scraper keeps its own codes in .env.
ACCOUNT_REFERRALS_KEY = "accountReferrals"
DEFAULT_ACCOUNT_REFERRALS = {"account1": "a312e1e1g1", "account2": "a3fg911a00"}
# settings doc holding Listing Guard run state (see the routes near the bottom).
LISTING_GUARD_KEY = "listingGuard"

GO_OUT_BASE_URL = "https://www.go-out.co"
GO_OUT_EVENT_BASE = f"{GO_OUT_BASE_URL}/event/"
GO_OUT_TICKETS_API_PATH = "/endOne/getEventsByTypeNew"
GO_OUT_TICKETS_PREFIX = "/tickets/"
ISRAEL_TIMEZONE = timezone(timedelta(hours=3), name="Israel Daylight Time")

CANONICAL_PATTERNS = {
    "event": "/event/{slug}",
    "city": "/city/{slug}",
    "venue": "/venue/{slug}",
    "genre": "/genre/{slug}",
    "date": "/date/{slug}",
    "events_feed": "/feeds/events.{fmt}",
    "scoped_feed": "/feeds/{slug}.{fmt}",
    "events_ics": "/ics/event/{slug}.ics",
    "city_ics": "/ics/city/{slug}.ics",
    "sitemap_index": "/sitemap.xml",
    "sitemap_child": "/sitemaps/{name}",
}


def build_canonical(kind: str, **params) -> str:
    """Return an absolute canonical URL based on the configured host."""
    pattern = CANONICAL_PATTERNS.get(kind)
    if not pattern:
        raise KeyError(f"Unsupported canonical kind: {kind}")
    path = pattern.format(**params)
    if not path.startswith("/"):
        path = "/" + path
    return f"{CANONICAL_BASE_URL}{path}"


def absolute_url(path: str) -> str:
    """Build an absolute URL from an absolute or relative path."""
    if not path:
        return CANONICAL_BASE_URL
    if path.startswith("http://") or path.startswith("https://"):
        return path
    if not path.startswith("/"):
        path = "/" + path
    return f"{CANONICAL_BASE_URL}{path}"


_HE_TO_LATIN = {
    'א': 'a', 'ב': 'b', 'ג': 'g', 'ד': 'd', 'ה': 'h', 'ו': 'v',
    'ז': 'z', 'ח': 'ch', 'ט': 't', 'י': 'y', 'כ': 'k', 'ך': 'k',
    'ל': 'l', 'מ': 'm', 'ם': 'm', 'נ': 'n', 'ן': 'n', 'ס': 's',
    'ע': 'a', 'פ': 'p', 'ף': 'f', 'צ': 'ts', 'ץ': 'ts', 'ק': 'k',
    'ר': 'r', 'ש': 'sh', 'ת': 't',
}

def _transliterate_hebrew(text: str) -> str:
    return ''.join(_HE_TO_LATIN.get(c, c) for c in text)

def slugify_value(value: str | None) -> str | None:
    if not value:
        return None
    value = _transliterate_hebrew(value)
    slug = re.sub(r"[^0-9a-zA-Z]+", "-", value.lower()).strip("-")
    return slug or None

def slugify_party(name: str | None, date_str: str | None) -> str | None:
    """Generate an SEO-friendly slug from party name + date (day-month-year).

    Includes the day of month whenever the party title does not already embed
    that day+month (so weekly recurring events in the same month never collide
    on `<name>-<month>-<year>`), and trims the base title BEFORE appending the
    date suffix so long titles never truncate their date disambiguator.
    """
    base = slugify_value(name)
    if not base:
        return None
    suffix = ""
    if date_str:
        try:
            dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            month = dt.strftime("%B").lower()   # e.g. "december"
            year = str(dt.year)                 # e.g. "2026"
            has_day = bool(
                re.search(rf"(?:^|-)(?:0?{dt.day})-(?:0?{dt.month}|{month})(?:-|$)", base)
            )
            suffix = f"-{month}-{year}" if has_day else f"-{dt.day:02d}-{month}-{year}"
        except Exception:
            pass
    max_base_len = max(20, 80 - len(suffix))
    if len(base) > max_base_len:
        trimmed = base[:max_base_len].rsplit("-", 1)[0]
        base = trimmed or base[:max_base_len]
    full = f"{base}{suffix}"
    return full or None


def allocate_unique_slug(base_slug: str | None, canonical_url: str | None = None) -> str | None:
    """Ensure a newly created party never shares a slug with a different party."""
    if not base_slug or parties_collection is None:
        return base_slug
    candidate = base_slug
    counter = 2
    while True:
        try:
            exists = parties_collection.find_one(
                {"slug": candidate}, {"_id": 1, "canonicalUrl": 1, "goOutUrl": 1}
            )
        except TypeError:
            exists = parties_collection.find_one({"slug": candidate})
        except AttributeError:
            break
        if not exists:
            break
        if canonical_url and (
            exists.get("canonicalUrl") == canonical_url or exists.get("goOutUrl") == canonical_url
        ):
            return candidate
        candidate = f"{base_slug}-{counter}"
        counter += 1
    return candidate


def parse_datetime(value) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            if text.endswith("Z"):
                return datetime.fromisoformat(text[:-1]).replace(tzinfo=timezone.utc)
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(text, fmt)
                if fmt == "%Y-%m-%d":
                    return datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc)
                return dt.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def isoformat_or_none(value) -> str | None:
    dt = parse_datetime(value)
    if not dt:
        return None
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def extract_bilingual(source: dict, base_key: str, fallback: str | None = None) -> dict:
    he_keys = [f"{base_key}He", f"{base_key}_he", f"{base_key}_hebrew"]
    en_keys = [f"{base_key}En", f"{base_key}_en", f"{base_key}_english"]
    he_val = None
    en_val = None
    for key in he_keys:
        if key in source and source[key]:
            he_val = source[key]
            break
    for key in en_keys:
        if key in source and source[key]:
            en_val = source[key]
            break
    base_val = source.get(base_key)
    if isinstance(base_val, dict):
        he_val = he_val or base_val.get("he")
        en_val = en_val or base_val.get("en")
    elif isinstance(base_val, str):
        he_val = he_val or base_val
        en_val = en_val or base_val
    he_val = he_val or fallback or ""
    en_val = en_val or fallback or ""
    return {"he": he_val, "en": en_val}


def extract_geo(doc: dict) -> dict:
    geo = doc.get("geo") or {}
    if isinstance(geo, dict):
        lat = geo.get("lat") or geo.get("latitude")
        lon = geo.get("lon") or geo.get("lng") or geo.get("longitude")
        address = geo.get("address") or geo.get("street")
        postal = geo.get("postalCode") or geo.get("zip")
    else:
        lat = lon = address = postal = None
    lat = lat if isinstance(lat, (int, float)) else doc.get("lat") or doc.get("latitude")
    lon = lon if isinstance(lon, (int, float)) else doc.get("lon") or doc.get("longitude")
    address = address or doc.get("address") or doc.get("location")
    postal = postal or doc.get("postalCode")
    result = {
        "lat": float(lat) if isinstance(lat, (int, float, str)) and str(lat).strip() else None,
        "lon": float(lon) if isinstance(lon, (int, float, str)) and str(lon).strip() else None,
        "address": address or "",
        "postalCode": postal or "",
    }
    return result


def derive_status(doc: dict) -> str:
    status = (doc.get("status") or "").lower()
    allowed = {"scheduled", "cancelled", "postponed", "past"}
    if status in allowed:
        return status
    start = parse_datetime(doc.get("startsAt") or doc.get("date"))
    now = datetime.utcnow().replace(tzinfo=timezone.utc)
    if start and start < now:
        return "past"
    return "scheduled"

def normalize_url(raw: str) -> str:
    p = urlparse((raw or "").strip())
    scheme = (p.scheme or "https").lower()
    netloc = p.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    if netloc.endswith(":80") and scheme == "http":
        netloc = netloc[:-3]
    if netloc.endswith(":443") and scheme == "https":
        netloc = netloc[:-4]
    path = p.path.rstrip("/") or "/"
    cleaned_qs = []
    for k, v in parse_qsl(p.query, keep_blank_values=True):
        kl = k.lower()
        if kl.startswith(TRACKING_PREFIXES) or kl in TRACKING_KEYS:
            continue
        cleaned_qs.append((k, v))
    query = urlencode(cleaned_qs, doseq=True)
    return urlunparse((scheme, netloc, path, "", query, ""))

def normalized_or_none_for_dedupe(raw: str) -> str | None:
    n = normalize_url(raw)
    return n if urlparse(n).netloc else None


def _append_query_param(url: str | None, key: str, value: str | None) -> str | None:
    if not url or not value:
        return url
    try:
        parsed = urlparse(url)
    except Exception:
        return url
    if not parsed.netloc:
        return url
    query_items = parse_qsl(parsed.query, keep_blank_values=True)
    key_lower = key.lower()
    if any(k.lower() == key_lower for k, _ in query_items):
        return urlunparse(parsed)
    query_items.append((key, value))
    new_query = urlencode(query_items, doseq=True)
    return urlunparse(parsed._replace(query=new_query))


def append_referral_param(url: str | None, referral: str | None) -> str | None:
    """Append the referral query parameter to the URL when missing."""
    return _append_query_param(url, "ref", referral)


def append_affiliate_param(url: str | None, referral: str | None) -> str | None:
    """Append the Go-Out affiliate parameter if a referral code exists."""
    return _append_query_param(url, "aff", referral)


# --- Short-lived read cache for /api/parties ---
#
# The Render<->Atlas Mongo link moves ~140 KB/s (see CLAUDE.md), and every
# call to get_parties() ran its own full collection scan plus a separate
# settings lookup for the referral code. Under any burst of concurrent
# requests (a Vercel deploy's static generation, a handful of visitors
# landing on an uncached page at once, or just our own repeated testing) each
# one independently paid that slow round trip, and with the API's own thread
# pool this queued up badly enough to time out (2026-09-17 outage).
#
# This is a single-flight, short-TTL cache: the first request for a given
# query does the real Mongo fetch; anything else asking for the same query
# within PARTIES_CACHE_TTL_SECONDS gets the already-fetched, already-processed
# list instead of starting a second scan. `_parties_cache_lock` also means
# concurrent misses don't all hit Mongo at once — they queue briefly behind
# whichever request is already filling that entry.
#
# TTL default is deliberately short (well under the 30-minute price-scan
# cadence and every frontend page's own revalidate window) so this is a
# concurrency shock absorber, not a source of stale data.
PARTIES_CACHE_TTL_SECONDS = int(os.environ.get("PARTIES_CACHE_TTL_SECONDS", "60"))
REFERRAL_CACHE_TTL_SECONDS = int(os.environ.get("REFERRAL_CACHE_TTL_SECONDS", "60"))

_parties_cache: dict[str, dict] = {}
_parties_cache_lock = threading.Lock()
_raw_parties_lock = threading.Lock()
_events_bundle_lock = threading.Lock()
_carousels_cache: dict = {"items": None, "fetched_at": 0.0}
_carousels_cache_lock = threading.Lock()
_REFERRAL_UNSET = object()  # distinct from "fetched, and it's genuinely unset"
_referral_cache: dict = {"value": _REFERRAL_UNSET, "fetched_at": 0.0}
_referral_cache_lock = threading.Lock()


# The raw GoOut snapshot is only needed by the Listing Guard routes, which
# query it themselves. Keeping it out of the list reads matters: every byte
# here crosses the ~140 KB/s Render<->Atlas link on each cache miss.
_PARTY_LIST_PROJECTION = {"source": 0}


def _find_parties(query: dict):
    try:
        return parties_collection.find(query, _PARTY_LIST_PROJECTION)
    except TypeError:  # pragma: no cover - simple test stubs without a projection arg
        try:
            return parties_collection.find(query)
        except TypeError:  # pragma: no cover - 0-arg test stubs
            return parties_collection.find()


def _load_raw_all_parties() -> list[dict]:
    """Single-flight raw read of all parties (without `source`), shared by both
    `_fetch_parties_cached({})` and `all_events()`/`find_event_by_slug()`.
    Stored inside `_parties_cache` so every `_parties_cache.clear()` invalidates
    it atomically. Callers must copy before mutating."""
    if parties_collection is None:
        return []
    now = time.monotonic()
    cached = _parties_cache.get("__raw_all__")
    if cached and now - cached["fetched_at"] < PARTIES_CACHE_TTL_SECONDS:
        return cached["docs"]

    with _raw_parties_lock:
        cached = _parties_cache.get("__raw_all__")
        if cached and time.monotonic() - cached["fetched_at"] < PARTIES_CACHE_TTL_SECONDS:
            return cached["docs"]

        cursor = _find_parties({})
        try:
            raw_iter = cursor.sort("date", 1)
        except (AttributeError, TypeError):
            raw_iter = cursor

        docs = []
        by_id: dict[str, dict] = {}
        by_slug: dict[str, dict] = {}
        for raw in raw_iter:
            if not isinstance(raw, dict):
                continue
            doc = dict(raw)
            if "_id" in doc and doc["_id"] is not None:
                doc["_id"] = str(doc["_id"])
                by_id[doc["_id"]] = doc
            slug_val = sanitize_analytics_text(doc.get("slug"))
            if slug_val:
                by_slug.setdefault(slug_val, doc)
            docs.append(doc)

        _parties_cache["__raw_all__"] = {
            "docs": docs,
            "by_id": by_id,
            "by_slug": by_slug,
            "fetched_at": time.monotonic(),
        }
        return docs


def _public_party(party: dict) -> dict:
    """Site-facing copy: without the admin-only lock list or the party's
    commission deal (the site only gets the derived `rankScore`)."""
    return {k: v for k, v in party.items() if k not in ("source", "locks", "commission")}


# --- Site ranking (promo.rank_parties) ---
#
# Inputs that are slow to gather (sales log aggregate, sales-tracker accounts,
# per-party view/click counters) are cached far longer than the 20s parties
# cache: they move slowly, and re-reading them on every parties miss would
# bring back the slow-link pile-up of 2026-09-17. The ranking itself is pure
# and recomputed from whatever party list is being served.
RANKING_INPUTS_TTL_SECONDS = int(os.environ.get("RANKING_INPUTS_TTL_SECONDS", "600"))
_ranking_inputs_cache: dict = {"value": None, "fetched_at": 0.0}
_ranking_inputs_lock = threading.Lock()


def _party_stats_by_id() -> dict[str, dict]:
    stats: dict[str, dict] = {}
    if party_analytics_collection is None:
        return stats
    for doc in fetch_all_documents(party_analytics_collection,
                                   projection={"_id": 0, "partyId": 1, "views": 1, "redirects": 1}):
        if doc.get("partyId"):
            stats[str(doc["partyId"])] = {"views": doc.get("views") or 0, "redirects": doc.get("redirects") or 0}
    return stats


def _ranking_inputs() -> dict:
    cached = _ranking_inputs_cache["value"]
    if cached is not None and time.monotonic() - _ranking_inputs_cache["fetched_at"] < RANKING_INPUTS_TTL_SECONDS:
        return cached
    with _ranking_inputs_lock:
        cached = _ranking_inputs_cache["value"]
        if cached is not None and time.monotonic() - _ranking_inputs_cache["fetched_at"] < RANKING_INPUTS_TTL_SECONDS:
            return cached
        value = {
            "sales_by_event_id": _sales_totals_by_event_id(cutoff=None),
            "accounts_by_event_id": _accounts_by_event_id() if goout_sales_collection is not None else {},
            "stats_by_party_id": _party_stats_by_id(),
        }
        _ranking_inputs_cache.update(value=value, fetched_at=time.monotonic())
        return value


# Admin analytics responses (sales, funnel, recent sales, party index), cached
# briefly so the dashboard's burst of calls on open and its once-a-minute refresh
# don't each re-scan `parties` / `goout_sales` over the slow Atlas link. A cached
# value that depends on sales is keyed on the newest goout_sales_log row, so a
# sale logged by the fetcher shows up on the very next request, not after the TTL.
ADMIN_ANALYTICS_TTL_SECONDS = int(os.environ.get("ADMIN_ANALYTICS_TTL_SECONDS", "60"))
_admin_analytics_cache: dict[str, dict] = {}
_admin_analytics_locks: dict[str, threading.Lock] = {}
_admin_analytics_locks_guard = threading.Lock()


def _sales_log_stamp():
    """Newest goout_sales_log `recorded_at` (one indexed read), None if unknown."""
    if goout_sales_log_collection is None:
        return None
    try:
        doc = goout_sales_log_collection.find_one({}, {"recorded_at": 1}, sort=[("recorded_at", -1)])
    except Exception as exc:  # a failed stamp just means "rebuild"
        app.logger.warning(f"sales log stamp lookup failed: {exc}")
        return object()
    return (doc or {}).get("recorded_at")


def _admin_cached(key: str, build, stamp=None, ttl: float | None = None):
    """Single-flight TTL cache: concurrent misses on one key share one build."""
    ttl = ADMIN_ANALYTICS_TTL_SECONDS if ttl is None else ttl

    def fresh():
        entry = _admin_analytics_cache.get(key)
        if entry and entry["stamp"] == stamp and time.monotonic() - entry["at"] < ttl:
            return entry
        return None

    entry = fresh()
    if entry:
        return entry["value"]
    with _admin_analytics_locks_guard:
        lock = _admin_analytics_locks.setdefault(key, threading.Lock())
    with lock:
        entry = fresh()
        if entry:
            return entry["value"]
        value = build()
        _admin_analytics_cache[key] = {"value": value, "stamp": stamp, "at": time.monotonic()}
        return value


def _rank(parties: list[dict]) -> dict[str, dict]:
    return promo.rank_parties(parties, account1_referral=ACCOUNT1_REFERRAL_CODE, **_ranking_inputs())


def _attach_rank_scores(docs: list[dict]) -> None:
    """Sets `rankScore` (0-100, best party = 100) on each party; the site
    orders by it. Best effort: without it the site falls back to date order."""
    try:
        now_local = _local_now()
        # Upcoming only: a past party's lifetime sales would otherwise set the
        # "100" and squeeze every upcoming party's rankScore toward 0.
        ranking = _rank([d for d in docs if not listings.is_hidden(d) and listings.is_upcoming(d, now_local)])
    except Exception as exc:
        app.logger.warning(f"[RANKING] could not rank parties: {exc}")
        return
    for doc in docs:
        row = ranking.get(str(doc.get("_id")))
        if row:
            doc["rankScore"] = row["rankScore"]


def _fetch_parties_cached(query: dict, include_hidden: bool = False) -> list[dict]:
    """Returns fully-processed party dicts (str _id, slug, referral applied)
    for the given Mongo query, shared across requests for
    PARTIES_CACHE_TTL_SECONDS. Callers must treat the returned list and its
    dicts as read-only — they are shared across threads and requests.

    By default only listed parties, trimmed for the public site.
    include_hidden=True is for the admin and the scraper VM: every party,
    hidden/merged included, with `locks`."""
    key = json.dumps(query, sort_keys=True, default=str)
    view = "docs" if include_hidden else "public"
    now = time.monotonic()

    cached = _parties_cache.get(key)
    if cached and now - cached["fetched_at"] < PARTIES_CACHE_TTL_SECONDS:
        return cached[view]

    with _parties_cache_lock:
        # Re-check: another thread may have just filled this while we waited
        # for the lock, which is the whole point — avoid a second scan.
        cached = _parties_cache.get(key)
        if cached and time.monotonic() - cached["fetched_at"] < PARTIES_CACHE_TTL_SECONDS:
            return cached[view]

        referral = default_referral_code()
        if not query:
            source_iter = (dict(d) for d in _load_raw_all_parties())
        else:
            cursor = _find_parties(query)
            try:
                source_iter = cursor.sort("date", 1)
            except (AttributeError, TypeError):
                source_iter = cursor
        docs = []
        for party in source_iter:
            party = dict(party)
            party["_id"] = str(party["_id"])
            slug = party.get("slug") or slugify_value(party.get("name"))
            party["slug"] = slug or ""
            apply_default_referral(party, referral)
            docs.append(party)
        _attach_rank_scores(docs)

        _parties_cache[key] = {
            "docs": docs,
            "public": [_public_party(p) for p in docs if not listings.is_hidden(p)],
            "fetched_at": time.monotonic(),
        }
        return _parties_cache[key][view]


def default_referral_code() -> str | None:
    """Fetch the default referral code from the settings collection, cached
    for REFERRAL_CACHE_TTL_SECONDS (see _fetch_parties_cached's module note —
    same slow-link, same fix)."""
    if settings_collection is None:
        return None

    now = time.monotonic()
    if _referral_cache["value"] is not _REFERRAL_UNSET and now - _referral_cache["fetched_at"] < REFERRAL_CACHE_TTL_SECONDS:
        return _referral_cache["value"]

    with _referral_cache_lock:
        if _referral_cache["value"] is not _REFERRAL_UNSET and time.monotonic() - _referral_cache["fetched_at"] < REFERRAL_CACHE_TTL_SECONDS:
            return _referral_cache["value"]
        try:
            doc = settings_collection.find_one({"key": REFERRAL_KEY}) or {}
        except Exception as exc:
            app.logger.warning(f"Failed to fetch referral code: {exc}")
            fallback = _referral_cache["value"]
            return None if fallback is _REFERRAL_UNSET else fallback  # last known value beats none
        value = (doc.get("value") or "").strip() or None
        _referral_cache["value"] = value
        _referral_cache["fetched_at"] = time.monotonic()
        return value


def apply_default_referral(party: dict, referral: str | None) -> None:
    """Mutate the party dict to ensure URLs carry the referral code."""
    if not party or not referral:
        return
    for key in ("goOutUrl", "originalUrl"):
        if key in party:
            party[key] = append_referral_param(party.get(key), referral)
    if not party.get("referralCode"):
        party["referralCode"] = referral

ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_PORTS = {80, 443}

def is_url_allowed(raw: str) -> bool:
    try:
        parsed = urlparse(raw)
    except Exception:
        return False
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        return False
    if parsed.port and parsed.port not in ALLOWED_PORTS:
        return False
    host = parsed.hostname
    if not host:
        return False
    try:
        infos = socket.getaddrinfo(host, parsed.port or (80 if parsed.scheme == "http" else 443))
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_link_local or ip.is_multicast:
            return False
    return True


def json_response(payload, status: int = 200, cache_seconds: int | None = None, robots: str | None = "noindex"):
    headers = {
        "Content-Type": "application/json",
    }
    if cache_seconds is not None:
        headers["Cache-Control"] = f"public, max-age={cache_seconds}"
    if robots:
        headers["X-Robots-Tag"] = robots
    return jsonify(payload), status, headers


def text_response(body: str, content_type: str, cache_seconds: int | None = None, robots: str | None = None, status: int = 200):
    headers = {"Content-Type": content_type}
    if cache_seconds is not None:
        headers["Cache-Control"] = f"public, max-age={cache_seconds}"
    if robots:
        headers["X-Robots-Tag"] = robots
    return body, status, headers

# --- Mongo helpers ---
def ensure_index(coll: Collection, keys, name: str, **kwargs):
    info = coll.index_information()
    if name in info:
        meta = info[name]
        same_keys = meta.get("key") == list(keys)
        same_unique = bool(meta.get("unique", False)) == bool(kwargs.get("unique", False))
        same_pfe = meta.get("partialFilterExpression") == kwargs.get("partialFilterExpression")
        same_expire = meta.get("expireAfterSeconds") == kwargs.get("expireAfterSeconds")
        if same_keys and same_unique and same_pfe and same_expire:
            return
        try:
            coll.drop_index(name)
        except Exception as e:
            app.logger.warning(f"Drop index {name} failed: {e}")
    coll.create_index(list(keys), name=name, **kwargs)

# --- Mongo connection + index hygiene ---
try:
    client = MongoClient(os.environ.get("MONGODB_URI"))
    db = client["party247"]
    parties_collection: Collection = db.parties
    carousels_collection: Collection = db.carousels
    sections_collection: Collection = db.sections
    tags_collection: Collection = db.tags
    settings_collection: Collection = db.settings
    party_analytics_collection: Collection = db.partyAnalytics
    visitor_analytics_collection: Collection = db.analyticsVisitors
    analytics_collection: Collection = db.analytics

    try:
        parties_collection.update_many(
            {"$or": [{"goOutUrl": None}, {"goOutUrl": ""}]},
            {"$unset": {"goOutUrl": ""}}
        )
    except Exception as e:
        app.logger.warning(f"goOutUrl cleanup failed: {e}")

    try:
        for name, meta in parties_collection.index_information().items():
            if meta.get("unique") and meta.get("key") == [("originalUrl", 1)]:
                parties_collection.drop_index(name)
                app.logger.info(f"Dropped legacy unique index on originalUrl: {name}")
    except Exception as e:
        app.logger.warning(f"Drop originalUrl index failed: {e}")

    try:
        for name, meta in parties_collection.index_information().items():
            if meta.get("key") == [("goOutUrl", 1)]:
                parties_collection.drop_index(name)
                app.logger.info(f"Dropped legacy index on goOutUrl: {name}")
    except Exception as e:
        app.logger.warning(f"Drop goOutUrl index failed: {e}")

    ensure_index(
        parties_collection,
        [("canonicalUrl", 1)],
        name="unique_canonicalUrl",
        unique=True,
        partialFilterExpression={"canonicalUrl": {"$exists": True, "$type": "string"}}
    )
    ensure_index(
        parties_collection,
        [("goOutUrl", 1)],
        name="unique_goOutUrl",
        unique=True,
        partialFilterExpression={"goOutUrl": {"$exists": True, "$type": "string"}}
    )
    ensure_index(parties_collection, [("date", 1)], name="date_asc")
    ensure_index(parties_collection, [("slug", 1)], name="party_slug")

    ensure_index(carousels_collection, [("title", 1)], name="title_asc")
    ensure_index(carousels_collection, [("order", 1)], name="carousel_order_asc")

    ensure_index(tags_collection, [("slug", 1)], name="unique_slug", unique=True)
    ensure_index(tags_collection, [("order", 1)], name="tag_order_asc")

    ensure_index(settings_collection, [("key", 1)], name="unique_key", unique=True)
    ensure_index(party_analytics_collection, [("partyId", 1)], name="unique_party", unique=True)
    ensure_index(visitor_analytics_collection, [("sessionId", 1)], name="unique_session", unique=True)
    ensure_index(analytics_collection, [("category", 1), ("action", 1)], name="category_action")
    # The funnel / time-series builders always filter this event log by category
    # + a createdAt window; without this the "last N days" match was a full scan.
    ensure_index(analytics_collection, [("category", 1), ("createdAt", -1)], name="category_created_desc")
    # POST /api/internal/wa/rebuild-facts joins this log by waCode every 20
    # minutes (parties247_fetcher/wa_sales_watch.py) — without an index that
    # $in query would be a full collection scan on every tick.
    ensure_index(analytics_collection, [("waCode", 1)], name="wa_code", sparse=True)
    ensure_index(
        visitor_analytics_collection,
        [("createdAt", 1)],
        name="visitor_created_ttl",
        # 35 days: covers the longest range (30d) the admin analytics dashboard
        # requests from this collection, with a few days of buffer. Previously
        # 172800s (48h), which silently zeroed out the "visits" column in
        # /api/admin/analytics/detailed for any day older than 2 days.
        expireAfterSeconds=35 * 24 * 60 * 60,
    )

    # --- Go-Out scraper collections ---
    goout_sessions_collection = db.goout_sessions
    goout_pending_collection = db.goout_pending
    ensure_index(goout_sessions_collection, [("account_id", 1)], name="unique_account", unique=True)
    ensure_index(goout_pending_collection, [("goOutUrl", 1)], name="pending_goout_url")
    ensure_index(goout_pending_collection, [("status", 1)], name="pending_status")

    # Sales-tracker collections (written by goout-scraper, read-only here for
    # the admin sales-by-party join — see build_sales_by_party()).
    goout_sales_collection = db.goout_sales
    goout_sales_log_collection = db.goout_sales_log
    # Written by goout-scraper, but the admin analytics joins are the heavy
    # readers: windowed revenue sums filter the log by recorded_at, and both
    # collections are joined by go_out_id.
    ensure_index(goout_sales_log_collection, [("recorded_at", -1)], name="sales_log_recorded_desc")
    ensure_index(goout_sales_log_collection, [("go_out_id", 1)], name="sales_log_go_out_id")
    ensure_index(goout_sales_collection, [("go_out_id", 1)], name="sales_go_out_id")

    # --- Admin action audit log ---
    admin_audit_collection = db.adminAuditLog
    ensure_index(admin_audit_collection, [("createdAt", -1)], name="audit_created_desc")

    # Slug redirects left behind when a duplicate party is deleted (e.g. by
    # goout-scraper's dedupe_parties.py) — lets a dead /event/<slug> URL send
    # visitors/search engines to the surviving canonical party instead of a
    # dead link, preserving whatever SEO/traffic signal the old URL had.
    party_redirects_collection = db.party_redirects
    ensure_index(party_redirects_collection, [("fromSlug", 1)], name="unique_from_slug", unique=True)

    # --- Listing Guard (see listings.py) ---
    # listing_issues: the review queue; a resolved issue doubles as the stored
    # decision, so its fingerprint is never asked about again.
    # listing_rules: remembered answers that apply to future parties too.
    # listing_changes: append-only "what the sync changed and why", 90 days.
    listing_issues_collection = db.listing_issues
    listing_rules_collection = db.listing_rules
    listing_changes_collection = db.listing_changes
    ensure_index(listing_issues_collection, [("fingerprint", 1)], name="unique_fingerprint", unique=True)
    ensure_index(listing_issues_collection, [("status", 1), ("lastSeen", -1)], name="issue_status_seen")
    ensure_index(listing_rules_collection, [("kind", 1), ("key", 1)], name="unique_rule", unique=True)
    ensure_index(listing_changes_collection, [("at", 1)], name="change_at_ttl",
                 expireAfterSeconds=90 * 24 * 60 * 60)
    ensure_index(listing_changes_collection, [("partyId", 1), ("at", -1)], name="change_party_at")

    # --- WhatsApp engine collections ---
    # Written directly by the whatsapp-engine (VPS, Mongo access, not through
    # this API — see WHATSAPP-PROMO-PLAN.md) for waGroups/waMembers/waSettings
    # and campaign *outcome* fields on waCampaigns. This API owns campaign
    # *intent* (admin-created fields) and everything click/link related.
    wa_groups_collection = db.waGroups
    wa_members_collection = db.waMembers
    wa_templates_collection = db.waTemplates
    wa_campaigns_collection = db.waCampaigns
    wa_links_collection = db.waLinks
    wa_clicks_collection = db.waClicks
    wa_settings_collection = db.waSettings
    # Named, reusable sets of target chatIds ("Techno groups", "Youth groups") — pure
    # admin convenience, the engine never reads this collection.
    wa_group_bundles_collection = db.waGroupBundles
    # Written by the whatsapp-engine: per-group hourly activity counts and
    # reaction/reply/deletion events on our own sent messages (counts/types
    # only, never content or other members' identities — see wa_facts.py).
    wa_group_activity_collection = db.waGroupActivity
    wa_message_events_collection = db.waMessageEvents
    wa_group_events_collection = db.waGroupEvents
    # The dataset this API builds by joining the above with goout_sales_snapshots
    # (written by the fetcher — see parties247_fetcher/wa_sales_watch.py).
    wa_send_facts_collection = db.waSendFacts
    goout_sales_snapshots_collection = db.goout_sales_snapshots

    ensure_index(wa_groups_collection, [("chatId", 1)], name="unique_chat_id", unique=True)
    ensure_index(wa_members_collection, [("memberHash", 1)], name="unique_member_hash", unique=True)
    ensure_index(wa_members_collection, [("groups", 1)], name="member_groups")
    ensure_index(wa_templates_collection, [("name", 1)], name="template_name")
    ensure_index(wa_group_bundles_collection, [("name", 1)], name="bundle_name")
    ensure_index(wa_campaigns_collection, [("status", 1), ("scheduledFor", 1)], name="campaign_status_scheduled")
    ensure_index(wa_campaigns_collection, [("partyId", 1)], name="campaign_party")
    ensure_index(wa_links_collection, [("code", 1)], name="unique_link_code", unique=True)
    ensure_index(wa_clicks_collection, [("code", 1), ("at", 1)], name="click_code_at")
    ensure_index(wa_clicks_collection, [("campaignId", 1)], name="click_campaign")
    ensure_index(wa_settings_collection, [("key", 1)], name="unique_setting_key", unique=True)
    ensure_index(wa_group_activity_collection, [("chatId", 1), ("hourStart", 1)], name="activity_chat_hour")
    ensure_index(wa_message_events_collection, [("waMsgId", 1), ("chatId", 1)], name="msgevent_msg_chat")
    ensure_index(wa_send_facts_collection, [("campaignId", 1), ("chatId", 1)], name="unique_send_fact", unique=True)
    ensure_index(goout_sales_snapshots_collection, [("go_out_id", 1), ("at", 1)], name="snapshot_event_at")

    app.logger.info("Connected to MongoDB and ensured indexes.")
except Exception as e:
    app.logger.error(f"Error connecting to MongoDB Atlas: {e}")
    parties_collection = None
    carousels_collection = None
    sections_collection = None
    tags_collection = None
    settings_collection = None
    party_analytics_collection = None
    visitor_analytics_collection = None
    analytics_collection = None
    goout_sessions_collection = None
    goout_pending_collection = None
    goout_sales_collection = None
    goout_sales_log_collection = None
    admin_audit_collection = None
    party_redirects_collection = None
    listing_issues_collection = None
    listing_rules_collection = None
    listing_changes_collection = None
    wa_groups_collection = None
    wa_members_collection = None
    wa_templates_collection = None
    wa_campaigns_collection = None
    wa_links_collection = None
    wa_clicks_collection = None
    wa_settings_collection = None
    wa_group_bundles_collection = None
    wa_group_activity_collection = None
    wa_message_events_collection = None
    wa_group_events_collection = None
    wa_send_facts_collection = None
    goout_sales_snapshots_collection = None


def record_setting_hit(key: str, extra: dict | None = None):
    if settings_collection is None:
        return
    payload = {"key": key, "lastHit": datetime.utcnow()}
    if extra:
        payload.update(extra)
    try:
        settings_collection.update_one({"key": key}, {"$set": payload}, upsert=True)
    except Exception as exc:  # pragma: no cover - best effort only
        app.logger.warning(f"Failed to persist analytics hit {key}: {exc}")


ANALYTICS_TEXT_LIMIT = 256


def sanitize_analytics_text(value: str | None) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:ANALYTICS_TEXT_LIMIT]


def extract_client_ip(flask_request) -> str | None:
    candidates = [
        flask_request.headers.get("X-Forwarded-For"),
        flask_request.headers.get("CF-Connecting-IP"),
        flask_request.headers.get("X-Real-IP"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        ip = candidate.split(",")[0].strip()
        if ip:
            return ip
    return getattr(flask_request, "remote_addr", None)


def record_admin_action(action: str, target_type: str | None = None, target_id: str | None = None, details: dict | None = None):
    """Best-effort admin audit log write. Never raises — a logging failure must not block the mutation it describes.

    Note: admin auth is a single shared password (see `protect`), so there is no
    per-admin identity to record here — only the calling IP/User-Agent.
    """
    if admin_audit_collection is None:
        return
    try:
        entry = {
            "action": action,
            "targetType": target_type,
            "targetId": target_id,
            "ip": extract_client_ip(request),
            "userAgent": sanitize_analytics_text(request.headers.get("User-Agent")),
            "createdAt": datetime.now(timezone.utc),
        }
        if details:
            entry["details"] = details
        admin_audit_collection.insert_one(entry)
    except Exception as exc:  # pragma: no cover - best effort only
        app.logger.warning(f"Failed to record admin audit entry for {action}: {exc}")


def is_party_live(party: dict, now: datetime | None = None) -> bool:
    """Return True when the party occurs within the live window."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=1)
    for key in ("date", "startsAt", "endsAt"):
        value = party.get(key)
        dt = parse_datetime(value)
        if dt:
            return dt >= cutoff
    return True


def fetch_all_documents(coll: Collection | None, projection: dict | None = None) -> list[dict]:
    """
    Read a whole collection. Pass `projection` whenever only a few fields are
    needed — the admin analytics endpoints used to pull every party (description,
    images, tags...) and every goout_sales doc (full endOne blobs incl. buyer
    lists) two or three times per request, which is where most of their multi-
    second latency came from.
    """
    if coll is None:
        return []
    try:
        cursor = coll.find({}, projection) if projection else coll.find({})
    except TypeError:  # pragma: no cover - compatibility with simple stubs
        cursor = coll.find()
    except Exception as exc:  # pragma: no cover - defensive; surfaced to caller
        app.logger.error(f"Failed to read documents from collection: {exc}")
        raise
    if cursor is None:
        return []
    if isinstance(cursor, list):
        return list(cursor)
    try:
        return list(cursor)
    except TypeError:  # pragma: no cover - fallback for cursors missing __iter__
        return []


def find_party_for_analytics(party_id: str | None, party_slug: str | None) -> dict | None:
    if parties_collection is None:
        return None
    # Fast path: serve from the warm in-process raw cache with zero Atlas round-trips.
    raw_cached = _parties_cache.get("__raw_all__")
    if raw_cached and time.monotonic() - raw_cached["fetched_at"] < PARTIES_CACHE_TTL_SECONDS:
        if party_id and str(party_id) in raw_cached["by_id"]:
            return raw_cached["by_id"][str(party_id)]
        clean_slug = sanitize_analytics_text(party_slug)
        if clean_slug and clean_slug in raw_cached["by_slug"]:
            return raw_cached["by_slug"][clean_slug]

    queries = []
    if party_id:
        try:
            queries.append({"_id": ObjectId(party_id)})
        except Exception:
            pass
        queries.append({"_id": party_id})
    if party_slug:
        queries.append({"slug": party_slug})
    seen: set[tuple] = set()
    for query in queries:
        key = tuple(sorted(query.items()))
        if key in seen:
            continue
        seen.add(key)
        try:
            doc = parties_collection.find_one(query, _PARTY_LIST_PROJECTION)
        except TypeError:  # pragma: no cover - 1-arg test stubs
            try:
                doc = parties_collection.find_one(query)
            except Exception:
                doc = None
        except Exception as exc:
            app.logger.warning(f"Failed to lookup party for analytics: {exc}")
            doc = None
        if doc:
            return doc
    if not queries:
        return None
    # Projected, single-flight cached fallback (never pull `source` across the wire).
    clean_slug = sanitize_analytics_text(party_slug)
    for doc in _load_raw_all_parties():
        identifier = doc.get("_id")
        if party_id and identifier is not None and str(identifier) == party_id:
            return doc
        if clean_slug and sanitize_analytics_text(doc.get("slug")) == clean_slug:
            return doc
    return None


# Fields build_analytics_summary reads. Without these it pulled every full party
# document (descriptions, images...) over the slow Render<->Atlas link: ~20s per call.
_SUMMARY_PARTY_PROJECTION = {"name": 1, "slug": 1, "date": 1, "startsAt": 1, "endsAt": 1}
_SUMMARY_VISITOR_PROJECTION = {
    "createdAt": 1, "trafficSource": 1, "referer": 1, "utm": 1, "deviceType": 1, "userAgent": 1,
}

def build_analytics_summary(window_hours: int = 24) -> dict:
    if (
        party_analytics_collection is None
        or visitor_analytics_collection is None
        or parties_collection is None
    ):
        raise RuntimeError("Analytics datastore unavailable")

    now = datetime.now(timezone.utc)
    visitor_cutoff = now - timedelta(hours=window_hours)

    try:
        try:
            visitor_docs = list(visitor_analytics_collection.find(
                {"createdAt": {"$gte": visitor_cutoff}}, _SUMMARY_VISITOR_PROJECTION
            ))
        except TypeError:  # pragma: no cover - compatibility with tests
            visitor_docs = list(visitor_analytics_collection.find())
    except Exception as exc:
        app.logger.error(f"Failed to read visitor analytics: {exc}")
        raise

    unique_visitors = 0
    for doc in visitor_docs:
        created_at = parse_datetime(doc.get("createdAt"))
        if created_at and created_at >= visitor_cutoff:
            unique_visitors += 1

    try:
        analytics_docs = fetch_all_documents(party_analytics_collection)
    except Exception:
        raise

    metrics_by_party: dict[str, dict] = {}
    for doc in analytics_docs:
        identifier = doc.get("partyId")
        if identifier is None:
            continue
        metrics_by_party[str(identifier)] = doc

    live_parties: list[dict] = []
    live_ids: set[str] = set()
    for party in fetch_all_documents(parties_collection, projection=_SUMMARY_PARTY_PROJECTION):
        if not isinstance(party, dict):
            continue
        party_identifier = party.get("_id")
        if party_identifier is None:
            continue
        party_id = str(party_identifier)
        if not is_party_live(party, now=now):
            if party_id in metrics_by_party:
                try:
                    party_analytics_collection.delete_one({"partyId": party_id})
                except Exception:  # pragma: no cover - best effort cleanup
                    pass
            continue
        live_ids.add(party_id)
        metrics = metrics_by_party.get(party_id, {})
        live_parties.append(
            {
                "partyId": party_id,
                "slug": sanitize_analytics_text(party.get("slug")),
                "name": sanitize_analytics_text(party.get("name")),
                "date": isoformat_or_none(party.get("date") or party.get("startsAt")),
                "views": int(metrics.get("views", 0) or 0),
                "redirects": int(metrics.get("redirects", 0) or 0),
            }
        )

    for doc in analytics_docs:
        identifier = doc.get("partyId")
        if identifier is None:
            continue
        party_id = str(identifier)
        if party_id in live_ids:
            continue
        try:
            party_analytics_collection.delete_one({"partyId": party_id})
        except Exception:  # pragma: no cover - best effort cleanup
            pass

    live_parties.sort(
        key=lambda item: (
            item.get("date") or "",
            item.get("name") or "",
            item.get("partyId"),
        )
    )

    # --- Traffic source breakdown ---
    source_counts = {}
    device_counts = {}
    for doc in visitor_docs:
        created_at = parse_datetime(doc.get("createdAt"))
        if not (created_at and created_at >= visitor_cutoff):
            continue
        source = doc.get("trafficSource") or _parse_referrer_source(doc.get("referer"), (doc.get("utm") or {}).get("source"))
        source_counts[source] = source_counts.get(source, 0) + 1
        device = doc.get("deviceType") or _parse_device_type(doc.get("userAgent"))
        device_counts[device] = device_counts.get(device, 0) + 1

    def to_breakdown_list(d):
        total = sum(d.values()) or 1
        items = sorted(d.items(), key=lambda x: x[1], reverse=True)
        return [{"label": k, "count": v, "percent": round(v / total * 100, 1)} for k, v in items]

    summary = {
        "generatedAt": now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "uniqueVisitors24h": int(unique_visitors),
        "parties": live_parties,
        "trafficSources": to_breakdown_list(source_counts),
        "devices": to_breakdown_list(device_counts),
    }
    return summary


# The only party fields the analytics joins ever read. Keeping this a projection
# (instead of full documents) is the single biggest win for /api/admin/analytics/*.
_PARTY_INDEX_PROJECTION = {"name": 1, "slug": 1, "date": 1, "startsAt": 1, "goOutEventId": 1}

# goout_sales fields the funnel / sales-by-party joins read. `endone_stats` holds
# the raw endOne responses (incl. full buyer lists) — never load it whole here.
_SALES_FUNNEL_PROJECTION = {
    "go_out_id": 1, "account_id": 1, "views": 1, "real_own_revenue": 1,
    "endone_stats.views.Views": 1,
}
_SALES_BY_PARTY_PROJECTION = {
    "go_out_id": 1, "account_id": 1, "event_name": 1, "confirmed_count": 1,
    "pending_count": 1, "views": 1, "real_total_revenue": 1, "real_own_revenue": 1,
    "endone_stats.sales_per_date.dates": 1, "endone_stats.last_accepted.users": 1,
}


def _load_party_index() -> tuple[dict[str, dict], dict[str, dict]]:
    """
    One projected pass over `parties` -> (parties_by_id, party_by_goout_event_id).
    Both analytics builders need both views; loading once instead of twice halves
    the Atlas round-trips for the funnel endpoint. Cached for the admin TTL:
    sales, funnel, attribution and the recent-sales feed all read it. Callers
    must treat the result as read-only.
    """
    return _admin_cached("party_index", _build_party_index)


def _build_party_index() -> tuple[dict[str, dict], dict[str, dict]]:
    parties_by_id: dict[str, dict] = {}
    party_by_event_id: dict[str, dict] = {}
    for party in fetch_all_documents(parties_collection, projection=_PARTY_INDEX_PROJECTION):
        party_identifier = party.get("_id")
        if party_identifier is None:
            continue
        pid = str(party_identifier)
        parties_by_id[pid] = party
        event_id = party.get("goOutEventId")
        if event_id:
            party_by_event_id[str(event_id)] = {
                "partyId": pid,
                "partyName": sanitize_analytics_text(party.get("name")),
                "partySlug": sanitize_analytics_text(party.get("slug")),
                "partyDate": isoformat_or_none(party.get("date") or party.get("startsAt")),
            }
    return parties_by_id, party_by_event_id


def _party_by_goout_event_id() -> dict[str, dict]:
    return _load_party_index()[1]


def _sales_totals_by_event_id(cutoff: datetime | None = None) -> dict[str, dict]:
    """
    Sum goout_sales_log revenue/tickets per go_out_id, optionally restricted to
    entries recorded on/after `cutoff`. Pass cutoff=None for lifetime totals.
    """
    totals: dict[str, dict] = {}
    if goout_sales_log_collection is None:
        return totals
    match_stage = {"recorded_at": {"$gte": cutoff}} if cutoff is not None else {}
    pipeline = []
    if match_stage:
        pipeline.append({"$match": match_stage})
    pipeline.append({"$group": {
        "_id": "$go_out_id",
        "totalRevenue": {"$sum": "$revenue_earned"},
        "totalTicketsSold": {"$sum": "$delta_confirmed"},
    }})
    for doc in goout_sales_log_collection.aggregate(pipeline):
        totals[str(doc["_id"])] = {
            "totalRevenue": doc.get("totalRevenue") or 0.0,
            "totalTicketsSold": doc.get("totalTicketsSold") or 0,
        }
    return totals


def build_sales_by_party() -> list[dict]:
    """
    Join the sales-tracker's goout_sales / goout_sales_log (written by
    goout-scraper, keyed by GoOut's numeric EventSerial) onto parties by
    goOutEventId, so real ticket sales can be matched to click/view analytics
    per party. Ticket/revenue numbers are business-sensitive, so this backs
    an authenticated endpoint only — never the public analytics summary.

    Carries the party's own name/slug/date directly (not just its id) —
    `build_analytics_summary()`'s "live parties" list drops any party whose
    date has passed, but ticket sales keep trickling in for days around and
    after an event's date, so most real sales data is for parties that list
    would already have excluded. Callers must not assume every row here also
    appears in `/api/admin/analytics/summary`.
    """
    if goout_sales_collection is None or parties_collection is None:
        raise RuntimeError("Sales datastore unavailable")

    party_by_event_id = _party_by_goout_event_id()
    lifetime_by_event_id = _sales_totals_by_event_id(cutoff=None)

    results = []
    for doc in fetch_all_documents(goout_sales_collection, projection=_SALES_BY_PARTY_PROJECTION):
        go_out_id = doc.get("go_out_id")
        if not go_out_id:
            continue
        go_out_id = str(go_out_id)
        lifetime = lifetime_by_event_id.get(go_out_id, {})
        party = party_by_event_id.get(go_out_id, {})

        # Real per-event data from www.go-out.co/endOne/* (via cf-relay), written by
        # scraper.py::_fetch_endone_stats — separate from confirmed_count/totalRevenue
        # above, which come from the myEvents API + our own sale-delta bookkeeping.
        # See goout-scraper/cf-relay/README.md. Optional: None/[] when a given event
        # hasn't had a successful endOne scrape yet.
        endone = doc.get("endone_stats") or {}
        sales_per_date = ((endone.get("sales_per_date") or {}).get("dates")) or {}
        last_accepted = (endone.get("last_accepted") or {}).get("users") or []

        results.append({
            "goOutEventId": go_out_id,
            "accountId": doc.get("account_id"),
            "partyId": party.get("partyId"),
            "partyName": party.get("partyName"),
            "partySlug": party.get("partySlug"),
            "partyDate": party.get("partyDate"),
            "eventName": sanitize_analytics_text(doc.get("event_name")),
            "confirmedTickets": int(doc.get("confirmed_count") or 0),
            "pendingTickets": int(doc.get("pending_count") or 0),
            # totalRevenue is OUR calculated revenue (account1: flat ₪15/ticket,
            # account2: 6% of gross event revenue) via sales_tracker.py's
            # _calc_revenue — not GoOut's own revenue figures. See realOwnRevenue
            # below for GoOut's raw (informational) gross numbers.
            "totalRevenue": lifetime.get("totalRevenue", 0.0),
            "totalTicketsSold": lifetime.get("totalTicketsSold", doc.get("confirmed_count") or 0),
            "realViews": doc.get("views"),
            "realTotalRevenue": doc.get("real_total_revenue"),
            "realOwnRevenue": doc.get("real_own_revenue"),
            "realSalesPerDate": sales_per_date,
            "realBuyerCount": len(last_accepted),
        })
    return results


def build_party_funnel(days: int = 30, real_month: str | None = None) -> dict:
    """
    Full conversion funnel — page views → GoOut redirect clicks → confirmed
    GoOut purchases — both per party and site-wide.

    Views/redirects are aggregated fresh from the raw `analytics` event log,
    not the `partyAnalytics` rollup that `build_analytics_summary()` uses:
    that rollup is *deleted* the moment a party's date passes, which would
    silently zero out the funnel for exactly the past events real GoOut
    sales data is richest for (sales keep arriving for days around and after
    an event — see build_sales_by_party()'s docstring).
    """
    if analytics_collection is None or parties_collection is None:
        raise RuntimeError("Analytics datastore unavailable")

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)

    views_by_party: dict[str, int] = {}
    redirects_by_party: dict[str, int] = {}
    try:
        pipeline = [
            {"$match": {"category": "party", "createdAt": {"$gte": cutoff}}},
            {"$group": {"_id": {"partyId": "$partyId", "action": "$action"}, "count": {"$sum": 1}}},
        ]
        for doc in analytics_collection.aggregate(pipeline):
            party_id = (doc.get("_id") or {}).get("partyId")
            if not party_id:
                continue
            party_id = str(party_id)
            action = (doc.get("_id") or {}).get("action")
            count = int(doc.get("count") or 0)
            if action == "redirect":
                redirects_by_party[party_id] = redirects_by_party.get(party_id, 0) + count
            else:
                views_by_party[party_id] = views_by_party.get(party_id, 0) + count
    except Exception as exc:
        app.logger.error(f"Failed to aggregate party funnel views/redirects: {exc}")
        raise

    # Windowed (not lifetime) sales — `days`-scoped, same as views/redirects above.
    # build_sales_by_party() returns all-time totals; using it here would mislabel
    # every event's entire history as having happened "in the last N days".
    tickets_by_party: dict[str, int] = {}
    revenue_by_party: dict[str, float] = {}
    parties_by_id, party_by_event_id = _load_party_index()
    windowed_by_event_id = _sales_totals_by_event_id(cutoff=cutoff)
    for go_out_id, totals in windowed_by_event_id.items():
        party = party_by_event_id.get(go_out_id)
        if not party:
            continue
        pid = party["partyId"]
        tickets_by_party[pid] = tickets_by_party.get(pid, 0) + int(totals.get("totalTicketsSold") or 0)
        revenue_by_party[pid] = revenue_by_party.get(pid, 0.0) + float(totals.get("totalRevenue") or 0.0)

    # Real GoOut per-event stats (views/revenue via cf-relay's endOne scraping —
    # see goout-scraper/cf-relay/README.md). This is a *current snapshot* per event
    # (GoOut's own lifetime view/revenue counter), not something that can be
    # windowed by `days` the way our own analytics/ticket deltas are — so it's
    # joined in separately rather than folded into the windowed dicts above.
    # Critically, party_ids below must include partyIds that ONLY have real GoOut
    # data (zero site-side views/redirects/ticket-deltas in this window) — otherwise
    # those rows never appear in `by_party` at all, no matter what columns the
    # frontend adds.
    real_views_by_party: dict[str, int] = {}
    real_revenue_by_party: dict[str, float] = {}
    # Every account that has a goout_sales doc for this party — a plain single
    # accountId here would have to arbitrarily pick one when the same event is
    # tracked by both accounts (confirmed to happen: ~50 events tracked by both
    # account1 and account2), which previously caused a party to show account1's
    # badge while its actual revenue came entirely from account2's ticket sales.
    # See goout-scraper's sales_tracker.py _reconcile_dual_account_referrals for
    # the companion fix that keeps the *site's* referral on account1 in this case.
    accounts_by_party: dict[str, set[str]] = {}
    # GoOut's views/revenue counters are a *current cumulative snapshot* per event,
    # not a windowed delta -- there is no way to ask "how many views did this event
    # get in July" the way we can for our own site analytics. What we CAN do is
    # filter *which events* contribute, by the event's own date (party.date), so
    # "real revenue in August" means "real revenue from parties that happened in
    # August" -- not a trailing N-day window from now like `days` above.
    real_months_available: set[str] = set()
    if goout_sales_collection is not None:
        for doc in fetch_all_documents(goout_sales_collection, projection=_SALES_FUNNEL_PROJECTION):
            go_out_id = doc.get("go_out_id")
            if not go_out_id:
                continue
            party = party_by_event_id.get(str(go_out_id))
            if not party:
                continue
            pid = party["partyId"]
            if doc.get("account_id"):
                accounts_by_party.setdefault(pid, set()).add(doc["account_id"])
            party_date = party.get("partyDate")
            party_month = party_date[:7] if party_date else None
            if party_month:
                real_months_available.add(party_month)
            if real_month and real_month != "all" and party_month != real_month:
                continue
            endone = doc.get("endone_stats") or {}
            views = doc.get("views")
            if views is None:
                views = (endone.get("views") or {}).get("Views")
            if views is not None:
                real_views_by_party[pid] = real_views_by_party.get(pid, 0) + int(views)
            # GoOut's `total_revenue` field is always 0 for these accounts (confirmed
            # against live data — likely requires an organizer-level role we don't have).
            # `own_revenue` is the real, non-zero figure and lines up with confirmed
            # ticket counts (e.g. 8 tickets -> ₪910), so that's what we use.
            revenue = doc.get("real_own_revenue")
            if revenue is not None:
                real_revenue_by_party[pid] = real_revenue_by_party.get(pid, 0.0) + float(revenue)

    party_ids = (
        set(views_by_party) | set(redirects_by_party) | set(tickets_by_party)
        | set(real_views_by_party) | set(real_revenue_by_party)
    )
    by_party = []
    for party_id in party_ids:
        party_doc = parties_by_id.get(party_id)
        if party_doc is None:
            # Analytics/sales data referencing a party that no longer exists in the
            # catalog (deleted party, stale partyId) -- can't have a name/slug/link,
            # since there's no real party behind it. Confirmed 2026-08-07: showing
            # these as rows with blank name/slug/account produced "data with no
            # name" holes in the dashboard/CSV export that looked like a bug in the
            # merge itself rather than orphaned analytics for a deleted party.
            continue
        views = views_by_party.get(party_id, 0)
        redirects = redirects_by_party.get(party_id, 0)
        purchases = tickets_by_party.get(party_id, 0)
        party_accounts = sorted(accounts_by_party.get(party_id, set()))
        by_party.append({
            "partyId": party_id,
            "accountIds": party_accounts,
            # Back-compat single-value field for existing consumers (SEO routine,
            # older frontend builds) -- None when tracked by more than one account,
            # since picking one there would silently hide the ambiguity again.
            "accountId": party_accounts[0] if len(party_accounts) == 1 else None,
            "name": sanitize_analytics_text(party_doc.get("name")) if party_doc else None,
            "slug": sanitize_analytics_text(party_doc.get("slug")) if party_doc else None,
            "date": isoformat_or_none(party_doc.get("date") or party_doc.get("startsAt")) if party_doc else None,
            "views": views,
            "redirects": redirects,
            "purchases": purchases,
            "revenue": revenue_by_party.get(party_id, 0.0),
            "viewToRedirectRate": round(redirects / views * 100, 1) if views else None,
            "redirectToPurchaseRate": round(purchases / redirects * 100, 1) if redirects else None,
            "realGoOutViews": real_views_by_party.get(party_id),
            "realGoOutRevenue": real_revenue_by_party.get(party_id),
        })
    by_party.sort(key=lambda p: (p["views"], p["redirects"], p["purchases"]), reverse=True)

    total_views = sum(views_by_party.values())
    total_redirects = sum(redirects_by_party.values())
    total_purchases = sum(tickets_by_party.values())
    total_revenue = sum(revenue_by_party.values())
    total_real_goout_views = sum(real_views_by_party.values())
    total_real_goout_revenue = sum(real_revenue_by_party.values())

    site_wide = {
        "views": total_views,
        "redirects": total_redirects,
        "purchases": total_purchases,
        "revenue": total_revenue,
        "viewToRedirectRate": round(total_redirects / total_views * 100, 1) if total_views else None,
        "redirectToPurchaseRate": round(total_purchases / total_redirects * 100, 1) if total_redirects else None,
        "windowDays": days,
        # Filtered by the event's own date (party.date), not windowed by `days`
        # like the fields above — see comment where real_month is applied.
        "realGoOutViews": total_real_goout_views,
        "realGoOutRevenue": total_real_goout_revenue,
        "realMonth": real_month if real_month else "all",
    }

    return {
        "siteWide": site_wide,
        "byParty": by_party,
        "realMonthsAvailable": sorted(real_months_available),
    }


_TIME_SERIES_VISITOR_PROJECTION = {"_id": 0, "createdAt": 1, "sessionId": 1}
_TIME_SERIES_EVENT_PROJECTION = {"_id": 0, "createdAt": 1, "action": 1, "partyId": 1, "label": 1}


def _time_series_target_ids(party_slug: str | None) -> set[str]:
    """IDs/slugs an optional party filter matches (input may be either)."""
    target_ids: set[str] = set()
    if party_slug:
        # User input might be an ID or a Slug. We accept both by resolving loosely.
        # We also look up the party to get its canonical ID and Slug to be safe.
        p = find_party_for_analytics(party_slug, party_slug)
        if p:
            if p.get("_id"):
                target_ids.add(str(p["_id"]))
            if p.get("slug"):
                target_ids.add(p.get("slug"))
        # Also add the raw input just in case analytics were logged with raw input before resolution
        target_ids.add(party_slug)
    return target_ids


def _time_series_via_aggregation(start: datetime, end: datetime, interval: str,
                                 target_ids: set[str]) -> list[dict]:
    """
    Same buckets as the Python loop in build_time_series_analytics, but counted
    inside Mongo. Pulling every raw view/click over the ~140 KB/s Atlas link made
    the admin chart's 30-day, month and all-time ranges time out, and the admin
    then kept showing an old cached series with empty recent days.
    """
    fmt = "%Y-%m-%dT%H:00:00Z" if interval == "hour" else "%Y-%m-%d"
    bucket = {"$dateToString": {"format": fmt, "date": "$createdAt"}}  # UTC, like the Python path
    window = {"$gte": start, "$lte": end}

    buckets: dict[str, dict] = {}

    def row(key: str) -> dict:
        return buckets.setdefault(key, {"timestamp": key, "visits": 0, "partyViews": 0, "purchases": 0})

    try:
        # One visitor doc per session (sessionId is unique), so a count is the
        # number of distinct sessions that started in the bucket.
        for doc in visitor_analytics_collection.aggregate([
            {"$match": {"createdAt": window}},
            {"$group": {"_id": bucket, "visits": {"$sum": 1}}},
        ]):
            if doc.get("_id"):
                row(doc["_id"])["visits"] = int(doc.get("visits") or 0)
    except Exception as exc:
        app.logger.error(f"Failed to aggregate visitor analytics: {exc}")
        raise

    event_match: dict = {"createdAt": window, "category": "party", "action": {"$in": ["view", "redirect"]}}
    if target_ids:
        ids = sorted(target_ids)
        event_match["$or"] = [{"partyId": {"$in": ids}}, {"label": {"$in": ids}}]
    try:
        for doc in analytics_collection.aggregate([
            {"$match": event_match},
            {"$group": {"_id": {"b": bucket, "a": "$action"}, "n": {"$sum": 1}}},
        ]):
            key = (doc.get("_id") or {}).get("b")
            if not key:
                continue
            field = "purchases" if doc["_id"].get("a") == "redirect" else "partyViews"
            row(key)[field] += int(doc.get("n") or 0)
    except Exception as exc:
        app.logger.error(f"Failed to aggregate analytics events: {exc}")
        raise

    return sorted(buckets.values(), key=lambda r: r["timestamp"])


def build_time_series_analytics(start: datetime, end: datetime, interval: str = "day", party_slug: str | None = None) -> list[dict]:
    """
    Build time-series analytics for visits, party views, and purchases.
    
    Args:
        start: Start datetime (timezone-aware)
        end: End datetime (timezone-aware)
        interval: Aggregation granularity ("hour" or "day")
        party_slug: Optional party slug to filter metrics
    
    Returns:
        List of time buckets with metrics
    """
    if visitor_analytics_collection is None or analytics_collection is None:
        raise RuntimeError("Analytics datastore unavailable")

    if hasattr(analytics_collection, "aggregate") and hasattr(visitor_analytics_collection, "aggregate"):
        return _time_series_via_aggregation(start, end, interval, _time_series_target_ids(party_slug))

    # Query visitor analytics for unique sessions (Visits)
    visitor_query = {"createdAt": {"$gte": start, "$lte": end}}
    try:
        # Only the bucket timestamp and session are read; full visitor docs
        # (UA, referer, geo...) made the admin's 7d hourly call take seconds.
        visitor_docs = list(visitor_analytics_collection.find(visitor_query, _TIME_SERIES_VISITOR_PROJECTION))
    except Exception as exc:
        app.logger.error(f"Failed to read visitor analytics: {exc}")
        raise

    # Query analytics events for party views and purchases
    # We look for category="party" and action IN ["view", "redirect"]
    party_event_query = {
        "createdAt": {"$gte": start, "$lte": end},
        "category": "party",
        "action": {"$in": ["view", "redirect"]}
    }
    
    try:
        party_events = list(analytics_collection.find(party_event_query, _TIME_SERIES_EVENT_PROJECTION))
    except Exception as exc:
        app.logger.error(f"Failed to read analytics events: {exc}")
        raise

    target_ids = _time_series_target_ids(party_slug)

    buckets = {}
    
    # helper to get bucket key
    def get_key(dt):
        if interval == "hour":
            return dt.strftime("%Y-%m-%dT%H:00:00Z")
        return dt.strftime("%Y-%m-%d")

    # 1. Process visits
    for doc in visitor_docs:
        created_at = parse_datetime(doc.get("createdAt"))
        if not created_at:
            continue
        key = get_key(created_at)
        
        if key not in buckets:
            buckets[key] = {
                "timestamp": key,
                "visits": set(),
                "partyViews": 0,
                "purchases": 0
            }
        
        session_id = doc.get("sessionId")
        if session_id:
            buckets[key]["visits"].add(session_id)
            
    # 2. Process party events
    for doc in party_events:
        # Filter if needed
        if target_ids:
            # Match either partyId or label (slug)
            doc_id = doc.get("partyId")
            doc_label = doc.get("label")
            matched = False
            if doc_id and str(doc_id) in target_ids:
                matched = True
            elif doc_label and doc_label in target_ids:
                matched = True
            
            if not matched:
                continue
        
        created_at = parse_datetime(doc.get("createdAt"))
        if not created_at:
            continue
            
        key = get_key(created_at)
        if key not in buckets:
            buckets[key] = {
                "timestamp": key,
                "visits": set(),
                "partyViews": 0,
                "purchases": 0
            }
            
        action = doc.get("action")
        if action == "view":
            buckets[key]["partyViews"] += 1
        elif action == "redirect":
            buckets[key]["purchases"] += 1

    # Convert sets to counts
    results = []
    for key, data in buckets.items():
        data["visits"] = len(data["visits"])
        results.append(data)
        
    results.sort(key=lambda x: x["timestamp"])
    return results


def _event_slug_candidates(doc: dict, normalized: dict) -> set[str]:
    candidates = {(normalized.get("slug") or "").casefold()}
    slug_source = doc.get("name") or doc.get("title")
    if isinstance(slug_source, dict):
        slug_source = slug_source.get("en") or slug_source.get("he")
    fallback_slug = slugify_value(slug_source) if slug_source else ""
    if fallback_slug:
        candidates.add(fallback_slug.casefold())
    slug_override = doc.get("slugOverride")
    if slug_override:
        candidates.add(str(slug_override).casefold())
    explicit_slug = doc.get("slug") or doc.get("slug_en") or doc.get("slug_he")
    if isinstance(explicit_slug, dict):
        explicit_slug = explicit_slug.get("en") or explicit_slug.get("he")
    if explicit_slug:
        candidates.add(str(explicit_slug).casefold())
    candidates.discard("")
    return candidates


def _slug_candidate_priority(cand: str, normalized: dict, doc: dict) -> tuple:
    """Lower tuple wins when two events share a legacy slug:
    1. Exact stored `slugOverride`/`slug` match beats a derived title fallback.
    2. Live/upcoming (`status != 'past'`) beats past — prevents a passed week's
       event from 308-redirecting an active sibling with the same month slug.
    3. Nearest upcoming first; among past-only matches, most recent past first.
    """
    explicit = str(doc.get("slugOverride") or doc.get("slug") or "").casefold()
    exact_rank = 0 if explicit == cand else 1
    is_past = normalized.get("status") == "past"
    past_rank = 1 if is_past else 0
    dt = parse_datetime(normalized.get("startsAt") or doc.get("date") or doc.get("startsAt"))
    ts = dt.timestamp() if dt else (0.0 if is_past else float("inf"))
    time_rank = -ts if is_past else ts
    return (exact_rank, past_rank, time_rank)


def _store_best_slug_match(
    index: dict[str, tuple[dict, dict]],
    priorities: dict[str, tuple],
    cand: str,
    normalized: dict,
    doc: dict,
) -> None:
    prio = _slug_candidate_priority(cand, normalized, doc)
    prev = priorities.get(cand)
    if prev is None or prio < prev:
        index[cand] = (normalized, doc)
        priorities[cand] = prio


def _get_events_bundle() -> dict:
    """Single-flight, TTL-cached event normalization + O(1) slug index shared by
    `all_events()`, `serialize_events()`, `find_event_by_slug()` and sitemaps/feeds.
    Stored under `_parties_cache['__events__']` so any `_parties_cache.clear()`
    invalidates it immediately alongside `/api/parties`."""
    now = time.monotonic()
    cached = _parties_cache.get("__events__")
    if cached and now - cached["fetched_at"] < PARTIES_CACHE_TTL_SECONDS:
        return cached

    with _events_bundle_lock:
        cached = _parties_cache.get("__events__")
        if cached and time.monotonic() - cached["fetched_at"] < PARTIES_CACHE_TTL_SECONDS:
            return cached

        all_docs = _load_raw_all_parties()
        public_docs: list[dict] = []
        serialized_all: list[dict] = []
        by_slug_public: dict[str, tuple[dict, dict]] = {}
        by_slug_unlisted: dict[str, tuple[dict, dict]] = {}
        prio_public: dict[str, tuple] = {}
        prio_unlisted: dict[str, tuple] = {}

        for doc in all_docs:
            is_hidden = listings.is_hidden(doc)
            is_merged = doc.get("listingStatus") == "merged"
            if not is_hidden:
                public_docs.append(doc)
            if is_merged:
                continue
            normalized = normalize_event(doc)
            if not is_hidden:
                serialized_all.append(normalized)
            for cand in _event_slug_candidates(doc, normalized):
                _store_best_slug_match(by_slug_unlisted, prio_unlisted, cand, normalized, doc)
                if not is_hidden:
                    _store_best_slug_match(by_slug_public, prio_public, cand, normalized, doc)

        serialized_all.sort(key=lambda event: (event.get("startsAt") or "", event.get("slug")))
        serialized_upcoming = [event for event in serialized_all if event["status"] != "past"]

        bundle = {
            "all_docs": all_docs,
            "public_docs": public_docs,
            "serialized_all": serialized_all,
            "serialized_upcoming": serialized_upcoming,
            "by_slug_public": by_slug_public,
            "by_slug_unlisted": by_slug_unlisted,
            "fetched_at": time.monotonic(),
        }
        _parties_cache["__events__"] = bundle
        return bundle


def all_events(include_hidden: bool = False) -> list[dict]:
    """Every party as the site-facing surfaces (event API, sitemaps, feeds,
    ICS) should see it: hidden and merged listings are left out unless asked."""
    if parties_collection is None:
        return []
    try:
        bundle = _get_events_bundle()
    except Exception as exc:
        app.logger.error(f"Failed to fetch events: {exc}")
        return []
    return list(bundle["all_docs"] if include_hidden else bundle["public_docs"])


_default_all_events = all_events


def normalize_event(doc: dict) -> dict:
    title = extract_bilingual(doc, "name", fallback=doc.get("title"))
    slug_source = doc.get("name") or doc.get("title")
    if isinstance(slug_source, dict):
        slug_source = slug_source.get("en") or slug_source.get("he")

    slug_override = doc.get("slugOverride")
    slug = slugify_value(
        slug_override or slug_source or title.get("en") or title.get("he")
    )
    if not slug:
        slug = (
            slug_override
            or doc.get("slug")
            or doc.get("slug_en")
            or doc.get("slug_he")
            or slugify_value(doc.get("canonicalUrl"))
        )
    description = extract_bilingual(doc, "description")
    summary = extract_bilingual(doc, "summary", fallback=description.get("en") or description.get("he"))
    starts_at = isoformat_or_none(doc.get("startsAt") or doc.get("date"))
    ends_at = isoformat_or_none(doc.get("endsAt") or doc.get("endDate"))
    lastmod_candidates = [
        doc.get("updatedAt"),
        doc.get("modifiedAt"),
        doc.get("lastModified"),
        doc.get("lastmod"),
        doc.get("createdAt"),
        doc.get("date"),
    ]
    lastmod = None
    for candidate in lastmod_candidates:
        lastmod = isoformat_or_none(candidate)
        if lastmod:
            break
    geo = extract_geo(doc)

    city_raw = doc.get("city") or {}
    if isinstance(city_raw, str):
        city_name = city_raw
        city_slug = slugify_value(city_raw)
        city_geo = geo
    elif isinstance(city_raw, dict):
        city_name = city_raw.get("name") or city_raw.get("title") or ""
        city_slug = city_raw.get("slug") or slugify_value(city_name)
        city_geo = extract_geo(city_raw)
    else:
        city_name = ""
        city_slug = None
        city_geo = {"lat": None, "lon": None, "address": "", "postalCode": ""}
    city = {
        "slug": city_slug or "",
        "name": extract_bilingual(city_raw if isinstance(city_raw, dict) else {}, "name", fallback=city_name),
        "geo": city_geo,
        "canonicalUrl": build_canonical("city", slug=city_slug or ""),
    }

    venue_raw = doc.get("venue") or {}
    if isinstance(venue_raw, str):
        venue_name = venue_raw
        venue_slug = slugify_value(venue_raw)
        venue_geo = geo
    elif isinstance(venue_raw, dict):
        venue_name = venue_raw.get("name") or venue_raw.get("title") or ""
        venue_slug = venue_raw.get("slug") or slugify_value(venue_name)
        venue_geo = extract_geo(venue_raw)
    else:
        venue_name = ""
        venue_slug = None
        venue_geo = {"lat": None, "lon": None, "address": "", "postalCode": ""}
    venue = {
        "slug": venue_slug or "",
        "name": extract_bilingual(venue_raw if isinstance(venue_raw, dict) else {}, "name", fallback=venue_name),
        "geo": venue_geo,
        "canonicalUrl": build_canonical("venue", slug=venue_slug or ""),
    }

    genres = []
    raw_genres = doc.get("genres") or []
    if isinstance(raw_genres, str):
        raw_genres = [raw_genres]
    for item in raw_genres:
        if isinstance(item, dict):
            name = item.get("name") or item.get("title") or ""
            slug_val = item.get("slug") or slugify_value(name)
            genres.append({
                "slug": slug_val or "",
                "name": extract_bilingual(item, "name", fallback=name),
                "canonicalUrl": build_canonical("genre", slug=slug_val or ""),
            })
        elif isinstance(item, str):
            slug_val = slugify_value(item)
            genres.append({
                "slug": slug_val or "",
                "name": {"he": item, "en": item},
                "canonicalUrl": build_canonical("genre", slug=slug_val or ""),
            })

    event_status = derive_status(doc)
    canonical_url = build_canonical("event", slug=slug or "")
    images = doc.get("images") or []
    if isinstance(images, str):
        images = [images]

    return {
        "slug": slug or "",
        "status": event_status,
        "title": title,
        "summary": summary,
        "description": description,
        "canonicalUrl": canonical_url,
        "lastmod": lastmod,
        "startsAt": starts_at,
        "endsAt": ends_at,
        "geo": geo,
        "city": city,
        "venue": venue,
        "genres": genres,
        "images": images,
        "language": doc.get("language") or {"primary": "he", "available": ["he", "en"]},
    }


def upcoming_events(events: list[dict]) -> list[dict]:
    now = datetime.utcnow().replace(tzinfo=timezone.utc)
    upcoming = []
    for event in events:
        status = derive_status(event)
        start = parse_datetime(event.get("startsAt") or event.get("date"))
        if status == "past":
            continue
        if start and start < now:
            continue
        upcoming.append(event)
    return upcoming


def aggregate_dimension(events: list[dict], key: str) -> list[dict]:
    aggregates: dict[str, dict] = {}
    for event in events:
        resource = event.get(key) or {}
        if not isinstance(resource, dict):
            continue
        slug = resource.get("slug") or ""
        if not slug:
            continue
        entry = aggregates.setdefault(slug, {
            "slug": slug,
            "name": resource.get("name", {"he": "", "en": ""}),
            "geo": resource.get("geo", {"lat": None, "lon": None, "address": "", "postalCode": ""}),
            "lastmod": event.get("lastmod"),
            "eventCount": 0,
        })
        entry["eventCount"] += 1
        if event.get("lastmod"):
            if not entry.get("lastmod") or event["lastmod"] > entry["lastmod"]:
                entry["lastmod"] = event["lastmod"]
    result = []
    for slug, payload in aggregates.items():
        payload["canonicalUrl"] = build_canonical(key[:-1] if key.endswith("s") else key, slug=slug)
        result.append(payload)
    result.sort(key=lambda item: item["slug"])
    return result


def serialize_events(include_past: bool = True) -> list[dict]:
    if all_events is _default_all_events:
        if parties_collection is None:
            return []
        try:
            bundle = _get_events_bundle()
        except Exception as exc:
            app.logger.error(f"Failed to serialize events: {exc}")
            return []
        return list(bundle["serialized_all"] if include_past else bundle["serialized_upcoming"])
    docs = all_events()
    serialized = [normalize_event(doc) for doc in docs]
    if not include_past:
        serialized = [event for event in serialized if event["status"] != "past"]
    serialized.sort(key=lambda event: (event.get("startsAt") or "", event.get("slug")))
    return serialized


def find_event_by_slug(slug: str, include_unlisted: bool = False) -> tuple[dict | None, dict | None]:
    """Return the normalized event and original document for the given slug.

    include_unlisted=True also finds a *hidden* party: hidden means "off every
    list, no buy button", but its own page still opens for someone who has the
    link (owner decision 2026-10-10). A merged party is never returned — its
    slug redirects to the keeper."""
    if not slug:
        return None, None
    slug_key = slug.casefold()
    if all_events is _default_all_events:
        if parties_collection is None:
            return None, None
        try:
            bundle = _get_events_bundle()
        except Exception as exc:
            app.logger.error(f"Failed to lookup event '{slug}': {exc}")
            return None, None
        index = bundle["by_slug_unlisted"] if include_unlisted else bundle["by_slug_public"]
        return index.get(slug_key, (None, None))
    docs = all_events(include_hidden=include_unlisted)
    if include_unlisted:
        docs = [doc for doc in docs if doc.get("listingStatus") != "merged"]
    best_pair: tuple[dict, dict] | None = None
    best_prio: tuple | None = None
    for doc in docs:
        normalized = normalize_event(doc)
        if slug_key in _event_slug_candidates(doc, normalized):
            prio = _slug_candidate_priority(slug_key, normalized, doc)
            if best_prio is None or prio < best_prio:
                best_pair = (normalized, doc)
                best_prio = prio
    return best_pair or (None, None)


def unique_dates(events: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for event in events:
        start = event.get("startsAt")
        if not start:
            continue
        day = start.split("T", 1)[0]
        entry = seen.setdefault(day, {"slug": day, "lastmod": event.get("lastmod"), "eventCount": 0})
        entry["eventCount"] += 1
        if event.get("lastmod") and event["lastmod"] > (entry.get("lastmod") or ""):
            entry["lastmod"] = event["lastmod"]
    results = []
    for slug, payload in seen.items():
        payload["canonicalUrl"] = build_canonical("date", slug=slug)
        results.append(payload)
    results.sort(key=lambda item: item["slug"])
    return results


def aggregate_genres(events: list[dict]) -> list[dict]:
    aggregates: dict[str, dict] = {}
    for event in events:
        for genre in event.get("genres", []):
            slug = genre.get("slug") or ""
            if not slug:
                continue
            entry = aggregates.setdefault(slug, {
                "slug": slug,
                "name": genre.get("name", {"he": "", "en": ""}),
                "canonicalUrl": genre.get("canonicalUrl", build_canonical("genre", slug=slug)),
                "lastmod": event.get("lastmod"),
                "eventCount": 0,
            })
            entry["eventCount"] += 1
            if event.get("lastmod") and event["lastmod"] > (entry.get("lastmod") or ""):
                entry["lastmod"] = event["lastmod"]
    items = list(aggregates.values())
    items.sort(key=lambda item: item["slug"])
    return items


def shard_events(events: list[dict], chunk_size: int = EVENT_SITEMAP_CHUNK) -> list[list[dict]]:
    if chunk_size <= 0:
        return [events]
    return [events[i : i + chunk_size] for i in range(0, len(events), chunk_size)] or [[]]


def format_rfc822(date_str: str | None) -> str | None:
    if not date_str:
        return None
    dt = parse_datetime(date_str)
    if not dt:
        return None
    return format_datetime(dt)


def format_ics(date_str: str | None) -> str | None:
    if not date_str:
        return None
    dt = parse_datetime(date_str)
    if not dt:
        return None
    return dt.strftime("%Y%m%dT%H%M%SZ")


def build_feed(events: list[dict], title: str, url: str, fmt: str) -> str:
    updated = None
    for event in events:
        if event.get("lastmod"):
            if not updated or event["lastmod"] > updated:
                updated = event["lastmod"]
    updated_rfc = format_rfc822(updated) or format_rfc822(datetime.utcnow().replace(tzinfo=timezone.utc).isoformat())

    if fmt == "rss":
        items = []
        for event in events:
            pub = format_rfc822(event.get("startsAt") or event.get("lastmod")) or updated_rfc
            description = event.get("summary", {}).get("en") or event.get("summary", {}).get("he")
            items.append(
                """<item><title>{title}</title><link>{link}</link><guid isPermaLink="true">{link}</guid><pubDate>{pub}</pubDate><description>{desc}</description></item>""".format(
                    title=(event.get("title", {}).get("en") or event.get("title", {}).get("he") or ""),
                    link=event.get("canonicalUrl"),
                    pub=pub,
                    desc=(description or ""),
                )
            )
        return (
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
            f"<rss version=\"2.0\"><channel><title>{title}</title><link>{url}</link><lastBuildDate>{updated_rfc}</lastBuildDate>"
            + "".join(items)
            + "</channel></rss>"
        )
    if fmt == "atom":
        entries = []
        for event in events:
            updated_entry = event.get("lastmod") or updated or ""
            entries.append(
                """<entry><title>{title}</title><id>{link}</id><link href="{link}"/><updated>{updated}</updated><summary>{summary}</summary></entry>""".format(
                    title=(event.get("title", {}).get("en") or event.get("title", {}).get("he") or ""),
                    link=event.get("canonicalUrl"),
                    updated=event.get("lastmod") or updated or "",
                    summary=(event.get("summary", {}).get("en") or event.get("summary", {}).get("he") or ""),
                )
            )
        return (
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
            f"<feed xmlns=\"http://www.w3.org/2005/Atom\"><title>{title}</title><id>{url}</id><updated>{updated or ''}</updated>"
            + "".join(entries)
            + "</feed>"
        )
    # default to json feed
    items = []
    for event in events:
        items.append(
            {
                "id": event.get("canonicalUrl"),
                "url": event.get("canonicalUrl"),
                "title": event.get("title", {}).get("en") or event.get("title", {}).get("he"),
                "summary": event.get("summary", {}).get("en") or event.get("summary", {}).get("he"),
                "date_published": event.get("startsAt"),
                "date_modified": event.get("lastmod"),
            }
        )
    feed = {
        "version": "https://jsonfeed.org/version/1.1",
        "title": title,
        "home_page_url": url,
        "feed_url": url,
        "items": items,
    }
    return json.dumps(feed)


def build_ics(events: list[dict], title: str) -> str:
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//parties247//Events//EN",
        f"X-WR-CALNAME:{title}",
    ]
    generated = format_ics(datetime.utcnow().replace(tzinfo=timezone.utc).isoformat())
    for event in events:
        uid = f"{event.get('slug')}@parties247"
        dtstart = format_ics(event.get("startsAt"))
        dtend = format_ics(event.get("endsAt"))
        dtstamp = format_ics(event.get("lastmod")) or generated
        location = event.get("venue", {}).get("name", {}).get("en") or event.get("venue", {}).get("name", {}).get("he")
        description = event.get("summary", {}).get("en") or event.get("summary", {}).get("he")
        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{uid}",
                f"DTSTAMP:{dtstamp}",
                f"DTSTART:{dtstart}" if dtstart else "",
                f"DTEND:{dtend}" if dtend else "",
                f"SUMMARY:{event.get('title', {}).get('en') or event.get('title', {}).get('he')}",
                f"DESCRIPTION:{description or ''}",
                f"LOCATION:{location or ''}",
                f"URL:{event.get('canonicalUrl')}",
                "END:VEVENT",
            ]
        )
    lines.append("END:VCALENDAR")
    return "\r\n".join(filter(None, lines)) + "\r\n"


def indexnow_urls(urls: Iterable[str]) -> list[str]:
    """Absolute, de-duplicated URLs on INDEXNOW_SITE's host (IndexNow rejects a batch
    whose URLs are on a different host than the key file). Accepts paths or absolute
    URLs on any host; keeps path + query, drops fragments."""
    out: set[str] = set()
    for url in urls:
        if not url:
            continue
        parsed = urlparse(url if "://" in url else "/" + url.lstrip("/"))
        path = parsed.path or "/"
        if path.strip("/") == "":
            path = "/"
        out.add(f"{INDEXNOW_SITE}{path}" + (f"?{parsed.query}" if parsed.query else ""))
    return sorted(out)


def build_indexnow_payload(urls: Iterable[str]) -> dict | None:
    url_list = indexnow_urls(urls)[:10000]
    if not INDEXNOW_KEY or not url_list:
        return None
    return {
        "host": urlparse(INDEXNOW_SITE).netloc,
        "key": INDEXNOW_KEY,
        "keyLocation": INDEXNOW_KEY_LOCATION or f"{INDEXNOW_SITE}/{INDEXNOW_KEY}.txt",
        "urlList": url_list,
    }


def _post_indexnow(payload: dict):
    try:
        resp = requests.post(INDEXNOW_ENDPOINT, json=payload, timeout=10)
        if resp.status_code >= 300:
            app.logger.warning(f"IndexNow ping returned {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:  # pragma: no cover - network best effort
        app.logger.warning(f"IndexNow ping failed: {exc}")


def notify_indexers(urls: list[str]):
    """Tell IndexNow engines these URLs changed. Best effort, off the request thread.
    (The old google.com/bing.com sitemap ping endpoints were retired by both engines.)"""
    payload = build_indexnow_payload(urls)
    if payload is None:
        return
    record_setting_hit(
        "indexing:lastPing",
        {"urls": payload["urlList"][:50], "count": len(payload["urlList"]), "timestamp": datetime.utcnow().isoformat()},
    )
    threading.Thread(target=_post_indexnow, args=(payload,), daemon=True).start()


def trigger_revalidation(paths: list[str]):
    if not REVALIDATE_ENDPOINT or not paths:
        return
    payload = {"paths": paths}
    if REVALIDATE_SECRET:
        payload["secret"] = REVALIDATE_SECRET
    try:
        requests.post(REVALIDATE_ENDPOINT, json=payload, timeout=5)
        record_setting_hit("indexing:lastRevalidate", {"paths": paths})
    except Exception as exc:  # pragma: no cover
        app.logger.warning(f"Revalidation webhook failed: {exc}")

# --- Security ---
JWT_SECRET = os.environ.get("JWT_SECRET_KEY", "")
ADMIN_HASH = os.environ.get("ADMIN_PASSWORD_HASH", "").encode()

def protect(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not JWT_SECRET:
            app.logger.error("JWT secret not configured; rejecting protected request.")
            return jsonify({"message": "Server misconfigured."}), 500
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header.split(" ", 1)[1].strip()
            try:
                jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
                return f(*args, **kwargs)
            except jwt.ExpiredSignatureError:
                return jsonify({"message": "Token expired."}), 401
            except jwt.InvalidTokenError:
                return jsonify({"message": "Invalid token."}), 401
        return jsonify({"message": "Unauthorized."}), 401
    return decorated_function

def _check_service_token() -> bool:
    """Return True if the request carries the correct service-to-service token."""
    if not SERVICE_TOKEN:
        return False
    return request.headers.get("X-Service-Token", "") == SERVICE_TOKEN


def _request_is_trusted() -> bool:
    """Service token or a valid admin JWT — for the few public routes that
    return more to our own callers (e.g. /api/parties?includeHidden=1)."""
    if _check_service_token():
        return True
    auth_header = request.headers.get("Authorization", "")
    if not JWT_SECRET or not auth_header.startswith("Bearer "):
        return False
    try:
        jwt.decode(auth_header.split(" ", 1)[1].strip(), JWT_SECRET, algorithms=["HS256"])
        return True
    except Exception:
        return False


def apply_security_headers(response):
    """Apply a minimal set of security headers on every response."""
    headers = getattr(response, "headers", None)
    if headers is None:
        return response
    headers.setdefault("X-Content-Type-Options", "nosniff")
    headers.setdefault("X-Frame-Options", "DENY")
    headers.setdefault("Referrer-Policy", "same-origin")
    headers.setdefault("X-XSS-Protection", "1; mode=block")
    return response


if hasattr(app, "after_request"):
    app.after_request(apply_security_headers)


@app.route("/api/health", methods=["GET"])
def health():
    """Lightweight health-check endpoint used by monitoring probes."""
    return jsonify({"status": "ok"}), 200


_BOT_UA_MARKERS = (
    "bot", "crawl", "spider", "slurp", "lighthouse", "pagespeed", "headlesschrome",
    "phantomjs", "puppeteer", "playwright", "prerender", "preview", "facebookexternalhit",
    "python-requests", "python-urllib", "aiohttp", "httpx", "curl/", "wget", "go-http-client",
    "okhttp", "axios", "node-fetch", "undici", "java/", "scrapy", "feedfetcher",
)


def _is_bot_user_agent(user_agent_str: str | None) -> bool:
    if not isinstance(user_agent_str, str) or not user_agent_str:
        return False
    ua = user_agent_str.strip().lower()
    if ua == "node" or ua.startswith("node/") or "vercel" in ua or "nextjs" in ua:
        return True
    return any(k in ua for k in _BOT_UA_MARKERS)


def _parse_device_type(user_agent_str: str | None) -> str:
    """Derive device type from User-Agent string."""
    if not user_agent_str:
        return "unknown"
    ua = user_agent_str.lower()
    # Bots first: Googlebot Smartphone and friends carry "Android ... Mobile" too,
    # and were being counted as real mobile visitors.
    if _is_bot_user_agent(ua):
        return "bot"
    if any(k in ua for k in ("mobile", "android", "iphone", "ipod", "windows phone")):
        return "mobile"
    if any(k in ua for k in ("ipad", "tablet")):
        return "tablet"
    return "desktop"


def _parse_browser(user_agent_str: str | None) -> str:
    """Derive browser name from User-Agent string."""
    if not user_agent_str:
        return "unknown"
    ua = user_agent_str.lower()
    if "edg" in ua:
        return "Edge"
    if "opr" in ua or "opera" in ua:
        return "Opera"
    if "chrome" in ua and "safari" in ua:
        return "Chrome"
    if "firefox" in ua:
        return "Firefox"
    if "safari" in ua:
        return "Safari"
    if "msie" in ua or "trident" in ua:
        return "IE"
    return "Other"


def _parse_os(user_agent_str: str | None) -> str:
    """Derive OS from User-Agent string."""
    if not user_agent_str:
        return "unknown"
    ua = user_agent_str.lower()
    if "windows" in ua:
        return "Windows"
    if "mac os" in ua or "macintosh" in ua:
        return "macOS"
    if "iphone" in ua or "ipad" in ua:
        return "iOS"
    if "android" in ua:
        return "Android"
    if "linux" in ua:
        return "Linux"
    return "Other"


def _parse_referrer_source(referrer: str | None, utm_source: str | None) -> str:
    """Categorize traffic source from referrer URL or UTM source."""
    if utm_source:
        return sanitize_analytics_text(utm_source) or "direct"
    if not referrer:
        return "direct"
    ref = referrer.lower()
    if any(d in ref for d in ("google.", "bing.", "yahoo.", "duckduckgo.", "yandex.")):
        return "organic_search"
    if any(d in ref for d in ("facebook.", "fb.", "instagram.", "t.co", "twitter.", "x.com", "tiktok.", "linkedin.", "whatsapp.")):
        return "social"
    if any(d in ref for d in ("parties247", "localhost")):
        return "direct"
    return "referral"


_CHANNEL_HOST_MAP = (
    (("google.",), "google"),
    (("bing.", "yahoo.", "duckduckgo.", "yandex.", "ecosia."), "other_search"),
    (("instagram.",), "instagram"),
    (("facebook.", "fb.", "m.facebook", "l.facebook"), "facebook"),
    (("tiktok.",), "tiktok"),
    (("t.me", "telegram."), "telegram"),
    (("whatsapp.", "wa.me"), "whatsapp"),
    (("twitter.", "t.co", "x.com"), "twitter"),
    (("chatgpt.", "openai.", "perplexity.", "claude.ai", "gemini.google", "copilot."), "ai_assistant"),
)
_CHANNEL_SOURCE_ALIASES = {
    "ig": "instagram", "insta": "instagram", "fb": "facebook", "wa": "whatsapp",
    "tg": "telegram", "yt": "youtube", "chatgpt": "ai_assistant",
}


def classify_channel(
    first_source: str | None,
    first_referrer_host: str | None,
    wa_code: str | None = None,
    fallback_referer: str | None = None,
) -> str:
    """Single acquisition-channel label for a session's original touch.

    Precedence: WhatsApp campaign code > explicit utm_source > external
    referrer host (first touch) > the beacon's own referrer (legacy clients
    that don't send first-touch) > "direct". "direct" therefore means "no
    signal", which is exactly why untagged links we control need UTMs.
    """
    if wa_code:
        return "whatsapp"
    if first_source:
        src = first_source.strip().lower()
        return _CHANNEL_SOURCE_ALIASES.get(src, src)[:40] or "direct"
    host = (first_referrer_host or "").strip().lower()
    if not host and fallback_referer:
        try:
            host = (urlparse(fallback_referer).hostname or "").lower().removeprefix("www.")
        except ValueError:
            host = ""
    if not host or "parties247" in host or host == "localhost":
        return "direct"
    for needles, label in _CHANNEL_HOST_MAP:
        if any(n in host for n in needles):
            return label
    return "referral"


@app.route("/api/analytics/visitor", methods=["POST"])
@limiter.limit("120 per minute")
def record_unique_visitor():
    """Record a unique visitor session with enriched context data."""
    if visitor_analytics_collection is None:
        return jsonify({"message": "Analytics datastore unavailable."}), 503
    payload = request.get_json(silent=True) or {}
    try:
        body = AnalyticsVisitorRequest(**payload)
    except ValidationError as exc:
        errors = exc.errors() if hasattr(exc, "errors") else []
        return jsonify({"message": "Invalid analytics event.", "errors": errors}), 400

    session_id = sanitize_analytics_text(body.sessionId)
    if not session_id:
        return jsonify({"message": "Invalid analytics event.", "errors": [{"loc": ["sessionId"], "msg": "sessionId is required."}]}), 400

    now = datetime.now(timezone.utc)
    user_agent = sanitize_analytics_text(request.headers.get("User-Agent"))
    if _is_bot_user_agent(user_agent):
        # Crawlers/prerenderers run the site's JS too; they are not visitors.
        return jsonify({"message": "Ignored (bot)."}), 202
    referer = sanitize_analytics_text(body.referrer or request.headers.get("Referer"))
    client_ip = sanitize_analytics_text(extract_client_ip(request))

    record = {
        "sessionId": session_id,
        "createdAt": now,
    }

    if user_agent:
        record["userAgent"] = user_agent
        record["deviceType"] = _parse_device_type(user_agent)
        record["browser"] = _parse_browser(user_agent)
        record["os"] = _parse_os(user_agent)
    if referer:
        record["referer"] = referer
    if client_ip:
        record["clientIp"] = client_ip

    # Page context
    if body.pageUrl:
        record["pageUrl"] = sanitize_analytics_text(body.pageUrl)
    if body.language:
        record["language"] = sanitize_analytics_text(body.language)
    if body.timezone:
        record["timezone"] = sanitize_analytics_text(body.timezone)
    if body.screenWidth and body.screenHeight:
        record["screen"] = f"{body.screenWidth}x{body.screenHeight}"

    # UTM parameters
    utm = {}
    if body.utmSource:
        utm["source"] = sanitize_analytics_text(body.utmSource)
    if body.utmMedium:
        utm["medium"] = sanitize_analytics_text(body.utmMedium)
    if body.utmCampaign:
        utm["campaign"] = sanitize_analytics_text(body.utmCampaign)
    if body.utmTerm:
        utm["term"] = sanitize_analytics_text(body.utmTerm)
    if body.utmContent:
        utm["content"] = sanitize_analytics_text(body.utmContent)
    if utm:
        record["utm"] = utm

    # Traffic source classification
    record["trafficSource"] = _parse_referrer_source(referer, body.utmSource)

    try:
        visitor_analytics_collection.update_one(
            {"sessionId": session_id},
            {"$set": record},
            upsert=True,
        )
    except Exception as exc:  # pragma: no cover - best effort persistence
        app.logger.error(f"Failed to persist visitor analytics: {exc}")
        return jsonify({"message": "Failed to record analytics event."}), 500

    return jsonify({"message": "Recorded"}), 202


def persist_party_metric(party: dict | None, metric: str) -> tuple[bool, str | None]:
    """Persist the requested metric for the provided party document."""

    if party_analytics_collection is None:
        return False, "unavailable"

    if not party:
        return False, "not_found"

    party_identifier = party.get("_id")
    if party_identifier is None:
        return False, "not_found"

    if not is_party_live(party):
        try:
            party_analytics_collection.delete_one({"partyId": str(party_identifier)})
        except Exception:  # pragma: no cover - best effort cleanup
            pass
        return False, "archived"

    now = datetime.now(timezone.utc)
    party_id = str(party_identifier)
    slug = sanitize_analytics_text(party.get("slug"))
    name = sanitize_analytics_text(party.get("name"))
    party_date = isoformat_or_none(party.get("date") or party.get("startsAt"))

    update = {
        "$set": {
            "partyId": party_id,
            "partySlug": slug,
            "partyName": name,
            "partyDate": party_date,
            "updatedAt": now,
        },
        "$inc": {metric: 1},
    }

    initial_metrics = {"views": 0, "redirects": 0}
    initial_metrics.pop(metric, None)
    if initial_metrics:
        update["$setOnInsert"] = initial_metrics
    if metric == "views":
        update["$set"]["lastViewedAt"] = now
    elif metric == "redirects":
        update["$set"]["lastRedirectAt"] = now

    try:
        party_analytics_collection.update_one({"partyId": party_id}, update, upsert=True)
    except Exception as exc:  # pragma: no cover - best effort persistence
        app.logger.error(f"Failed to persist party analytics: {exc}")
        return False, "error"

    return True, None


def record_party_interaction(metric: str):
    if party_analytics_collection is None or parties_collection is None:
        return jsonify({"message": "Analytics datastore unavailable."}), 503

    payload = request.get_json(silent=True) or {}
    try:
        body = PartyAnalyticsRequest(**payload)
    except ValidationError as exc:
        errors = exc.errors() if hasattr(exc, "errors") else []
        return jsonify({"message": "Invalid analytics event.", "errors": errors}), 400

    if not (body.partyId or body.partySlug):
        return jsonify({"message": "Invalid analytics event.", "errors": [{"loc": ["partyId", "partySlug"], "msg": "Provide partyId or partySlug."}]}), 400

    if _is_bot_user_agent(request.headers.get("User-Agent")):
        return jsonify({"message": "Ignored (bot)."}), 202

    party_id_input = body.partyId.strip() if isinstance(body.partyId, str) else body.partyId
    party_slug_input = sanitize_analytics_text(body.partySlug)

    party = find_party_for_analytics(party_id_input, party_slug_input)
    if not party:
        return jsonify({"message": "Party not found."}), 404

    success, reason = persist_party_metric(party, metric)
    if success:
        # Also log to main event stream for time-series aggregation with visitor context
        if analytics_collection is not None:
            try:
                user_agent = sanitize_analytics_text(request.headers.get("User-Agent"))
                client_ip = sanitize_analytics_text(extract_client_ip(request))
                referer = sanitize_analytics_text(body.referrer or request.headers.get("Referer"))
                session_id = sanitize_analytics_text(body.sessionId)

                record = {
                    "category": "party",
                    "action": "view" if metric == "views" else "redirect",
                    "label": sanitize_analytics_text(party.get("slug")),
                    "partyId": str(party["_id"]),
                    "partyName": sanitize_analytics_text(party.get("name")),
                    "createdAt": datetime.now(timezone.utc),
                    "context": {"partyId": str(party["_id"]), "metric": metric},
                }
                if session_id:
                    record["sessionId"] = session_id
                if user_agent:
                    record["userAgent"] = user_agent
                    record["deviceType"] = _parse_device_type(user_agent)
                if client_ip:
                    record["clientIp"] = client_ip
                if referer:
                    record["referer"] = referer
                    record["trafficSource"] = _parse_referrer_source(referer, None)
                first_source = sanitize_analytics_text(body.firstSource)
                first_host = sanitize_analytics_text(body.firstReferrerHost)
                if first_source:
                    record["firstSource"] = first_source
                if body.firstMedium:
                    record["firstMedium"] = sanitize_analytics_text(body.firstMedium)
                if body.firstCampaign:
                    record["firstCampaign"] = sanitize_analytics_text(body.firstCampaign)
                if first_host:
                    record["firstReferrerHost"] = first_host
                if body.landingPath:
                    record["landingPath"] = sanitize_analytics_text(body.landingPath)
                wa_code = sanitize_analytics_text(getattr(body, "waCode", None))
                record["channel"] = classify_channel(first_source, first_host, wa_code, referer)
                if wa_code:
                    record["waCode"] = wa_code
                    wa_first_seen = parse_datetime(getattr(body, "waFirstSeenAt", None))
                    if wa_first_seen:
                        record["waFirstSeenAt"] = wa_first_seen

                analytics_collection.insert_one(record)
            except Exception as e:
                app.logger.error(f"Failed to log party stream event: {e}")

        return jsonify({"message": "Recorded"}), 202

    if reason == "archived":
        return jsonify({"message": "Party is archived."}), 410
    if reason == "unavailable":
        return jsonify({"message": "Analytics datastore unavailable."}), 503
    if reason == "error":
        return jsonify({"message": "Failed to record analytics event."}), 500

    return jsonify({"message": "Party not found."}), 404


@app.route("/api/analytics/party-view", methods=["POST"])
@limiter.limit("240 per minute")
def record_party_view():
    """Increment the view counter for a party analytics record."""
    return record_party_interaction("views")


@app.route("/api/analytics/party-redirect", methods=["POST"])
@limiter.limit("240 per minute")
def record_party_redirect():
    """Increment the redirect counter for a party analytics record."""
    return record_party_interaction("redirects")


def _is_wa_click_bot(user_agent_str: str | None) -> bool:
    """True for hits that never reached a real reader: generic bots, and the
    link-preview fetchers WhatsApp/Facebook/Telegram run against a URL the
    instant it's typed into the composer — before any group member has seen
    it. Those would otherwise inflate every campaign's click count by one
    per group the moment it's sent, which is exactly the kind of fake
    precision the funnel design explicitly avoids elsewhere."""
    if not user_agent_str:
        return False
    ua = user_agent_str.lower()
    if _parse_device_type(user_agent_str) == "bot":
        return True
    return any(k in ua for k in ("whatsapp", "facebookexternalhit", "telegrambot", "preview"))


@app.route("/api/wa/click", methods=["POST"])
@limiter.limit("240 per minute")
def record_wa_click():
    """Public click-ingest endpoint for WhatsApp campaign links
    (parties247.co.il/event/<slug>?w=<code>). Called server-side from the
    website's edge middleware (proxy.ts), not the browser directly — see
    WHATSAPP-PROMO-PLAN.md. Never blocks the page render it's called from,
    so it fails soft: an unknown/expired code is a 404 the caller ignores."""
    if wa_links_collection is None or wa_clicks_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503

    payload = request.get_json(silent=True) or {}
    try:
        body = WaClickRequest(**payload)
    except ValidationError as exc:
        errors = exc.errors() if hasattr(exc, "errors") else []
        return jsonify({"message": "Invalid click event.", "errors": errors}), 400

    code = sanitize_analytics_text(body.code)
    if not code:
        return jsonify({"message": "Invalid click event."}), 400

    link = wa_links_collection.find_one({"code": code})
    if not link:
        return jsonify({"message": "Unknown code."}), 404

    user_agent = sanitize_analytics_text(request.headers.get("User-Agent"))
    is_bot = _is_wa_click_bot(user_agent)
    client_ip = extract_client_ip(request)
    ip_hash = None
    if client_ip and WA_HASH_SALT:
        ip_hash = hashlib.sha256(f"{WA_HASH_SALT}{client_ip}".encode("utf-8")).hexdigest()

    now = datetime.now(timezone.utc)
    local_now = now.astimezone(JERUSALEM_TZ)
    try:
        wa_clicks_collection.insert_one({
            "code": code,
            "campaignId": link.get("campaignId"),
            "chatId": link.get("chatId"),
            "partyId": link.get("partyId"),
            "at": now,
            "localHour": local_now.hour,
            "localDow": local_now.weekday(),
            "deviceType": sanitize_analytics_text(body.deviceType) or _parse_device_type(user_agent),
            "ipHash": ip_hash,
            "ua": user_agent,
            "isBot": is_bot,
        })
        if not is_bot:
            wa_links_collection.update_one(
                {"code": code},
                {"$inc": {"clicks": 1}, "$set": {"lastClickAt": now}},
            )
    except Exception as exc:  # pragma: no cover - best effort persistence
        app.logger.error(f"Failed to record wa click: {exc}")
        return jsonify({"message": "Failed to record click."}), 500

    return jsonify({"message": "Recorded"}), 202


@app.route("/api/analytics/summary", methods=["GET"])
@limiter.limit("30 per minute")
def analytics_summary():
    """Return aggregated analytics collected within the reporting window."""
    try:
        summary = build_analytics_summary()
    except RuntimeError:
        return jsonify({"message": "Analytics datastore unavailable."}), 503
    except Exception as exc:  # pragma: no cover - defensive
        app.logger.error(f"Failed to build analytics summary: {exc}")
        return jsonify({"message": "Failed to build analytics summary."}), 500
    return jsonify(summary), 200


@app.route("/api/analytics/recent", methods=["GET"])
@limiter.limit("30 per minute")
def analytics_recent():
    """Return recent analytics events for the live activity feed.

    Supports optional filtering/pagination via query params:
    - type: comma-separated subset of view,redirect,goout_purchase,visit (default: all)
    - device: comma-separated subset of mobile,desktop,tablet,unknown (default: all)
    - source: comma-separated subset of direct,organic_search,social,referral,... (default: all)
    - hours: lookback window in hours, 1-720 (default: 24)
    - limit: page size, 1-200 (default: 50)
    - offset: pagination offset into the merged, timestamp-sorted result (default: 0)

    NOTE: "redirect" (a click on the site's own purchase link, which sends the
    visitor to GoOut) used to be exposed here as "purchase" — misleading,
    since nothing is actually purchased at that point. Renamed 2026-08-07.
    "goout_purchase" is the real thing: a confirmed ticket sale reported back
    by the GoOut sales tracker (goout_sales_log), joined onto a party by
    goOutEventId.
    """
    valid_types = {"view", "redirect", "goout_purchase", "visit"}
    type_param = (request.args.get("type") or "").strip().lower()
    requested_types = {t for t in type_param.split(",") if t} & valid_types
    if not requested_types:
        requested_types = set(valid_types)

    device_param = (request.args.get("device") or "").strip().lower()
    requested_devices = {d for d in device_param.split(",") if d}

    source_param = (request.args.get("source") or "").strip().lower()
    requested_sources = {s for s in source_param.split(",") if s}

    try:
        hours = int(request.args.get("hours", 24))
    except (TypeError, ValueError):
        hours = 24
    hours = max(1, min(hours, 24 * 30))

    try:
        limit = int(request.args.get("limit", 50))
    except (TypeError, ValueError):
        limit = 50
    limit = max(1, min(limit, 200))

    try:
        offset = int(request.args.get("offset", 0))
    except (TypeError, ValueError):
        offset = 0
    offset = max(0, offset)

    if analytics_collection is None and visitor_analytics_collection is None:
        return jsonify({"events": [], "total": 0, "hasMore": False}), 200

    # Fetch one extra record so we can tell whether another page exists.
    # Device/source filters are applied after fetch (since they may need UA
    # parsing), so pull a larger candidate pool when those filters are active
    # to keep pagination reasonably accurate.
    base_fetch = offset + limit + 1
    fetch_count = min(base_fetch * 5, 1000) if (requested_devices or requested_sources) else base_fetch

    events = []
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=hours)

    want_party_events = bool(requested_types & {"view", "redirect"})
    want_visits = "visit" in requested_types
    want_goout_purchases = "goout_purchase" in requested_types

    # Fetch recent party events (views + redirects)
    if want_party_events and analytics_collection is not None:
        try:
            party_query = {"createdAt": {"$gte": cutoff}, "category": "party"}
            if requested_types == {"redirect"}:
                party_query["action"] = "redirect"
            elif requested_types == {"view"}:
                party_query["action"] = {"$ne": "redirect"}

            try:
                party_docs = list(
                    analytics_collection.find(party_query).sort("createdAt", -1).limit(fetch_count)
                )
            except TypeError:
                party_docs = list(analytics_collection.find(party_query))
                party_docs.sort(key=lambda d: d.get("createdAt", ""), reverse=True)
                party_docs = party_docs[:fetch_count]

            for doc in party_docs:
                action = doc.get("action", "view")
                event_type = "redirect" if action == "redirect" else "view"
                if event_type not in requested_types:
                    continue
                device_type = doc.get("deviceType") or _parse_device_type(doc.get("userAgent"))
                source = doc.get("trafficSource") or _parse_referrer_source(doc.get("referer"), None)

                if requested_devices and (device_type or "unknown").lower() not in requested_devices:
                    continue
                if requested_sources and (source or "unknown").lower() not in requested_sources:
                    continue

                details_parts = []
                if device_type and device_type != "unknown":
                    details_parts.append(f"📱 {device_type}" if device_type == "mobile" else f"🖥️ {device_type}")
                if source and source != "direct":
                    details_parts.append(f"🔗 {source}")

                events.append({
                    "id": str(doc.get("_id", "")),
                    "type": event_type,
                    "partyName": doc.get("partyName") or doc.get("label") or "",
                    "partyId": doc.get("partyId") or "",
                    "timestamp": isoformat_or_none(doc.get("createdAt")) or now.isoformat(),
                    "details": " · ".join(details_parts) if details_parts else None,
                    "device": device_type or "unknown",
                    "source": source or "unknown",
                })
        except Exception as exc:
            app.logger.error(f"Failed to read recent party events: {exc}")
            return jsonify({"message": "Analytics datastore unavailable."}), 503

    # Fetch recent real GoOut purchases (confirmed ticket sales, not clicks)
    if want_goout_purchases and goout_sales_log_collection is not None:
        try:
            # Shared, cached party index instead of a full `parties` scan per call:
            # the dashboard asks for recent sales three times on every refresh.
            party_by_event_id = _party_by_goout_event_id() if parties_collection is not None else {}

            sale_query = {"recorded_at": {"$gte": cutoff}, "delta_confirmed": {"$gt": 0}}
            try:
                sale_docs = list(
                    goout_sales_log_collection.find(sale_query).sort("recorded_at", -1).limit(fetch_count)
                )
            except TypeError:
                sale_docs = list(goout_sales_log_collection.find(sale_query))
                sale_docs.sort(key=lambda d: d.get("recorded_at", ""), reverse=True)
                sale_docs = sale_docs[:fetch_count]

            for doc in sale_docs:
                go_out_id = doc.get("go_out_id")
                party = party_by_event_id.get(str(go_out_id)) if go_out_id else None
                ticket_count = int(doc.get("delta_confirmed") or 0)
                events.append({
                    "id": str(doc.get("_id", "")),
                    "type": "goout_purchase",
                    "partyName": (party.get("partyName") if party else None) or sanitize_analytics_text(doc.get("event_name")) or "",
                    "partyId": party.get("partyId") if party else "",
                    "timestamp": isoformat_or_none(doc.get("recorded_at")) or now.isoformat(),
                    "details": f"{ticket_count} כרטיסים" if ticket_count != 1 else "כרטיס אחד",
                    "tickets": ticket_count,
                    "commission": round(float(doc.get("revenue_earned") or 0), 2),
                    "device": "unknown",
                    "source": "goout",
                })
        except Exception as exc:
            app.logger.error(f"Failed to read recent GoOut purchases: {exc}")
            return jsonify({"message": "Analytics datastore unavailable."}), 503

    # Fetch recent visitor sessions
    if want_visits and visitor_analytics_collection is not None:
        try:
            visitor_query = {"createdAt": {"$gte": cutoff}}
            try:
                visitor_docs = list(
                    visitor_analytics_collection.find(visitor_query).sort("createdAt", -1).limit(fetch_count)
                )
            except TypeError:
                visitor_docs = list(visitor_analytics_collection.find(visitor_query))
                visitor_docs.sort(key=lambda d: d.get("createdAt", ""), reverse=True)
                visitor_docs = visitor_docs[:fetch_count]

            for doc in visitor_docs:
                device_type = doc.get("deviceType") or _parse_device_type(doc.get("userAgent"))
                source = doc.get("trafficSource") or _parse_referrer_source(doc.get("referer"), None)
                browser = doc.get("browser") or _parse_browser(doc.get("userAgent"))

                if requested_devices and (device_type or "unknown").lower() not in requested_devices:
                    continue
                if requested_sources and (source or "unknown").lower() not in requested_sources:
                    continue

                details_parts = []
                if device_type and device_type != "unknown":
                    details_parts.append(f"📱 {device_type}" if device_type == "mobile" else f"🖥️ {device_type}")
                if browser and browser != "unknown":
                    details_parts.append(browser)
                if source and source != "direct":
                    details_parts.append(f"🔗 {source}")
                elif source == "direct":
                    details_parts.append("ישיר")

                events.append({
                    "id": str(doc.get("_id", "")),
                    "type": "visit",
                    "partyName": None,
                    "partyId": None,
                    "timestamp": isoformat_or_none(doc.get("createdAt")) or now.isoformat(),
                    "details": " · ".join(details_parts) if details_parts else None,
                    "device": device_type or "unknown",
                    "source": source or "unknown",
                })
        except Exception as exc:
            app.logger.error(f"Failed to read recent visitors: {exc}")
            return jsonify({"message": "Analytics datastore unavailable."}), 503

    # Sort merged events by timestamp descending, then paginate
    events.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
    total = len(events)
    page = events[offset:offset + limit]
    has_more = total > offset + limit

    return jsonify({"events": page, "total": total, "hasMore": has_more}), 200


@app.route("/api/admin/audit-log", methods=["GET"])
@limiter.limit("30 per minute")
@protect
def admin_audit_log():
    """Return recent admin mutation actions for the audit trail view.

    Query params:
    - action: comma-separated subset of action names (default: all)
    - limit: page size, 1-200 (default: 50)
    - offset: pagination offset (default: 0)

    Note: admin auth here is a single shared password with no per-user claims,
    so entries are attributed by IP/User-Agent, not a distinguishable admin identity.
    """
    if admin_audit_collection is None:
        return jsonify({"entries": [], "total": 0, "hasMore": False}), 200

    action_param = (request.args.get("action") or "").strip()
    requested_actions = [a for a in action_param.split(",") if a]

    try:
        limit = int(request.args.get("limit", 50))
    except (TypeError, ValueError):
        limit = 50
    limit = max(1, min(limit, 200))

    try:
        offset = int(request.args.get("offset", 0))
    except (TypeError, ValueError):
        offset = 0
    offset = max(0, offset)

    query = {"action": {"$in": requested_actions}} if requested_actions else {}

    try:
        total = admin_audit_collection.count_documents(query)
        docs = list(
            admin_audit_collection.find(query).sort("createdAt", -1).skip(offset).limit(limit)
        )
    except Exception as exc:
        app.logger.error(f"Failed to read admin audit log: {exc}")
        return jsonify({"message": "Failed to read audit log."}), 500

    entries = [{
        "id": str(doc.get("_id", "")),
        "action": doc.get("action"),
        "targetType": doc.get("targetType"),
        "targetId": doc.get("targetId"),
        "ip": doc.get("ip"),
        "userAgent": doc.get("userAgent"),
        "details": doc.get("details"),
        "timestamp": isoformat_or_none(doc.get("createdAt")),
    } for doc in docs]

    return jsonify({"entries": entries, "total": total, "hasMore": offset + limit < total}), 200


def purge_bot_analytics(cutoff: datetime, dry_run: bool = True) -> dict:
    """Find (and unless dry_run, delete) bot hits recorded since `cutoff`, re-judged
    by the current `_is_bot_user_agent`: visitor sessions, party view/redirect
    events, and the matching increments on the per-party counters."""
    bot_visitor_ids: list = []
    if visitor_analytics_collection is not None:
        for doc in visitor_analytics_collection.find({"createdAt": {"$gte": cutoff}}, {"userAgent": 1}):
            if _is_bot_user_agent(doc.get("userAgent")):
                bot_visitor_ids.append(doc["_id"])

    bot_event_ids: list = []
    per_party: dict[str, dict[str, int]] = {}
    if analytics_collection is not None:
        query = {"createdAt": {"$gte": cutoff}, "category": "party"}
        for doc in analytics_collection.find(query, {"userAgent": 1, "partyId": 1, "action": 1}):
            if not _is_bot_user_agent(doc.get("userAgent")):
                continue
            bot_event_ids.append(doc["_id"])
            metric = "redirects" if doc.get("action") == "redirect" else "views"
            counts = per_party.setdefault(str(doc.get("partyId") or ""), {"views": 0, "redirects": 0})
            counts[metric] += 1
    per_party.pop("", None)

    if not dry_run:
        if bot_visitor_ids:
            visitor_analytics_collection.delete_many({"_id": {"$in": bot_visitor_ids}})
        if bot_event_ids:
            analytics_collection.delete_many({"_id": {"$in": bot_event_ids}})
        if party_analytics_collection is not None:
            for party_id, counts in per_party.items():
                party_analytics_collection.update_one(
                    {"partyId": party_id}, {"$inc": {k: -v for k, v in counts.items() if v}}
                )
            for metric in ("views", "redirects"):
                party_analytics_collection.update_many({metric: {"$lt": 0}}, {"$set": {metric: 0}})

    return {
        "dryRun": dry_run,
        "since": cutoff.isoformat(),
        "visitorSessions": len(bot_visitor_ids),
        "partyEvents": len(bot_event_ids),
        "byParty": per_party,
    }


@app.route("/api/admin/analytics/purge-bots", methods=["POST"])
@protect
def admin_purge_bot_analytics():
    """Remove bot hits already stored. Dry run unless `?dryRun=0`.
    `hours` (1-840, default 48) bounds how far back to look."""
    try:
        hours = int(request.args.get("hours", 48))
    except (TypeError, ValueError):
        hours = 48
    hours = max(1, min(hours, 24 * 35))
    dry_run = request.args.get("dryRun", "1") != "0"
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    try:
        result = purge_bot_analytics(cutoff, dry_run=dry_run)
    except Exception as exc:
        app.logger.error(f"Bot purge failed: {exc}")
        return jsonify({"message": "Bot purge failed."}), 500
    if not dry_run:
        record_admin_action("purge_bot_analytics", "analytics", None, {
            "hours": hours, "visitorSessions": result["visitorSessions"], "partyEvents": result["partyEvents"],
        })
    return jsonify(result), 200


@app.route("/api/admin/analytics/visitors", methods=["GET"])
@protect
def analytics_visitors():
    """Return detailed visitor data with device, browser, traffic source info."""
    if visitor_analytics_collection is None:
        return jsonify({"message": "Analytics datastore unavailable."}), 503

    range_param = request.args.get("range", "24h")
    now = datetime.now(timezone.utc)

    if range_param == "7d":
        cutoff = now - timedelta(days=7)
    elif range_param == "30d":
        cutoff = now - timedelta(days=30)
    else:
        cutoff = now - timedelta(hours=24)

    try:
        try:
            docs = list(visitor_analytics_collection.find({"createdAt": {"$gte": cutoff}}))
        except TypeError:
            docs = list(visitor_analytics_collection.find())
    except Exception as exc:
        app.logger.error(f"Failed to read visitor analytics: {exc}")
        return jsonify({"message": "Failed to read visitor analytics."}), 500

    # Build aggregated breakdowns
    device_counts = {}
    browser_counts = {}
    os_counts = {}
    source_counts = {}
    language_counts = {}
    referrer_domains = {}
    total = 0

    visitors_list = []
    for doc in docs:
        created_at = parse_datetime(doc.get("createdAt"))
        if created_at and created_at < cutoff:
            continue
        total += 1

        device = doc.get("deviceType") or _parse_device_type(doc.get("userAgent"))
        browser = doc.get("browser") or _parse_browser(doc.get("userAgent"))
        os_name = doc.get("os") or _parse_os(doc.get("userAgent"))
        source = doc.get("trafficSource") or _parse_referrer_source(doc.get("referer"), (doc.get("utm") or {}).get("source"))
        lang = doc.get("language") or "unknown"

        device_counts[device] = device_counts.get(device, 0) + 1
        browser_counts[browser] = browser_counts.get(browser, 0) + 1
        os_counts[os_name] = os_counts.get(os_name, 0) + 1
        source_counts[source] = source_counts.get(source, 0) + 1
        language_counts[lang] = language_counts.get(lang, 0) + 1

        ref = doc.get("referer")
        if ref:
            try:
                domain = urlparse(ref).netloc or ref
                referrer_domains[domain] = referrer_domains.get(domain, 0) + 1
            except Exception:
                pass

        visitors_list.append({
            "sessionId": doc.get("sessionId"),
            "timestamp": isoformat_or_none(doc.get("createdAt")),
            "deviceType": device,
            "browser": browser,
            "os": os_name,
            "trafficSource": source,
            "referer": doc.get("referer"),
            "language": lang,
            "screen": doc.get("screen"),
            "pageUrl": doc.get("pageUrl"),
            "utm": doc.get("utm"),
        })

    visitors_list.sort(key=lambda v: v.get("timestamp") or "", reverse=True)

    def to_breakdown(d):
        items = sorted(d.items(), key=lambda x: x[1], reverse=True)
        return [{"label": k, "count": v, "percent": round(v / total * 100, 1) if total > 0 else 0} for k, v in items]

    return jsonify({
        "total": total,
        "range": range_param,
        "devices": to_breakdown(device_counts),
        "browsers": to_breakdown(browser_counts),
        "operatingSystems": to_breakdown(os_counts),
        "trafficSources": to_breakdown(source_counts),
        "languages": to_breakdown(language_counts),
        "topReferrers": to_breakdown(referrer_domains),
        "visitors": visitors_list[:300],
    }), 200


@app.route("/api/admin/analytics/detailed", methods=["GET"])
@protect
def analytics_detailed():
    """Return time-series analytics for visits, views, and purchases."""
    start_str = request.args.get("start")
    end_str = request.args.get("end")
    range_param = request.args.get("range", "7d")
    interval = request.args.get("interval", "day")
    party_slug = request.args.get("partyId")
    
    now = datetime.now(timezone.utc)
    
    start = None
    end = None
    
    # Parse provided dates
    if start_str and end_str:
        start = parse_datetime(start_str)
        end = parse_datetime(end_str)
    
    # Use presets if no custom range
    if not start:
        if range_param == "24h":
            start = now - timedelta(hours=24)
            end = now
        elif range_param == "30d":
            start = now - timedelta(days=30)
            end = now
        else:
            # default 7d
            start = now - timedelta(days=7)
            end = now
            
    if not end:
        end = now

    if party_slug:
        # Validate party existence to prevent confusion (e.g. passing "hour" as partyId)
        if not find_party_for_analytics(party_slug, party_slug):
             return jsonify({"message": f"Party '{party_slug}' not found."}), 404

    try:
        data = build_time_series_analytics(start, end, interval, party_slug)
    except RuntimeError:
        return jsonify({"message": "Analytics datastore unavailable."}), 503
    except Exception as exc:
        app.logger.error(f"Failed to build detailed analytics: {exc}")
        return jsonify({"message": "Failed to build detailed analytics."}), 500
        
    return jsonify({
        "data": data,
        "range": range_param,
        "interval": interval,
        "partyId": party_slug
    }), 200


@app.route("/api/admin/analytics/sales", methods=["GET"])
@limiter.limit("30 per minute")
@protect
def analytics_sales():
    """
    Real per-party ticket sales (from the sales tracker), joined by
    goOutEventId. Authenticated — this is the only place ticket/revenue
    numbers are exposed; never add these fields to the public
    /api/analytics/summary payload.
    """
    try:
        data = _admin_cached("sales", build_sales_by_party, stamp=_sales_log_stamp())
    except RuntimeError:
        return jsonify({"message": "Sales datastore unavailable."}), 503
    except Exception as exc:
        app.logger.error(f"Failed to build sales analytics: {exc}")
        return jsonify({"message": "Failed to build sales analytics."}), 500
    return jsonify({"data": data}), 200


def build_attribution(days: int = 30) -> dict:
    """Acquisition-channel breakdown: views -> buy click-outs -> estimated revenue.

    Channel comes from the first-touch fields the website attaches to every
    view/redirect beacon (see classify_channel). Events recorded before that
    shipped carry no `channel` and are reported as "untracked" rather than
    guessed at.

    GoOut exposes no per-order source, so `estRevenue` is an ESTIMATE: each
    party's windowed commission revenue is split across channels in
    proportion to that party's click-outs by channel, then summed. Parties
    with sales but zero tracked click-outs land in `unattributedRevenue`.
    """
    if analytics_collection is None or parties_collection is None:
        raise RuntimeError("Analytics datastore unavailable")

    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    pipeline = [
        {"$match": {"category": "party", "createdAt": {"$gte": cutoff}}},
        {"$group": {
            "_id": {
                "channel": {"$ifNull": ["$channel", "untracked"]},
                "action": "$action",
                "partyId": "$partyId",
            },
            "events": {"$sum": 1},
            "sessions": {"$addToSet": "$sessionId"},
        }},
    ]

    views: dict[str, int] = {}
    view_sessions: dict[str, set] = {}
    redirects: dict[str, int] = {}
    redirect_sessions: dict[str, set] = {}
    redirects_by_party_channel: dict[str, dict[str, int]] = {}
    for doc in analytics_collection.aggregate(pipeline):
        key = doc.get("_id") or {}
        channel = key.get("channel") or "untracked"
        sessions = {sid for sid in (doc.get("sessions") or []) if sid}
        count = int(doc.get("events") or 0)
        if key.get("action") == "redirect":
            redirects[channel] = redirects.get(channel, 0) + count
            redirect_sessions.setdefault(channel, set()).update(sessions)
            pid = key.get("partyId")
            if pid:
                per = redirects_by_party_channel.setdefault(str(pid), {})
                per[channel] = per.get(channel, 0) + count
        else:
            views[channel] = views.get(channel, 0) + count
            view_sessions.setdefault(channel, set()).update(sessions)

    est_revenue: dict[str, float] = {}
    unattributed = 0.0
    _, party_by_event_id = _load_party_index()
    for go_out_id, totals in _sales_totals_by_event_id(cutoff=cutoff).items():
        party = party_by_event_id.get(go_out_id)
        revenue = float(totals.get("totalRevenue") or 0.0)
        per = redirects_by_party_channel.get(party["partyId"]) if party else None
        total_clicks = sum(per.values()) if per else 0
        if not per or total_clicks == 0:
            unattributed += revenue
            continue
        for channel, clicks in per.items():
            est_revenue[channel] = est_revenue.get(channel, 0.0) + revenue * clicks / total_clicks

    channels = []
    for channel in set(views) | set(redirects) | set(est_revenue):
        v_sessions = len(view_sessions.get(channel, ()))
        r_sessions = len(redirect_sessions.get(channel, ()))
        channels.append({
            "channel": channel,
            "views": views.get(channel, 0),
            "viewSessions": v_sessions,
            "redirects": redirects.get(channel, 0),
            "redirectSessions": r_sessions,
            "clickOutRate": round(r_sessions / v_sessions, 4) if v_sessions else None,
            "estRevenue": round(est_revenue.get(channel, 0.0), 2),
        })
    channels.sort(key=lambda c: (c["estRevenue"], c["redirects"], c["views"]), reverse=True)

    tracking_since = None
    try:
        first = analytics_collection.find_one(
            {"category": "party", "channel": {"$exists": True}},
            {"createdAt": 1},
            sort=[("createdAt", 1)],
        )
        if first and first.get("createdAt"):
            tracking_since = isoformat_or_none(first["createdAt"])
    except Exception as exc:  # pragma: no cover - informational only
        app.logger.warning(f"attribution trackingSince lookup failed: {exc}")

    return {
        "days": days,
        "trackingSince": tracking_since,
        "channels": channels,
        "unattributedRevenue": round(unattributed, 2),
        "note": "estRevenue splits each party's commission by its click-outs per channel; GoOut gives no per-order source.",
    }


@app.route("/api/admin/analytics/attribution", methods=["GET"])
@limiter.limit("30 per minute")
@protect
def analytics_attribution():
    """Acquisition-channel funnel (views, click-outs, click-out rate, estimated
    revenue). Query param: days (default 30, max 180). Authenticated because
    it derives from commission revenue."""
    try:
        days = int(request.args.get("days", 30))
    except (TypeError, ValueError):
        days = 30
    days = max(1, min(days, 180))
    try:
        data = build_attribution(days=days)
    except RuntimeError:
        return jsonify({"message": "Analytics datastore unavailable."}), 503
    except Exception as exc:
        app.logger.error(f"Failed to build attribution: {exc}")
        return jsonify({"message": "Failed to build attribution analytics."}), 500
    return jsonify(data), 200


_EXPORT_PARTY_PROJECTION = {
    "name": 1, "slug": 1, "date": 1, "startsAt": 1, "goOutEventId": 1, "mergedInto": 1,
    "listingStatus": 1, "region": 1, "location": 1, "musicType": 1, "ticketPrice": 1,
}
# No clientIp / userAgent / full referer: the file leaves the system.
_EXPORT_CLICK_PROJECTION = {
    "_id": 0, "createdAt": 1, "partyId": 1, "partyName": 1, "channel": 1, "deviceType": 1,
    "firstSource": 1, "firstMedium": 1, "firstCampaign": 1, "firstReferrerHost": 1,
    "landingPath": 1, "waCode": 1, "sessionId": 1, "referer": 1,
}
# Only these two endone_stats paths: the rest holds buyer lists.
_EXPORT_SNAPSHOT_PROJECTION = {
    "_id": 0, "go_out_id": 1, "account_id": 1, "views": 1, "real_own_revenue": 1,
    "endone_stats.ticket_stats": 1, "endone_stats.sales_per_date.dates": 1,
}


def _israel_midnight_utc(day: str) -> datetime:
    local = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=JERUSALEM_TZ)
    return local.astimezone(timezone.utc)


def load_export(start: datetime | None, end: datetime) -> dict:
    """Read the window from Mongo (views grouped there, never pulled raw) and join it."""
    if analytics_collection is None or parties_collection is None or goout_sales_log_collection is None:
        raise RuntimeError("Analytics datastore unavailable")
    window = {"$gte": start, "$lt": end} if start else {"$lt": end}
    match = {"category": "party", "createdAt": window}

    def load_parties():
        return {str(p["_id"]): p for p in fetch_all_documents(parties_collection, projection=_EXPORT_PARTY_PROJECTION)
                if p.get("_id") is not None}

    def load_view_buckets():
        return [{
            "partyId": doc["_id"].get("partyId"), "day": doc["_id"].get("day"),
            "action": doc["_id"].get("action"), "channel": doc["_id"].get("channel"),
            "bot": doc["_id"].get("bot"), "count": doc.get("count"),
        } for doc in analytics_collection.aggregate([
            {"$match": match},
            {"$group": {"_id": {
                "partyId": "$partyId", "action": "$action", "channel": "$channel",
                "bot": {"$eq": ["$deviceType", "bot"]},
                "day": {"$dateToString": {"format": "%Y-%m-%d", "date": "$createdAt", "timezone": "Asia/Jerusalem"}},
            }, "count": {"$sum": 1}}},
        ], allowDiskUse=True)]

    def load_unique_sessions():
        unique_sessions: dict[str, dict] = {}
        for doc in analytics_collection.aggregate([
            {"$match": {**match, "sessionId": {"$nin": [None, ""]}}},
            {"$group": {"_id": {"partyId": "$partyId", "action": "$action", "sessionId": "$sessionId"}}},
            {"$group": {"_id": {"partyId": "$_id.partyId", "action": "$_id.action"}, "n": {"$sum": 1}}},
        ], allowDiskUse=True):
            pid = doc["_id"].get("partyId")
            if pid:
                unique_sessions.setdefault(str(pid), {})[doc["_id"].get("action")] = doc.get("n") or 0
        return unique_sessions

    def load_clicks():
        # Clicks from 24h before the window too, so a sale right after it opens
        # still sees the click that led to it.
        click_window = {"$gte": start - export_data.CLICK_TO_SALE_WINDOW, "$lt": end} if start else {"$lt": end}
        clicks = []
        for click in analytics_collection.find({"category": "party", "action": "redirect", "createdAt": click_window},
                                               _EXPORT_CLICK_PROJECTION):
            referer = click.pop("referer", None)
            if referer and not click.get("firstReferrerHost"):
                click["refererHost"] = urlparse(referer).hostname
            clicks.append(click)
        return clicks

    def load_sales():
        return list(goout_sales_log_collection.find(
            {"recorded_at": window},
            {"_id": 0, "account_id": 1, "go_out_id": 1, "event_name": 1, "delta_confirmed": 1,
             "delta_event_revenue": 1, "ticket_price": 1, "revenue_earned": 1, "recorded_at": 1,
             "source": 1, "double_count_fix": 1, "fee_change": 1},
        ))

    def load_snapshots():
        if goout_sales_collection is None:
            return []
        return fetch_all_documents(goout_sales_collection, projection=_EXPORT_SNAPSHOT_PROJECTION)

    # Seven independent reads over the slow Render<->Atlas link: ~21s one after
    # another, about as long as the slowest one (the view grouping) in parallel.
    loaders = {"parties": load_parties, "view_buckets": load_view_buckets,
               "unique_sessions": load_unique_sessions, "clicks": load_clicks,
               "sales": load_sales, "snapshots": load_snapshots,
               "lifetime_by_event": lambda: _sales_totals_by_event_id(cutoff=None)}
    with ThreadPoolExecutor(max_workers=len(loaders)) as pool:
        futures = {name: pool.submit(fn) for name, fn in loaders.items()}
        loaded = {name: future.result() for name, future in futures.items()}

    return export_data.build_export(start=start, end=end, now=datetime.now(timezone.utc), **loaded)


@app.route("/api/admin/export", methods=["GET"])
@limiter.limit("10 per minute")
@protect
def admin_export():
    """Everything in one window for the admin's Excel export (see export_data.py).
    Query: from=YYYY-MM-DD (omit for all time), to=YYYY-MM-DD (inclusive, default
    today), both Israel-local days."""
    today = datetime.now(JERUSALEM_TZ).strftime("%Y-%m-%d")
    raw_from = (request.args.get("from") or "").strip()
    raw_to = (request.args.get("to") or "").strip() or today
    try:
        start = _israel_midnight_utc(raw_from) if raw_from else None
        end = _israel_midnight_utc(raw_to) + timedelta(days=1)
    except ValueError:
        return jsonify({"message": "Dates must be YYYY-MM-DD."}), 400
    if start and start >= end:
        return jsonify({"message": "'from' must be on or before 'to'."}), 400
    try:
        data = _admin_cached(f"export:{raw_from}:{raw_to}", lambda: load_export(start, end),
                             stamp=_sales_log_stamp())
    except RuntimeError:
        return jsonify({"message": "Analytics datastore unavailable."}), 503
    except Exception as exc:
        app.logger.error(f"Failed to build export: {exc}")
        return jsonify({"message": "Failed to build export."}), 500
    return jsonify(data), 200


@app.route("/api/admin/analytics/funnel", methods=["GET"])
@limiter.limit("30 per minute")
@protect
def analytics_funnel():
    """
    Conversion funnel — views → GoOut redirect clicks → confirmed GoOut
    purchases — site-wide and per party. Query params: days (default 30,
    max 180), realMonth (YYYY-MM, or "all" — filters real GoOut views/revenue
    by the event's own date, since that data is a lifetime snapshot per event
    with no windowed-delta equivalent). Authenticated for the same reason as
    /api/admin/analytics/sales.
    """
    try:
        days = int(request.args.get("days", 30))
    except (TypeError, ValueError):
        days = 30
    days = max(1, min(days, 180))

    real_month = (request.args.get("realMonth") or "").strip()
    if real_month and not re.fullmatch(r"\d{4}-\d{2}", real_month):
        real_month = ""

    try:
        data = _admin_cached(
            f"funnel:{days}:{real_month}",
            lambda: build_party_funnel(days=days, real_month=real_month or None),
            stamp=_sales_log_stamp(),
        )
    except RuntimeError:
        return jsonify({"message": "Analytics datastore unavailable."}), 503
    except Exception as exc:
        app.logger.error(f"Failed to build party funnel: {exc}")
        return jsonify({"message": "Failed to build funnel analytics."}), 500
    return jsonify(data), 200


_PROMO_PARTY_PROJECTION = {
    "name": 1, "slug": 1, "date": 1, "startsAt": 1, "goOutEventId": 1,
    "goOutUrl": 1, "originalUrl": 1, "canonicalUrl": 1, "location": 1,
    "musicType": 1, "age": 1, "ticketPrice": 1, "referralCode": 1,
    "hidden": 1, "isPromotion": 1, "listingStatus": 1, "commission": 1,
}


def _int_arg(name: str, default: int, lo: int, hi: int) -> int:
    args = getattr(request, "args", None) or {}
    try:
        value = int(args.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(lo, min(value, hi))


def build_whatsapp_promo(days: int = 7, limit: int = 12) -> dict:
    """
    Rank upcoming parties by expected commission and draft WhatsApp messages
    for them (see promo.py). Ticket/revenue-derived, so admin-only.
    """
    if parties_collection is None:
        raise RuntimeError("Parties datastore unavailable")
    now = datetime.now(timezone.utc)
    referral = default_referral_code()
    parties: list[dict] = []
    for party in fetch_all_documents(parties_collection, projection=_PROMO_PARTY_PROJECTION):
        if listings.is_hidden(party):
            continue  # not on the site — a promo link to it would 404 or redirect
        party = dict(party)
        party["_id"] = str(party.get("_id"))
        apply_default_referral(party, referral)
        parties.append(party)

    sales_by_event_id = _sales_totals_by_event_id(cutoff=now - timedelta(days=30))
    accounts_by_event_id = _accounts_by_event_id()

    candidates = promo.rank_promo_candidates(
        parties,
        sales_by_event_id=sales_by_event_id,
        accounts_by_event_id=accounts_by_event_id,
        now=now,
        days=days,
        limit=limit,
        account1_referral=ACCOUNT1_REFERRAL_CODE,
    )
    return {
        "days": days,
        "limit": limit,
        "generatedAt": now.isoformat(),
        "candidates": candidates,
        "digest": promo.format_digest_message(candidates, days=days),
    }


# Optional: account1's referral code, so an account1 party with no sales yet is
# still recognised by its link (otherwise tier comes from goout_sales accounts).
ACCOUNT1_REFERRAL_CODE = os.environ.get("ACCOUNT1_REFERRAL_CODE", "").strip() or None


def _accounts_by_event_id() -> dict[str, set[str]]:
    accounts: dict[str, set[str]] = {}
    for doc in fetch_all_documents(goout_sales_collection, projection={"go_out_id": 1, "account_id": 1}):
        if doc.get("go_out_id") and doc.get("account_id"):
            accounts.setdefault(str(doc["go_out_id"]), set()).add(str(doc["account_id"]))
    return accounts


@app.route("/api/admin/parties/commission", methods=["GET"])
@limiter.limit("30 per minute")
@protect
def admin_party_commission():
    """Our commission per ticket and lifetime earnings for every upcoming party,
    keyed by party id (used by the admin's holiday-pages screen)."""
    if parties_collection is None:
        return jsonify({"message": "Parties datastore unavailable."}), 503
    try:
        now = datetime.now(timezone.utc)
        parties = fetch_all_documents(parties_collection, projection={
            "date": 1, "startsAt": 1, "goOutEventId": 1, "ticketPrice": 1, "referralCode": 1, "commission": 1,
        })
        data = promo.commission_by_party(
            parties,
            sales_by_event_id=_sales_totals_by_event_id(cutoff=None),
            accounts_by_event_id=_accounts_by_event_id(),
            now=now,
            account1_referral=ACCOUNT1_REFERRAL_CODE,
        )
    except Exception as exc:
        app.logger.error(f"Failed to build party commission: {exc}")
        return jsonify({"message": "Failed to build party commission."}), 500
    return jsonify({"generatedAt": now.isoformat(), "parties": data}), 200


@app.route("/api/admin/promo/whatsapp", methods=["GET"])
@limiter.limit("30 per minute")
@protect
def promo_whatsapp():
    """
    Ready-to-paste WhatsApp promo drafts for the parties most worth pushing in
    the next `days` days (1-30, default 7), best first, plus a single roundup
    ("digest") message. `limit` caps candidates (1-50, default 12).
    """
    days = _int_arg("days", 7, 1, 30)
    limit = _int_arg("limit", 12, 1, 50)
    try:
        data = build_whatsapp_promo(days=days, limit=limit)
    except RuntimeError:
        return jsonify({"message": "Parties datastore unavailable."}), 503
    except Exception as exc:
        app.logger.error(f"Failed to build WhatsApp promo drafts: {exc}")
        return jsonify({"message": "Failed to build promo drafts."}), 500
    return jsonify(data), 200


_RANKING_PARTY_PROJECTION = {
    "name": 1, "slug": 1, "date": 1, "startsAt": 1, "goOutEventId": 1, "ticketPrice": 1,
    "referralCode": 1, "soldOut": 1, "listingStatus": 1, "commission": 1, "imageUrl": 1,
}


@app.route("/api/admin/ranking", methods=["GET"])
@limiter.limit("30 per minute")
@protect
def admin_ranking():
    """Upcoming listed parties in site order: our ₪ per ticket (with the
    party's own commission deal if set), buy likelihood, and the score the
    site sorts by. Reads fresh inputs, not the 10-minute cache."""
    if parties_collection is None:
        return jsonify({"message": "Parties datastore unavailable."}), 503
    try:
        now_local = _local_now()
        parties = [p for p in fetch_all_documents(parties_collection, projection=_RANKING_PARTY_PROJECTION)
                   if not listings.is_hidden(p) and listings.is_upcoming(p, now_local)]
        _ranking_inputs_cache.update(value=None, fetched_at=0.0)
        ranking = _rank(parties)
    except Exception as exc:
        app.logger.error(f"Failed to build ranking: {exc}")
        return jsonify({"message": "Failed to build ranking."}), 500
    rows = []
    for party in parties:
        row = ranking.get(str(party["_id"]))
        if not row:
            continue
        rows.append({**row, "name": party.get("name"), "slug": party.get("slug"),
                     "date": party.get("date") or party.get("startsAt"), "imageUrl": party.get("imageUrl")})
    rows.sort(key=lambda r: r["position"])
    return jsonify({
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "defaults": {"account1FlatFee": promo.ACCOUNT1_FLAT_FEE, "account2Percent": promo.ACCOUNT2_PCT * 100},
        "parties": rows,
    }), 200


@app.route("/api/admin/parties/<party_id>/commission", methods=["PUT"])
@limiter.limit("60 per minute")
@protect
def set_party_commission(party_id):
    """Set this party's own commission deal: {type: "fixed", value: ₪ per
    ticket} or {type: "percent", value: % of the ticket price}. {type: null}
    goes back to the account default."""
    if parties_collection is None:
        return jsonify({"message": "Parties datastore unavailable."}), 503
    data = request.get_json(silent=True) or {}
    clearing = data.get("type") is None
    commission = None if clearing else promo.clean_commission(data)
    if not clearing and commission is None:
        return jsonify({"message": "Body must be {type: 'fixed'|'percent', value: number} (percent 0-100), or {type: null}."}), 400
    try:
        obj_id = ObjectId(party_id)
        party = parties_collection.find_one({"_id": obj_id}, {"name": 1, "commission": 1})
    except Exception:
        return jsonify({"message": "Invalid ID."}), 400
    if not party:
        return jsonify({"message": "Party not found."}), 404
    update = {"$unset": {"commission": ""}} if clearing else {"$set": {"commission": commission}}
    parties_collection.update_one({"_id": obj_id}, update)
    _parties_cache.clear()
    record_admin_action("set_party_commission", "party", party_id,
                        {"name": party.get("name"), "old": party.get("commission"), "new": commission})
    return jsonify({"message": "Commission saved.", "commission": commission}), 200


@app.route("/analytics", methods=["GET"])
def analytics_page():
    """Render a lightweight HTML dashboard summarizing analytics events."""
    try:
        summary = build_analytics_summary()
    except RuntimeError:
        body = """<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Analytics</title></head><body><h1>Analytics</h1><p>Analytics datastore unavailable.</p></body></html>"""
        return body, 503, {"Content-Type": "text/html; charset=utf-8"}
    except Exception as exc:  # pragma: no cover - defensive
        app.logger.error(f"Failed to render analytics dashboard: {exc}")
        body = """<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Analytics</title></head><body><h1>Analytics</h1><p>Unable to render analytics dashboard.</p></body></html>"""
        return body, 500, {"Content-Type": "text/html; charset=utf-8"}

    parties = summary.get("parties", [])
    unique_visitors = summary.get("uniqueVisitors24h", 0)

    if parties:
        rows = "".join(
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(value))}</td>"
                for value in (
                    item.get("name") or "",
                    item.get("slug") or "",
                    item.get("date") or "",
                    item.get("views", 0),
                    item.get("redirects", 0),
                )
            )
            + "</tr>"
            for item in parties
        )
    else:
        rows = "<tr><td colspan='5'>No live parties found.</td></tr>"

    body = f"""<!doctype html>
<html lang='en'>
  <head>
    <meta charset='utf-8'>
    <title>Analytics dashboard</title>
    <meta name='viewport' content='width=device-width, initial-scale=1'>
    <style>
      body {{ font-family: system-ui, -apple-system, 'Segoe UI', sans-serif; margin: 0; padding: 2rem; background-color: #f8fafc; color: #0f172a; }}
      h1 {{ margin-top: 0; }}
      section {{ background: #ffffff; padding: 1.5rem; margin-bottom: 1.5rem; border-radius: 12px; box-shadow: 0 10px 20px rgba(15, 23, 42, 0.08); }}
      table {{ width: 100%; border-collapse: collapse; margin-top: 0.5rem; }}
      th, td {{ text-align: left; padding: 0.5rem; border-bottom: 1px solid #e2e8f0; }}
      th {{ font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.08em; color: #475569; }}
      td {{ font-size: 0.95rem; }}
      .stats {{ display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 2rem; }}
      .stat {{ background: linear-gradient(135deg, #6366f1, #8b5cf6); color: white; padding: 1.25rem 1.5rem; border-radius: 16px; min-width: 200px; box-shadow: 0 20px 25px -15px rgba(99, 102, 241, 0.8); }}
      .stat strong {{ display: block; font-size: 2rem; line-height: 1.1; margin-bottom: 0.25rem; }}
    </style>
  </head>
  <body>
    <h1>Parties247 analytics</h1>
    <div class='stats'>
      <div class='stat'>
        <strong>{unique_visitors}</strong>
        <span>Unique visitors (last 24h)</span>
      </div>
      <div class='stat'>
        <strong>{len(parties)}</strong>
        <span>Live parties tracked</span>
      </div>
    </div>
    <section>
      <h2>Live party performance</h2>
      <table>
        <thead>
          <tr>
            <th>Name</th>
            <th>Slug</th>
            <th>Date</th>
            <th>Views</th>
            <th>Redirects</th>
          </tr>
        </thead>
        <tbody>
          {rows}
        </tbody>
      </table>
    </section>
  </body>
</html>"""

    return body, 200, {"Content-Type": "text/html; charset=utf-8"}


OPENAPI_TEMPLATE = {
    "openapi": "3.1.0",
    "info": {
        "title": "Parties247 API",
        "version": "1.0.0",
        "description": "REST API for reading party data and managing the Parties247 catalog.",
        "contact": {
            "name": "Parties247",
            "url": "https://parties247-website.vercel.app",
        },
    },
    "paths": {
        "/api/health": {
            "get": {
                "summary": "Health check",
                "description": "Returns a simple status payload indicating the API is responsive.",
                "responses": {
                    "200": {
                        "description": "Service is healthy.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "status": {"type": "string", "example": "ok"}
                                    },
                                }
                            }
                        },
                    }
                },
            }
        },
        "/api/analytics/visitor": {
            "post": {
                "summary": "Record unique visitor",
                "description": "Mark a visitor session as active within the last 24 hours.",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/AnalyticsVisitorRequest"}
                        }
                    }
                },
                "responses": {
                    "202": {
                        "description": "Visitor was recorded successfully.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string", "example": "Recorded"}
                                    }
                                }
                            }
                        }
                    },
                    "400": {
                        "description": "Invalid analytics payload.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"},
                                        "errors": {"type": "array", "items": {"type": "object"}}
                                    }
                                }
                            }
                        }
                    },
                    "503": {
                        "description": "Analytics datastore unavailable.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"}
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
        "/api/analytics/party-view": {
            "post": {
                "summary": "Record party view",
                "description": "Increment the view counter when a party page is opened.",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/PartyAnalyticsRequest"}
                        }
                    }
                },
                "responses": {
                    "202": {
                        "description": "View was recorded successfully.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string", "example": "Recorded"}
                                    }
                                }
                            }
                        }
                    },
                    "400": {
                        "description": "Invalid analytics payload.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"},
                                        "errors": {"type": "array", "items": {"type": "object"}}
                                    }
                                }
                            }
                        }
                    },
                    "404": {"description": "Party not found."},
                    "410": {"description": "Party archived."},
                    "503": {
                        "description": "Analytics datastore unavailable.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"}
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
        "/api/analytics/party-redirect": {
            "post": {
                "summary": "Record party redirect",
                "description": "Increment the redirect counter when a user clicks a purchase link for the party.",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/PartyAnalyticsRequest"}
                        }
                    }
                },
                "responses": {
                    "202": {
                        "description": "Redirect was recorded successfully.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string", "example": "Recorded"}
                                    }
                                }
                            }
                        }
                    },
                    "400": {
                        "description": "Invalid analytics payload.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"},
                                        "errors": {"type": "array", "items": {"type": "object"}}
                                    }
                                }
                            }
                        }
                    },
                    "404": {"description": "Party not found."},
                    "410": {"description": "Party archived."},
                    "503": {
                        "description": "Analytics datastore unavailable.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"}
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
        "/api/analytics/summary": {
            "get": {
                "summary": "Analytics summary",
                "description": "Retrieve live party analytics including view and redirect totals plus unique visitors recorded in the last 24 hours.",
                "responses": {
                    "200": {
                        "description": "Aggregated analytics counters.",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/AnalyticsSummary"}
                            }
                        }
                    },
                    "503": {
                        "description": "Analytics datastore unavailable.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"}
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
        "/api/admin/analytics/purge-bots": {
            "post": {
                "summary": "Remove stored bot hits",
                "description": "Re-checks visitor sessions and party view/redirect events recorded in the last `hours` against the bot User-Agent list, deletes the bot ones and takes their increments back off the per-party counters. Dry run (counts only) unless dryRun=0. New bot hits are already dropped at ingest.",
                "security": [{"bearerAuth": []}],
                "parameters": [
                    {"name": "hours", "in": "query", "schema": {"type": "integer", "minimum": 1, "maximum": 840, "default": 48}},
                    {"name": "dryRun", "in": "query", "schema": {"type": "string", "enum": ["0", "1"], "default": "1"}},
                ],
                "responses": {
                    "200": {"description": "Counts of bot visitor sessions and party events found (and removed unless dry run), per party."},
                    "401": {"description": "Missing or invalid admin token."},
                },
            }
        },
        "/api/admin/analytics/detailed": {
            "get": {
                "summary": "Detailed time-series analytics",
                "description": "Retrieve hourly or daily analytics metrics including website visits, party views, and purchases. Requires admin authentication.",
                "security": [{"bearerAuth": []}],
                "parameters": [
                    {
                        "name": "start",
                        "in": "query",
                        "schema": {"type": "string", "format": "date-time"},
                        "description": "Start date/time (ISO 8601 format). If not provided, uses preset range."
                    },
                    {
                        "name": "end",
                        "in": "query",
                        "schema": {"type": "string", "format": "date-time"},
                        "description": "End date/time (ISO 8601 format). If not provided, uses preset range."
                    },
                    {
                        "name": "range",
                        "in": "query",
                        "schema": {"type": "string", "enum": ["24h", "7d", "30d"], "default": "7d"},
                        "description": "Preset time range. Ignored if start/end are provided."
                    },
                    {
                        "name": "interval",
                        "in": "query",
                        "schema": {"type": "string", "enum": ["hour", "day"], "default": "day"},
                        "description": "Time bucket granularity for aggregation."
                    },
                    {
                        "name": "partyId",
                        "in": "query",
                        "schema": {"type": "string"},
                        "description": "Optional party slug to filter metrics to a specific party."
                    }
                ],
                "responses": {
                    "200": {
                        "description": "Time-series analytics data.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "data": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "timestamp": {"type": "string", "description": "ISO timestamp or date for the bucket"},
                                                    "visits": {"type": "integer", "description": "Unique website visits in this period"},
                                                    "partyViews": {"type": "integer", "description": "Total party page views in this period"},
                                                    "purchases": {"type": "integer", "description": "Ticket purchase clicks in this period"}
                                                }
                                            }
                                        },
                                        "range": {"type": "string"},
                                        "interval": {"type": "string"},
                                        "partyId": {"type": "string", "nullable": True}
                                    }
                                }
                            }
                        }
                    },
                    "401": {"description": "Unauthorized - valid admin token required."},
                    "503": {"description": "Analytics datastore unavailable."}
                }
            }
        },
        "/api/parties": {
            "get": {
                "summary": "List parties",
                "description": "Fetch the public parties currently tracked by Parties247.",
                "parameters": [
                    {
                        "name": "date",
                        "in": "query",
                        "required": False,
                        "schema": {"type": "string", "format": "date"},
                        "description": "ISO-8601 date (YYYY-MM-DD) used to filter results to a specific calendar day.",
                    },
                    {
                        "name": "upcoming",
                        "in": "query",
                        "required": False,
                        "schema": {"type": "boolean"},
                        "description": "When true, limit results to parties occurring today or later.",
                    },
                ],
                "responses": {
                    "200": {
                        "description": "Array of party objects.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"$ref": "#/components/schemas/Party"},
                                }
                            }
                        },
                    },
                    "400": {
                        "description": "Invalid query parameters.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"},
                                    },
                                },
                            }
                        },
                    },
                    "500": {
                        "description": "Unexpected error fetching parties.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"},
                                        "error": {"type": "string"},
                                    },
                                }
                            }
                        },
                    },
                },
            }
        },
        "/api/events": {
            "get": {
                "summary": "Events feed",
                "description": "Return a denormalized events list used by downstream integrations.",
                "responses": {
                    "200": {
                        "description": "Events response payload.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "generatedAt": {"type": "string", "format": "date-time"},
                                        "items": {
                                            "type": "array",
                                            "items": {"$ref": "#/components/schemas/Event"},
                                        },
                                    },
                                }
                            }
                        },
                    }
                },
            }
        },
        "/api/events/{slug}": {
            "get": {
                "summary": "Event detail",
                "description": "Fetch a single event by slug, including purchase links when available.",
                "parameters": [
                    {
                        "name": "slug",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"},
                        "description": "Event slug, e.g. `thursday-moon-02-10`."
                    }
                ],
                "responses": {
                    "200": {
                        "description": "Event payload containing metadata and purchase URLs.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "generatedAt": {"type": "string", "format": "date-time"},
                                        "event": {"$ref": "#/components/schemas/Event"},
                                    },
                                }
                            }
                        },
                    },
                    "404": {
                        "description": "Event could not be found.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"}
                                    },
                                }
                            }
                        },
                    },
                },
            }
        },
        "/api/cities": {
            "get": {
                "summary": "List cities",
                "description": "Aggregate the number of parties per city.",
                "responses": {
                    "200": {
                        "description": "List of cities with event counts.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "generatedAt": {"type": "string", "format": "date-time"},
                                        "items": {
                                            "type": "array",
                                            "items": {"$ref": "#/components/schemas/Dimension"},
                                        },
                                    },
                                }
                            }
                        },
                    }
                },
            }
        },
        "/api/venues": {
            "get": {
                "summary": "List venues",
                "description": "Aggregate the number of parties per venue.",
                "responses": {
                    "200": {
                        "description": "List of venues with event counts.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "generatedAt": {"type": "string", "format": "date-time"},
                                        "items": {
                                            "type": "array",
                                            "items": {"$ref": "#/components/schemas/Dimension"},
                                        },
                                    },
                                }
                            }
                        },
                    }
                },
            }
        },
        "/api/genres": {
            "get": {
                "summary": "List genres",
                "description": "Aggregate the number of parties per genre.",
                "responses": {
                    "200": {
                        "description": "List of genres with event counts.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "generatedAt": {"type": "string", "format": "date-time"},
                                        "items": {
                                            "type": "array",
                                            "items": {"$ref": "#/components/schemas/Dimension"},
                                        },
                                    },
                                }
                            }
                        },
                    }
                },
            }
        },
        "/api/tags": {
            "get": {
                "summary": "List tags",
                "description": "Return the curated tags available for parties.",
                "responses": {
                    "200": {
                        "description": "List of tags.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"$ref": "#/components/schemas/Tag"},
                                }
                            }
                        },
                    }
                },
            }
        },
        "/api/referral": {
            "get": {
                "summary": "Get referral configuration",
                "description": "Expose the configured default referral code used in external links.",
                "responses": {
                    "200": {
                        "description": "Referral configuration payload.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "referral": {"type": "string", "nullable": True}
                                    },
                                }
                            }
                        },
                    }
                },
            }
        },
        "/api/admin/account-referrals": {
            "get": {
                "summary": "Get each GoOut account's referral code",
                "description": "Returns {account1, account2}. Used by the admin to label which account a referral code belongs to. Admin JWT.",
                "responses": {"200": {"description": "Codes per account."}, "401": {"description": "Unauthorized"}},
            },
            "post": {
                "summary": "Set each GoOut account's referral code",
                "description": "Body {account1, account2}; each 1-64 chars [A-Za-z0-9_-]. Labels only: the scraper's own codes are not changed. Admin JWT.",
                "responses": {"200": {"description": "Saved codes."}, "400": {"description": "Invalid payload"}, "401": {"description": "Unauthorized"}},
            },
        },
        "/api/admin/parties/commission": {
            "get": {
                "summary": "Commission per upcoming party",
                "description": "For every upcoming party, keyed by party id: our commission per ticket (the party's own commission deal if set, else account1 flat ₪15 / account2 6% of the ticket price; perTicketEstimated when the price is unknown) and lifetime tickets/commission from goout_sales_log.",
                "security": [{"bearerAuth": []}],
                "responses": {
                    "200": {
                        "description": "Commission map.",
                        "content": {"application/json": {"schema": {
                            "type": "object",
                            "properties": {
                                "generatedAt": {"type": "string", "format": "date-time"},
                                "parties": {"type": "object", "additionalProperties": {
                                    "type": "object",
                                    "properties": {
                                        "tier": {"type": "string", "enum": ["account1", "account2"]},
                                        "perTicket": {"type": "number"},
                                        "perTicketEstimated": {"type": "boolean"},
                                        "ticketPrice": {"type": "number", "nullable": True},
                                        "ticketsSold": {"type": "integer"},
                                        "earned": {"type": "number"},
                                    },
                                }},
                            },
                        }}},
                    },
                },
            }
        },
        "/api/admin/ranking": {
            "get": {
                "summary": "Site ranking of upcoming parties",
                "description": "Upcoming listed parties in the order the site shows them: perTicket (our ₪ per ticket, from the party's own commission if set, else account1 flat fee / account2 6%), views/redirects (site counters), tickets (lifetime, any of our links), ticketsPer100Views (buy likelihood, shrunk toward the site average), score = perTicket x ticketsPer100Views (expected ₪ per 100 views; 0 when sold out), rankScore (0-100, the only figure the public site gets) and position.",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "{generatedAt, defaults: {account1FlatFee, account2Percent}, parties: [...]}"}},
            }
        },
        "/api/admin/export": {
            "get": {
                "summary": "Data export for one date range (admin Excel download)",
                "description": "Everything that happened in the window, joined per party: site views (grouped per party per Israel day, bots counted like the dashboard and also shown separately), every click to GoOut, every sale row from goout_sales_log (with the clicks on that party in the 24h before it), per-day totals, channels, GoOut's own per-day ticket record and lifetime counters. from/to are Israel-local days, to inclusive; no from = all time. Times are Israel local. No IPs, user agents or buyer details.",
                "security": [{"bearerAuth": []}],
                "parameters": [
                    {"name": "from", "in": "query", "required": False, "schema": {"type": "string", "format": "date"}},
                    {"name": "to", "in": "query", "required": False, "schema": {"type": "string", "format": "date"}},
                ],
                "responses": {"200": {"description": "{range, totals, parties, sales, clicks, daily, partyDaily, channels, goOutDaily}"},
                              "400": {"description": "Bad date."}},
            }
        },
        "/api/admin/parties/{party_id}/commission": {
            "put": {
                "summary": "Set a party's own commission deal",
                "description": "Body {type: 'fixed', value: ₪ per ticket} or {type: 'percent', value: % of the ticket price (0-100)}; {type: null} returns the party to its account default. Used for ranking, promo drafts, duplicate keeping and the commission column; recorded sales keep what the sales tracker logged.",
                "security": [{"bearerAuth": []}],
                "parameters": [{"name": "party_id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "responses": {"200": {"description": "Saved."}, "400": {"description": "Invalid body or id."}, "404": {"description": "Party not found."}},
            }
        },
        "/api/holiday-pages/{slug}": {
            "get": {
                "summary": "Get a holiday page's party curation",
                "description": "Parties pinned to the top of a holiday landing page (in order) and parties hidden from it. Parties not listed keep the default: in the holiday date window, sorted by date.",
                "parameters": [{"name": "slug", "in": "path", "required": True, "schema": {"type": "string"}, "example": "halloween"}],
                "responses": {
                    "200": {
                        "description": "Curation for the page (empty lists when never set).",
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/HolidayCuration"}}},
                    },
                    "400": {"description": "Invalid slug."},
                },
            }
        },
        "/api/admin/holiday-pages/{slug}": {
            "put": {
                "summary": "Set a holiday page's party curation",
                "description": "Replaces the pinned (ordered) and hidden party id lists for a holiday page and revalidates it. A party in both lists stays pinned.",
                "security": [{"bearerAuth": []}],
                "parameters": [{"name": "slug", "in": "path", "required": True, "schema": {"type": "string"}}],
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {
                        "type": "object",
                        "properties": {
                            "partyIds": {"type": "array", "items": {"type": "string"}, "maxItems": 300},
                            "hiddenIds": {"type": "array", "items": {"type": "string"}, "maxItems": 300},
                        },
                    }}},
                },
                "responses": {
                    "200": {"description": "Saved curation.", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/HolidayCuration"}}}},
                    "400": {"description": "Invalid slug or body."},
                },
            }
        },
        "/api/admin/refresh-token": {
            "post": {
                "summary": "Refresh admin token",
                "description": "Exchange a valid, or recently expired (up to 14 days), admin JWT for a fresh 30-day token without re-sending the password. Intended for unattended jobs that only hold a token.",
                "security": [{"bearerAuth": []}],
                "responses": {
                    "200": {
                        "description": "New JWT issued.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "token": {"type": "string"},
                                        "expiresAt": {"type": "string", "format": "date-time"},
                                    },
                                }
                            }
                        },
                    },
                    "401": {"description": "Missing, invalid, or too-old token."},
                },
            }
        },
        "/api/admin/refresh-content": {
            "post": {
                "summary": "Request a full listing sync",
                "description": "Asks the goout-scraper VM's next Listing Guard sync (within 30 minutes) to be a full one: GoOut page + ticket tiers for every upcoming party. Same effect as /api/admin/update-prices; nothing is scraped by this request itself.",
                "security": [{"bearerAuth": []}],
                "responses": {
                    "200": {
                        "description": "Scan completed.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"},
                                        "details": {
                                            "type": "object",
                                            "properties": {
                                                "checked": {"type": "integer"},
                                                "updated": {"type": "integer"},
                                            },
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "401": {"description": "Missing or invalid admin token."},
                },
            }
        },
        "/api/admin/listings/issues": {
            "get": {
                "summary": "Listing Guard review queue",
                "description": "Open listing issues (duplicates, unclassified free tiers, vague locations, title/date mismatches, live-page mismatches) with a card per involved party. ?status=open|resolved|ignored|auto_fixed|all.",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "OK"}, "401": {"description": "Missing or invalid admin token."}},
            }
        },
        "/api/admin/listings/issues/{issueId}/resolve": {
            "post": {
                "summary": "Answer a listing issue",
                "description": "Body depends on the issue type: duplicate {decision: keep, keeperId, remember} or {decision: different, remember}; zero_tier {decision: free|not_free}; location_vague {decision: set, location}; any type {decision: ignore|hide}. The answer is stored, so the same question is never asked again.",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "OK"}, "401": {"description": "Missing or invalid admin token."}},
            }
        },
        "/api/admin/listings/changes": {
            "get": {
                "summary": "What the sync changed",
                "description": "Field-level change log of the Listing Guard (old value, new value, reason). ?hours=24&partyId=.",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "OK"}, "401": {"description": "Missing or invalid admin token."}},
            }
        },
        "/api/admin/listings/hidden": {
            "get": {
                "summary": "Unlisted upcoming parties",
                "description": "Upcoming parties that exist but are not listed: test events, vanished GoOut pages, merged duplicates, hidden by hand. A merged party carries mergedIntoParty {id, name, slug, date, listingStatus} (null if that party is gone).",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "OK"}, "401": {"description": "Missing or invalid admin token."}},
            }
        },
        "/api/admin/listings/{partyId}/status": {
            "post": {
                "summary": "Hide or relist a party",
                "description": "Body {status: live|hidden}. Relisting a merged party also removes its redirect. The choice is locked against the automatic hide rules.",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "OK"}, "401": {"description": "Missing or invalid admin token."}},
            }
        },
        "/api/admin/listings/{partyId}/unlock": {
            "post": {
                "summary": "Unlock a manually edited field",
                "description": "Body {field}. Hands a field the admin edited back to the sync.",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "OK"}, "401": {"description": "Missing or invalid admin token."}},
            }
        },
        "/api/admin/listings/{partyId}/resync": {
            "post": {
                "summary": "Resync one party from GoOut now",
                "description": "Re-reads the GoOut page and ticket tiers for one party from this server and applies the Listing Guard rules.",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "OK"}, "401": {"description": "Missing or invalid admin token."}},
            }
        },
        "/api/internal/listings/targets": {
            "get": {
                "summary": "Listing sync targets (service)",
                "description": "Upcoming parties the goout-scraper VM should fetch, plus whether a full sync was requested. X-Service-Token.",
                
                "responses": {"200": {"description": "OK"}, "401": {"description": "Missing or invalid service token."}},
            }
        },
        "/api/internal/listings/sync": {
            "post": {
                "summary": "Apply a listing sync batch (service)",
                "description": "Body {items: [{partyId, event?, ogImage?, pageStatus?, tiers?}], dryRun?, fullDone?} with at most 60 items. Parses the raw GoOut data, updates price / name / date / location / image / region honouring admin locks, hides test events and vanished pages. X-Service-Token.",
                
                "responses": {"200": {"description": "OK"}, "401": {"description": "Missing or invalid service token."}},
            }
        },
        "/api/internal/listings/audit": {
            "post": {
                "summary": "Run the daily listing audit (service)",
                "description": "Body {account1Referral, siteChecks: [{partyId, status, finalUrl, name, price}], dryRun?}. Detects duplicates and other issues, auto-merges the certain ones into the account1 listing and queues the rest. X-Service-Token.",
                
                "responses": {"200": {"description": "OK"}, "401": {"description": "Missing or invalid service token."}},
            }
        },
        "/api/admin/promo/whatsapp": {
            "get": {
                "summary": "WhatsApp promo drafts",
                "description": "Upcoming parties ranked by expected commission (account1 flat fee first, then account2 percentage), each with a ready-to-paste Hebrew WhatsApp message, plus one roundup digest message.",
                "security": [{"bearerAuth": []}],
                "parameters": [
                    {"name": "days", "in": "query", "schema": {"type": "integer", "minimum": 1, "maximum": 30, "default": 7}},
                    {"name": "limit", "in": "query", "schema": {"type": "integer", "minimum": 1, "maximum": 50, "default": 12}},
                ],
                "responses": {
                    "200": {
                        "description": "Ranked candidates and digest.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "days": {"type": "integer"},
                                        "limit": {"type": "integer"},
                                        "generatedAt": {"type": "string", "format": "date-time"},
                                        "digest": {"type": "string"},
                                        "candidates": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "partyId": {"type": "string"},
                                                    "slug": {"type": "string"},
                                                    "name": {"type": "string"},
                                                    "date": {"type": "string"},
                                                    "dateLabel": {"type": "string"},
                                                    "location": {"type": "string"},
                                                    "tier": {"type": "string", "enum": ["account1", "account2"]},
                                                    "expectedPerTicket": {"type": "number"},
                                                    "ticketsLast30d": {"type": "integer"},
                                                    "revenueLast30d": {"type": "number"},
                                                    "daysUntil": {"type": "number"},
                                                    "score": {"type": "number"},
                                                    "url": {"type": "string"},
                                                    "siteUrl": {"type": "string", "nullable": True},
                                                    "message": {"type": "string"},
                                                    "campaignTemplate": {"type": "string", "description": "Same message with a literal {link} placeholder, for creating a WhatsApp campaign directly."},
                                                },
                                            },
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "401": {"description": "Unauthorized."},
                },
            }
        },
        "/api/admin/wa/facts": {
            "get": {
                "summary": "WhatsApp send facts",
                "description": "One row per (campaign, group): frozen party/message/group context at send time, joined with click/buy-click/reaction/sales outcomes over 1h/6h/24h/72h windows. The dataset behind the future send-time/group recommender. Sales figures are time-window correlations, not verified per-link attribution — GoOut exposes none.",
                "security": [{"bearerAuth": []}],
                "parameters": [
                    {"name": "days", "in": "query", "schema": {"type": "integer", "minimum": 1, "maximum": 180, "default": 14}},
                ],
                "responses": {
                    "200": {
                        "description": "Send facts, most recent first.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "days": {"type": "integer"},
                                        "facts": {"type": "array", "items": {"type": "object"}},
                                    },
                                }
                            }
                        },
                    },
                    "401": {"description": "Unauthorized."},
                },
            }
        },
        "/api/admin/login": {
            "post": {
                "summary": "Obtain admin token",
                "description": "Authenticate with the admin password to receive a JWT for protected endpoints.",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {"password": {"type": "string"}},
                                "required": ["password"],
                            }
                        }
                    },
                },
                "responses": {
                    "200": {
                        "description": "JWT issued.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {"token": {"type": "string"}},
                                }
                            }
                        },
                    },
                    "401": {
                        "description": "Invalid credentials.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {"message": {"type": "string"}},
                                }
                            }
                        },
                    },
                },
            }
        },
        "/api/admin/carousels": {
            "get": {
                "summary": "List carousels",
                "description": "Return the ordered list of carousels with their assigned parties. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "responses": {
                    "200": {
                        "description": "Array of carousels.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"$ref": "#/components/schemas/Carousel"}
                                }
                            }
                        }
                    },
                    "500": {"description": "Error fetching carousels."}
                }
            },
            "post": {
                "summary": "Create a carousel",
                "description": "Create a new carousel at the end of the display order. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "required": ["title"],
                                "properties": {
                                    "title": {"type": "string"},
                                    "partyIds": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                        "description": "Party identifiers to include in the carousel."
                                    }
                                }
                            }
                        }
                    }
                },
                "responses": {
                    "201": {
                        "description": "Carousel created.",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/Carousel"}
                            }
                        }
                    },
                    "400": {"description": "Invalid payload."},
                    "500": {"description": "Error creating carousel."}
                }
            }
        },
        "/api/admin/carousels/{carouselId}": {
            "put": {
                "summary": "Update carousel info",
                "description": "Update carousel metadata such as title or display order. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "parameters": [
                    {
                        "name": "carouselId",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"}
                    }
                ],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "title": {"type": "string"},
                                    "order": {"type": "integer"}
                                }
                            }
                        }
                    }
                },
                "responses": {
                    "200": {
                        "description": "Carousel updated.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"},
                                        "carousel": {"$ref": "#/components/schemas/Carousel"}
                                    }
                                }
                            }
                        }
                    },
                    "400": {"description": "Invalid payload."},
                    "404": {"description": "Carousel not found."},
                    "500": {"description": "Error updating carousel."}
                }
            },
            "delete": {
                "summary": "Delete a carousel",
                "description": "Remove a carousel by identifier. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "parameters": [
                    {
                        "name": "carouselId",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"}
                    }
                ],
                "responses": {
                    "200": {"description": "Carousel deleted."},
                    "404": {"description": "Carousel not found."},
                    "500": {"description": "Error deleting carousel."}
                }
            }
        },
        "/api/admin/carousels/{carouselId}/parties": {
            "get": {
                "summary": "List carousel parties",
                "description": "Return the parties currently assigned to the carousel in order. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "parameters": [
                    {
                        "name": "carouselId",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"}
                    }
                ],
                "responses": {
                    "200": {
                        "description": "Array of party documents.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"$ref": "#/components/schemas/Party"}
                                }
                            }
                        }
                    },
                    "400": {"description": "Invalid carousel id."},
                    "404": {"description": "Carousel not found."},
                    "500": {"description": "Error fetching carousel parties."}
                }
            },
            "put": {
                "summary": "Update carousel parties",
                "description": "Replace the ordered party list for a carousel. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "parameters": [
                    {
                        "name": "carouselId",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"}
                    }
                ],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "required": ["partyIds"],
                                "properties": {
                                    "partyIds": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "manualOrder": {"type": "boolean"}
                                }
                            }
                        }
                    }
                },
                "responses": {
                    "200": {
                        "description": "Carousel parties updated.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"},
                                        "carousel": {"$ref": "#/components/schemas/Carousel"}
                                    }
                                }
                            }
                        }
                    },
                    "400": {"description": "Invalid payload or missing parties."},
                    "404": {"description": "Carousel not found."},
                    "500": {"description": "Error updating carousel parties."}
                }
            }
        },
        "/api/admin/carousels/reorder": {
            "post": {
                "summary": "Reorder carousels",
                "description": "Persist a new display order for the supplied carousel IDs. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "required": ["orderedIds"],
                                "properties": {
                                    "orderedIds": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                        "description": "Carousel IDs in their desired order."
                                    }
                                }
                            }
                        }
                    }
                },
                "responses": {
                    "200": {
                        "description": "Carousels reordered.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"}
                                    }
                                }
                            }
                        }
                    },
                    "400": {"description": "Invalid payload or missing items."},
                    "500": {"description": "Error reordering carousels."}
                }
            }
        },
        "/api/admin/sections": {
            "post": {
                "summary": "Create a section",
                "description": "Persist a static section entry for the homepage. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "required": ["title", "content"],
                                "properties": {
                                    "title": {"type": "string"},
                                    "content": {"type": "string"},
                                    "slug": {"type": "string"}
                                }
                            }
                        }
                    }
                },
                "responses": {
                    "201": {
                        "description": "Section created.",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/Section"}
                            }
                        }
                    },
                    "400": {"description": "Invalid payload."},
                    "500": {"description": "Server error while creating the section."}
                }
            }
        },
        "/api/admin/add-party": {
            "post": {
                "summary": "Add a party",
                "description": "Scrape and persist a new party. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {"url": {"type": "string", "format": "uri"}},
                                "required": ["url"],
                            }
                        }
                    },
                },
                "responses": {
                    "201": {
                        "description": "Party created.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"},
                                        "party": {"$ref": "#/components/schemas/Party"},
                                    },
                                }
                            }
                        },
                    },
                    "400": {"description": "Invalid payload."},
                    "409": {"description": "Party already exists."},
                    "500": {"description": "Server error."},
                },
            }
        },
        "/api/admin/clone-party": {
            "post": {
                "summary": "Clone a party",
                "description": "Create a copy of an existing party with a new slug, purchase link, and optional tracking overrides. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/ClonePartyRequest"}
                        }
                    },
                },
                "responses": {
                    "201": {
                        "description": "Party cloned.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"},
                                        "party": {"$ref": "#/components/schemas/Party"},
                                    },
                                }
                            }
                        },
                    },
                    "400": {"description": "Invalid payload or slug."},
                    "404": {"description": "Source party not found."},
                    "409": {"description": "New slug already exists."},
                    "500": {"description": "Server error."},
                },
            }
        },
        "/api/admin/import/carousel-urls": {
            "post": {
                "summary": "Import carousel from explicit URLs",
                "description": "Ensure parties exist for the provided URLs and update the referenced carousel. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/CarouselUrlImportRequest"}
                        }
                    }
                },
                "responses": {
                    "200": {
                        "description": "Carousel updated from URLs.",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "message": {"type": "string"},
                                        "carousel": {"$ref": "#/components/schemas/Carousel"},
                                        "addedCount": {"type": "integer"},
                                        "processedUrlCount": {"type": "integer"},
                                        "warnings": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "additionalProperties": True,
                                            },
                                        },
                                    },
                                },
                            }
                        },
                    },
                    "400": {"description": "Invalid payload or URLs."},
                    "404": {"description": "Unable to update carousel from provided URLs."}
                },
            }
        },
        "/api/admin/delete-party/{partyId}": {
            "delete": {
                "summary": "Delete a party",
                "description": "Remove an existing party by its identifier. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "parameters": [
                    {
                        "name": "partyId",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"},
                        "description": "MongoDB ObjectId of the party to delete.",
                    }
                ],
                "responses": {
                    "200": {"description": "Party deleted."},
                    "404": {"description": "Party not found."},
                    "500": {"description": "Error deleting party."},
                },
            }
        },
        "/api/admin/update-party/{partyId}": {
            "put": {
                "summary": "Update a party",
                "description": "Update select fields on an existing party. Supports editing titles, slugs, images, URLs, timing, descriptions, and location metadata. Requires admin token.",
                "security": [{"bearerAuth": []}],
                "parameters": [
                    {
                        "name": "partyId",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"},
                    }
                ],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/PartyUpdateRequest"}
                        }
                    },
                },
                "responses": {
                    "200": {"description": "Party updated."},
                    "400": {"description": "Invalid payload."},
                    "404": {"description": "Party not found."},
                    "500": {"description": "Server error."},
                },
            }
        },
    },
    "components": {
        "securitySchemes": {
            "bearerAuth": {
                "type": "http",
                "scheme": "bearer",
                "bearerFormat": "JWT",
            }
        },
        "schemas": {
            "HolidayCuration": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "partyIds": {"type": "array", "items": {"type": "string"}, "description": "Pinned party ids, shown first in this order."},
                    "hiddenIds": {"type": "array", "items": {"type": "string"}, "description": "Party ids removed from the page."},
                    "updatedAt": {"type": "string", "format": "date-time", "nullable": True},
                },
            },
            "Party": {
                "type": "object",
                "properties": {
                    "_id": {"type": "string"},
                    "name": {"type": "string"},
                    "date": {"type": "string"},
                    "goOutUrl": {"type": "string", "format": "uri"},
                    "originalUrl": {"type": "string", "format": "uri"},
                    "startsAt": {"type": "string", "format": "date-time"},
                    "endsAt": {"type": "string", "format": "date-time"},
                    "city": {"type": "string"},
                    "venue": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "audiences": {"type": "array", "items": {"type": "string"}},
                    "musicGenres": {"type": "array", "items": {"type": "string"}},
                    "areas": {"type": "array", "items": {"type": "string"}},
                    "pixelId": {"type": "string", "nullable": True, "description": "Meta Pixel ID for conversion tracking."},
                },
                "additionalProperties": True,
            },
            "ClonePartyRequest": {
                "type": "object",
                "required": ["sourceSlug", "newSlug", "purchaseLink"],
                "properties": {
                    "sourceSlug": {"type": "string", "description": "Slug of the party to copy from."},
                    "newSlug": {"type": "string", "description": "New unique slug for the cloned party."},
                    "purchaseLink": {"type": "string", "format": "uri", "description": "New purchase URL (replaces original)."},
                    "referralCode": {"type": "string", "nullable": True, "description": "Optional new referral code."},
                    "pixelId": {"type": "string", "nullable": True, "description": "Optional new Meta Pixel ID."},
                },
                "additionalProperties": False,
            },
            "PartyUpdateRequest": {
                "type": "object",
                "description": "Optional fields an admin can edit on a party. Unspecified fields remain unchanged.",
                "properties": {
                    "title": {"type": "string", "description": "Display title; maps to the party name."},
                    "slug": {"type": "string", "description": "Custom slug override used for lookups."},
                    "image": {"type": "string", "format": "uri", "description": "Primary image URL; updates imageUrl and images."},
                    "url": {"type": "string", "format": "uri", "description": "Canonical event URL; also sets originalUrl."},
                    "name": {"type": "string", "description": "Existing name field for backward compatibility."},
                    "imageUrl": {"type": "string", "format": "uri", "description": "Image URL field stored directly on the party."},
                    "date": {"type": "string", "description": "Date value stored alongside startsAt."},
                    "time": {"type": "string", "format": "date-time", "description": "Convenience alias for startsAt/date."},
                    "startsAt": {"type": "string", "format": "date-time", "description": "Event start time in ISO-8601 format."},
                    "endsAt": {"type": "string", "format": "date-time", "description": "Event end time in ISO-8601 format."},
                    "location": {"type": "string", "description": "Freeform location text."},
                    "description": {"type": "string", "description": "Detailed party description."},
                    "region": {"type": "string", "description": "Region or city grouping."},
                    "musicType": {"type": "string", "description": "Music genre or tag."},
                    "eventType": {"type": "string", "description": "Type of event (festival, concert, etc.)."},
                    "age": {"type": "string", "description": "Age restriction text."},
                    "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags applied to the party."},
                    "originalUrl": {"type": "string", "format": "uri", "description": "Source URL of the party."},
                    "canonicalUrl": {"type": "string", "format": "uri", "description": "Normalized canonical URL of the party."},
                    "goOutUrl": {"type": "string", "format": "uri", "description": "Go-Out source URL if applicable."},
                    "referralCode": {"type": "string", "description": "Referral code appended to outbound links."},
                    "pixelId": {"type": "string", "description": "Meta Pixel ID for conversion tracking on this party."},
                },
                "additionalProperties": False,
            },
            "Event": {
                "type": "object",
                "description": "Normalized event payload consumed by listings.",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "startsAt": {"type": "string", "format": "date-time"},
                    "endsAt": {"type": "string", "format": "date-time"},
                    "canonicalUrl": {"type": "string", "format": "uri"},
                    "purchaseUrl": {"type": "string", "format": "uri"},
                    "originalUrl": {"type": "string", "format": "uri"},
                    "referralCode": {"type": "string"},
                },
                "additionalProperties": True,
            },
            "Dimension": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "name": {"type": "string"},
                    "eventCount": {"type": "integer", "minimum": 0},
                },
                "additionalProperties": True,
            },
            "Tag": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "name": {"type": "string"},
                    "order": {"type": "integer"},
                },
                "required": ["slug", "name"],
            },
            "Carousel": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "order": {"type": "integer"},
                    "partyIds": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "manualOrder": {"type": "boolean", "description": "When true the site shows partyIds in saved order instead of by date."}
                },
                "additionalProperties": True,
            },
            "Section": {
                "type": "object",
                "properties": {
                    "_id": {"type": "string"},
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                    "slug": {"type": "string"},
                    "order": {"type": "integer"},
                    "createdAt": {"type": "string", "format": "date-time"},
                    "updatedAt": {"type": "string", "format": "date-time"}
                },
                "additionalProperties": True,
            },
            "AnalyticsVisitorRequest": {
                "type": "object",
                "properties": {
                    "sessionId": {"type": "string"}
                },
                "required": ["sessionId"],
                "additionalProperties": False,
            },
            "PartyAnalyticsRequest": {
                "type": "object",
                "description": "Identify a party by ID or slug to increment analytics counters.",
                "properties": {
                    "partyId": {"type": "string"},
                    "partySlug": {"type": "string"},
                },
                "additionalProperties": False,
            },
            "PartyAnalyticsEntry": {
                "type": "object",
                "properties": {
                    "partyId": {"type": "string"},
                    "slug": {"type": "string"},
                    "name": {"type": "string"},
                    "date": {"type": "string"},
                    "views": {"type": "integer", "minimum": 0},
                    "redirects": {"type": "integer", "minimum": 0},
                },
                "required": ["partyId", "views", "redirects"],
                "additionalProperties": True,
            },
            "AnalyticsSummary": {
                "type": "object",
                "properties": {
                    "generatedAt": {"type": "string", "format": "date-time"},
                    "uniqueVisitors24h": {"type": "integer", "minimum": 0},
                    "parties": {
                        "type": "array",
                        "items": {"$ref": "#/components/schemas/PartyAnalyticsEntry"},
                    },
                },
                "required": ["generatedAt", "uniqueVisitors24h", "parties"],
            },
            "CarouselUrlImportRequest": {
                "type": "object",
                "required": ["carouselName", "urls"],
                "properties": {
                    "carouselName": {"type": "string"},
                    "urls": {
                        "type": "array",
                        "items": {"type": "string", "format": "uri"},
                        "minItems": 1,
                    },
                    "referral": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
}


def build_openapi_document():
    """Generate the OpenAPI document, hydrating runtime server information."""
    document = copy.deepcopy(OPENAPI_TEMPLATE)
    server_url = (request.host_url or "").rstrip("/")
    if not server_url:
        server_url = "http://localhost"
    document["servers"] = [{"url": server_url}]
    return document


@app.route("/openapi.json", methods=["GET"])
def openapi_json():
    """Expose the OpenAPI definition for API consumers."""
    return jsonify(build_openapi_document()), 200


@app.route("/docs", methods=["GET"])
def docs_page():
    """Render Swagger UI backed by the generated OpenAPI definition."""
    spec_url = url_for("openapi_json", _external=True)
    html = f"""<!doctype html>
<html lang=\"en\">
  <head>
    <meta charset=\"utf-8\">
    <title>Parties247 API Documentation</title>
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
    <link rel=\"stylesheet\" href=\"https://cdnjs.cloudflare.com/ajax/libs/swagger-ui/5.10.5/swagger-ui.min.css\" crossorigin=\"anonymous\" />
    <style>
      body {{ margin: 0; background-color: #f5f5f5; }}
      #swagger-ui {{ box-shadow: none; }}
    </style>
  </head>
  <body>
    <div id=\"swagger-ui\"></div>
    <noscript>
      <p>JavaScript is required to view the interactive documentation. Download the <a href=\"{spec_url}\">OpenAPI JSON</a>.</p>
    </noscript>
    <script src=\"https://cdnjs.cloudflare.com/ajax/libs/swagger-ui/5.10.5/swagger-ui-bundle.min.js\" crossorigin=\"anonymous\"></script>
    <script src=\"https://cdnjs.cloudflare.com/ajax/libs/swagger-ui/5.10.5/swagger-ui-standalone-preset.min.js\" crossorigin=\"anonymous\"></script>
    <script>
      window.onload = () => {{
        SwaggerUIBundle({{
          url: "{spec_url}",
          dom_id: '#swagger-ui',
          presets: [SwaggerUIBundle.presets.apis, SwaggerUIStandalonePreset],
          layout: 'BaseLayout'
        }});
      }};
    </script>
  </body>
</html>"""
    return html, 200, {"Content-Type": "text/html; charset=utf-8"}


@app.route("/api/admin/login", methods=["POST"])
def admin_login():
    data = request.get_json(silent=True) or {}
    password = (data.get("password") or "").encode()
    if not ADMIN_HASH or not JWT_SECRET:
        app.logger.error("Admin credentials or JWT secret missing; refusing login attempt.")
        return jsonify({"message": "Server misconfigured."}), 500
    try:
        hashed_attempt = bcrypt.hashpw(password, ADMIN_HASH)
        if hmac.compare_digest(hashed_attempt, ADMIN_HASH):
            token, exp = issue_admin_token()
            return jsonify({"token": token, "expiresAt": exp.replace(tzinfo=timezone.utc).isoformat()}), 200
    except ValueError:
        pass
    return jsonify({"message": "Invalid credentials."}), 401


ADMIN_TOKEN_LIFETIME = timedelta(days=30)
# How long after expiry a token may still be exchanged for a fresh one. The
# unattended /seo-update run only ever holds a token (never the password) and
# runs every ~3 days, so a two-week grace survives a few missed runs; anything
# older has to go through /api/admin/login with the password again.
REFRESH_TOKEN_GRACE = timedelta(days=14)


def issue_admin_token(now: datetime | None = None) -> tuple[str, datetime]:
    now = now or datetime.utcnow()
    exp = now + ADMIN_TOKEN_LIFETIME
    token = jwt.encode({"exp": exp}, JWT_SECRET, algorithm="HS256")
    if isinstance(token, bytes):
        token = token.decode()
    return token, exp


@app.route("/api/admin/refresh-token", methods=["POST"])
@limiter.limit("10 per minute")
def refresh_admin_token():
    """
    Exchange a valid — or recently expired (see REFRESH_TOKEN_GRACE) — admin JWT
    for a fresh 30-day one, without the admin password. Exists so unattended
    jobs that hold only a token (the /seo-update routine's `.admin-token`) can
    keep themselves alive instead of going dark every 30 days.
    """
    if not JWT_SECRET:
        app.logger.error("JWT secret not configured; rejecting refresh request.")
        return jsonify({"message": "Server misconfigured."}), 500
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return jsonify({"message": "Unauthorized."}), 401
    token = auth_header.split(" ", 1)[1].strip()
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=["HS256"], options={"verify_exp": False})
    except jwt.InvalidTokenError:
        return jsonify({"message": "Invalid token."}), 401
    exp_raw = payload.get("exp") if isinstance(payload, dict) else None
    if exp_raw is None:
        return jsonify({"message": "Invalid token."}), 401
    exp_dt = datetime.fromtimestamp(float(exp_raw), tz=timezone.utc)
    now = datetime.now(timezone.utc)
    if exp_dt < now - REFRESH_TOKEN_GRACE:
        return jsonify({"message": "Token expired beyond the refresh window. Log in again."}), 401
    new_token, new_exp = issue_admin_token()
    record_admin_action("refresh_token", None, None, {
        "previousExpiry": exp_dt.isoformat(),
        "wasExpired": exp_dt < now,
    })
    return jsonify({"token": new_token, "expiresAt": new_exp.replace(tzinfo=timezone.utc).isoformat()}), 200

# --- Tag helpers + schemas ---
def slugify_tag(name: str) -> str:
    return "-".join((name or "").strip().lower().split())

def ensure_tags_seeded():
    """Backfill tags collection from parties if empty."""
    if tags_collection.count_documents({}) == 0:
        distinct_tags = [t for t in (parties_collection.distinct("tags") or []) if isinstance(t, str) and t.strip()]
        ops = []
        for idx, t in enumerate(sorted(set(distinct_tags), key=lambda x: x.lower())):
            ops.append(tags_collection.update_one(
                {"slug": slugify_tag(t)},
                {"$setOnInsert": {"slug": slugify_tag(t), "name": t, "order": idx}},
                upsert=True
            ))
        if ops:
            tags_collection.bulk_write(ops)

class TagOrderRequest(BaseModel):
    slug: str
    newIndex: int
    class Config:
        extra = "forbid"

class TagRenameRequest(BaseModel):
    oldName: str
    newName: str
    class Config:
        extra = "forbid"

# --- Referral schemas ---
class ReferralUpdateSchema(BaseModel):
    code: str
    class Config:
        extra = "forbid"


class AnalyticsVisitorRequest(BaseModel):
    sessionId: str
    pageUrl: str | None = None
    referrer: str | None = None
    utmSource: str | None = None
    utmMedium: str | None = None
    utmCampaign: str | None = None
    utmTerm: str | None = None
    utmContent: str | None = None
    screenWidth: int | None = None
    screenHeight: int | None = None
    language: str | None = None
    timezone: str | None = None

    class Config:
        extra = "forbid"


class PartyAnalyticsRequest(BaseModel):
    partyId: str | None = None
    partySlug: str | None = None
    sessionId: str | None = None
    referrer: str | None = None
    # Set by the website when the visit carries a WhatsApp click code
    # (?w=<code> on /event/<slug>, read from localStorage with a 72h expiry
    # — see waAttribution.ts) — lets a view/buy click be joined back to the
    # WhatsApp campaign/group that drove it, even after navigating away.
    waCode: str | None = None
    # When that code was first captured (ISO string) — how long ago the
    # WhatsApp touch happened relative to this view/click, for recency
    # weighting later; not required, since older clients won't send it.
    waFirstSeenAt: str | None = None
    # Original acquisition touch (website lib/firstTouch.ts, 30d) — the
    # per-event `referrer` above is usually one of our own pages by the time
    # someone clicks buy, so the real source has to travel separately.
    firstSource: str | None = None
    firstMedium: str | None = None
    firstCampaign: str | None = None
    firstReferrerHost: str | None = None
    landingPath: str | None = None

    class Config:
        extra = "forbid"


class WaClickRequest(BaseModel):
    code: str
    deviceType: str | None = None

    class Config:
        extra = "forbid"

# --- Parties schemas ---
class AddPartyRequest(BaseModel):
    url: str
    carouselName: str | None = None
    referralCode: str | None = None

    class Config:
        extra = "forbid"

class ClonePartyRequest(BaseModel):
    sourceSlug: str
    newSlug: str
    purchaseLink: str
    referralCode: str | None = None
    pixelId: str | None = None

    class Config:
        extra = "forbid"

class PartyUpdateSchema(BaseModel):
    title: str | None = None
    slug: str | None = None
    image: str | None = None
    url: str | None = None
    name: str | None = None
    imageUrl: str | None = None
    date: str | None = None
    time: str | None = None
    startsAt: str | None = None
    endsAt: str | None = None
    location: str | None = None
    description: str | None = None
    region: str | None = None
    musicType: str | None = None
    eventType: str | None = None
    age: str | None = None
    tags: list[str] | None = None
    originalUrl: str | None = None
    canonicalUrl: str | None = None
    goOutUrl: str | None = None
    goOutEventId: str | None = None
    referralCode: str | None = None
    pixelId: str | None = None
    ticketPrice: float | None = None
    soldOut: bool | None = None
    class Config:
        extra = "forbid"


# --- Carousel schemas ---
class CarouselCreateSchema(BaseModel):
    title: str
    partyIds: list[str] = []
    class Config:
        extra = "forbid"

class CarouselUpdateSchema(BaseModel):
    title: str | None = None
    order: int | None = None
    class Config:
        extra = "forbid"


class CarouselPartiesUpdateSchema(BaseModel):
    partyIds: list[str]
    # True: the public site shows this carousel in exactly partyIds order
    # (admin-curated). False/absent leaves the flag untouched -- the fetcher's
    # auto-assign PUTs never send it, so they can't switch manual order off.
    manualOrder: bool | None = None
    class Config:
        extra = "forbid"

class CarouselReorderSchema(BaseModel):
    orderedIds: list[str]
    class Config:
        extra = "forbid"


class CarouselUrlListImportSchema(BaseModel):
    carouselName: str
    urls: list[str]
    referral: str | None = None

    class Config:
        extra = "forbid"


class SectionCreateSchema(BaseModel):
    title: str
    content: str
    slug: str | None = None

    class Config:
        extra = "forbid"


class SectionUpdateSchema(BaseModel):
    title: str | None = None
    content: str | None = None
    slug: str | None = None

    class Config:
        extra = "forbid"


class SectionReorderSchema(BaseModel):
    orderedIds: list[str]

    class Config:
        extra = "forbid"

# --- Classification helpers ---

def _norm_geo_text(s: str) -> str:
    """Lowercase + fold punctuation that splits city names in GoOut addresses
    ("Tel-Aviv", "Be'er Sheva", "Rishon LeZion,Israel") down to plain spaces,
    so keyword matching isn't defeated by a hyphen or apostrophe."""
    s = (s or "").lower()
    # apostrophes/geresh join letters ("Be'er" -> "beer") — drop, don't split
    for ch in ("'", "’", "`", "׳", "״", '"'):
        s = s.replace(ch, "")
    for ch in ("-", ".", ",", "/", "\\", "|", "(", ")", "[", "]", ":", ";"):
        s = s.replace(ch, " ")
    return re.sub(r"\s+", " ", s).strip()

def get_region(location: str) -> str:
    # NB: no "שדרות" — it's the everyday word for "boulevard" (street type),
    # not just the city Sderot; matches "שדרות רוטשילד" etc. Use "sderot" only.
    south_keywords = ["באר שבע", "beer sheva", "beersheba", "אילת", "eilat", "אשדוד", "ashdod",
                      "אשקלון", "ashkelon", "דרום", "south", "sderot", "נתיבות", "אופקים",
                      "דימונה", "מצפה רמון", "ערבה", "arava", "מדבר", "desert"]
    north_keywords = ["חיפה", "haifa", "טבריה", "tiberias", "צפון", "north", "קריות", "krayot",
                      "כרמיאל", "עכו", "acre", "נהריה", "קצרין", "גליל", "galil", "galilee",
                      "כנרת", "kinneret", "עמק", "dalton", "מגידו", "יקנעם", "זכרון יעקב"]
    center_keywords = ["תל אביב", "tel aviv", "tlv", "ירושלים", "jerusalem", "י ם",
                       "ראשון לציון", "rishon", "הרצליה", "herzliya", "herzeliya", "נתניה", "netanya",
                       "מרכז", "center", "חולון", "holon", "בת ים", "bat yam", "רמת גן", "ramat gan",
                       "גבעתיים", "givatayim", "בני ברק", "bnei brak", "פתח תקווה", "petah tikva",
                       "petach tikva", "ראש העין", "כפר סבא", "kfar saba", "רעננה", "raanana",
                       "מודיעין", "לוד", "רמלה", "רחובות", "rehovot", "נס ציונה", "יבנה", "ראשל צ"]
    loc = _norm_geo_text(location)
    if any(k in loc for k in south_keywords):
        return "דרום"
    if any(k in loc for k in north_keywords):
        return "צפון"
    if any(k in loc for k in center_keywords):
        return "מרכז"
    return "לא ידוע"

def get_music_type(text: str) -> str:
    techno_keywords = ["טכנו", "techno", "after", "אפטר", "house", "האוס", "electronic", "אלקטרונית"]
    trance_keywords = ["טראנס", "trance", "פסיי", "psy-trance", "psytrance"]
    mainstream_keywords = ["מיינסטרים", "mainstream", "היפ הופ", "hip hop", "רגאטון", "reggaeton", "pop", "פופ"]
    txt = (text or "").lower()
    if any(k in txt for k in techno_keywords):
        return "טכנו"
    if any(k in txt for k in trance_keywords):
        return "טראנס"
    if any(k in txt for k in mainstream_keywords):
        return "מיינסטרים"
    return "אחר"

def get_event_type(text: str) -> str:
    festival_keywords = ["פסטיבל", "festival"]
    nature_keywords = ["טבע", "nature", "יער", "forest", "חוף", "beach", "open air", "בחוץ"]
    club_keywords = ["מועדון", "club", "גגרין", "בלוק", "האומן 17", "gagarin", "block", "haoman 17", "rooftop", "גג"]
    txt = (text or "").lower()
    if any(k in txt for k in festival_keywords):
        return "פסטיבל"
    if any(k in txt for k in nature_keywords):
        return "מסיבת טבע"
    if any(k in txt for k in club_keywords):
        return "מסיבת מועדון"
    return "אחר"

def get_age(text: str, minimum_age: int) -> str:
    # Go-Out's MinimumAge field is sometimes "" instead of a number/absent.
    try:
        minimum_age = int(minimum_age)
    except (TypeError, ValueError):
        minimum_age = 0
    if minimum_age >= 21:
        return "21+"
    if minimum_age >= 18:
        return "18+"
    if "נוער" in (text or "").lower():
        return "נוער"
    if minimum_age > 0:
        return "18+"
    return "כל הגילאים"

def get_tags(text: str, location: str) -> list:
    tags = []
    tag_map = {
        "אלכוהול חופשי": ["אלכוהול חופשי", "free alcohol", "בר חופשי", "free bar"],
        "בחוץ": ["open air", "בחוץ", "טבע", "חוף", "יער", "rooftop", "גג"],
        "אילת": ["אילת", "eilat"],
        "תל אביב": ["תל אביב", "tel aviv", "tlv"],
        "סוכות": ["סוכות", "sukkot", "sukkos"],
        "פורים": ["פורים", "purim"],
        "ראש השנה": ["ראש השנה", "ראש-השנה", "rosh hashana", "rosh hashanah"],
    }
    combined_text = f"{text or ''} {location or ''}".lower()
    for tag, keywords in tag_map.items():
        if any(keyword in combined_text for keyword in keywords):
            tags.append(tag)
    return list(set(tags))

# --- GoOut fetch + Listing Guard glue ---
#
# listings.py holds every rule about what a listing says; this section is only
# the I/O around it. Day to day the goout-scraper VM does the fetching and
# posts raw data to /api/internal/listings/sync (see the Listing Guard routes
# near the bottom of this file) — the fetchers here exist for the two cases
# where this process has to look at GoOut itself: adding a party by URL and
# the admin's single-party "resync".
GO_OUT_TIERS_URL = f"{GO_OUT_BASE_URL}/endOne/loadEventTickets"
_GO_OUT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "he-IL,he;q=0.9,en-US;q=0.8,en;q=0.7",
}
PLACEHOLDER_IMAGE_URL = "https://via.placeholder.com/600x400?text=No+Image+Available"


def fetch_goout_event(url: str) -> tuple[dict, str | None]:
    """Fetch a public GoOut event page -> (pageProps.event, og:image). Raises
    when the page has no event (removed, not found, shape changed)."""
    response = requests.get(url, headers=_GO_OUT_HEADERS, timeout=15)
    app.logger.info(f"[SCRAPER] status {response.status_code}")
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    script_tag = soup.find("script", {"id": "__NEXT_DATA__"})
    if not script_tag:
        raise ValueError("Could not find party data script (__NEXT_DATA__).")
    json_data = json.loads(script_tag.string)
    event_data = json_data.get("props", {}).get("pageProps", {}).get("event")
    if not event_data:
        raise ValueError("Event data not in expected format inside JSON.")

    og_image_tag = soup.find("meta", {"property": "og:image"})
    og_image = og_image_tag.get("content") if og_image_tag else None
    return event_data, og_image


def fetch_goout_tiers(url_id: str | None) -> list | None:
    """Real ticket tiers for an event, or None when they can't be read. The
    `Tickets` array on the event page itself is a placeholder (see listings.py)
    and must never be used as a fallback for this."""
    if not url_id:
        return None
    try:
        response = requests.get(
            GO_OUT_TIERS_URL,
            params={"eventUrl": url_id},
            headers={**_GO_OUT_HEADERS, "Referer": f"{GO_OUT_BASE_URL}/"},
            timeout=15,
        )
        payload = response.json()
        if payload.get("status") and isinstance(payload.get("tickets"), list):
            return payload["tickets"]
    except Exception as exc:
        app.logger.warning(f"[LISTING] tiers fetch failed for {url_id}: {exc}")
    return None


def _zero_tier_rules() -> dict:
    """Remembered free / not-free answers for ₪0 tier names (listing_rules)."""
    if listing_rules_collection is None:
        return {}
    try:
        return {doc["key"]: doc.get("decision") for doc in listing_rules_collection.find({"kind": "zero_tier"})}
    except Exception as exc:
        app.logger.warning(f"[LISTING] could not load zero-tier rules: {exc}")
        return {}


def build_listing_fields(source: dict, price_info: dict | None) -> dict:
    """Display fields for a source snapshot: listings.derive_fields, with the
    older keyword classifiers filling region/areas only where GoOut gave no
    usable coordinates."""
    fields = listings.derive_fields(source, price_info)
    location = fields.get("location") or ""
    if "region" not in fields:
        region = get_region(location)
        if region != "לא ידוע":
            fields["region"] = region
    if "areas" not in fields:
        areas = classify_party_data(source.get("title") or "", source.get("description") or "", location).get("areas")
        if areas:
            fields["areas"] = areas
    return fields


def scrape_party_details(url: str):
    if not is_url_allowed(url):
        raise ValueError("URL is not allowed.")
    app.logger.info(f"[SCRAPER] start {url}")
    try:
        event_data, og_image = fetch_goout_event(url)
        fetched_at = datetime.now(timezone.utc).isoformat()
        tiers = fetch_goout_tiers(str(event_data.get("Url") or "") or None)
        source = listings.parse_source(event_data, tiers, og_image, fetched_at)
        price_info = listings.compute_price_info(source.get("tiers"), _zero_tier_rules())
        fields = build_listing_fields(source, price_info)

        description = event_data.get("Description", "")
        title = event_data.get("Title", "")
        full_text = f"{title} {description}"
        location = fields.get("location") or ""
        classification = classify_party_data(title=title, description=description, location=location)
        canonical = normalize_url(url)
        go_out = normalized_or_none_for_dedupe(url)
        if not fields.get("imageUrl"):
            app.logger.warning(f"Could not find party image URL for {url}. Using placeholder.")

        party_details = {
            "name": fields.get("name") or "Unknown Event",
            "imageUrl": fields.get("imageUrl") or PLACEHOLDER_IMAGE_URL,
            "date": fields.get("date") or "Unknown Date",
            "location": location or "Unknown Location",
            "description": fields.get("description") or "No description available.",
            # Numeric GoOut panel ID (EventSerial) — the join key against the
            # sales-tracker's goout_sales/goout_sales_log collections, which are
            # keyed by this same value (see goout-scraper/scraper.py go_out_id).
            "goOutEventId": fields.get("goOutEventId"),
            "region": fields.get("region") or "לא ידוע",
            "musicType": get_music_type(full_text),
            "eventType": get_event_type(full_text),
            "age": get_age(full_text, event_data.get("MinimumAge", 0)),
            "tags": get_tags(full_text, location),
            "audiences": classification["audiences"],
            "musicGenres": classification["musicGenres"],
            "areas": fields.get("areas") or [],
            "originalUrl": url,
            "canonicalUrl": canonical,
            # Unverified (tiers unreachable from here) stays None — the VM's
            # next sync fills it in within the half hour.
            "ticketPrice": fields.get("ticketPrice"),
            "soldOut": bool(fields.get("soldOut")),
            "priceInfo": price_info,
            "source": source,
            "listingStatus": "live",
        }
        if go_out:
            party_details["goOutUrl"] = go_out

        # Removed the ValueError so that even draft/invalid events are returned
        return party_details

    except requests.exceptions.RequestException as e:
        app.logger.error(f"[SCRAPER] HTTP error: {e}")
        raise
    except Exception as e:
        app.logger.error(f"[SCRAPER] error: {e}")
        raise


def upsert_party_doc(party_data: dict, query: dict | None = None) -> tuple[str | None, bool]:
    """The one place a party document gets created. Returns (party id,
    created). An existing party is left untouched — bringing existing parties
    up to date is the sync's job, never an ingest path's."""
    if query is None:
        or_clauses = []
        if party_data.get("canonicalUrl"):
            or_clauses.append({"canonicalUrl": party_data["canonicalUrl"]})
        if party_data.get("goOutUrl"):
            or_clauses.append({"goOutUrl": party_data["goOutUrl"]})
        query = {"$or": or_clauses} if or_clauses else {"name": party_data.get("name")}
    party_data.setdefault("listingStatus", "live")
    result = parties_collection.update_one(query, {"$setOnInsert": party_data}, upsert=True)
    upserted_id = getattr(result, "upserted_id", None)
    if upserted_id is not None:
        _parties_cache.clear()
        return str(upserted_id), True
    existing = parties_collection.find_one(query, {"_id": 1})
    return (str(existing["_id"]) if existing else None), False


def _listing_guard_state() -> dict:
    if settings_collection is None:
        return {}
    try:
        return (settings_collection.find_one({"key": LISTING_GUARD_KEY}) or {}).get("value") or {}
    except Exception:
        return {}


def _set_listing_guard_state(**fields):
    if settings_collection is None:
        return
    try:
        settings_collection.update_one(
            {"key": LISTING_GUARD_KEY},
            {"$set": {f"value.{name}": value for name, value in fields.items()}},
            upsert=True,
        )
    except Exception as exc:
        app.logger.warning(f"[LISTING] could not save guard state: {exc}")


def _request_full_listing_sync(action: str):
    """The old "update prices" / "refresh content" buttons. Prices and content
    are now one sync run by the goout-scraper VM every 30 minutes; this only
    asks its next run to be a full one (page + tiers) instead of tiers only."""
    _set_listing_guard_state(fullSyncRequestedAt=datetime.now(timezone.utc).isoformat())
    record_admin_action(action, None, None, {"details": "full listing sync requested"})
    return jsonify({
        "message": "Full sync requested — it runs with the next sync (within 30 minutes).",
        "details": {"checked": 0, "updated": 0},
    }), 200


@app.route("/api/admin/update-prices", methods=["POST"])
@protect
def manual_price_scan():
    return _request_full_listing_sync("manual_price_scan")


@app.route("/api/admin/refresh-content", methods=["POST"])
@protect
def manual_content_refresh():
    return _request_full_listing_sync("manual_content_refresh")

# --- Routes ---

# Static generation data APIs


def event_related_paths(event: dict) -> list[str]:
    paths = {f"/event/{event.get('slug') or ''}"}
    city_slug = event.get("city", {}).get("slug")
    if city_slug:
        paths.add(f"/city/{city_slug}")
    venue_slug = event.get("venue", {}).get("slug")
    if venue_slug:
        paths.add(f"/venue/{venue_slug}")
    for genre in event.get("genres", []):
        if genre.get("slug"):
            paths.add(f"/genre/{genre['slug']}")
    if event.get("startsAt"):
        day = event["startsAt"].split("T", 1)[0]
        paths.add(f"/date/{day}")
    return sorted(paths)


@app.route("/api/events", methods=["GET"])
@limiter.limit("100 per minute")
def list_events_api():
    events = serialize_events(include_past=True)
    payload = {
        "generatedAt": isoformat_or_none(datetime.utcnow().replace(tzinfo=timezone.utc)),
        "items": events,
    }
    return json_response(payload, cache_seconds=EVENT_CACHE_SECONDS)


@app.route("/api/events/<slug>", methods=["GET"])
@limiter.limit("100 per minute")
def event_detail_api(slug: str):
    event, original = find_event_by_slug(slug, include_unlisted=True)
    if not event:
        return jsonify({"message": "Event not found."}), 404

    if original and not _is_bot_user_agent(request.headers.get("User-Agent")):
        updated, reason = persist_party_metric(original, "views")
        if not updated and reason not in {None, "archived", "unavailable"}:
            app.logger.warning(
                f"Failed to increment view counter for event '{slug}': reason={reason}"
            )

    referral = default_referral_code()
    original_copy = dict(original or {})
    apply_default_referral(original_copy, referral)

    purchase_url = (
        original_copy.get("goOutUrl")
        or original_copy.get("originalUrl")
        or original_copy.get("canonicalUrl")
    )

    event_payload = dict(event)
    if listings.is_hidden(original or {}):
        event_payload["listingStatus"] = "hidden"
    if purchase_url:
        event_payload["purchaseUrl"] = purchase_url
    original_url = original_copy.get("originalUrl")
    if original_url:
        event_payload["originalUrl"] = original_url
    referral_code = original_copy.get("referralCode")
    if referral_code:
        event_payload["referralCode"] = referral_code

    payload = {
        "generatedAt": isoformat_or_none(datetime.utcnow().replace(tzinfo=timezone.utc)),
        "event": event_payload,
    }
    return json_response(payload, cache_seconds=EVENT_CACHE_SECONDS)


@app.route("/api/cities", methods=["GET"])
@limiter.limit("100 per minute")
def list_cities_api():
    events = serialize_events(include_past=False)
    items = [item for item in aggregate_dimension(events, "city") if item.get("eventCount")]
    payload = {
        "generatedAt": isoformat_or_none(datetime.utcnow().replace(tzinfo=timezone.utc)),
        "items": items,
    }
    return json_response(payload, cache_seconds=LIST_CACHE_SECONDS)


@app.route("/api/venues", methods=["GET"])
@limiter.limit("100 per minute")
def list_venues_api():
    events = serialize_events(include_past=False)
    items = [item for item in aggregate_dimension(events, "venue") if item.get("eventCount")]
    payload = {
        "generatedAt": isoformat_or_none(datetime.utcnow().replace(tzinfo=timezone.utc)),
        "items": items,
    }
    return json_response(payload, cache_seconds=LIST_CACHE_SECONDS)


@app.route("/api/genres", methods=["GET"])
@limiter.limit("100 per minute")
def list_genres_api():
    events = serialize_events(include_past=False)
    items = [item for item in aggregate_genres(events) if item.get("eventCount")]
    payload = {
        "generatedAt": isoformat_or_none(datetime.utcnow().replace(tzinfo=timezone.utc)),
        "items": items,
    }
    return json_response(payload, cache_seconds=LIST_CACHE_SECONDS)


# Parties
@app.route("/api/admin/add-party", methods=["POST"])
@limiter.limit("100 per minute")
@protect
def add_party():
    payload = request.get_json(silent=True) or {}
    try:
        req = AddPartyRequest(**payload)
    except ValidationError as ve:
        app.logger.warning(f"[VALIDATION] {ve}")
        return jsonify({"message": "Invalid request", "errors": ve.errors()}), 400
    url = req.url
    if not is_url_allowed(url):
        return jsonify({"message": "URL is not allowed."}), 400
    try:
        party_data = scrape_party_details(url)
        referral = req.referralCode or default_referral_code()
        apply_default_referral(party_data, referral)
        canonical = party_data["canonicalUrl"]
        if not party_data.get("slug"):
            party_data["slug"] = allocate_unique_slug(
                slugify_party(party_data.get("name"), party_data.get("date")),
                canonical_url=canonical,
            )
        party_db_id, created = upsert_party_doc(
            party_data, {"$or": [{"canonicalUrl": canonical}, {"goOutUrl": canonical}]}
        )
        carousel_info = None
        added_to_carousel = False
        if not created:
            doc = {"_id": party_db_id} if party_db_id else None
            if doc and req.carouselName:
                carousel_doc, added = ensure_carousel_contains_party(req.carouselName, doc.get("_id"))
                if carousel_doc:
                    carousel_info = serialize_carousel(carousel_doc)
                added_to_carousel = added
                response_payload = {
                    "message": "Party already existed.",
                    "id": str(doc.get("_id")),
                    "addedToCarousel": added_to_carousel,
                }
                if carousel_info:
                    response_payload["carousel"] = carousel_info
                return jsonify(response_payload), 200
            return jsonify({"message": "This party has already been added.", "id": party_db_id}), 409
        party_data["_id"] = party_db_id
        event_view = normalize_event(party_data)
        notify_indexers([event_view.get("canonicalUrl")])
        trigger_revalidation(event_related_paths(event_view))
        if req.carouselName:
            carousel_doc, added_to_carousel = ensure_carousel_contains_party(req.carouselName, party_data.get("_id"))
            if carousel_doc:
                carousel_info = serialize_carousel(carousel_doc)
        response_payload = {
            "message": "Party added successfully!",
            "party": party_data,
        }
        if carousel_info:
            response_payload["carousel"] = carousel_info
            response_payload["addedToCarousel"] = added_to_carousel
        record_admin_action("add_party", "party", str(party_data.get("_id")), {"name": party_data.get("name"), "slug": party_data.get("slug")})
        return jsonify(response_payload), 201
    except errors.DuplicateKeyError as e:
        app.logger.warning(f"[DB] DuplicateKeyError: {getattr(e, 'details', None)}")
        return jsonify({"message": "This party has already been added."}), 409
        app.logger.error(f"[DB] {str(e)}")
        return jsonify({"message": f"An error occurred: {str(e)}"}), 500

@app.route("/api/admin/clone-party", methods=["POST"])
@limiter.limit("20 per minute")
@protect
def clone_party():
    payload = request.get_json(silent=True) or {}
    try:
        req = ClonePartyRequest(**payload)
    except ValidationError as ve:
        app.logger.warning(f"[VALIDATION] {ve}")
        return jsonify({"message": "Invalid request", "errors": ve.errors()}), 400

    new_slug = slugify_value(req.newSlug)
    if not new_slug:
        return jsonify({"message": "Invalid new slug."}), 400

    if parties_collection.find_one({"slug": new_slug}):
         return jsonify({"message": "New slug already exists."}), 409

    _, source_doc = find_event_by_slug(req.sourceSlug)
    if not source_doc:
         return jsonify({"message": "Source party not found."}), 404

    new_party = copy.deepcopy(source_doc)
    # A deliberate second listing of the same GoOut event — this marker is what
    # keeps the Listing Guard from merging it back into its source as a duplicate.
    new_party["cloneOf"] = str(new_party.pop("_id", "") or "")
    new_party.pop("locks", None)
    
    new_party["slug"] = new_slug
    new_party["slugOverride"] = new_slug
    
    canonical = normalize_url(req.purchaseLink)
    new_party["originalUrl"] = req.purchaseLink
    new_party["canonicalUrl"] = canonical
    new_party["goOutUrl"] = canonical

    if req.referralCode is not None:
        new_party["referralCode"] = req.referralCode
    
    if req.pixelId is not None:
        new_party["pixelId"] = req.pixelId
    
    # Update title/name based on slug? 
    # Usually better to keep original name or maybe user wants to change it later.
    # The request doesn't include name change.
    
    try:
         res = parties_collection.insert_one(new_party)
         new_party["_id"] = str(res.inserted_id)
         _parties_cache.clear()
         
         event_view = normalize_event(new_party)
         notify_indexers([event_view.get("canonicalUrl")])
         trigger_revalidation(event_related_paths(event_view))

         record_admin_action("clone_party", "party", str(new_party.get("_id")), {"sourceSlug": req.sourceSlug, "newSlug": new_slug})
         return jsonify({
            "message": "Party cloned successfully!",
            "party": normalize_event(new_party)
         }), 201
    except Exception as e:
        app.logger.error(f"[DB] {str(e)}")
        return jsonify({"message": f"An error occurred: {str(e)}"}), 500

@app.route("/api/admin/delete-party/<party_id>", methods=["DELETE"])
@limiter.limit("100 per minute")
@protect
def delete_party(party_id):
    try:
        # Optional: when this delete is merging a duplicate party into a
        # surviving one (e.g. goout-scraper's dedupe_parties.py), the caller
        # passes the survivor's slug so /event/<deleted-slug> keeps working
        # as a redirect instead of 404ing and losing any accumulated SEO
        # signal. Accepts both a JSON body and a query param for convenience.
        payload = request.get_json(silent=True) or {}
        redirect_to = (payload.get("redirectTo") or request.args.get("redirectTo") or "").strip()

        obj_id = ObjectId(party_id)
        existing = parties_collection.find_one({"_id": obj_id}) or {}
        result = parties_collection.delete_one({"_id": obj_id})
        if result.deleted_count == 0:
            return jsonify({"message": "Party not found."}), 404
        _parties_cache.clear()

        deleted_slug = existing.get("slug")
        if redirect_to and deleted_slug and redirect_to != deleted_slug and party_redirects_collection is not None:
            try:
                party_redirects_collection.update_one(
                    {"fromSlug": deleted_slug},
                    {"$set": {"fromSlug": deleted_slug, "toSlug": redirect_to, "createdAt": datetime.utcnow()}},
                    upsert=True,
                )
            except Exception as exc:
                app.logger.warning(f"Failed to record party redirect {deleted_slug} -> {redirect_to}: {exc}")

        event_view = normalize_event(existing)
        notify_indexers([event_view.get("canonicalUrl")])
        trigger_revalidation(event_related_paths(event_view))
        record_admin_action("delete_party", "party", party_id, {"name": existing.get("name"), "slug": existing.get("slug"), "redirectTo": redirect_to or None})
        return jsonify({"message": "Party deleted successfully!"}), 200
    except Exception as e:
        return jsonify({"message": "Error deleting party", "error": str(e)}), 500


@app.route("/api/redirects/<slug>", methods=["GET"])
@limiter.limit("120 per minute")
def get_party_redirect(slug):
    """
    Public, unauthenticated lookup for slugs of deleted (merged-away)
    duplicate parties. Used by parties247-website's proxy.ts to 308-redirect
    a dead /event/<slug> to the surviving canonical party instead of 404ing.
    """
    if party_redirects_collection is None:
        return jsonify({"message": "Redirects datastore unavailable."}), 503
    doc = party_redirects_collection.find_one({"fromSlug": slug})
    if not doc:
        return jsonify({"message": "No redirect found."}), 404
    return jsonify({"fromSlug": doc["fromSlug"], "toSlug": doc["toSlug"]}), 200

@app.route("/api/admin/update-party/<party_id>", methods=["PUT"])
@limiter.limit("100 per minute")
@protect
def update_party(party_id):
    try:
        payload = request.get_json(silent=True) or {}
        obj_id = ObjectId(party_id)
        update = PartyUpdateSchema(**payload)
        data = update.dict(exclude_unset=True)

        if "title" in data:
            data.setdefault("name", data.pop("title"))

        if "slug" in data:
            slug_value = data.pop("slug")
            if slug_value is not None:
                data["slugOverride"] = slug_value
                data.setdefault("slug", slug_value)

        if "image" in data:
            image_value = data.pop("image")
            if image_value is not None:
                data["imageUrl"] = image_value
                data["images"] = [image_value]

        if "url" in data:
            url_value = data.pop("url")
            if url_value is not None:
                data["canonicalUrl"] = url_value
                data.setdefault("originalUrl", url_value)

        if "time" in data:
            time_value = data.pop("time")
            if time_value is not None:
                data["startsAt"] = time_value
                data["date"] = time_value

        if data.get("startsAt") and not data.get("date"):
            data["date"] = data["startsAt"]
        if not data:
            return jsonify({"message": "No valid fields provided."}), 400
        # A field the admin really changed becomes theirs: the sync stops
        # overwriting it (it used to be wiped by the next price scan within
        # 30 minutes). Compared against the stored value because the admin
        # form sends every field on every save.
        existing_doc = parties_collection.find_one({"_id": obj_id}) or {}
        new_locks = listings.locks_for_admin_edit(data, existing_doc)
        update_ops = {"$set": data}
        if new_locks:
            update_ops["$addToSet"] = {"locks": {"$each": new_locks}}
        result = parties_collection.update_one({"_id": obj_id}, update_ops)
        if result.matched_count == 0:
            return jsonify({"message": "Party not found."}), 404
        _parties_cache.clear()
        updated_doc = parties_collection.find_one({"_id": obj_id}) or {}
        event_view = normalize_event(updated_doc)
        notify_indexers([event_view.get("canonicalUrl")])
        trigger_revalidation(event_related_paths(event_view))
        record_admin_action("update_party", "party", party_id, {"fields": list(data.keys()), "locked": new_locks})
        return jsonify({"message": "Party updated successfully!"}), 200
    except ValidationError as ve:
        app.logger.warning(f"[VALIDATION] {ve}")
        return jsonify({"message": "Invalid party data", "errors": ve.errors()}), 400
    except Exception as e:
        app.logger.error(f"Error updating party {party_id}: {e}")
        return jsonify({"message": "An error occurred", "error": str(e)}), 500

@app.route("/api/parties", methods=["GET"])
@limiter.limit("100 per minute")
def get_parties():
    try:
        items = []
        now = datetime.now(timezone.utc)
        try:
            date_param = request.args.get("date")
            upcoming_param = request.args.get("upcoming")
            
            audience_filter = request.args.get("audience") # e.g. ?audience=18+
            genre_filter = request.args.get("genre")       # e.g. ?genre=techno
            area_filter = request.args.get("area")         # e.g. ?area=haifa
        except Exception:
            date_param = None
            upcoming_param = None
            audience_filter = None
            genre_filter = None
            area_filter = None
        # README-documented contract: an unparseable ?date= is a 400, not a
        # silently ignored filter (regressed at some point; test pins it now).
        if date_param and parse_datetime(date_param) is None:
            return jsonify({"message": "Invalid date filter."}), 400

        filter_date = None
        upcoming_only = False
        query = {}
        
        # Existing Date Logic (simplified for query construction)
        # Note: We usually filter dates in python loop in your code because of complex parsing,
        # but strictly speaking, filters like genres/areas are best done in Mongo query.
        
        if audience_filter:
            query["audiences"] = audience_filter
        if genre_filter:
            query["musicGenres"] = genre_filter
        if area_filter:
            query["areas"] = area_filter

        # Fetch with query — shared across concurrent identical requests, see
        # _fetch_parties_cached's module note (this used to be its own
        # uncached parties_collection.find() + settings_collection lookup).
        include_hidden = (
            str(request.args.get("includeHidden") or "").lower() in {"1", "true", "yes", "on"}
            and _request_is_trusted()
        )
        cached_docs = _fetch_parties_cached(query, include_hidden=include_hidden)

        # ?slug=<slug>: the one party behind a direct link — also when it is
        # hidden (off the lists, page still opens, no buy button). The site's
        # event page falls back to this when the slug is not in the list.
        slug_param = (request.args.get("slug") or "").strip()
        if slug_param:
            slug_key = slug_param.casefold()
            candidates = [
                party for party in _fetch_parties_cached(query, include_hidden=True)
                if (party.get("slug") or "").casefold() == slug_key and party.get("listingStatus") != "merged"
            ]
            if len(candidates) > 1:
                candidates.sort(
                    key=lambda p: _slug_candidate_priority(
                        slug_key, {"status": derive_status(p), "startsAt": p.get("startsAt") or p.get("date")}, p
                    )
                )
            match = [_public_party(party) for party in candidates[:1]]
            return json_response(match, cache_seconds=PARTIES_CACHE_TTL_SECONDS)

        # Iterate and apply Python-side Date logic (Cleaning/Upcoming/Date Match).
        # cached_docs is shared across requests/threads — read-only here.
        for party in cached_docs:
            event_date = parse_datetime(party.get("date") or party.get("startsAt"))

            if event_date:
                event_date = event_date.astimezone(timezone.utc)

                # Filter specific Date (Python side)
                if date_param:
                    parsed_filter = parse_datetime(date_param)
                    if parsed_filter and event_date.date() != parsed_filter.date():
                        continue

                # Filter Upcoming (Python side) — past events are kept in the
                # collection (see /archive on the frontend) and only excluded
                # here when the caller explicitly asks for upcoming=true.
                if upcoming_param:
                     is_upcoming = str(upcoming_param).lower() in {"1", "true", "yes", "on"}
                     if is_upcoming and event_date.date() < now.date():
                         continue
            else:
                # If no date, and filtering by date/upcoming, skip
                if date_param or upcoming_param:
                    continue

            items.append(party)

        # Public, wide-open endpoint (see CORS/limiter above) with no cache
        # headers used to mean every direct call — bots, crawlers, anything
        # bypassing the frontend's own ISR cache — paid the full ~1MB payload
        # against Render's bandwidth quota every time. Cache-Control here
        # mirrors PARTIES_CACHE_TTL_SECONDS so it's never staler than the
        # in-process cache already backing this data.
        compact = str(request.args.get("compact") or "").lower() in {"1", "true", "yes", "on"}
        if compact:
            items = [{k: v for k, v in p.items() if k != "description"} for p in items]

        return json_response(items, cache_seconds=PARTIES_CACHE_TTL_SECONDS)
    except Exception as e:
        app.logger.error(f"Error fetching parties: {e}")
        return jsonify({"message": "Error fetching parties", "error": str(e)}), 500

# --- Carousels ---


def build_carousel_parties_update(party_ids: list[str], manual_order: bool | None) -> dict:
    """$set payload for replacing a carousel's party list (manualOrder only when given)."""
    fields: dict = {"partyIds": party_ids}
    if manual_order is not None:
        fields["manualOrder"] = manual_order
    return fields


def serialize_carousel(doc: dict) -> dict:
    data = dict(doc or {})
    raw_id = data.pop("_id", None)
    if raw_id is not None:
        data["id"] = str(raw_id)
    elif "id" in data and data["id"] is not None:
        data["id"] = str(data["id"])
    party_ids = []
    for pid in data.get("partyIds", []):
        if isinstance(pid, ObjectId):
            party_ids.append(str(pid))
        elif isinstance(pid, str):
            party_ids.append(pid)
    data["partyIds"] = party_ids
    return data


def _is_go_out_tickets_url(url: str) -> bool:
    try:
        parsed = urlparse((url or "").strip())
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = parsed.netloc.lower()
    if not host.endswith("go-out.co"):
        return False
    path = parsed.path or ""
    return path.startswith(GO_OUT_TICKETS_PREFIX)


def _lookup_case_insensitive(source: dict, *candidates: str):
    if not isinstance(source, dict):
        return None
    lower_map = {str(key).lower(): key for key in source.keys()}
    for name in candidates:
        if name in source:
            return source[name]
        key = lower_map.get(str(name).lower())
        if key is not None:
            return source[key]
    return None


def _sanitize_ticket_payload(raw: dict) -> dict | None:
    if not isinstance(raw, dict):
        return None
    types = _lookup_case_insensitive(raw, "Types")
    if not isinstance(types, list):
        return None
    normalized_types = []
    for item in types:
        text = str(item).strip()
        if text:
            normalized_types.append(text)
    if not normalized_types:
        return None

    skip_raw = _lookup_case_insensitive(raw, "skip")
    limit_raw = _lookup_case_insensitive(raw, "limit")
    has_range = skip_raw is not None or limit_raw is not None
    if not has_range:
        return None

    try:
        skip_val = int(skip_raw)
    except Exception:
        skip_val = 0
    try:
        limit_val = int(limit_raw)
    except Exception:
        limit_val = 20
    if skip_val < 0:
        skip_val = 0
    if limit_val <= 0:
        limit_val = 20

    location = _lookup_case_insensitive(raw, "location")
    location_text = str(location).strip() if isinstance(location, str) else None
    if not location_text:
        location_text = "IL"

    recived_raw = _lookup_case_insensitive(raw, "recivedDate", "receivedDate", "recievedDate")
    recived_text = None
    if isinstance(recived_raw, str) and recived_raw.strip():
        recived_text = recived_raw.strip()
    else:
        parsed = parse_datetime(recived_raw)
        if parsed:
            recived_text = parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if not recived_text:
        recived_text = datetime.utcnow().replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")

    payload = {
        "skip": skip_val,
        "limit": limit_val,
        "location": location_text,
        "Types": normalized_types,
        "recivedDate": recived_text,
    }
    return payload


def _extract_ticket_category_payload(next_data: dict) -> dict | None:
    candidates: list[dict] = []

    def _walk(node):
        if isinstance(node, dict):
            payload = _sanitize_ticket_payload(node)
            if payload:
                candidates.append(payload)
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(next_data or {})
    if not candidates:
        return None
    return candidates[0]


def _extract_event_slug_from_ticket_item(item: dict) -> str | None:
    if not isinstance(item, dict):
        return None
    for key in ("Url", "url", "slug", "Slug", "_id", "id"):
        if key in item:
            value = item.get(key)
            if isinstance(value, (int, float)):
                value = str(int(value))
            elif value is None:
                continue
            text = str(value).strip()
            if text:
                if "/" in text:
                    parsed = urlparse(text)
                    if parsed.path and "/event/" in parsed.path:
                        slug = parsed.path.rsplit("/", 1)[-1]
                        return slug
                return text
    return None


def fetch_ticket_category_event_urls(source_url: str, next_data: dict) -> list[str]:
    if not _is_go_out_tickets_url(source_url):
        return []
    payload = _extract_ticket_category_payload(next_data)
    if not payload:
        return []
    endpoint = urljoin(GO_OUT_BASE_URL, GO_OUT_TICKETS_API_PATH)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Origin": GO_OUT_BASE_URL,
        "Referer": source_url,
        "User-Agent": "Mozilla/5.0",
    }
    try:
        response = requests.post(endpoint, json=payload, headers=headers, timeout=15)
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        app.logger.warning(f"Failed to fetch Go-Out tickets events for {source_url}: {exc}")
        return []
    try:
        body = response.json()
    except ValueError:
        return []
    events = body.get("events") if isinstance(body, dict) else None
    if not isinstance(events, list):
        return []
    urls: list[str] = []
    for event in events:
        slug = _extract_event_slug_from_ticket_item(event)
        if not slug:
            continue
        slug = slug.lstrip("/")
        if slug.startswith("event/"):
            slug = slug[len("event/") :]
        if not slug:
            continue
        urls.append(f"{GO_OUT_EVENT_BASE}{slug}")
    return urls


def extract_event_urls_from_page(source_url: str, html: str) -> list[str]:
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return []

    referral = default_referral_code()
    discovered: list[str] = []
    seen: set[str] = set()

    def _dedupe_key(parsed: ParseResult) -> str:
        filtered_qs = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if k.lower() != "ref"
        ]
        query = urlencode(filtered_qs, doseq=True)
        return urlunparse(parsed._replace(query=query, fragment=""))

    def _store(raw_url: str) -> None:
        try:
            normalized = normalize_url(raw_url)
        except Exception:
            return
        parsed = urlparse(normalized)
        if "/event/" not in parsed.path:
            return
        key = _dedupe_key(parsed)
        if key in seen:
            return
        seen.add(key)
        final_url = append_referral_param(normalized, referral)
        discovered.append(final_url or normalized)

    def _build_candidate(value: str | None) -> str | None:
        candidate = (value or "").strip()
        if not candidate:
            return None
        parsed = urlparse(candidate)
        if parsed.scheme and parsed.netloc:
            return candidate
        if candidate.startswith("/"):
            return urljoin(source_url, candidate)
        slug = candidate.lstrip("/")
        if not slug:
            return None
        if slug.startswith("event/"):
            slug = slug[len("event/") :]
        return f"{GO_OUT_EVENT_BASE}{slug}"

    for anchor in soup.find_all("a"):
        href = getattr(anchor, "get", lambda *args, **kwargs: None)("href")
        if not href:
            continue
        absolute = urljoin(source_url, href)
        _store(absolute)
    if discovered:
        return discovered

    script_tag = soup.find("script", {"id": "__NEXT_DATA__"})
    if not script_tag or not getattr(script_tag, "string", None):
        return []
    try:
        data = json.loads(script_tag.string)
    except Exception:
        return []

    for api_url in fetch_ticket_category_event_urls(source_url, data):
        _store(api_url)

    def _collect_from_event_dict(item: dict) -> None:
        for key in ("Url", "url", "slug"):
            if key in item:
                candidate = _build_candidate(item.get(key))
                if candidate:
                    _store(candidate)

    root = data if isinstance(data, dict) else {}
    page_props = root.get("props", {}).get("pageProps", {}) if isinstance(root, dict) else {}
    initial_params = page_props.get("pageInitialParams", {}) if isinstance(page_props, dict) else {}
    for key in ("events", "firstEvents"):
        collection = initial_params.get(key)
        if isinstance(collection, list):
            for item in collection:
                if isinstance(item, dict):
                    _collect_from_event_dict(item)

    ordered: list[str] = []

    def _walk(node):
        if isinstance(node, dict):
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, str):
            candidate = _build_candidate(node) if "/event/" not in node else urljoin(source_url, node)
            if candidate:
                _store(candidate)

    _walk(data)
    ordered.extend(discovered)
    return ordered


def ensure_party_for_url(event_url: str, referral: str | None) -> tuple[dict | None, bool]:
    if parties_collection is None:
        return None, False
    canonical = normalize_url(event_url)
    query = {"$or": [{"canonicalUrl": canonical}, {"goOutUrl": canonical}]}
    existing = None
    try:
        existing = parties_collection.find_one(query)
    except Exception as exc:
        app.logger.error(f"Failed to query party for {event_url}: {exc}")
    if existing:
        if referral:
            mutated = dict(existing)
            apply_default_referral(mutated, referral)
            updates = {}
            for key in ("goOutUrl", "originalUrl", "referralCode"):
                if mutated.get(key) != existing.get(key):
                    updates[key] = mutated.get(key)
            if updates:
                try:
                    parties_collection.update_one({"_id": existing.get("_id")}, {"$set": updates})
                    existing.update(updates)
                except Exception as exc:
                    app.logger.warning(
                        f"Failed to update referral for party {existing.get('_id')}: {exc}"
                    )
        return existing, False

    party_data = scrape_party_details(event_url)
    party_data.setdefault("canonicalUrl", canonical)
    if not party_data.get("originalUrl"):
        party_data["originalUrl"] = event_url
    if not party_data.get("goOutUrl"):
        party_data["goOutUrl"] = canonical
    apply_default_referral(party_data, referral)
    party_data.setdefault("slug", slugify_value(party_data.get("name")))
    try:
        upserted_id, created = upsert_party_doc(party_data, query)
    except Exception as exc:
        app.logger.error(f"Failed to upsert party from {event_url}: {exc}")
        raise
    if not created:
        try:
            existing = parties_collection.find_one(query)
        except Exception as exc:
            app.logger.error(f"Failed to load existing party for {event_url}: {exc}")
            existing = None
        return existing, False

    party_data["_id"] = upserted_id
    event_view = normalize_event(party_data)
    notify_indexers([event_view.get("canonicalUrl")])
    trigger_revalidation(event_related_paths(event_view))
    return party_data, True


def ensure_carousel_contains_party(title: str, party_id) -> tuple[dict | None, bool]:
    if carousels_collection is None:
        return None, False
    carousel_title = (title or "").strip()
    if not carousel_title:
        return None, False

    def _normalize_party_id(value):
        if isinstance(value, ObjectId):
            return value, str(value)
        try:
            oid = ObjectId(value)
            return oid, str(oid)
        except Exception:
            text = str(value)
            return text, text

    storage_id, normalized_id = _normalize_party_id(party_id)

    try:
        existing = carousels_collection.find_one({"title": carousel_title})
    except Exception as exc:
        app.logger.error(f"Failed to query carousel '{carousel_title}': {exc}")
        return None, False

    if existing:
        existing_ids = {str(pid) for pid in existing.get("partyIds", [])}
        if normalized_id in existing_ids:
            return existing, False
        try:
            carousels_collection.update_one({"_id": existing.get("_id")}, {"$push": {"partyIds": storage_id}})
            _carousels_cache.update({"items": None, "fetched_at": 0.0})
            refreshed = carousels_collection.find_one({"_id": existing.get("_id")}) or existing
            return refreshed, True
        except Exception as exc:
            app.logger.error(
                f"Failed to append party {normalized_id} to carousel '{carousel_title}': {exc}"
            )
            return existing, False

    try:
        last = carousels_collection.find().sort("order", -1).limit(1)
        last_order = next(last, {}).get("order", -1)
    except Exception:
        last_order = -1

    doc = {
        "title": carousel_title,
        "partyIds": [storage_id],
        "order": int(last_order) + 1,
    }
    try:
        result = carousels_collection.insert_one(doc)
        _carousels_cache.update({"items": None, "fetched_at": 0.0})
        doc["_id"] = getattr(result, "inserted_id", doc.get("_id"))
        return doc, True
    except Exception as exc:
        app.logger.error(f"Failed to create carousel '{carousel_title}': {exc}")
        return None, False


@app.route("/api/admin/carousels", methods=["POST"])
@limiter.limit("10 per minute")
@protect
def add_carousel():
    payload = request.get_json(silent=True) or {}
    try:
        carousel = CarouselCreateSchema(**payload)
    except ValidationError as ve:
        app.logger.warning(f"[VALIDATION] {ve}")
        return jsonify({"message": "Invalid carousel data", "errors": ve.errors()}), 400
    try:
        doc = carousel.dict()
        # assign at end
        last = carousels_collection.find().sort("order", -1).limit(1)
        last_order = next(last, {}).get("order", -1)
        doc["order"] = last_order + 1
        result = carousels_collection.insert_one(doc)
        doc["_id"] = result.inserted_id
        _carousels_cache.update({"items": None, "fetched_at": 0.0})
        record_admin_action("add_carousel", "carousel", str(result.inserted_id), {"title": doc.get("title")})
        return jsonify(serialize_carousel(doc)), 201
    except Exception as e:
        return jsonify({"message": "Error adding carousel", "error": str(e)}), 500

@app.route("/api/admin/carousels", methods=["GET"])
@limiter.limit("30 per minute")
@protect
def list_admin_carousels():
    try:
        items = [serialize_carousel(doc) for doc in carousels_collection.find().sort("order", 1)]
        return jsonify(items), 200
    except Exception as e:
        return jsonify({"message": "Error fetching carousels", "error": str(e)}), 500


@app.route("/api/admin/carousels/<carousel_id>", methods=["PUT"])
@protect
def update_carousel(carousel_id):
    payload = request.get_json(silent=True) or {}
    try:
        update = CarouselUpdateSchema(**payload)
    except ValidationError as ve:
        app.logger.warning(f"[VALIDATION] {ve}")
        return jsonify({"message": "Invalid carousel data", "errors": ve.errors()}), 400
    update_data = update.dict(exclude_unset=True)
    if not update_data:
        return jsonify({"message": "No valid fields provided."}), 400
    try:
        obj_id = ObjectId(carousel_id)
        result = carousels_collection.update_one({"_id": obj_id}, {"$set": update_data})
        if result.matched_count == 0:
            return jsonify({"message": "Carousel not found"}), 404
        _carousels_cache.update({"items": None, "fetched_at": 0.0})
        updated_doc = carousels_collection.find_one({"_id": obj_id}) or {}
        record_admin_action("update_carousel", "carousel", carousel_id, {"fields": list(update_data.keys())})
        return (
            jsonify({"message": "Carousel updated successfully!", "carousel": serialize_carousel(updated_doc)}),
            200,
        )
    except Exception as e:
        return jsonify({"message": "Error updating carousel", "error": str(e)}), 500


@app.route("/api/admin/carousels/<carousel_id>/parties", methods=["GET"])
@limiter.limit("60 per minute")
@protect
def get_carousel_parties(carousel_id):
    try:
        obj_id = ObjectId(carousel_id)
    except Exception:
        return jsonify({"message": "Invalid carousel id."}), 400
    try:
        carousel = carousels_collection.find_one({"_id": obj_id})
        if not carousel:
            return jsonify({"message": "Carousel not found"}), 404
        party_ids = carousel.get("partyIds") or []
        resolved_ids: list[tuple[str, ObjectId]] = []
        for pid in party_ids:
            try:
                resolved_ids.append((str(pid), ObjectId(pid)))
            except Exception:
                return jsonify({"message": "Carousel contains invalid party identifiers."}), 400
        if not resolved_ids:
            return jsonify([]), 200
        lookup_ids = [oid for _, oid in resolved_ids]
        parties = list(parties_collection.find({"_id": {"$in": lookup_ids}}))
        parties_by_id = {str(doc.get("_id")): doc for doc in parties}
        items = []
        for original_id, oid in resolved_ids:
            doc = parties_by_id.get(str(oid))
            if not doc:
                continue
            payload = dict(doc)
            payload["_id"] = str(payload.get("_id"))
            items.append(payload)
        return jsonify(items), 200
    except Exception as e:
        return jsonify({"message": "Error fetching carousel parties", "error": str(e)}), 500


@app.route("/api/admin/carousels/<carousel_id>/parties", methods=["PUT"])
@protect
def update_carousel_parties(carousel_id):
    payload = request.get_json(silent=True) or {}
    try:
        update = CarouselPartiesUpdateSchema(**payload)
    except ValidationError as ve:
        app.logger.warning(f"[VALIDATION] {ve}")
        return jsonify({"message": "Invalid carousel data", "errors": ve.errors()}), 400
    normalized_ids: list[str] = []
    lookup_ids: list[ObjectId] = []
    for pid in update.partyIds:
        try:
            oid = ObjectId(pid)
        except Exception:
            return jsonify({"message": "partyIds must contain valid identifiers."}), 400
        normalized_ids.append(str(oid))
        lookup_ids.append(oid)
    try:
        obj_id = ObjectId(carousel_id)
    except Exception:
        return jsonify({"message": "Invalid carousel id."}), 400
    try:
        if lookup_ids:
            existing_ids = {str(doc.get("_id")) for doc in parties_collection.find({"_id": {"$in": lookup_ids}}, {"_id": 1})}
            missing = [pid for pid in normalized_ids if pid not in existing_ids]
            if missing:
                return jsonify({"message": "Some parties do not exist.", "missing": missing}), 400
        set_fields = build_carousel_parties_update(normalized_ids, update.manualOrder)
        result = carousels_collection.update_one({"_id": obj_id}, {"$set": set_fields})
        if result.matched_count == 0:
            return jsonify({"message": "Carousel not found"}), 404
        _carousels_cache.update({"items": None, "fetched_at": 0.0})
        updated_doc = carousels_collection.find_one({"_id": obj_id}) or {}
        record_admin_action("update_carousel_parties", "carousel", carousel_id, {"partyCount": len(normalized_ids), "manualOrder": update.manualOrder})
        return (
            jsonify({"message": "Carousel parties updated successfully!", "carousel": serialize_carousel(updated_doc)}),
            200,
        )
    except Exception as e:
        return jsonify({"message": "Error updating carousel parties", "error": str(e)}), 500


@app.route("/api/admin/carousels/<carousel_id>", methods=["DELETE"])
@protect
def delete_carousel(carousel_id):
    try:
        obj_id = ObjectId(carousel_id)
        existing = carousels_collection.find_one({"_id": obj_id}) or {}
        result = carousels_collection.delete_one({"_id": obj_id})
        if result.deleted_count == 0:
            return jsonify({"message": "Carousel not found."}), 404
        _carousels_cache.update({"items": None, "fetched_at": 0.0})
        record_admin_action("delete_carousel", "carousel", carousel_id, {"title": existing.get("title")})
        return jsonify({"message": "Carousel deleted successfully!"}), 200
    except Exception as e:
        return jsonify({"message": "Error deleting carousel", "error": str(e)}), 500


def _fetch_carousels_cached() -> list[dict]:
    now = time.monotonic()
    cached = _carousels_cache.get("items")
    if cached is not None and now - _carousels_cache["fetched_at"] < PARTIES_CACHE_TTL_SECONDS:
        return cached
    with _carousels_cache_lock:
        cached = _carousels_cache.get("items")
        if cached is not None and time.monotonic() - _carousels_cache["fetched_at"] < PARTIES_CACHE_TTL_SECONDS:
            return cached
        items = [serialize_carousel(carousel) for carousel in carousels_collection.find().sort("order", 1)]
        _carousels_cache.update({"items": items, "fetched_at": time.monotonic()})
        return items


@app.route("/api/carousels", methods=["GET"])
@limiter.limit("100 per minute")
def get_carousels():
    try:
        items = _fetch_carousels_cached()
        return json_response(items, cache_seconds=LIST_CACHE_SECONDS)
    except Exception as e:
        return jsonify({"message": "Error fetching carousels", "error": str(e)}), 500

@app.route("/api/admin/carousels/reorder", methods=["POST"])
@protect
def reorder_carousels():
    payload = request.get_json(silent=True) or {}
    try:
        req = CarouselReorderSchema(**payload)
    except ValidationError as ve:
        return jsonify({"message": "Invalid payload", "errors": ve.errors()}), 400
    ids = []
    try:
        ids = [ObjectId(i) for i in req.orderedIds]
    except Exception:
        return jsonify({"message": "orderedIds must be valid ObjectIds"}), 400
    existing = list(carousels_collection.find({"_id": {"$in": ids}}, {"_id": 1}))
    if len(existing) != len(ids):
        return jsonify({"message": "Some carousel IDs do not exist."}), 400
    ids = [ObjectId(i) for i in req.orderedIds]
    ops = [UpdateOne({"_id": oid}, {"$set": {"order": idx}}) for idx, oid in enumerate(ids)]
    if not ops:
        return jsonify({"message": "No items to reorder"}), 400
    try:
        carousels_collection.bulk_write(ops, ordered=True)
        _carousels_cache.update({"items": None, "fetched_at": 0.0})
        record_admin_action("reorder_carousels", "carousel", None, {"orderedIds": req.orderedIds})
        return jsonify({"message": "Reordered"}), 200
    except Exception as e:
        return jsonify({"message": "Error reordering carousels", "error": str(e)}), 500
# --- Tags APIs ---
@app.route("/api/tags", methods=["GET"])
@limiter.limit("100 per minute")
def list_tags():
    try:
        ensure_tags_seeded()
        docs = list(tags_collection.find().sort([("order", 1), ("name", 1)]))
        items = [{"slug": d["slug"], "name": d.get("name", d["slug"]), "order": d.get("order", 0)} for d in docs]
        return json_response(items, cache_seconds=LIST_CACHE_SECONDS)
    except Exception as e:
        return jsonify({"message": "Error fetching tags", "error": str(e)}), 500

@app.route("/api/admin/tags/order", methods=["POST"])
@limiter.limit("100 per minute")
@protect
def reorder_tag():
    payload = request.get_json(silent=True) or {}
    try:
        req = TagOrderRequest(**payload)
    except ValidationError as ve:
        return jsonify({"message": "Invalid payload", "errors": ve.errors()}), 400
    ensure_tags_seeded()
    docs = list(tags_collection.find().sort([("order", 1), ("name", 1)]))
    slugs = [d["slug"] for d in docs]
    if req.slug not in slugs:
        return jsonify({"message": "Tag not found"}), 404
    old_index = slugs.index(req.slug)
    new_index = max(0, min(req.newIndex, len(slugs) - 1))
    if new_index == old_index:
        return jsonify({"message": "No change"}), 200
    # reorder list
    item = docs.pop(old_index)
    docs.insert(new_index, item)
    # write back sequential order
    ops = []
    for idx, d in enumerate(docs):
        ops.append(tags_collection.update_one({"_id": d["_id"]}, {"$set": {"order": idx}}))
    try:
        tags_collection.bulk_write(ops)
        record_admin_action("reorder_tag", "tag", req.slug, {"newIndex": new_index})
        return jsonify({"message": "Tag order updated"}), 200
    except Exception as e:
        return jsonify({"message": "Error updating tag order", "error": str(e)}), 500

@app.route("/api/admin/tags/rename", methods=["POST"])
@limiter.limit("100 per minute")
@protect
def rename_tag():
    payload = request.get_json(silent=True) or {}
    tag_id_raw = (payload.get("tagId") or "").strip()
    new_name = (payload.get("newName") or "").strip()
    if not tag_id_raw or not new_name:
        return jsonify({"message": "tagId and newName are required"}), 400

    try:
        tag_id = ObjectId(tag_id_raw)
    except Exception as exc:
        return jsonify({"message": "Invalid tagId", "error": str(exc)}), 400

    tag_doc = tags_collection.find_one({"_id": tag_id})
    if not tag_doc:
        return jsonify({"message": "Tag not found"}), 404

    new_slug = slugify_tag(new_name)
    existing = tags_collection.find_one({"slug": new_slug})
    if existing and existing.get("_id") != tag_doc.get("_id"):
        return jsonify({"message": "A tag with that name already exists"}), 409

    old_name = tag_doc.get("name", "")
    try:
        tags_collection.update_one(
            {"_id": tag_doc["_id"]},
            {"$set": {"name": new_name, "slug": new_slug}},
        )
        if old_name:
            parties_collection.update_many(
                {"tags": old_name},
                {"$set": {"tags.$[elem]": new_name}},
                array_filters=[{"elem": old_name}],
            )
            _parties_cache.clear()
        record_admin_action("rename_tag", "tag", tag_id_raw, {"oldName": old_name, "newName": new_name})
        return jsonify({"message": "Tag renamed"}), 200
    except Exception as exc:
        return jsonify({"message": "Error renaming tag", "error": str(exc)}), 500


@app.route("/api/admin/carousel/rename", methods=["POST"])
@limiter.limit("100 per minute")
@protect
def rename_carousel():
    payload = request.get_json(silent=True) or {}
    carousel_id = (payload.get("carouselId") or "").strip()
    new_title = (payload.get("newName") or "").strip()
    if not carousel_id or not new_title:
        return jsonify({"message": "carouselId and newName are required"}), 400

    try:
        obj_id = ObjectId(carousel_id)
    except Exception as e:
        return jsonify({"message": "Invalid carouselId", "error": str(e)}), 400

    carousel = carousels_collection.find_one({"_id": obj_id})
    if not carousel:
        return jsonify({"message": "Carousel not found"}), 404

    old_title = carousel.get("title", "")
    if old_title == new_title:
        return jsonify({"message": "No change"}), 200

    existing = carousels_collection.find_one({"title": new_title})
    if existing and existing["_id"] != carousel["_id"]:
        return jsonify({"message": "A carousel with the new title already exists"}), 409

    try:
        carousels_collection.update_one(
            {"_id": carousel["_id"]},
            {"$set": {"title": new_title}}
        )
        _carousels_cache.update({"items": None, "fetched_at": 0.0})
        record_admin_action("rename_carousel", "carousel", carousel_id, {"oldTitle": old_title, "newTitle": new_title})
        return jsonify({"message": "Carousel renamed"}), 200
    except Exception as e:
        return jsonify({"message": "Error renaming carousel", "error": str(e)}), 500


def normalize_section_doc(doc: dict | None) -> dict:
    data = dict(doc or {})
    if "_id" in data and data["_id"] is not None:
        data["_id"] = str(data["_id"])
    return data


def _coerce_section_id(value):
    try:
        return ObjectId(value)
    except Exception:
        return value


@app.route("/api/admin/sections/<section_id>", methods=["PUT"])
@protect
def update_section(section_id):
    if sections_collection is None:
        return jsonify({"message": "Storage unavailable."}), 503
    payload = request.get_json(silent=True) or {}
    try:
        req = SectionUpdateSchema(**payload)
    except ValidationError as ve:
        app.logger.warning(f"[VALIDATION] {ve}")
        return jsonify({"message": "Invalid payload", "errors": ve.errors()}), 400
    updates = {}
    if req.title is not None:
        updates["title"] = (req.title or "").strip()
    if req.content is not None:
        updates["content"] = req.content
    if req.slug is not None:
        slug = slugify_value(req.slug)
        if not slug:
            return jsonify({"message": "Unable to derive slug from provided data."}), 400
        updates["slug"] = slug
    if not updates:
        return jsonify({"message": "No valid fields provided."}), 400
    updates["updatedAt"] = isoformat_or_none(datetime.utcnow().replace(tzinfo=timezone.utc))
    identifier = _coerce_section_id(section_id)
    try:
        result = sections_collection.update_one({"_id": identifier}, {"$set": updates})
    except Exception as exc:
        return jsonify({"message": "Error updating section", "error": str(exc)}), 500
    if getattr(result, "matched_count", 0) == 0:
        return jsonify({"message": "Section not found"}), 404
    try:
        updated_doc = sections_collection.find_one({"_id": identifier})
    except Exception as exc:
        return jsonify({"message": "Error loading section", "error": str(exc)}), 500
    record_admin_action("update_section", "section", section_id, {"fields": list(updates.keys())})
    return (
        jsonify({"message": "Section updated successfully!", "section": normalize_section_doc(updated_doc)}),
        200,
    )


@app.route("/api/admin/sections/reorder", methods=["POST"])
@protect
def reorder_sections():
    if sections_collection is None:
        return jsonify({"message": "Storage unavailable."}), 503
    payload = request.get_json(silent=True) or {}
    try:
        req = SectionReorderSchema(**payload)
    except ValidationError as ve:
        app.logger.warning(f"[VALIDATION] {ve}")
        return jsonify({"message": "Invalid payload", "errors": ve.errors()}), 400
    if not req.orderedIds:
        return jsonify({"message": "No items to reorder"}), 400
    missing: list[str] = []
    for idx, raw_id in enumerate(req.orderedIds):
        identifier = _coerce_section_id(raw_id)
        try:
            result = sections_collection.update_one({"_id": identifier}, {"$set": {"order": idx}})
        except Exception as exc:
            return jsonify({"message": "Error reordering sections", "error": str(exc)}), 500
        if getattr(result, "matched_count", 0) == 0:
            missing.append(str(raw_id))
    if missing:
        return jsonify({"message": "Some sections were not found.", "missing": missing}), 404
    record_admin_action("reorder_sections", "section", None, {"orderedIds": req.orderedIds})
    return jsonify({"message": "Sections reordered"}), 200


@app.route("/api/sections", methods=["GET"])
def list_sections():
    if sections_collection is None:
        return jsonify([]), 200
    try:
        cursor = sections_collection.find().sort("order", 1)
    except AttributeError:
        cursor = sections_collection.find()
    except Exception as exc:
        return jsonify({"message": "Error fetching sections", "error": str(exc)}), 500
    items = [normalize_section_doc(doc) for doc in cursor]
    return json_response(items, cache_seconds=LIST_CACHE_SECONDS)


def add_parties_to_carousel_from_urls(
    title: str, event_urls: Iterable[str], referral: str | None
) -> tuple[dict | None, int, list[dict]]:
    collected: list[dict] = []
    warnings: list[dict] = []

    for event_url in event_urls:
        try:
            party_doc, _created = ensure_party_for_url(event_url, referral)
        except Exception as exc:
            warnings.append({"url": event_url, "error": str(exc)})
            continue
        if not party_doc or not party_doc.get("_id"):
            warnings.append({"url": event_url, "error": "Missing party identifier"})
            continue
        collected.append(party_doc)

    carousel_doc = None
    added_count = 0
    for doc in collected:
        raw_id = doc.get("_id")
        if raw_id is None:
            continue
        carousel_doc, added = ensure_carousel_contains_party(title, raw_id)
        if added:
            added_count += 1

    return carousel_doc, added_count, warnings


def _import_carousel_from_urls(carousel_name: str, urls: list[str], referral: str | None):
    if not urls:
        return None, 0, []
    return add_parties_to_carousel_from_urls(carousel_name, urls, referral)


@app.route("/api/admin/import/carousel-urls", methods=["POST"])
@limiter.limit("5 per minute")
@protect
def import_carousel_from_urls():
    payload = request.get_json(silent=True) or {}
    try:
        req = CarouselUrlListImportSchema(**payload)
    except ValidationError as ve:
        app.logger.warning(f"[VALIDATION] {ve}")
        return jsonify({"message": "Invalid payload", "errors": ve.errors()}), 400

    carousel_name = (req.carouselName or "").strip()
    if not carousel_name:
        return jsonify({"message": "carouselName is required"}), 400

    cleaned_urls: list[str] = []
    for raw in req.urls:
        url = (raw or "").strip()
        if not url or not is_url_allowed(url):
            return jsonify({"message": "All URLs must be valid and publicly reachable."}), 400
        cleaned_urls.append(url)

    if not cleaned_urls:
        return jsonify({"message": "At least one URL is required."}), 400

    referral = (req.referral or "").strip() or default_referral_code()

    carousel_doc, added_count, warnings = _import_carousel_from_urls(
        carousel_name, cleaned_urls, referral
    )

    if carousel_doc is None:
        return (
            jsonify({"message": "Unable to update carousel from provided URLs."}),
            404,
        )

    response_payload = {
        "message": "Carousel updated from URLs.",
        "carousel": serialize_carousel(carousel_doc),
        "addedCount": added_count,
        "processedUrlCount": len(cleaned_urls),
    }
    if warnings:
        response_payload["warnings"] = warnings

    record_admin_action("import_carousel_from_urls", "carousel", str(carousel_doc.get("_id")), {"carouselName": carousel_name, "addedCount": added_count})
    return jsonify(response_payload), 200


@app.route("/api/admin/sections", methods=["POST"])
@limiter.limit("5 per minute")
@protect
def add_section():
    payload = request.get_json(silent=True) or {}
    if sections_collection is None:
        return jsonify({"message": "Storage unavailable."}), 503
    try:
        section_req = SectionCreateSchema(**payload)
    except ValidationError as ve:
        app.logger.warning(f"[VALIDATION] {ve}")
        return jsonify({"message": "Invalid payload", "errors": ve.errors()}), 400
    title = (section_req.title or "").strip()
    content = section_req.content
    if not title:
        return jsonify({"message": "title is required"}), 400
    slug_source = section_req.slug or title
    slug = slugify_value(slug_source)
    if not slug:
        return jsonify({"message": "Unable to derive slug from provided data."}), 400
    try:
        last = sections_collection.find().sort("order", -1).limit(1)
        last_order = next(last, {}).get("order", -1)
    except Exception:
        last_order = -1
    now = isoformat_or_none(datetime.utcnow().replace(tzinfo=timezone.utc))
    doc = {
        "title": title,
        "content": content,
        "slug": slug,
        "order": int(last_order) + 1,
        "createdAt": now,
        "updatedAt": now,
    }
    try:
        result = sections_collection.insert_one(doc)
        doc["_id"] = getattr(result, "inserted_id", doc.get("_id"))
    except Exception as exc:
        return jsonify({"message": "Error creating section", "error": str(exc)}), 500
    payload = dict(doc)
    if payload.get("_id") is not None:
        payload["_id"] = str(payload["_id"])
    record_admin_action("add_section", "section", payload.get("_id"), {"title": title})
    return jsonify(payload), 201


# --- Discovery surfaces ---


def sitemap_xml(entries: list[dict], root_tag: str = "urlset") -> str:
    item_tag = "sitemap" if root_tag == "sitemapindex" else "url"
    body = [f"<{root_tag} xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">"]
    for entry in entries:
        loc = entry.get("loc")
        lastmod = entry.get("lastmod")
        if not loc:
            continue
        body.append(f"<{item_tag}><loc>{loc}</loc>{'<lastmod>'+lastmod+'</lastmod>' if lastmod else ''}</{item_tag}>")
    body.append(f"</{root_tag}>")
    return "".join(body)


@app.route("/sitemap.xml")
def sitemap_index():
    upcoming = serialize_events(include_past=False)
    shards = shard_events(upcoming)
    entries = []
    for idx, shard in enumerate(shards):
        lastmod = None
        for event in shard:
            if event.get("lastmod") and (not lastmod or event["lastmod"] > lastmod):
                lastmod = event["lastmod"]
        name = f"events-{idx}.xml"
        entries.append({
            "loc": build_canonical("sitemap_child", name=name),
            "lastmod": lastmod,
        })
    for name, getter in (
        ("cities.xml", lambda: aggregate_dimension(upcoming, "city")),
        ("venues.xml", lambda: aggregate_dimension(upcoming, "venue")),
        ("genres.xml", lambda: aggregate_genres(upcoming)),
        ("dates.xml", lambda: unique_dates(upcoming)),
    ):
        items = getter()
        lastmod = None
        for item in items:
            if item.get("lastmod") and (not lastmod or item["lastmod"] > lastmod):
                lastmod = item["lastmod"]
        entries.append({
            "loc": build_canonical("sitemap_child", name=name),
            "lastmod": lastmod,
        })
    record_setting_hit("analytics:sitemap:index")
    xml = sitemap_xml(entries, root_tag="sitemapindex")
    return text_response(xml, "application/xml", cache_seconds=SITEMAP_CACHE_SECONDS, robots=None)


def sitemap_child_response(items: list[dict]):
    entries = []
    for item in items:
        loc = item.get("canonicalUrl") or item.get("loc")
        if not loc:
            continue
        entries.append({"loc": loc, "lastmod": item.get("lastmod")})
    xml = sitemap_xml(entries)
    return text_response(xml, "application/xml", cache_seconds=SITEMAP_CACHE_SECONDS, robots=None)


@app.route("/sitemaps/events-<int:shard>.xml")
def sitemap_events_shard(shard: int):
    upcoming = serialize_events(include_past=False)
    shards = shard_events(upcoming)
    if shard < 0 or shard >= len(shards):
        return text_response("", "application/xml", cache_seconds=SITEMAP_CACHE_SECONDS, robots=None, status=404)
    events = shards[shard]
    items = [{"canonicalUrl": event.get("canonicalUrl"), "lastmod": event.get("lastmod") } for event in events]
    record_setting_hit("analytics:sitemap:events", {"shard": shard})
    return sitemap_child_response(items)


@app.route("/sitemaps/cities.xml")
def sitemap_cities():
    upcoming = serialize_events(include_past=False)
    items = aggregate_dimension(upcoming, "city")
    record_setting_hit("analytics:sitemap:cities")
    return sitemap_child_response(items)


@app.route("/sitemaps/venues.xml")
def sitemap_venues():
    upcoming = serialize_events(include_past=False)
    items = aggregate_dimension(upcoming, "venue")
    record_setting_hit("analytics:sitemap:venues")
    return sitemap_child_response(items)


@app.route("/sitemaps/genres.xml")
def sitemap_genres():
    upcoming = serialize_events(include_past=False)
    items = aggregate_genres(upcoming)
    record_setting_hit("analytics:sitemap:genres")
    return sitemap_child_response(items)


@app.route("/sitemaps/dates.xml")
def sitemap_dates():
    upcoming = serialize_events(include_past=False)
    items = unique_dates(upcoming)
    record_setting_hit("analytics:sitemap:dates")
    return sitemap_child_response(items)


def filtered_events_for_scope(scope_slug: str | None) -> tuple[list[dict], str, str]:
    events = serialize_events(include_past=False)
    scope_title = "Parties247 Events"
    scope_url = build_canonical("events_feed", fmt="rss").rsplit(".", 1)[0]
    if scope_slug:
        cities = {item["slug"]: item for item in aggregate_dimension(events, "city")}
        genres = {item["slug"]: item for item in aggregate_genres(events)}
        matched = []
        if scope_slug in cities:
            matched = [event for event in events if event.get("city", {}).get("slug") == scope_slug]
            scope_title = f"Events in {cities[scope_slug]['name']['en'] or cities[scope_slug]['name']['he']}"
            scope_url = build_canonical("scoped_feed", slug=scope_slug, fmt="rss").rsplit(".", 1)[0]
        elif scope_slug in genres:
            matched = [event for event in events if any(g.get("slug") == scope_slug for g in event.get("genres", []))]
            scope_title = f"{genres[scope_slug]['name']['en'] or genres[scope_slug]['name']['he']} Events"
            scope_url = build_canonical("scoped_feed", slug=scope_slug, fmt="rss").rsplit(".", 1)[0]
        events = matched
    return events, scope_title, scope_url


def feed_response(scope_slug: str | None, fmt: str):
    fmt = fmt.lower()
    events, title, url = filtered_events_for_scope(scope_slug)
    if scope_slug and not events:
        return text_response("", "text/plain", cache_seconds=FEED_CACHE_SECONDS, robots="noindex", status=404)
    body = build_feed(events, title, url, fmt)
    content_type = {
        "rss": "application/rss+xml",
        "atom": "application/atom+xml",
        "json": "application/feed+json",
    }.get(fmt, "application/octet-stream")
    record_setting_hit("analytics:feed", {"scope": scope_slug or "events", "format": fmt})
    return text_response(body, content_type, cache_seconds=FEED_CACHE_SECONDS, robots="noindex")


@app.route("/feeds/events.<fmt>")
def feeds_events(fmt: str):
    return feed_response(None, fmt)


@app.route("/feeds/<slug>.<fmt>")
def feeds_scope(slug: str, fmt: str):
    return feed_response(slug, fmt)


@app.route("/ics/event/<slug>.ics")
def ics_event(slug: str):
    events = [event for event in serialize_events(include_past=True) if event.get("slug") == slug]
    if not events:
        return text_response("", "text/calendar", cache_seconds=ICS_CACHE_SECONDS, robots="noindex", status=404)
    body = build_ics(events, title=events[0].get("title", {}).get("en") or events[0].get("title", {}).get("he") or "Event")
    record_setting_hit("analytics:ics:event", {"slug": slug})
    return text_response(body, "text/calendar", cache_seconds=ICS_CACHE_SECONDS, robots="noindex")


@app.route("/ics/city/<slug>.ics")
def ics_city(slug: str):
    events = [event for event in serialize_events(include_past=False) if event.get("city", {}).get("slug") == slug]
    if not events:
        return text_response("", "text/calendar", cache_seconds=ICS_CACHE_SECONDS, robots="noindex", status=404)
    title = f"Events in {events[0].get('city', {}).get('name', {}).get('en') or events[0].get('city', {}).get('name', {}).get('he') or slug}"
    body = build_ics(events, title=title)
    record_setting_hit("analytics:ics:city", {"slug": slug})
    return text_response(body, "text/calendar", cache_seconds=ICS_CACHE_SECONDS, robots="noindex")


@app.route("/robots.txt")
def robots_txt():
    lines = [
        "User-agent: *",
        "Disallow: /api/",
        "Disallow: /feeds/",
        "Disallow: /search",
        "Disallow: /admin",
        f"Sitemap: {build_canonical('sitemap_index')}",
    ]
    return text_response("\n".join(lines) + "\n", "text/plain", cache_seconds=LIST_CACHE_SECONDS, robots=None)

@app.route("/api/referral", methods=["GET"])
def get_referral():
    try:
        code = default_referral_code() or ""
        return jsonify({"referral": code}), 200
    except Exception as e:
        return jsonify({"message": "Error fetching referral", "error": str(e)}), 500

@app.route("/api/admin/referral", methods=["POST"])
@protect
def set_referral():
    payload = request.get_json(silent=True) or {}
    try:
        req = ReferralUpdateSchema(**payload)
    except ValidationError as ve:
        return jsonify({"message": "Invalid payload", "errors": ve.errors()}), 400
    val = (req.code or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", val):
        return jsonify({"message": "Invalid referral format. Use 1-64 chars [A-Za-z0-9_-]."}), 400
    try:
        settings_collection.update_one(
            {"key": REFERRAL_KEY},
            {"$set": {"key": REFERRAL_KEY, "value": val}},
            upsert=True
        )
        record_admin_action("set_referral", "setting", REFERRAL_KEY, {"value": val})
        return jsonify({"message": "Referral updated"}), 200
    except Exception as e:
        return jsonify({"message": "Error updating referral", "error": str(e)}), 500

def parse_account_referrals(payload) -> dict | None:
    """{account1, account2} with valid codes, or None."""
    if not isinstance(payload, dict) or set(payload) != set(DEFAULT_ACCOUNT_REFERRALS):
        return None
    out = {}
    for account in DEFAULT_ACCOUNT_REFERRALS:
        code = payload[account].strip() if isinstance(payload[account], str) else ""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", code):
            return None
        out[account] = code
    if out["account1"] == out["account2"]:
        return None
    return out


def load_account_referrals() -> dict:
    doc = settings_collection.find_one({"key": ACCOUNT_REFERRALS_KEY}) or {}
    saved = doc.get("value") if isinstance(doc.get("value"), dict) else {}
    return {a: (saved.get(a) or default) for a, default in DEFAULT_ACCOUNT_REFERRALS.items()}


@app.route("/api/admin/account-referrals", methods=["GET"])
@protect
def get_account_referrals():
    try:
        return jsonify(load_account_referrals()), 200
    except Exception as e:
        return jsonify({"message": "Error fetching account referrals", "error": str(e)}), 500


@app.route("/api/admin/account-referrals", methods=["POST"])
@protect
def set_account_referrals():
    codes = parse_account_referrals(request.get_json(silent=True))
    if codes is None:
        return jsonify({"message": "Send {account1, account2}: two different codes, 1-64 chars [A-Za-z0-9_-]."}), 400
    try:
        settings_collection.update_one(
            {"key": ACCOUNT_REFERRALS_KEY},
            {"$set": {"key": ACCOUNT_REFERRALS_KEY, "value": codes}},
            upsert=True,
        )
        record_admin_action("set_account_referrals", "setting", ACCOUNT_REFERRALS_KEY, codes)
        return jsonify(codes), 200
    except Exception as e:
        return jsonify({"message": "Error updating account referrals", "error": str(e)}), 500

# --- Holiday page curation ---
# The site's holiday pages (/halloween, /sylvester, ...) list every party whose
# date falls in the holiday window, by date. The owner can pin parties (shown
# first, in the given order, even outside the window) and hide ones that
# matched the window but shouldn't be there. Stored per page in `settings`.
HOLIDAY_SLUG_RE = re.compile(r"[a-z0-9-]{1,40}")
HOLIDAY_SETTING_PREFIX = "holidayPage:"
HOLIDAY_MAX_IDS = 300


def _clean_party_ids(values) -> list[str] | None:
    """Dedupe (keeping first position) and validate a list of party id strings."""
    if not isinstance(values, list) or len(values) > HOLIDAY_MAX_IDS:
        return None
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if not isinstance(value, str):
            return None
        value = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            return None
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def parse_holiday_curation(payload) -> dict | None:
    """Validate an admin PUT body; returns {partyIds, hiddenIds} or None.
    A party can't be both pinned and hidden: pinning wins."""
    if not isinstance(payload, dict) or set(payload) - {"partyIds", "hiddenIds"}:
        return None
    party_ids = _clean_party_ids(payload.get("partyIds", []))
    hidden_ids = _clean_party_ids(payload.get("hiddenIds", []))
    if party_ids is None or hidden_ids is None:
        return None
    pinned = set(party_ids)
    return {"partyIds": party_ids, "hiddenIds": [i for i in hidden_ids if i not in pinned]}


def load_holiday_curation(slug: str) -> dict:
    empty = {"slug": slug, "partyIds": [], "hiddenIds": [], "updatedAt": None}
    if settings_collection is None:
        return empty
    doc = settings_collection.find_one({"key": HOLIDAY_SETTING_PREFIX + slug}) or {}
    return {
        "slug": slug,
        "partyIds": [str(i) for i in doc.get("partyIds") or []],
        "hiddenIds": [str(i) for i in doc.get("hiddenIds") or []],
        "updatedAt": isoformat_or_none(doc.get("updatedAt")),
    }


@app.route("/api/holiday-pages/<slug>", methods=["GET"])
def get_holiday_curation(slug):
    if not HOLIDAY_SLUG_RE.fullmatch(slug or ""):
        return jsonify({"message": "Invalid holiday slug."}), 400
    try:
        return json_response(load_holiday_curation(slug), cache_seconds=30)
    except Exception as e:
        return jsonify({"message": "Error fetching holiday page", "error": str(e)}), 500


@app.route("/api/admin/holiday-pages/<slug>", methods=["PUT"])
@protect
def set_holiday_curation(slug):
    if not HOLIDAY_SLUG_RE.fullmatch(slug or ""):
        return jsonify({"message": "Invalid holiday slug."}), 400
    data = parse_holiday_curation(request.get_json(silent=True))
    if data is None:
        return jsonify({"message": "Body must be {partyIds: string[], hiddenIds: string[]} (party ids, max 300 each)."}), 400
    key = HOLIDAY_SETTING_PREFIX + slug
    try:
        settings_collection.update_one(
            {"key": key},
            {"$set": {"key": key, **data, "updatedAt": datetime.now(timezone.utc)}},
            upsert=True,
        )
        record_admin_action("set_holiday_page", "holiday_page", slug, data)
        trigger_revalidation([f"/{slug}"])
        return jsonify(load_holiday_curation(slug)), 200
    except Exception as e:
        return jsonify({"message": "Error updating holiday page", "error": str(e)}), 500

# --- Advanced Classification Helpers ---

def classify_party_data(title: str, description: str, location: str) -> dict:
    """
    Analyzes text to extract Audience, Genre, and Area based on specific keywords.
    Returns a dict with lists for 'audiences', 'musicGenres', 'areas'.
    """
    # Combine text for analysis
    full_text = f"{title or ''} {description or ''} {location or ''}".lower()
    loc_text = (location or "").lower()

    # 1. Audience Analysis
    audiences = set()
    
    # Age Keywords
    if "18+" in full_text or "18 +" in full_text or "18 plus" in full_text:
        audiences.add("18+")
    if "24+" in full_text or "24 +" in full_text or "24 plus" in full_text:
        audiences.add("24+")
    if "30+" in full_text or "30 +" in full_text or "30 plus" in full_text:
        audiences.add("30+")
    
    # Specific Groups
    if any(w in full_text for w in ["student", "סטודנט"]):
        audiences.add("students")
    if any(w in full_text for w in ["soldier", "חייל", "מדים", "uniform"]):
        audiences.add("soldiers")
    if any(w in full_text for w in ["noar", "נוער", "16+", "17+"]):
        audiences.add("youth")
        
    # If explicit older ages are found, it often implies 18+ as well, 
    # but we will stick to explicit tags found to allow precise filtering.

    # 2. Genre Analysis
    genres = set()
    if any(w in full_text for w in ["techno", "טכנו", "melodic", "after"]):
        genres.add("techno")
    if any(w in full_text for w in ["house", "האוס", "deep"]):
        genres.add("house")
    if any(w in full_text for w in ["trance", "טראנס", "psy", "פסיי", "goa"]):
        genres.add("trance")
    if any(w in full_text for w in ["hip hop", "hiphop", "היפ הופ", "rap", "ראפ", "black", "שחורה"]):
        genres.add("hiphop")
    if any(w in full_text for w in ["mainstream", "מיינסטרים", "pop", "פופ", "reggaeton", "רגאטון", "hits"]):
        genres.add("mainstream")

    # 3. Area Analysis
    #
    # Match against the normalized venue/address FIRST (most reliable), then fall
    # back to the whole normalized text for the coarse regional buckets only.
    # Punctuation is folded so "Tel-Aviv", "Be'er Sheva", "Rishon LeZion,Israel"
    # all match. Gush-Dan inner-ring cities + Herzliya fold into "tel aviv"
    # (greater-TLV nightlife catchment); Jerusalem is its own area.
    areas = set()
    geo_text = _norm_geo_text(f"{location or ''} {title or ''}")
    full_norm = _norm_geo_text(full_text)

    tel_aviv_kw = [
        "tel aviv", "tlv", "תל אביב", "florentin", "פלורנטין",
        "rothschild", "רוטשילד", "dizengoff", "דיזנגוף", "allenby", "אלנבי",
        "hatachana", "התחנה המרכזית",
        # greater Tel Aviv / Gush Dan
        "ramat gan", "רמת גן", "givatayim", "גבעתיים", "holon", "חולון",
        "bat yam", "בת ים", "bnei brak", "בני ברק", "petah tikva", "petach tikva",
        "פתח תקווה", "herzliya", "herzeliya", "הרצליה", "rishon", "ראשון לציון",
        "ראשלצ", "or yehuda", "אור יהודה", "kiryat ono", "קרית אונו",
    ]
    jerusalem_kw = ["jerusalem", "ירושלים", "yerushalayim", "מבשרת ציון", "עין כרם", "מלחה"]
    haifa_kw = ["haifa", "חיפה", "krayot", "קריות", "kiryat", "קרית ים",
                "קרית מוצקין", "קרית ביאליק", "קרית חיים", "נשר", "טירת כרמל"]
    eilat_kw = ["eilat", "אילת", "חוות הגמלים", "camel ranch", "ערבה", "arava",
                "טימנע", "timna", "be desert", "מדבר"]
    north_kw = ["north", "צפון", "tiberias", "טבריה", "kinneret", "כנרת", "galil",
                "galilee", "גליל", "עמק יזרעאל", "עמק חפר", "עכו", "נהריה", "כרמיאל",
                "dalton", "דלתון", "קצרין", "רמת הגולן", "golan", "זכרון יעקב",
                "פרדס חנה", "חדרה", "hadera", "בנימינה", "netanya", "נתניה"]
    # no bare "שדרות" (means "boulevard"); no "פלמחים" (central-coast beach, not south)
    south_kw = ["south", "דרום", "beer sheva", "beersheba", "באר שבע", "b7",
                "ashdod", "אשדוד", "ashkelon", "אשקלון", "sderot",
                "נתיבות", "אופקים", "דימונה", "מצפה רמון", "ניצנה", "מכתש"]

    # Specific-city tags: match on venue/address + title only. Descriptions are
    # full of marketing phrases ("the best party in Tel Aviv") that would
    # mislabel an event held elsewhere.
    def _geo(kws):
        return any(k in geo_text for k in kws)
    # Coarse regional buckets: fall back to the whole text — lower stakes, and
    # region words rarely appear as marketing filler.
    def _any(kws):
        return any(k in geo_text for k in kws) or any(k in full_norm for k in kws)

    ordered_areas = listings.city_areas_from_text(location, title)
    def _add_area(area_name: str):
        if area_name not in ordered_areas:
            ordered_areas.append(area_name)

    if _geo(tel_aviv_kw):
        _add_area("tel aviv")
    if _geo(jerusalem_kw):
        _add_area("jerusalem")
    if _geo(haifa_kw):
        _add_area("haifa")
        _add_area("north")
    if _geo(eilat_kw):
        _add_area("eilat")
        _add_area("south")
    if "haifa" not in ordered_areas and _any(north_kw):
        _add_area("north")
    if "eilat" not in ordered_areas and _any(south_kw):
        _add_area("south")

    return {
        "audiences": list(audiences),
        "musicGenres": list(genres),
        "areas": ordered_areas,
    }

# --- Token verify ---
@app.route('/api/admin/verify-token', methods=['POST'])
@limiter.limit("10 per minute")
@protect
def verify_token():
    return jsonify({"message": "Token is valid."}), 200


# ===================================================================
# Go-Out Scraper Integration
# ===================================================================

# --- Go-Out Admin API ---

@app.route("/api/admin/goout/status", methods=["GET"])
@protect
def goout_status():
    """Return scraper status and pending counts."""
    pending_count = 0
    sessions = []
    try:
        if goout_pending_collection is not None:
            pending_count = goout_pending_collection.count_documents({"status": "pending"})
    except Exception:
        pass
    try:
        if goout_sessions_collection is not None:
            for doc in goout_sessions_collection.find({}):
                doc.pop("_id", None)
                doc.pop("storage_state", None)  # Don't expose session tokens
                sessions.append(doc)
    except Exception:
        pass
    return jsonify({
        "pendingCount": pending_count,
        "sessions": sessions,
    }), 200




@app.route("/api/admin/goout/pending", methods=["GET"])
@protect
def goout_list_pending():
    """List pending parties from Go-Out scrape."""
    if goout_pending_collection is None:
        return jsonify({"message": "Database unavailable."}), 503
    try:
        docs = list(goout_pending_collection.find({"status": "pending"}).limit(50))
        for doc in docs:
            doc["_id"] = str(doc["_id"])
        return jsonify(docs), 200
    except Exception as exc:
        return jsonify({"message": str(exc)}), 500


def _approve_pending(pending_id: str, edits: dict | None = None):
    """Shared by the admin and service-token approve / edit-approve routes.
    Returns (response, status, party_db_id, party_data)."""
    if goout_pending_collection is None or parties_collection is None:
        return jsonify({"message": "Database unavailable."}), 503, None, None
    try:
        doc = goout_pending_collection.find_one({"_id": ObjectId(pending_id)})
    except Exception:
        return jsonify({"message": "Invalid ID."}), 400, None, None
    if not doc or doc.get("status") != "pending":
        return jsonify({"message": "Not found or already processed."}), 404, None, None

    party_data = {**doc.get("party_data", {}), **(edits or {})}
    if not party_data.get("slug"):
        party_data["slug"] = allocate_unique_slug(
            slugify_party(party_data.get("name"), party_data.get("date")),
            canonical_url=party_data.get("canonicalUrl") or party_data.get("goOutUrl"),
        )
    try:
        party_db_id, _created = upsert_party_doc(party_data)
        pending_update = {"status": "approved", "approved_at": datetime.now(timezone.utc)}
        if edits is not None:
            pending_update["party_data"] = party_data
        goout_pending_collection.update_one({"_id": ObjectId(pending_id)}, {"$set": pending_update})
        event_view = normalize_event(party_data)
        notify_indexers([event_view.get("canonicalUrl")])
        trigger_revalidation(event_related_paths(event_view))
        message = "Party edited and approved." if edits is not None else "Party approved and added."
        return jsonify({"message": message, "party_db_id": party_db_id}), 200, party_db_id, party_data
    except Exception as exc:
        return jsonify({"message": str(exc)}), 500, None, None


@app.route("/api/admin/goout/approve/<pending_id>", methods=["POST"])
@protect
def goout_approve(pending_id):
    """Approve a pending Go-Out party."""
    response, status, party_db_id, party_data = _approve_pending(pending_id)
    if status == 200:
        record_admin_action("goout_approve", "goout_pending", pending_id, {"partyDbId": party_db_id, "name": party_data.get("name")})
    return response, status


@app.route("/api/admin/goout/reject/<pending_id>", methods=["POST"])
@protect
def goout_reject(pending_id):
    """Reject a pending Go-Out party."""
    if goout_pending_collection is None:
        return jsonify({"message": "Database unavailable."}), 503
    try:
        result = goout_pending_collection.update_one(
            {"_id": ObjectId(pending_id)},
            {"$set": {"status": "rejected", "rejected_at": datetime.now(timezone.utc)}},
        )
        if result.modified_count == 0:
            return jsonify({"message": "Not found."}), 404
        record_admin_action("goout_reject", "goout_pending", pending_id)
        return jsonify({"message": "Party rejected."}), 200
    except Exception as exc:
        return jsonify({"message": str(exc)}), 500


@app.route("/api/admin/goout/edit-approve/<pending_id>", methods=["POST"])
@protect
def goout_edit_approve(pending_id):
    """Edit fields then approve a pending Go-Out party."""
    edits: dict = (request.get_json(silent=True) or {}).get("edits", {})
    response, status, party_db_id, party_data = _approve_pending(pending_id, edits)
    if status == 200:
        record_admin_action("goout_edit_approve", "goout_pending", pending_id, {"partyDbId": party_db_id, "name": party_data.get("name"), "editedFields": list(edits.keys())})
    return response, status


# --- WhatsApp engine: admin endpoints ---
#
# Ownership split (see WHATSAPP-PROMO-PLAN.md): the whatsapp-engine on the VPS
# writes waGroups/waMembers/waSettings and campaign *outcome* fields
# (status running|done|aborted, targets[].sentAt/waMsgId/error) directly to
# Mongo. This API is the admin's read/write surface and owns campaign
# *intent* (text, scheduledFor, targets[].chatId, status queued|cancelled).
# Both writers touch waCampaigns but never the same fields, so there's no
# read-modify-write race between them.

class WaTemplateRequest(BaseModel):
    name: str
    body: str
    active: bool = True

    class Config:
        extra = "forbid"


class WaGroupBundleRequest(BaseModel):
    name: str
    chatIds: list[str]

    class Config:
        extra = "forbid"


class WaCampaignCreateRequest(BaseModel):
    partyId: str | None = None
    partySlug: str | None = None
    templateId: str | None = None
    text: str
    scheduledFor: str | None = None  # ISO string; omitted = now
    targetChatIds: list[str]
    override: bool = False

    class Config:
        extra = "forbid"


class WaGroupPatchRequest(BaseModel):
    isTarget: bool

    class Config:
        extra = "forbid"


class WaSettingsPatchRequest(BaseModel):
    quietHoursStart: str | None = None  # "HH:MM", Asia/Jerusalem
    quietHoursEnd: str | None = None
    dailyCap: int | None = None
    pacingMinSec: int | None = None
    pacingMaxSec: int | None = None
    sendingEnabled: bool | None = None

    class Config:
        extra = "forbid"


WA_SETTINGS_DEFAULTS = {
    "quietHoursStart": "23:00",
    "quietHoursEnd": "09:00",
    "dailyCap": 3,
    "pacingMinSec": 30,
    "pacingMaxSec": 90,
    "sendingEnabled": True,
}


def _wa_settings() -> dict:
    """Current settings, defaults filled in for anything never set."""
    settings = dict(WA_SETTINGS_DEFAULTS)
    if wa_settings_collection is None:
        return settings
    try:
        for doc in wa_settings_collection.find({}):
            if doc.get("key") in settings:
                settings[doc["key"]] = doc.get("value")
    except Exception as exc:  # pragma: no cover - defensive
        app.logger.warning(f"Failed to read wa settings: {exc}")
    return settings


def _wa_serialize(doc: dict) -> dict:
    """Stringify _id and datetime fields for JSON — the same ad-hoc pattern
    used throughout this file (no generic Mongo-doc serializer exists)."""
    out = dict(doc)
    if "_id" in out:
        out["_id"] = str(out["_id"])
    for key, value in list(out.items()):
        if isinstance(value, datetime):
            out[key] = isoformat_or_none(value)
    return out


def _hhmm_to_minutes(text: str) -> int | None:
    try:
        h, m = text.split(":")
        return int(h) * 60 + int(m)
    except Exception:
        return None


def _apply_quiet_hours(scheduled_for: datetime, settings: dict) -> tuple[datetime, bool]:
    """If scheduled_for falls inside quiet hours (Asia/Jerusalem), push it to
    the next quietHoursEnd. Returns (possibly-adjusted time, was_deferred)."""
    start_min = _hhmm_to_minutes(settings.get("quietHoursStart") or "")
    end_min = _hhmm_to_minutes(settings.get("quietHoursEnd") or "")
    if start_min is None or end_min is None:
        return scheduled_for, False

    local = scheduled_for.astimezone(JERUSALEM_TZ)
    minute_of_day = local.hour * 60 + local.minute

    # Quiet hours span midnight (e.g. 23:00-09:00): "inside" means
    # >= start OR < end. A same-day window (start < end) would mean between
    # the two — not our default, but handled correctly either way.
    if start_min > end_min:
        inside = minute_of_day >= start_min or minute_of_day < end_min
    else:
        inside = start_min <= minute_of_day < end_min
    if not inside:
        return scheduled_for, False

    end_hour, end_minute = end_min // 60, end_min % 60
    deferred_local = local.replace(hour=end_hour, minute=end_minute, second=0, microsecond=0)
    if deferred_local <= local:
        deferred_local += timedelta(days=1)
    return deferred_local.astimezone(timezone.utc), True


def _generate_wa_code() -> str:
    """8-char base32 code, unique against waLinks. Collisions are astronomically
    unlikely (40 bits) but the retry loop costs nothing and removes the theoretical gap."""
    import base64
    for _ in range(5):
        code = base64.b32encode(secrets.token_bytes(5)).decode("ascii").rstrip("=").lower()
        if wa_links_collection is None or not wa_links_collection.find_one({"code": code}):
            return code
    raise RuntimeError("Could not generate a unique wa link code")


@app.route("/api/admin/wa/settings", methods=["GET"])
@protect
def get_wa_settings():
    return jsonify(_wa_settings()), 200


@app.route("/api/admin/wa/settings", methods=["PATCH"])
@protect
def patch_wa_settings():
    if wa_settings_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    payload = request.get_json(silent=True) or {}
    try:
        body = WaSettingsPatchRequest(**payload)
    except ValidationError as exc:
        return jsonify({"message": "Invalid settings.", "errors": exc.errors()}), 400

    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    if not updates:
        return jsonify({"message": "No fields to update."}), 400
    for key, value in updates.items():
        wa_settings_collection.update_one({"key": key}, {"$set": {"key": key, "value": value}}, upsert=True)
    record_admin_action("wa.settings.update", details=updates)
    return jsonify(_wa_settings()), 200


@app.route("/api/admin/wa/groups", methods=["GET"])
@protect
def list_wa_groups():
    if wa_groups_collection is None:
        return jsonify({"groups": []}), 200
    docs = list(wa_groups_collection.find({}).sort("name", 1))
    return jsonify({"groups": [_wa_serialize(d) for d in docs]}), 200


@app.route("/api/admin/wa/groups/<chat_id>", methods=["PATCH"])
@protect
def patch_wa_group(chat_id):
    if wa_groups_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    payload = request.get_json(silent=True) or {}
    try:
        body = WaGroupPatchRequest(**payload)
    except ValidationError as exc:
        return jsonify({"message": "Invalid request.", "errors": exc.errors()}), 400
    result = wa_groups_collection.update_one({"chatId": chat_id}, {"$set": {"isTarget": body.isTarget}})
    if result.matched_count == 0:
        return jsonify({"message": "Group not found."}), 404
    record_admin_action("wa.group.patch", target_type="waGroup", target_id=chat_id, details={"isTarget": body.isTarget})
    return jsonify({"message": "Updated."}), 200


@app.route("/api/admin/wa/templates", methods=["GET"])
@protect
def list_wa_templates():
    if wa_templates_collection is None:
        return jsonify({"templates": []}), 200
    docs = list(wa_templates_collection.find({}).sort("name", 1))
    return jsonify({"templates": [_wa_serialize(d) for d in docs]}), 200


@app.route("/api/admin/wa/templates", methods=["POST"])
@protect
def create_wa_template():
    if wa_templates_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    payload = request.get_json(silent=True) or {}
    try:
        body = WaTemplateRequest(**payload)
    except ValidationError as exc:
        return jsonify({"message": "Invalid template.", "errors": exc.errors()}), 400
    now = datetime.now(timezone.utc)
    doc = {
        "name": sanitize_analytics_text(body.name),
        "body": body.body,
        "placeholders": sorted(set(re.findall(r"\{(\w+)\}", body.body))),
        "active": body.active,
        "createdAt": now,
        "updatedAt": now,
    }
    result = wa_templates_collection.insert_one(doc)
    record_admin_action("wa.template.create", target_type="waTemplate", target_id=str(result.inserted_id))
    doc["_id"] = result.inserted_id
    return jsonify(_wa_serialize(doc)), 201


@app.route("/api/admin/wa/templates/<template_id>", methods=["PATCH"])
@protect
def patch_wa_template(template_id):
    if wa_templates_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    payload = request.get_json(silent=True) or {}
    try:
        body = WaTemplateRequest(**payload)
    except ValidationError as exc:
        return jsonify({"message": "Invalid template.", "errors": exc.errors()}), 400
    try:
        oid = ObjectId(template_id)
    except Exception:
        return jsonify({"message": "Invalid id."}), 400
    update = {
        "name": sanitize_analytics_text(body.name),
        "body": body.body,
        "placeholders": sorted(set(re.findall(r"\{(\w+)\}", body.body))),
        "active": body.active,
        "updatedAt": datetime.now(timezone.utc),
    }
    result = wa_templates_collection.update_one({"_id": oid}, {"$set": update})
    if result.matched_count == 0:
        return jsonify({"message": "Not found."}), 404
    record_admin_action("wa.template.update", target_type="waTemplate", target_id=template_id)
    return jsonify({"message": "Updated."}), 200


@app.route("/api/admin/wa/templates/<template_id>", methods=["DELETE"])
@protect
def delete_wa_template(template_id):
    if wa_templates_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    try:
        oid = ObjectId(template_id)
    except Exception:
        return jsonify({"message": "Invalid id."}), 400
    result = wa_templates_collection.delete_one({"_id": oid})
    if result.deleted_count == 0:
        return jsonify({"message": "Not found."}), 404
    record_admin_action("wa.template.delete", target_type="waTemplate", target_id=template_id)
    return jsonify({"message": "Deleted."}), 200


@app.route("/api/admin/wa/bundles", methods=["GET"])
@protect
def list_wa_bundles():
    """Named, reusable group selections ("Techno groups", "Youth groups") for
    the New Send tab's group picker — pure admin convenience, nothing else
    reads this collection."""
    if wa_group_bundles_collection is None:
        return jsonify({"bundles": []}), 200
    docs = list(wa_group_bundles_collection.find({}).sort("name", 1))
    return jsonify({"bundles": [_wa_serialize(d) for d in docs]}), 200


@app.route("/api/admin/wa/bundles", methods=["POST"])
@protect
def create_wa_bundle():
    if wa_group_bundles_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    payload = request.get_json(silent=True) or {}
    try:
        body = WaGroupBundleRequest(**payload)
    except ValidationError as exc:
        return jsonify({"message": "Invalid bundle.", "errors": exc.errors()}), 400
    name = sanitize_analytics_text(body.name)
    if not name:
        return jsonify({"message": "Invalid bundle.", "errors": [{"loc": ["name"], "msg": "name is required."}]}), 400
    if not body.chatIds:
        return jsonify({"message": "Invalid bundle.", "errors": [{"loc": ["chatIds"], "msg": "At least one group is required."}]}), 400
    now = datetime.now(timezone.utc)
    doc = {
        "name": name,
        "chatIds": body.chatIds,
        "createdAt": now,
        "updatedAt": now,
    }
    result = wa_group_bundles_collection.insert_one(doc)
    record_admin_action("wa.bundle.create", target_type="waGroupBundle", target_id=str(result.inserted_id), details={"groups": len(body.chatIds)})
    doc["_id"] = result.inserted_id
    return jsonify(_wa_serialize(doc)), 201


@app.route("/api/admin/wa/bundles/<bundle_id>", methods=["PATCH"])
@protect
def patch_wa_bundle(bundle_id):
    if wa_group_bundles_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    payload = request.get_json(silent=True) or {}
    try:
        body = WaGroupBundleRequest(**payload)
    except ValidationError as exc:
        return jsonify({"message": "Invalid bundle.", "errors": exc.errors()}), 400
    try:
        oid = ObjectId(bundle_id)
    except Exception:
        return jsonify({"message": "Invalid id."}), 400
    update = {
        "name": sanitize_analytics_text(body.name),
        "chatIds": body.chatIds,
        "updatedAt": datetime.now(timezone.utc),
    }
    result = wa_group_bundles_collection.update_one({"_id": oid}, {"$set": update})
    if result.matched_count == 0:
        return jsonify({"message": "Not found."}), 404
    record_admin_action("wa.bundle.update", target_type="waGroupBundle", target_id=bundle_id)
    return jsonify({"message": "Updated."}), 200


@app.route("/api/admin/wa/bundles/<bundle_id>", methods=["DELETE"])
@protect
def delete_wa_bundle(bundle_id):
    if wa_group_bundles_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    try:
        oid = ObjectId(bundle_id)
    except Exception:
        return jsonify({"message": "Invalid id."}), 400
    result = wa_group_bundles_collection.delete_one({"_id": oid})
    if result.deleted_count == 0:
        return jsonify({"message": "Not found."}), 404
    record_admin_action("wa.bundle.delete", target_type="waGroupBundle", target_id=bundle_id)
    return jsonify({"message": "Deleted."}), 200


def _render_wa_preview(text: str, party: dict) -> str:
    """Pure string substitution — the only server-side text step, and
    deliberately dumb: no AI, no rephrasing, per the user's explicit choice.
    {link} and {code} are per-target (one per group) and stay literal here;
    the engine fills them in at send time."""
    price = party.get("ticketPrice")
    values = {
        "party": party.get("name") or "",
        "date": (isoformat_or_none(party.get("date")) or "")[:10],
        "time": party.get("time") or "",
        "venue": party.get("location") or party.get("venue") or "",
        "city": party.get("city") or "",
        "price": f"₪{price}" if price is not None else "",
    }
    rendered = text
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", str(value))
    return rendered


@app.route("/api/admin/wa/preview", methods=["POST"])
@protect
def preview_wa_template():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text")
    party_id = payload.get("partyId")
    party_slug = payload.get("partySlug")
    if not text:
        return jsonify({"message": "Missing text."}), 400
    party = find_party_for_analytics(party_id, party_slug) if (party_id or party_slug) else None
    if (party_id or party_slug) and not party:
        return jsonify({"message": "Party not found."}), 404
    rendered = _render_wa_preview(text, party) if party else text
    return jsonify({"preview": rendered}), 200


def _wa_campaign_is_stale_party(party: dict) -> bool:
    """A party whose calendar day (Asia/Jerusalem) has already passed —
    mirrors the relay's parties.js staleness rule, ported here since the
    admin is now a second place a campaign can be created from."""
    dt = parse_datetime(party.get("date") or party.get("startsAt"))
    if not dt:
        return False
    today_local = datetime.now(JERUSALEM_TZ).date()
    party_local_date = dt.astimezone(JERUSALEM_TZ).date()
    return party_local_date < today_local


def _wa_blocked_reason(doc: dict) -> str | None:
    """Why a 'queued' campaign hasn't sent yet, for admin visibility. Was
    previously invisible: relay#21 campaigns default override=False and the
    scheduler's cap check just silently does nothing tick after tick, with
    no record anywhere that it's stuck rather than merely not-due-yet.
    Read-only — mirrors scheduler.js's own check, doesn't affect it."""
    if doc.get("status") != "queued" or wa_campaigns_collection is None:
        return None

    scheduled_for = parse_datetime(doc.get("scheduledFor"))
    now = datetime.now(timezone.utc)
    if scheduled_for and scheduled_for > now:
        local = scheduled_for.astimezone(JERUSALEM_TZ)
        return f"מתוזמן ל-{local.strftime('%H:%M')} ({'שעות שקט' if doc.get('deferredForQuietHours') else 'מועד עתידי'})"

    if not doc.get("override"):
        settings = _wa_settings()
        day_start_local = datetime.now(JERUSALEM_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
        today_count = wa_campaigns_collection.count_documents({
            "createdAt": {"$gte": day_start_local.astimezone(timezone.utc)},
            "status": {"$in": ["queued", "running", "done"]},
        })
        cap = int(settings.get("dailyCap", 3))
        if today_count >= cap:
            return f"תקרת קמפיינים יומית הגיעה ({today_count}/{cap}) — עקוף כדי לשלוח בכל זאת"

    return None


@app.route("/api/admin/wa/campaigns", methods=["GET"])
@protect
def list_wa_campaigns():
    if wa_campaigns_collection is None:
        return jsonify({"campaigns": []}), 200
    status_param = (request.args.get("status") or "").strip()
    query = {"status": status_param} if status_param else {}
    docs = list(wa_campaigns_collection.find(query).sort("createdAt", -1).limit(200))
    serialized = []
    for d in docs:
        row = _wa_serialize(d)
        row["blockedReason"] = _wa_blocked_reason(d)
        serialized.append(row)
    return jsonify({"campaigns": serialized}), 200


def _wa_account_context(go_out_event_id: str | None) -> tuple[set[str], dict]:
    """account_ids + the latest goout_sales doc for one event — same source
    build_whatsapp_promo already reads, reused here so a campaign's frozen
    `tier` always agrees with the promo drafter's."""
    if not go_out_event_id or goout_sales_collection is None:
        return set(), {}
    account_ids: set[str] = set()
    ticket_totals: dict = {}
    try:
        for doc in goout_sales_collection.find(
            {"go_out_id": go_out_event_id}, {"account_id": 1, "confirmed_count": 1},
        ):
            if doc.get("account_id"):
                account_ids.add(str(doc["account_id"]))
            if doc.get("confirmed_count") is not None:
                ticket_totals["confirmed_count"] = max(
                    ticket_totals.get("confirmed_count", 0), doc["confirmed_count"],
                )
    except Exception as exc:  # pragma: no cover - defensive
        app.logger.warning(f"Failed to read goout_sales for {go_out_event_id}: {exc}")
    return account_ids, ticket_totals


def _wa_freeze_campaign_features(party: dict, target_chat_ids: list[str], text: str, now: datetime) -> dict:
    """Everything build_send_facts will later need that is only true *right
    now*: the party's tier/price/timing, the message shape, and each target
    group's current size and recent-send fatigue. See wa_facts.py."""
    account_ids, ticket_totals = _wa_account_context(str(party.get("goOutEventId") or "") or None)
    features = wa_facts.build_party_features(
        party, account_ids=account_ids, account1_referral=None,
        ticket_totals=ticket_totals, now=now,
    )
    message_features = wa_facts.build_message_features(text)

    groups_by_chat_id: dict[str, dict] = {}
    if wa_groups_collection is not None:
        try:
            for g in wa_groups_collection.find({"chatId": {"$in": target_chat_ids}}, {"chatId": 1, "memberCount": 1, "kind": 1}):
                groups_by_chat_id[g["chatId"]] = g
        except Exception as exc:  # pragma: no cover - defensive
            app.logger.warning(f"Failed to read waGroups for feature snapshot: {exc}")

    recent_campaigns: list[dict] = []
    if wa_campaigns_collection is not None:
        try:
            recent_campaigns = list(wa_campaigns_collection.find(
                {"createdAt": {"$gte": now - timedelta(days=7)}}, {"createdAt": 1, "targets.chatId": 1},
            ))
        except Exception as exc:  # pragma: no cover - defensive
            app.logger.warning(f"Failed to read recent waCampaigns for fatigue signal: {exc}")

    group_snapshots = [
        wa_facts.build_group_snapshot(
            groups_by_chat_id.get(chat_id), chat_id=chat_id,
            sends_last_7d=wa_facts.count_recent_sends_per_group(recent_campaigns, chat_id=chat_id, before=now),
        )
        for chat_id in target_chat_ids
    ]

    unique_members_reached = None
    if wa_members_collection is not None:
        try:
            members = wa_members_collection.find({"groups": {"$in": target_chat_ids}}, {"memberHash": 1, "groups": 1})
            unique_members_reached = wa_facts.count_unique_members_reached(members, chat_ids=set(target_chat_ids))
        except Exception as exc:  # pragma: no cover - defensive
            app.logger.warning(f"Failed to compute unique members reached: {exc}")

    return {
        "features": features,
        "messageFeatures": message_features,
        "groupSnapshots": group_snapshots,
        "uniqueMembersReached": unique_members_reached,
    }


@app.route("/api/admin/wa/campaigns", methods=["POST"])
@protect
def create_wa_campaign():
    if wa_campaigns_collection is None or parties_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    payload = request.get_json(silent=True) or {}
    try:
        body = WaCampaignCreateRequest(**payload)
    except ValidationError as exc:
        return jsonify({"message": "Invalid campaign.", "errors": exc.errors()}), 400

    if not body.partyId and not body.partySlug:
        return jsonify({"message": "Provide partyId or partySlug."}), 400
    party = find_party_for_analytics(body.partyId, body.partySlug)
    if not party:
        return jsonify({"message": "Party not found."}), 404
    if _wa_campaign_is_stale_party(party) and not body.override:
        return jsonify({"message": "That party's date has already passed. Pass override to send anyway."}), 409

    if not body.targetChatIds:
        return jsonify({"message": "At least one target group is required."}), 400
    if "{link}" not in body.text:
        return jsonify({"message": "Message text must include a {link} placeholder."}), 400

    now = datetime.now(timezone.utc)
    scheduled_for = parse_datetime(body.scheduledFor) or now
    if scheduled_for < now - timedelta(minutes=1):
        return jsonify({"message": "scheduledFor cannot be in the past."}), 400

    settings = _wa_settings()

    if not body.override:
        day_start_local = datetime.now(JERUSALEM_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
        day_start_utc = day_start_local.astimezone(timezone.utc)
        today_count = wa_campaigns_collection.count_documents({
            "createdAt": {"$gte": day_start_utc},
            "status": {"$in": ["queued", "running", "done"]},
        })
        if today_count >= int(settings.get("dailyCap", 3)):
            return jsonify({"message": f"Daily campaign cap ({settings.get('dailyCap')}) reached. Pass override to send anyway."}), 409

    # override was only wired to skip the daily-cap check above — quiet hours
    # were applied unconditionally, so checking "override" and asking for
    # scheduledFor=now still silently deferred to quietHoursEnd. Fixed: both
    # guards override skips are the same flag.
    deferred = False
    if not body.override:
        scheduled_for, deferred = _apply_quiet_hours(scheduled_for, settings)

    # Resolve target names from waGroups where known, so the campaign doc is
    # self-describing without a join at read time.
    group_names = {}
    if wa_groups_collection is not None:
        for g in wa_groups_collection.find({"chatId": {"$in": body.targetChatIds}}):
            group_names[g["chatId"]] = g.get("name")

    targets = []
    for chat_id in body.targetChatIds:
        code = _generate_wa_code()
        targets.append({
            "chatId": chat_id,
            "name": group_names.get(chat_id, chat_id),
            "code": code,
            "status": "pending",
        })

    party_id_str = str(party["_id"])
    frozen = _wa_freeze_campaign_features(party, body.targetChatIds, body.text, now)
    campaign_doc = {
        "partyId": party_id_str,
        "partySlug": party.get("slug"),
        "templateId": body.templateId,
        "text": body.text,
        "scheduledFor": scheduled_for,
        "deferredForQuietHours": deferred,
        "status": "queued",
        "createdAt": now,
        "createdBy": "admin",
        "override": body.override,
        "targets": targets,
        **frozen,
    }
    result = wa_campaigns_collection.insert_one(campaign_doc)
    campaign_id = str(result.inserted_id)

    if wa_links_collection is not None:
        link_docs = [
            {
                "code": t["code"],
                "campaignId": campaign_id,
                "chatId": t["chatId"],
                "partyId": party_id_str,
                "partySlug": party.get("slug"),
                "createdAt": now,
                "clicks": 0,
                "lastClickAt": None,
            }
            for t in targets
        ]
        if link_docs:
            wa_links_collection.insert_many(link_docs)

    record_admin_action(
        "wa.campaign.create",
        target_type="waCampaign",
        target_id=campaign_id,
        details={"partyId": party_id_str, "targets": len(targets), "override": body.override},
    )
    campaign_doc["_id"] = result.inserted_id
    return jsonify(_wa_serialize(campaign_doc)), 201


@app.route("/api/admin/wa/campaigns/<campaign_id>", methods=["GET"])
@protect
def get_wa_campaign(campaign_id):
    if wa_campaigns_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    try:
        oid = ObjectId(campaign_id)
    except Exception:
        return jsonify({"message": "Invalid id."}), 400
    doc = wa_campaigns_collection.find_one({"_id": oid})
    if not doc:
        return jsonify({"message": "Not found."}), 404

    clicks_by_chat = {}
    if wa_clicks_collection is not None:
        try:
            pipeline = [
                {"$match": {"campaignId": campaign_id, "isBot": {"$ne": True}}},
                {"$group": {"_id": "$chatId", "count": {"$sum": 1}}},
            ]
            for row in wa_clicks_collection.aggregate(pipeline):
                clicks_by_chat[row["_id"]] = row["count"]
        except Exception as exc:  # pragma: no cover - defensive
            app.logger.warning(f"Failed to aggregate wa clicks for campaign {campaign_id}: {exc}")

    serialized = _wa_serialize(doc)
    serialized["blockedReason"] = _wa_blocked_reason(doc)
    for target in serialized.get("targets", []):
        target["clicks"] = clicks_by_chat.get(target.get("chatId"), 0)
    return jsonify(serialized), 200


@app.route("/api/admin/wa/campaigns/<campaign_id>/override", methods=["POST"])
@protect
def override_wa_campaign(campaign_id):
    """Sets override=true on an existing 'queued' campaign so the
    scheduler's daily-cap check stops blocking it (quiet-hours is only
    applied once at creation time, so nothing further to skip there once
    scheduledFor has already been set). The bypass the user asked for,
    directly: relay#21 campaigns are created with override=False and there
    was previously no way to change that short of editing the database."""
    if wa_campaigns_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    try:
        oid = ObjectId(campaign_id)
    except Exception:
        return jsonify({"message": "Invalid id."}), 400
    result = wa_campaigns_collection.update_one(
        {"_id": oid, "status": "queued"},
        {"$set": {"override": True}},
    )
    if result.matched_count == 0:
        return jsonify({"message": "Not found or not queued."}), 409
    record_admin_action("wa.campaign.override", target_type="waCampaign", target_id=campaign_id)
    return jsonify({"message": "Override set — will send on the next tick."}), 200


@app.route("/api/admin/wa/campaigns/<campaign_id>/cancel", methods=["POST"])
@protect
def cancel_wa_campaign(campaign_id):
    if wa_campaigns_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    try:
        oid = ObjectId(campaign_id)
    except Exception:
        return jsonify({"message": "Invalid id."}), 400
    result = wa_campaigns_collection.update_one(
        {"_id": oid, "status": "queued"},
        {"$set": {"status": "cancelled", "cancelledAt": datetime.now(timezone.utc)}},
    )
    if result.matched_count == 0:
        return jsonify({"message": "Not found or not cancellable (already running/done)."}), 409
    record_admin_action("wa.campaign.cancel", target_type="waCampaign", target_id=campaign_id)
    return jsonify({"message": "Cancelled."}), 200


@app.route("/api/admin/wa/campaigns/<campaign_id>/resume", methods=["POST"])
@protect
def resume_wa_campaign(campaign_id):
    """Re-queue an aborted campaign. Only 'failed' targets are reset to
    'pending' — 'sent' targets are left untouched, so the engine's own
    resume logic (skip anything already sent) never re-sends. Only
    'aborted' is resumable: 'done' has nothing left to do, 'cancelled' was
    a deliberate stop, 'queued'/'running' are already live."""
    if wa_campaigns_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503
    try:
        oid = ObjectId(campaign_id)
    except Exception:
        return jsonify({"message": "Invalid id."}), 400
    result = wa_campaigns_collection.update_one(
        {"_id": oid, "status": "aborted"},
        {
            "$set": {
                "status": "queued",
                "scheduledFor": datetime.now(timezone.utc),
                "targets.$[failed].status": "pending",
                "targets.$[failed].error": None,
            }
        },
        array_filters=[{"failed.status": "failed"}],
    )
    if result.matched_count == 0:
        return jsonify({"message": "Not found or not resumable (only aborted campaigns can be resumed)."}), 409
    record_admin_action("wa.campaign.resume", target_type="waCampaign", target_id=campaign_id)
    return jsonify({"message": "Re-queued — will resume from the first unsent target."}), 200


@app.route("/api/admin/wa/funnel", methods=["GET"])
@protect
def wa_funnel():
    """Reads -> clicks -> buy-clicks -> sales, each explicitly labelled with
    its confidence. Reads are cut until receipts are solved (see plan);
    sales are party+day level only — GoOut exposes no per-link attribution,
    so a WhatsApp campaign's sales figure is a time-correlation, not a
    verified attribution. Never presented as more precise than that."""
    if wa_campaigns_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503

    party_id = request.args.get("partyId")
    try:
        days = int(request.args.get("days", 30))
    except (TypeError, ValueError):
        days = 30
    days = max(1, min(days, 180))
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    query = {"createdAt": {"$gte": cutoff}}
    if party_id:
        query["partyId"] = party_id
    campaigns = list(wa_campaigns_collection.find(query))

    total_targets = sum(len(c.get("targets", [])) for c in campaigns)
    total_sent = sum(1 for c in campaigns for t in c.get("targets", []) if t.get("status") == "sent")

    total_clicks = 0
    buy_clicks = 0
    if wa_clicks_collection is not None:
        campaign_ids = [str(c["_id"]) for c in campaigns]
        if campaign_ids:
            total_clicks = wa_clicks_collection.count_documents({
                "campaignId": {"$in": campaign_ids}, "isBot": {"$ne": True},
            })
    if analytics_collection is not None:
        codes = [t.get("code") for c in campaigns for t in c.get("targets", []) if t.get("code")]
        if codes:
            buy_clicks = analytics_collection.count_documents({
                "category": "party", "action": "redirect", "waCode": {"$in": codes},
            })

    sales_note = "Sales are party+day level only — GoOut exposes no per-link attribution, so this is a time correlation, not a verified attribution."
    sales = None
    if party_id and goout_sales_collection is not None:
        try:
            party = parties_collection.find_one({"_id": ObjectId(party_id)}) if parties_collection is not None else None
        except Exception:
            party = None
        go_out_event_id = str(party.get("goOutEventId")) if party and party.get("goOutEventId") else None
        if go_out_event_id:
            totals = _sales_totals_by_event_id(cutoff=cutoff)
            sales = totals.get(go_out_event_id, {}).get("totalTicketsSold")

    return jsonify({
        "days": days,
        "partyId": party_id,
        "campaigns": len(campaigns),
        "funnel": {
            "sent": {"count": total_sent, "of": total_targets, "confidence": "exact"},
            "reads": {"count": None, "confidence": "not available — see plan (receipts deferred)"},
            "clicks": {"count": total_clicks, "confidence": "exact"},
            "buyClicks": {"count": buy_clicks, "confidence": "exact (client-beacon based)"},
            "sales": {"count": sales, "confidence": "correlational", "note": sales_note},
        },
    }), 200


@app.route("/api/admin/wa/overview", methods=["GET"])
@protect
def wa_overview():
    settings = _wa_settings()
    heartbeat = None
    if wa_settings_collection is not None:
        doc = wa_settings_collection.find_one({"key": "engineHeartbeat"})
        heartbeat = isoformat_or_none(doc.get("value")) if doc else None

    today_campaigns = 0
    if wa_campaigns_collection is not None:
        day_start_local = datetime.now(JERUSALEM_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
        today_campaigns = wa_campaigns_collection.count_documents({
            "createdAt": {"$gte": day_start_local.astimezone(timezone.utc)},
            "status": {"$in": ["queued", "running", "done"]},
        })

    group_count = wa_groups_collection.count_documents({"isTarget": True}) if wa_groups_collection is not None else 0
    member_count = wa_members_collection.estimated_document_count() if wa_members_collection is not None else 0

    return jsonify({
        "settings": settings,
        "engineHeartbeat": heartbeat,
        "todayCampaigns": today_campaigns,
        "dailyCap": settings.get("dailyCap"),
        "targetGroupCount": group_count,
        "memberCount": member_count,
    }), 200


@app.route("/api/admin/wa/members/overlap", methods=["GET"])
@protect
def wa_members_overlap():
    """Counts only — never a raw identifier (memberHash is itself a salted
    hash of a WhatsApp @lid, not a phone number; see whatsapp-engine's
    sync.js). Top group-pairs by shared members, computed in-process rather
    than as a Mongo aggregation: with a projection down to {groups: 1}, this
    is a few thousand small documents (each member is in a handful of
    groups at most), well within the same "don't fetch_all_documents
    without a projection" rule that governs the parties/goout_sales scans
    elsewhere in this file — the aggregation pipeline equivalent (a
    self-$lookup fanning out per pair) would move far more data for the
    same answer.
    """
    if wa_members_collection is None or wa_groups_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503

    try:
        limit = int(request.args.get("limit", 20))
    except (TypeError, ValueError):
        limit = 20
    limit = max(1, min(limit, 100))

    names = {g["chatId"]: g.get("name", g["chatId"]) for g in wa_groups_collection.find({}, {"chatId": 1, "name": 1})}

    pair_counts: dict[tuple[str, str], int] = {}
    per_group_counts: dict[str, int] = {}
    total_members = 0
    for doc in wa_members_collection.find({}, {"groups": 1}):
        groups = sorted(set(doc.get("groups") or []))
        if not groups:
            continue
        total_members += 1
        for g in groups:
            per_group_counts[g] = per_group_counts.get(g, 0) + 1
        for a, b in itertools.combinations(groups, 2):
            pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1

    top_pairs = sorted(pair_counts.items(), key=lambda kv: kv[1], reverse=True)[:limit]

    return jsonify({
        "totalMembers": total_members,
        "perGroup": [
            {"chatId": chat_id, "name": names.get(chat_id, chat_id), "memberCount": count}
            for chat_id, count in sorted(per_group_counts.items(), key=lambda kv: kv[1], reverse=True)
        ],
        "topPairs": [
            {
                "chatIdA": a, "nameA": names.get(a, a),
                "chatIdB": b, "nameB": names.get(b, b),
                "sharedMembers": count,
            }
            for (a, b), count in top_pairs
        ],
    }), 200


def _wa_goout_event_id_for_campaign(campaign: dict) -> str | None:
    """Prefer the frozen feature snapshot; fall back to a live party lookup
    for older/relay#21-created campaigns that predate feature-freezing."""
    event_id = (campaign.get("features") or {}).get("goOutEventId")
    if event_id:
        return str(event_id)
    party = find_party_for_analytics(campaign.get("partyId"), campaign.get("partySlug"))
    if party and party.get("goOutEventId"):
        return str(party["goOutEventId"])
    return None


@app.route("/api/admin/wa/facts", methods=["GET"])
@protect
def list_wa_send_facts():
    """The dataset behind the future send-time/group recommender: one row
    per (campaign, group) with frozen context and windowed outcomes. See
    wa_facts.py. Read-only — POST /api/internal/wa/rebuild-facts writes it."""
    if wa_send_facts_collection is None:
        return jsonify({"facts": []}), 200
    days = _int_arg("days", 14, 1, 180)
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    try:
        docs = list(wa_send_facts_collection.find({"sentAt": {"$gte": cutoff}}).sort("sentAt", -1).limit(1000))
    except Exception as exc:  # pragma: no cover - defensive against Atlas hiccups
        app.logger.error(f"Failed to read wa send facts: {exc}")
        return jsonify({"message": "Failed to read send facts."}), 500
    return jsonify({"days": days, "facts": [_wa_serialize(d) for d in docs]}), 200


@app.route("/api/internal/wa/rebuild-facts", methods=["POST"])
def rebuild_wa_send_facts():
    """Recomputes waSendFacts for campaigns sent in the last `days` (default
    14). Called by the fetcher after every sales snapshot/update so the
    dataset stays current without this API needing to poll GoOut itself.
    Idempotent: each (campaignId, chatId) row is fully replaced, never
    accumulated, so re-running after a late click or sales snapshot is safe."""
    if not _check_service_token():
        return jsonify({"message": "Unauthorized."}), 401
    if wa_send_facts_collection is None or wa_campaigns_collection is None:
        return jsonify({"message": "Datastore unavailable."}), 503

    payload = request.get_json(silent=True) or {}
    try:
        days = max(1, min(int(payload.get("days", 14)), 180))
    except (TypeError, ValueError):
        days = 14
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)

    try:
        campaigns = list(wa_campaigns_collection.find({"createdAt": {"$gte": cutoff}}))
        campaign_ids = [str(c["_id"]) for c in campaigns]
        for c in campaigns:
            c["_id"] = str(c["_id"])

        clicks = list(wa_clicks_collection.find({"campaignId": {"$in": campaign_ids}})) if wa_clicks_collection is not None and campaign_ids else []

        codes = [t.get("code") for c in campaigns for t in (c.get("targets") or []) if t.get("code")]
        analytics_rows = list(analytics_collection.find(
            {"category": "party", "waCode": {"$in": codes}},
            {"waCode": 1, "action": 1, "createdAt": 1, "partyId": 1},
        )) if analytics_collection is not None and codes else []

        event_ids = sorted({eid for c in campaigns if (eid := _wa_goout_event_id_for_campaign(c))})
        snapshots = list(goout_sales_snapshots_collection.find(
            {"go_out_id": {"$in": event_ids}},
        )) if goout_sales_snapshots_collection is not None and event_ids else []

        msg_ids = [t.get("waMsgId") for c in campaigns for t in (c.get("targets") or []) if t.get("waMsgId")]
        msg_events = list(wa_message_events_collection.find(
            {"waMsgId": {"$in": msg_ids}},
        )) if wa_message_events_collection is not None and msg_ids else []

        # goOutEventId isn't always on `features` for older campaigns — patch it
        # in-memory so build_send_facts's sales join works without touching the
        # stored campaign doc (feature snapshots are otherwise never rewritten).
        for c in campaigns:
            features = dict(c.get("features") or {})
            if not features.get("goOutEventId"):
                resolved = _wa_goout_event_id_for_campaign(c)
                if resolved:
                    features["goOutEventId"] = resolved
            c["features"] = features

        facts = wa_facts.build_send_facts(
            campaigns, clicks=clicks, analytics_rows=analytics_rows,
            snapshots=snapshots, msg_events=msg_events, now=now,
        )
        for fact in facts:
            key = {"campaignId": fact["campaignId"], "chatId": fact["chatId"]}
            wa_send_facts_collection.update_one(key, {"$set": fact}, upsert=True)
    except Exception as exc:  # pragma: no cover - defensive against Atlas hiccups
        app.logger.error(f"Failed to rebuild wa send facts: {exc}")
        return jsonify({"message": "Failed to rebuild send facts."}), 500

    return jsonify({"message": "Rebuilt.", "campaigns": len(campaigns), "facts": len(facts)}), 200


@app.route("/api/internal/wa/watchlist", methods=["GET"])
def wa_sales_watchlist():
    """GoOut event ids worth polling for ticket sales more often than the
    fetcher's normal 4h cycle: a campaign that's queued (need a pre-send
    baseline) or was sent within the last 24h (need the post-send curve).
    Called by parties247_fetcher's wa_sales_watch.py."""
    if not _check_service_token():
        return jsonify({"message": "Unauthorized."}), 401
    if wa_campaigns_collection is None:
        return jsonify({"watchlist": []}), 200

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=24)
    try:
        docs = wa_campaigns_collection.find({
            "$or": [
                {"status": {"$in": ["queued", "running"]}},
                {"targets.sentAt": {"$gte": cutoff}},
            ],
        })

        watchlist: dict[str, dict] = {}
        for c in docs:
            event_id = _wa_goout_event_id_for_campaign(c)
            if not event_id:
                continue
            entry = watchlist.setdefault(event_id, {"goOutEventId": event_id, "partyId": c.get("partyId"), "reasons": set()})
            if c.get("status") in ("queued", "running"):
                entry["reasons"].add("queued")
            # parse_datetime, not a raw comparison: pymongo hands back naive
            # UTC datetimes on read by default (no tz_aware=True on this
            # client — see _wa_blocked_reason above for the same pattern),
            # while `cutoff` is aware. Comparing them directly raised
            # "can't compare offset-naive and offset-aware datetimes" for
            # every real campaign with a sent target — confirmed live via
            # the fetcher's wa_sales_watch.py, 2026-09-13.
            if any((sent_at := parse_datetime(t.get("sentAt"))) and sent_at >= cutoff for t in (c.get("targets") or [])):
                entry["reasons"].add("recentlySent")
    except Exception as exc:  # pragma: no cover - defensive against Atlas hiccups
        app.logger.error(f"Failed to build wa sales watchlist: {exc}")
        return jsonify({"message": "Failed to build watchlist."}), 500

    return jsonify({"watchlist": [
        {**v, "reasons": sorted(v["reasons"])} for v in watchlist.values()
    ]}), 200


# --- Internal service-to-service endpoints (called by goout-scraper VM) ---

@app.route("/api/internal/scrape-party", methods=["POST"])
def internal_scrape_party():
    if not _check_service_token():
        return jsonify({"message": "Unauthorized."}), 401
    data = request.get_json(silent=True) or {}
    url = data.get("url", "")
    if not url:
        return jsonify({"message": "Missing url."}), 400
    try:
        party_data = scrape_party_details(url)
        return jsonify(party_data), 200
    except ValueError as exc:
        return jsonify({"message": str(exc)}), 400
    except Exception as exc:
        app.logger.error(f"[INTERNAL] scrape-party error for {url}: {exc}")
        return jsonify({"message": str(exc)}), 500


@app.route("/api/internal/goout/approve/<pending_id>", methods=["POST"])
def internal_goout_approve(pending_id):
    if not _check_service_token():
        return jsonify({"message": "Unauthorized."}), 401
    response, status, _party_db_id, _party_data = _approve_pending(pending_id)
    return response, status


@app.route("/api/internal/goout/reject/<pending_id>", methods=["POST"])
def internal_goout_reject(pending_id):
    if not _check_service_token():
        return jsonify({"message": "Unauthorized."}), 401
    if goout_pending_collection is None:
        return jsonify({"message": "Database unavailable."}), 503
    try:
        result = goout_pending_collection.update_one(
            {"_id": ObjectId(pending_id)},
            {"$set": {"status": "rejected", "rejected_at": datetime.now(timezone.utc)}},
        )
        if result.modified_count == 0:
            return jsonify({"message": "Not found."}), 404
        return jsonify({"message": "Party rejected."}), 200
    except Exception as exc:
        return jsonify({"message": str(exc)}), 500


@app.route("/api/internal/goout/edit-approve/<pending_id>", methods=["POST"])
def internal_goout_edit_approve(pending_id):
    if not _check_service_token():
        return jsonify({"message": "Unauthorized."}), 401
    edits: dict = (request.get_json(silent=True) or {}).get("edits", {})
    response, status, _party_db_id, _party_data = _approve_pending(pending_id, edits)
    return response, status


# ===================================================================
# Listing Guard — sync, audit, review queue
# ===================================================================
#
# One pipeline owns what every listing says (see listings.py for the rules):
#   goout-scraper VM (listing_sync.py) fetches raw GoOut data and posts it to
#   /api/internal/listings/sync   -> source snapshot, price, display fields
#   /api/internal/listings/audit  -> duplicates + everything that needs a person
#   /api/admin/listings/*         -> the admin "Issues" page
# Replaces scheduled_price_scan, scheduled_content_refresh, reclassify-geo and
# goout-scraper's dedupe_parties.py.

_LISTING_TARGET_PROJECTION = {
    "name": 1, "slug": 1, "date": 1, "startsAt": 1, "canonicalUrl": 1, "goOutUrl": 1,
    "originalUrl": 1, "listingStatus": 1, "statusReason": 1,
    "source.goOutUrlId": 1, "source.fetchedAt": 1,
}
_LISTING_CARD_FIELDS = (
    "name", "slug", "date", "location", "imageUrl", "referralCode", "ticketPrice",
    "soldOut", "priceInfo", "listingStatus", "statusReason", "mergedInto", "locks",
    "goOutEventId", "canonicalUrl",
)


def _local_now() -> datetime:
    """Israel wall-clock, naive — the same frame GoOut's own dates are in."""
    return datetime.now(JERUSALEM_TZ).replace(tzinfo=None)


def _upcoming_date_floor() -> str:
    return (_local_now() - timedelta(days=1)).strftime("%Y-%m-%d")


def _goout_url_id(party: dict) -> str | None:
    stored = (party.get("source") or {}).get("goOutUrlId")
    if stored:
        return stored
    url = party.get("canonicalUrl") or party.get("goOutUrl") or party.get("originalUrl") or ""
    match = re.search(r"/event/([^/?#]+)", url)
    return match.group(1) if match else None


def _log_listing_changes(rows: list[dict]):
    if not rows or listing_changes_collection is None:
        return
    try:
        listing_changes_collection.insert_many(rows)
    except Exception as exc:
        app.logger.warning(f"[LISTING] could not log changes: {exc}")


def _revalidate_parties(parties: list[dict]):
    paths: set[str] = set()
    event_pages: set[str] = set()
    for party in parties:
        try:
            event = normalize_event(party)
            paths.update(event_related_paths(event))
            if event.get("slug"):
                event_pages.add(f"/event/{event['slug']}")
        except Exception:
            continue
    if paths:
        trigger_revalidation(sorted(paths)[:300])
    if event_pages:
        # Only the event pages themselves: the listing pages these feed are covered
        # by the sitemap, and event_related_paths' /city/, /venue/, /date/ routes
        # don't exist on the site.
        notify_indexers(sorted(event_pages))


def compute_listing_sync(party: dict, item: dict, zero_rules: dict, now_iso: str) -> dict:
    """What one sync item changes on one party. Pure apart from reading the
    classifiers — returns {"set": {...}, "changes": {field: [old, new]}}."""
    source = dict(party.get("source") or {})

    event = item.get("event")
    if isinstance(event, dict) and event:
        fresh = listings.parse_source(event, None, item.get("ogImage"), now_iso)
        for key in ("tiers", "tiersFetchedAt", "tiersFailCount"):
            if key in source:
                fresh[key] = source[key]
        source = fresh
        source["failCount"] = 0
        source["pageStatus"] = 200
    elif item.get("pageStatus") is not None:
        source["failCount"] = int(source.get("failCount") or 0) + 1
        source["pageStatus"] = item.get("pageStatus")

    if "tiers" in item:
        parsed = listings.parse_tiers(item.get("tiers"))
        if parsed is not None:
            source["tiers"] = parsed
            source["tiersFetchedAt"] = now_iso
            source["tiersFailCount"] = 0
        else:
            source["tiersFailCount"] = int(source.get("tiersFailCount") or 0) + 1

    previous = party.get("priceInfo") or {}
    if "tiers" in source:
        price_info = listings.compute_price_info(source["tiers"], zero_rules, previous)
        # Stale tiers are still better than nothing for a couple of runs; after
        # that stop vouching for the price (it stays as last seen, flagged).
        if int(source.get("tiersFailCount") or 0) >= 3:
            price_info["verified"] = False
    else:
        price_info = listings.compute_price_info(None, zero_rules, previous)

    desired = build_listing_fields(source, price_info) if source.get("title") else {
        key: value for key, value in listings.derive_fields(source, price_info).items()
        if key in ("ticketPrice", "soldOut")
    }
    field_changes = listings.diff_fields(desired, party)
    set_doc: dict = {**field_changes, "source": source, "priceInfo": price_info}
    changes = {field: [party.get(field), new] for field, new in field_changes.items()}

    # Some parties also carry `startsAt`, and the event feeds read it before
    # `date` — a corrected start time has to land in both.
    if (isinstance(party.get("startsAt"), str) and desired.get("date")
            and "date" not in (party.get("locks") or [])
            and listings.parse_local(party["startsAt"]) != listings.parse_local(desired["date"])):
        set_doc["startsAt"] = desired["date"]
        changes.setdefault("date", [party.get("startsAt"), desired["date"]])

    status = listings.desired_status(source, party) if source.get("title") else None
    if status:
        set_doc["listingStatus"] = status[0]
        set_doc["statusReason"] = status[1]
        changes["listingStatus"] = [party.get("listingStatus") or "live", status[0]]
    return {"set": set_doc, "changes": changes}


def apply_listing_sync(items: list[dict], dry_run: bool = False) -> dict:
    ids = []
    for item in items:
        try:
            ids.append(ObjectId(str(item.get("partyId"))))
        except Exception:
            continue
    parties = {str(doc["_id"]): doc for doc in parties_collection.find({"_id": {"$in": ids}})}
    zero_rules = _zero_tier_rules()
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()

    operations, change_rows, results, touched = [], [], [], []
    for item in items:
        pid = str(item.get("partyId"))
        party = parties.get(pid)
        if not party:
            results.append({"partyId": pid, "status": "not_found"})
            continue
        outcome = compute_listing_sync(party, item, zero_rules, now_iso)
        results.append({"partyId": pid, "name": party.get("name"), "changes": outcome["changes"]})
        operations.append(UpdateOne({"_id": party["_id"]}, {"$set": outcome["set"]}))
        if outcome["changes"]:
            touched.append({**party, **outcome["set"]})
            for field, (old, new) in outcome["changes"].items():
                change_rows.append({"partyId": pid, "partyName": outcome["set"].get("name") or party.get("name"),
                                    "field": field, "old": old, "new": new, "at": now, "reason": "sync"})

    changed = sum(1 for row in results if row.get("changes"))
    if not dry_run and operations:
        parties_collection.bulk_write(operations, ordered=False)
        _log_listing_changes(change_rows)
        if touched:
            _parties_cache.clear()
            _revalidate_parties(touched)
    return {"synced": len(operations), "changed": changed, "dryRun": dry_run, "results": results}


@app.route("/api/internal/listings/targets", methods=["GET"])
def listing_sync_targets():
    """Upcoming parties the VM should fetch from GoOut (hidden ones too — a
    private event that goes public has to be able to come back)."""
    if not _check_service_token():
        return jsonify({"message": "Unauthorized."}), 401
    if parties_collection is None:
        return jsonify({"message": "Database unavailable."}), 503
    floor = _upcoming_date_floor()
    targets = []
    for party in parties_collection.find({"date": {"$gte": floor}}, _LISTING_TARGET_PROJECTION):
        if party.get("listingStatus") == "merged":
            continue
        url = party.get("canonicalUrl") or party.get("goOutUrl") or party.get("originalUrl")
        if not url:
            continue
        targets.append({
            "partyId": str(party["_id"]),
            "slug": party.get("slug") or "",
            "name": party.get("name"),
            "url": url,
            "urlId": _goout_url_id(party),
            "listingStatus": party.get("listingStatus") or "live",
            "hasSource": bool((party.get("source") or {}).get("fetchedAt")),
        })
    state = _listing_guard_state()
    full_requested = bool(state.get("fullSyncRequestedAt")) and (
        state.get("fullSyncRequestedAt") > (state.get("lastFullSyncAt") or "")
    )
    return jsonify({"targets": targets, "fullRequested": full_requested}), 200


@app.route("/api/internal/listings/sync", methods=["POST"])
def listing_sync():
    if not _check_service_token():
        return jsonify({"message": "Unauthorized."}), 401
    if parties_collection is None:
        return jsonify({"message": "Database unavailable."}), 503
    data = request.get_json(silent=True) or {}
    items = data.get("items") or []
    if not isinstance(items, list) or len(items) > 60:
        return jsonify({"message": "items must be a list of at most 60."}), 400
    dry_run = bool(data.get("dryRun"))
    try:
        result = apply_listing_sync(items, dry_run=dry_run)
        if data.get("fullDone") and not dry_run:
            _set_listing_guard_state(lastFullSyncAt=datetime.now(timezone.utc).isoformat())
        return jsonify(result), 200
    except Exception as exc:
        app.logger.error(f"[LISTING] sync failed: {exc}")
        return jsonify({"message": str(exc)}), 500


def merge_listing(loser: dict, keeper: dict, reason: str):
    """Fold a duplicate into its keeper: the loser stops being listed and its
    URL 308s to the keeper (party_redirects, read by the website's proxy.ts).
    Nothing is deleted, so sales history stays joined and the merge can be
    undone from the admin."""
    now = datetime.now(timezone.utc)
    parties_collection.update_one(
        {"_id": loser["_id"]},
        {"$set": {"listingStatus": "merged", "statusReason": reason,
                  "mergedInto": str(keeper["_id"]), "statusAt": now}},
    )
    loser_slug, keeper_slug = loser.get("slug"), keeper.get("slug")
    if loser_slug and keeper_slug and loser_slug != keeper_slug and party_redirects_collection is not None:
        try:
            party_redirects_collection.update_one(
                {"fromSlug": loser_slug},
                {"$set": {"fromSlug": loser_slug, "toSlug": keeper_slug, "createdAt": datetime.utcnow()}},
                upsert=True,
            )
        except Exception as exc:
            app.logger.warning(f"Failed to record party redirect {loser_slug} -> {keeper_slug}: {exc}")
    _log_listing_changes([{
        "partyId": str(loser["_id"]), "partyName": loser.get("name"), "field": "listingStatus",
        "old": loser.get("listingStatus") or "live", "new": "merged", "at": now,
        "reason": f"merged into {keeper.get('name')} ({reason})",
    }])
    _parties_cache.clear()
    _revalidate_parties([loser, keeper])


def _revenue_by_party_id(parties: list[dict]) -> dict[str, float]:
    try:
        totals = _sales_totals_by_event_id()
    except Exception as exc:
        app.logger.warning(f"[LISTING] revenue lookup failed: {exc}")
        return {}
    revenue = {}
    for party in parties:
        event_id = party.get("goOutEventId")
        if event_id and str(event_id) in totals:
            revenue[str(party["_id"])] = float(totals[str(event_id)].get("totalRevenue") or 0.0)
    return revenue


def _commission_by_party_id(parties: list[dict], account1_referral: str | None) -> dict[str, float]:
    """Expected commission per ticket for each listing — what decides which
    duplicate is kept. Rates live in promo.py only."""
    try:
        accounts = _accounts_by_event_id()
    except Exception as exc:
        app.logger.warning(f"[LISTING] account lookup failed: {exc}")
        accounts = {}
    result = {}
    for party in parties:
        tier = promo.account_tier(accounts.get(str(party.get("goOutEventId") or "")),
                                  party.get("referralCode"), account1_referral)
        price = party.get("ticketPrice")
        override = party.get("commission")
        if promo.commission_needs_price(tier, override) and not (isinstance(price, (int, float)) and price > 0):
            # A share of a free or unknown ticket: don't let promo's ₪100 guess
            # outrank a listing whose price we actually know.
            result[str(party["_id"])] = 0.0
            continue
        result[str(party["_id"])] = promo.expected_commission_per_ticket(tier, price, override)
    return result


def run_listing_audit(account1_referral: str | None, site_checks: list[dict], dry_run: bool = False) -> dict:
    now_local = _local_now()
    now = datetime.now(timezone.utc)
    docs = list(parties_collection.find({"date": {"$gte": _upcoming_date_floor()}}))
    live = [p for p in docs if not listings.is_hidden(p) and listings.is_upcoming(p, now_local)]
    by_id = {str(p["_id"]): p for p in live}

    detected: list[dict] = []
    for party in live:
        detected.extend(listings.detect_party_issues(party, now_local))
    # The site check runs right after a sync, and a page whose data just
    # changed is still served from ISR / runtime cache for a while. Comparing
    # those would fill the queue with mismatches that fix themselves.
    just_changed: set[str] = set()
    if site_checks and listing_changes_collection is not None:
        try:
            just_changed = {doc.get("partyId") for doc in listing_changes_collection.find(
                {"at": {"$gte": now - timedelta(hours=2)}}, {"partyId": 1})}
        except Exception as exc:
            app.logger.warning(f"[LISTING] could not load recent changes: {exc}")
    for check in site_checks or []:
        party = by_id.get(str(check.get("partyId")))
        if party and str(party["_id"]) not in just_changed:
            detected.extend(listings.detect_site_issues(party, check))

    series_rules, decided = {}, set()
    if listing_rules_collection is not None:
        series_rules = {doc["key"]: doc.get("decision") for doc in listing_rules_collection.find({"kind": "series"})}
    if listing_issues_collection is not None:
        decided = {doc["fingerprint"] for doc in listing_issues_collection.find(
            {"status": {"$in": ["resolved", "ignored"]}, "type": "duplicate"}, {"fingerprint": 1})}

    plan = listings.plan_duplicates(
        listings.find_duplicate_pairs(live), _commission_by_party_id(live, account1_referral),
        _revenue_by_party_id(live), series_rules, decided,
    )

    # One open question per fingerprint (the global ₪0-tier question is raised
    # by every party that has that tier).
    unique: dict[str, dict] = {}
    for issue in detected:
        known = unique.setdefault(issue["fingerprint"], issue)
        if known is not issue:
            known["partyIds"] = sorted(set(known["partyIds"]) | set(issue["partyIds"]))

    merges = [{**merge, "keeper": by_id[merge["keeperId"]].get("name"),
               "loser": by_id[merge["loserId"]].get("name")} for merge in plan["merges"]]
    summary = {"dryRun": dry_run, "checked": len(live), "merges": merges, "skipped": plan["skipped"],
               "issues": list(unique.values()) if dry_run else None}
    if dry_run or listing_issues_collection is None:
        summary["waiting"] = len(unique)
        return summary

    for merge in merges:
        merge_listing(by_id[merge["loserId"]], by_id[merge["keeperId"]], merge["reason"])
        listing_issues_collection.update_one(
            {"fingerprint": merge["fingerprint"]},
            {"$set": {"type": "duplicate", "partyIds": [merge["keeperId"], merge["loserId"]],
                      "summary": f"{merge['loser']} → {merge['keeper']}", "evidence": merge["evidence"],
                      "status": "auto_fixed", "decision": {"decision": "keep", "keeperId": merge["keeperId"],
                                                          "why": merge["reason"]},
                      "lastSeen": now, "resolvedAt": now},
             "$setOnInsert": {"firstSeen": now}},
            upsert=True,
        )

    new_count = 0
    for issue in unique.values():
        result = listing_issues_collection.update_one(
            {"fingerprint": issue["fingerprint"]},
            {"$set": {"type": issue["type"], "partyIds": issue["partyIds"], "summary": issue["summary"],
                      "evidence": issue.get("evidence") or {}, "suggestion": issue.get("suggestion"),
                      "lastSeen": now},
             "$setOnInsert": {"status": "watching" if issue["type"] == "site_render" else "open",
                              "firstSeen": now}},
            upsert=True,
        )
        if getattr(result, "upserted_id", None) is not None and issue["type"] != "site_render":
            new_count += 1

    # A page that disagrees with the database is first just re-rendered. Only
    # one that still disagrees at the next audit is worth a person's time.
    stale_pages = [by_id[pid] for issue in unique.values() if issue["type"] == "site_render"
                   for pid in issue["partyIds"] if pid in by_id]
    if stale_pages:
        _revalidate_parties(stale_pages)
    listing_issues_collection.update_many(
        {"type": "site_render", "status": "watching", "fingerprint": {"$in": list(unique.keys())},
         "firstSeen": {"$lt": now - timedelta(hours=12)}},
        {"$set": {"status": "open"}},
    )

    # A question whose cause went away (promoter fixed the title, the party
    # passed, sync caught up) closes itself instead of lingering in the queue.
    cleared = listing_issues_collection.update_many(
        {"status": {"$in": ["open", "watching"]}, "fingerprint": {"$nin": list(unique.keys())}},
        {"$set": {"status": "resolved", "decision": {"decision": "cleared"}, "resolvedAt": now}},
    )
    waiting = listing_issues_collection.count_documents({"status": "open"})
    summary.update({"waiting": waiting, "new": new_count,
                    "cleared": getattr(cleared, "modified_count", 0)})
    _set_listing_guard_state(
        account1Referral=account1_referral,
        lastAudit={"at": now.isoformat(), "checked": len(live), "waiting": waiting, "new": new_count,
                   "merged": len(merges), "siteChecked": len(site_checks or [])},
    )
    return summary


@app.route("/api/internal/listings/audit", methods=["POST"])
def listing_audit():
    if not _check_service_token():
        return jsonify({"message": "Unauthorized."}), 401
    if parties_collection is None:
        return jsonify({"message": "Database unavailable."}), 503
    data = request.get_json(silent=True) or {}
    try:
        summary = run_listing_audit(
            (data.get("account1Referral") or "").strip() or _listing_guard_state().get("account1Referral"),
            data.get("siteChecks") or [],
            dry_run=bool(data.get("dryRun")),
        )
        return jsonify(summary), 200
    except Exception as exc:
        app.logger.error(f"[LISTING] audit failed: {exc}")
        return jsonify({"message": str(exc)}), 500


def _listing_card(party: dict, account1_referral: str | None, revenue: dict) -> dict:
    source = party.get("source") or {}
    card = {field: party.get(field) for field in _LISTING_CARD_FIELDS}
    card["id"] = str(party["_id"])
    card["account"] = "account1" if account1_referral and party.get("referralCode") == account1_referral else "account2"
    card["commission"] = round(revenue.get(str(party["_id"]), 0.0), 2)
    card["source"] = {key: source.get(key) for key in (
        "title", "startsAt", "address", "englishAddress", "producersName", "publicity", "tiers", "fetchedAt")}
    return card


@app.route("/api/admin/listings/issues", methods=["GET"])
@limiter.limit("60 per minute")
@protect
def list_listing_issues():
    if listing_issues_collection is None or parties_collection is None:
        return jsonify({"message": "Database unavailable."}), 503
    status = request.args.get("status") or "open"
    query = {} if status == "all" else {"status": status}
    issues = list(listing_issues_collection.find(query).sort("lastSeen", -1).limit(200))
    party_ids = set()
    for issue in issues:
        party_ids.update(issue.get("partyIds") or [])
    lookup = []
    for pid in party_ids:
        try:
            lookup.append(ObjectId(pid))
        except Exception:
            continue
    parties = list(parties_collection.find({"_id": {"$in": lookup}})) if lookup else []
    state = _listing_guard_state()
    revenue = _revenue_by_party_id(parties)
    cards = {str(p["_id"]): _listing_card(p, state.get("account1Referral"), revenue) for p in parties}
    payload = []
    for issue in issues:
        payload.append({
            "id": str(issue["_id"]),
            "type": issue.get("type"),
            "status": issue.get("status"),
            "summary": issue.get("summary"),
            "evidence": issue.get("evidence") or {},
            "suggestion": issue.get("suggestion"),
            "decision": issue.get("decision"),
            "firstSeen": isoformat_or_none(issue.get("firstSeen")),
            "lastSeen": isoformat_or_none(issue.get("lastSeen")),
            "parties": [cards[pid] for pid in issue.get("partyIds") or [] if pid in cards],
        })
    return jsonify({
        "issues": payload,
        "waiting": listing_issues_collection.count_documents({"status": "open"}),
        "lastAudit": state.get("lastAudit"),
    }), 200


def _remember_rule(kind: str, key: str | None, decision: str):
    if not key or listing_rules_collection is None:
        return
    listing_rules_collection.update_one(
        {"kind": kind, "key": key},
        {"$set": {"kind": kind, "key": key, "decision": decision, "updatedAt": datetime.now(timezone.utc)}},
        upsert=True,
    )


def _lock_fields(party_id, fields: list[str]):
    if fields:
        parties_collection.update_one({"_id": party_id}, {"$addToSet": {"locks": {"$each": fields}}})


@app.route("/api/admin/listings/issues/<issue_id>/resolve", methods=["POST"])
@limiter.limit("60 per minute")
@protect
def resolve_listing_issue(issue_id):
    """Record the owner's answer to one issue and act on it.

    Body by issue type:
      duplicate       {"decision": "keep", "keeperId": "...", "remember": bool}
                      {"decision": "different", "remember": bool}
      zero_tier       {"decision": "free" | "not_free"}
      location_vague  {"decision": "set", "location": "..."}
      anything        {"decision": "ignore"}  |  {"decision": "hide"}
    """
    if listing_issues_collection is None or parties_collection is None:
        return jsonify({"message": "Database unavailable."}), 503
    try:
        issue = listing_issues_collection.find_one({"_id": ObjectId(issue_id)})
    except Exception:
        return jsonify({"message": "Invalid ID."}), 400
    if not issue:
        return jsonify({"message": "Issue not found."}), 404
    data = request.get_json(silent=True) or {}
    decision = str(data.get("decision") or "")
    now = datetime.now(timezone.utc)
    status = "resolved"

    parties = []
    for pid in issue.get("partyIds") or []:
        try:
            doc = parties_collection.find_one({"_id": ObjectId(pid)})
        except Exception:
            doc = None
        if doc:
            parties.append(doc)

    try:
        if decision == "ignore":
            status = "ignored"
        elif decision == "hide":
            for party in parties:
                parties_collection.update_one({"_id": party["_id"]}, {"$set": {
                    "listingStatus": "hidden", "statusReason": "admin", "statusAt": now}})
                _lock_fields(party["_id"], ["listingStatus"])
            _parties_cache.clear()
            _revalidate_parties(parties)
        elif issue.get("type") == "duplicate" and decision in ("keep", "different"):
            series_key = (issue.get("evidence") or {}).get("seriesKey")
            if decision == "keep":
                keeper = next((p for p in parties if str(p["_id"]) == str(data.get("keeperId"))), None)
                if keeper is None or len(parties) != 2:
                    return jsonify({"message": "keeperId must be one of the two parties."}), 400
                loser = next(p for p in parties if p is not keeper)
                merge_listing(loser, keeper, "admin")
                if data.get("remember"):
                    _remember_rule("series", series_key, "same")
            elif data.get("remember"):
                _remember_rule("series", series_key, "different")
        elif issue.get("type") == "zero_tier" and decision in ("free", "not_free"):
            _remember_rule("zero_tier", (issue.get("evidence") or {}).get("tierKey"),
                           "free" if decision == "free" else "ignore")
        elif issue.get("type") == "location_vague" and decision == "set":
            location = str(data.get("location") or "").strip()
            if not location:
                return jsonify({"message": "location is required."}), 400
            for party in parties:
                changes = {"location": location}
                region = get_region(location)
                if region != "לא ידוע":
                    changes["region"] = region
                areas = classify_party_data(party.get("name") or "", "", location).get("areas")
                if areas:
                    changes["areas"] = areas
                parties_collection.update_one({"_id": party["_id"]}, {"$set": changes})
                _lock_fields(party["_id"], list(changes.keys()))
            _parties_cache.clear()
            _revalidate_parties(parties)
        else:
            return jsonify({"message": f"Unsupported decision '{decision}' for {issue.get('type')}."}), 400
    except Exception as exc:
        app.logger.error(f"[LISTING] resolve failed for {issue_id}: {exc}")
        return jsonify({"message": str(exc)}), 500

    listing_issues_collection.update_one(
        {"_id": issue["_id"]},
        {"$set": {"status": status, "resolvedAt": now,
                  "decision": {k: data.get(k) for k in ("decision", "keeperId", "remember", "location") if k in data}}},
    )
    record_admin_action("resolve_listing_issue", "listing_issue", issue_id,
                        {"type": issue.get("type"), "decision": decision, "summary": issue.get("summary")})
    return jsonify({"message": "Issue resolved.", "status": status,
                    "waiting": listing_issues_collection.count_documents({"status": "open"})}), 200


@app.route("/api/admin/listings/changes", methods=["GET"])
@limiter.limit("60 per minute")
@protect
def list_listing_changes():
    """What the sync changed and why — the answer to "why does this party show
    that price now?"."""
    if listing_changes_collection is None:
        return jsonify({"message": "Database unavailable."}), 503
    hours = _int_arg("hours", 24, 1, 24 * 90)
    query: dict = {"at": {"$gte": datetime.now(timezone.utc) - timedelta(hours=hours)}}
    if request.args.get("partyId"):
        query["partyId"] = request.args.get("partyId")
    rows = []
    for doc in listing_changes_collection.find(query).sort("at", -1).limit(300):
        rows.append({
            "partyId": doc.get("partyId"), "partyName": doc.get("partyName"), "field": doc.get("field"),
            "old": doc.get("old"), "new": doc.get("new"), "reason": doc.get("reason"),
            "at": isoformat_or_none(doc.get("at")),
        })
    return jsonify({"changes": rows}), 200


@app.route("/api/admin/listings/hidden", methods=["GET"])
@limiter.limit("60 per minute")
@protect
def list_hidden_listings():
    """Upcoming parties that exist but aren't listed (test, gone, merged, hidden by hand).
    A merged one also carries the party it was merged into, so the admin can
    see where its traffic goes."""
    if parties_collection is None:
        return jsonify({"message": "Database unavailable."}), 503
    state = _listing_guard_state()
    docs = list(parties_collection.find(
        {"date": {"$gte": _upcoming_date_floor()}, "listingStatus": {"$in": list(listings.HIDDEN_STATUSES)}}
    ).sort("date", 1))
    keepers = _merge_keepers(docs)
    cards = []
    for doc in docs:
        card = _listing_card(doc, state.get("account1Referral"), {})
        if doc.get("listingStatus") == "merged":
            card["mergedIntoParty"] = keepers.get(str(doc.get("mergedInto") or ""))
        cards.append(card)
    return jsonify({"parties": cards}), 200


def _merge_keepers(docs: list[dict]) -> dict[str, dict]:
    """Party id -> {id, name, slug, date, listingStatus} for every party the
    merged listings in `docs` were folded into, in one projected read."""
    ids = []
    for doc in docs:
        if doc.get("listingStatus") == "merged" and doc.get("mergedInto"):
            try:
                ids.append(ObjectId(str(doc["mergedInto"])))
            except Exception:
                continue
    if not ids:
        return {}
    keepers = parties_collection.find(
        {"_id": {"$in": ids}}, {"name": 1, "slug": 1, "date": 1, "listingStatus": 1})
    return {str(k["_id"]): {"id": str(k["_id"]), "name": k.get("name"), "slug": k.get("slug"),
                            "date": k.get("date"), "listingStatus": k.get("listingStatus") or "live"}
            for k in keepers}


def _remember_unmerge(party: dict):
    """Relisting a merged party means "these are two parties". Remember it for
    the pair and for its venue + promoter series, so next week's edition of
    the same two parties is not merged again."""
    keeper_id = party.get("mergedInto")
    if party.get("listingStatus") != "merged" or not keeper_id:
        return
    try:
        keeper = parties_collection.find_one({"_id": ObjectId(keeper_id)})
        if not keeper:
            return
        now = datetime.now(timezone.utc)
        if listing_issues_collection is not None:
            listing_issues_collection.update_one(
                {"fingerprint": listings.pair_fingerprint(party, keeper)},
                {"$set": {"type": "duplicate", "status": "resolved", "decision": {"decision": "different"},
                          "partyIds": [str(keeper["_id"]), str(party["_id"])], "resolvedAt": now, "lastSeen": now},
                 "$setOnInsert": {"firstSeen": now}},
                upsert=True,
            )
        if (party.get("statusReason") or "").split(":")[0] != "identical":
            _remember_rule("series", listings.series_rule_key(party, keeper), "different")
    except Exception as exc:
        app.logger.warning(f"[LISTING] could not remember unmerge of {party.get('_id')}: {exc}")


@app.route("/api/admin/listings/<party_id>/status", methods=["POST"])
@limiter.limit("60 per minute")
@protect
def set_listing_status(party_id):
    """Hide a party or bring one back (also the undo for a merge). A manual
    choice is locked, so the automatic hide rules won't flip it back."""
    data = request.get_json(silent=True) or {}
    status = data.get("status")
    if status not in ("live", "hidden"):
        return jsonify({"message": "status must be 'live' or 'hidden'."}), 400
    try:
        obj_id = ObjectId(party_id)
        party = parties_collection.find_one({"_id": obj_id})
    except Exception:
        return jsonify({"message": "Invalid ID."}), 400
    if not party:
        return jsonify({"message": "Party not found."}), 404
    now = datetime.now(timezone.utc)
    update = {"$set": {"listingStatus": status, "statusReason": "admin" if status == "hidden" else None,
                       "statusAt": now},
              "$addToSet": {"locks": "listingStatus"}}
    if status == "live":
        update["$unset"] = {"mergedInto": ""}
        _remember_unmerge(party)
        if party.get("slug") and party_redirects_collection is not None:
            party_redirects_collection.delete_one({"fromSlug": party["slug"]})
    parties_collection.update_one({"_id": obj_id}, update)
    _log_listing_changes([{"partyId": party_id, "partyName": party.get("name"), "field": "listingStatus",
                           "old": party.get("listingStatus") or "live", "new": status, "at": now, "reason": "admin"}])
    _parties_cache.clear()
    _revalidate_parties([party])
    record_admin_action("set_listing_status", "party", party_id, {"status": status, "name": party.get("name")})
    return jsonify({"message": f"Party is now {status}."}), 200


@app.route("/api/admin/listings/<party_id>/unlock", methods=["POST"])
@limiter.limit("60 per minute")
@protect
def unlock_listing_field(party_id):
    """Hand a manually edited field back to the sync."""
    field = (request.get_json(silent=True) or {}).get("field")
    if field not in listings.LOCKABLE_FIELDS + ("listingStatus",):
        return jsonify({"message": "Unknown field."}), 400
    try:
        result = parties_collection.update_one({"_id": ObjectId(party_id)}, {"$pull": {"locks": field}})
    except Exception:
        return jsonify({"message": "Invalid ID."}), 400
    if result.matched_count == 0:
        return jsonify({"message": "Party not found."}), 404
    record_admin_action("unlock_listing_field", "party", party_id, {"field": field})
    return jsonify({"message": f"{field} follows GoOut again from the next sync."}), 200


@app.route("/api/admin/listings/<party_id>/resync", methods=["POST"])
@limiter.limit("30 per minute")
@protect
def resync_listing(party_id):
    """Re-read one party from GoOut right now (page + tiers), from this server."""
    try:
        party = parties_collection.find_one({"_id": ObjectId(party_id)})
    except Exception:
        return jsonify({"message": "Invalid ID."}), 400
    if not party:
        return jsonify({"message": "Party not found."}), 404
    url = party.get("canonicalUrl") or party.get("goOutUrl") or party.get("originalUrl")
    item: dict = {"partyId": party_id}
    try:
        event, og_image = fetch_goout_event(url)
        item.update({"event": event, "ogImage": og_image})
        item["tiers"] = fetch_goout_tiers(str(event.get("Url") or "") or _goout_url_id(party))
    except Exception as exc:
        return jsonify({"message": f"Could not read the GoOut page: {exc}"}), 502
    result = apply_listing_sync([item])
    record_admin_action("resync_listing", "party", party_id, {"name": party.get("name")})
    return jsonify({"message": "Resynced.", "changes": (result["results"] or [{}])[0].get("changes", {})}), 200


if __name__ == "__main__":
    flask_env = os.environ.get("FLASK_ENV", "production").lower()
    debug = flask_env == "development" or (
        flask_env != "production"
        and os.environ.get("DEBUG", "").lower() in ("1", "true", "yes")
    )
    app.run(debug=debug, port=int(os.environ.get("PORT", 3001)))
