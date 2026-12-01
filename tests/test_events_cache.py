import sys
import types

import app


class _CountingPartiesCollection:
    def __init__(self, docs):
        self.docs = [dict(d) for d in docs]
        self.find_calls = 0
        self.find_one_calls = 0
        self.last_projection = "UNSET"

    def find(self, query=None, projection=None):
        self.find_calls += 1
        self.last_projection = projection
        items = [
            {k: v for k, v in d.items() if not (projection and projection.get(k) == 0)}
            for d in self.docs
        ]
        return types.SimpleNamespace(
            sort=lambda key, direction: sorted(items, key=lambda r: r.get(key) or ""),
            __iter__=lambda self_inner=items: iter(items),
        )

    def find_one(self, query, projection=None):
        self.find_one_calls += 1
        self.last_projection = projection
        for d in self.docs:
            if all(d.get(k) == v for k, v in query.items()):
                return {k: v for k, v in d.items() if not (projection and projection.get(k) == 0)}
        return None


def test_events_and_parties_share_single_mongo_scan(monkeypatch):
    coll = _CountingPartiesCollection([
        {
            "_id": "p1",
            "name": "Friday Panda TLV",
            "slug": "friday-panda-tlv-december-2099",
            "date": "2099-12-04T23:00:00",
            "goOutUrl": "https://www.go-out.co/event/111",
            "originalUrl": "https://www.go-out.co/event/111",
            "source": {"heavy": "x" * 1000},
        },
        {
            "_id": "p2",
            "name": "Secret Party",
            "slug": "secret-party",
            "date": "2099-12-05T23:00:00",
            "listingStatus": "hidden",
            "source": {"heavy": "y" * 1000},
        },
        {
            "_id": "p3",
            "name": "Merged Party",
            "slug": "merged-party",
            "date": "2099-12-05T23:00:00",
            "listingStatus": "merged",
        },
    ])
    monkeypatch.setattr(app, "parties_collection", coll)
    monkeypatch.setattr(app, "settings_collection", types.SimpleNamespace(find_one=lambda q: {"value": "ref1"}))

    # Hit /api/parties cache, all_events, serialize_events, and repeated slug lookups:
    parties = app._fetch_parties_cached({})
    assert [p["slug"] for p in parties] == ["friday-panda-tlv-december-2099"]

    for _ in range(10):
        ev, orig = app.find_event_by_slug("friday-panda-tlv-december-2099", include_unlisted=True)
        assert ev is not None and orig["_id"] == "p1"
        assert "source" not in orig

    # Hidden found only with include_unlisted=True; merged never found:
    assert app.find_event_by_slug("secret-party", include_unlisted=False) == (None, None)
    assert app.find_event_by_slug("secret-party", include_unlisted=True)[1]["_id"] == "p2"
    assert app.find_event_by_slug("merged-party", include_unlisted=True) == (None, None)

    serialized = app.serialize_events(include_past=False)
    assert len(serialized) == 1

    # Every call above shared ONE single MongoDB scan:
    assert coll.find_calls == 1
    assert coll.last_projection == {"source": 0}

    # Clearing _parties_cache invalidates the event bundle too:
    app._parties_cache.clear()
    app.find_event_by_slug("friday-panda-tlv-december-2099", include_unlisted=True)
    assert coll.find_calls == 2


def test_event_detail_skips_analytics_write_for_bots_and_ssr(monkeypatch):
    coll = _CountingPartiesCollection([
        {
            "_id": "p1",
            "name": "Party One",
            "slug": "party-one",
            "date": "2099-12-04T23:00:00",
            "goOutUrl": "https://www.go-out.co/event/1",
        }
    ])
    writes = []
    monkeypatch.setattr(app, "parties_collection", coll)
    monkeypatch.setattr(app, "settings_collection", types.SimpleNamespace(find_one=lambda q: None))
    monkeypatch.setattr(
        app,
        "party_analytics_collection",
        types.SimpleNamespace(update_one=lambda *a, **k: writes.append((a, k))),
    )

    flask_request = sys.modules["flask"].request
    for bot_ua in [
        "Mozilla/5.0 (compatible; bingbot/2.0; +http://www.bing.com/bingbot.htm)",
        "Mozilla/5.0 (compatible; YandexBot/3.0; +http://yandex.com/bots)",
        "node",
        "undici",
        "python-requests/2.31.0",
    ]:
        monkeypatch.setattr(flask_request, "headers", {"User-Agent": bot_ua})
        _, status, _ = app.event_detail_api("party-one")
        assert status == 200
    assert writes == []

    monkeypatch.setattr(flask_request, "headers", {"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)"})
    _, status, _ = app.event_detail_api("party-one")
    assert status == 200
    assert len(writes) == 1


def test_find_party_for_analytics_uses_warm_cache_and_projected_fallback(monkeypatch):
    coll = _CountingPartiesCollection([
        {"_id": "p1", "name": "One", "slug": "party-one", "source": {"big": "blob"}},
    ])
    monkeypatch.setattr(app, "parties_collection", coll)

    # Missing party triggers projected _load_raw_all_parties once, not unprojected scan:
    assert app.find_party_for_analytics("missing-id", "missing-slug") is None
    assert coll.find_calls == 1
    assert coll.last_projection == {"source": 0}

    # Subsequent hits resolve from warm RAM cache with zero extra Mongo calls:
    found = app.find_party_for_analytics(None, "party-one")
    assert found is not None and found["_id"] == "p1"
    assert "source" not in found
    assert coll.find_calls == 1
    assert coll.find_one_calls == 2  # only from the initial cold miss


def test_carousels_endpoint_caches_and_invalidates(monkeypatch):
    calls = {"n": 0}

    class FakeCarousels:
        def __init__(self):
            self.docs = [{"_id": "c1", "title": "Hot", "partyIds": ["p1"], "order": 0}]

        def find(self):
            calls["n"] += 1
            items = list(self.docs)
            return types.SimpleNamespace(sort=lambda k, d: items)

    monkeypatch.setattr(app, "carousels_collection", FakeCarousels())

    res1, status1, _ = app.get_carousels()
    res2, status2, _ = app.get_carousels()
    assert status1 == 200 and status2 == 200
    assert len(res1) == 1 and res1[0]["title"] == "Hot"
    assert calls["n"] == 1


def test_parties_compact_param_strips_description_for_nextjs_cache_limit(monkeypatch):
    coll = _CountingPartiesCollection([
        {
            "_id": "p1",
            "name": "Big Description Party",
            "slug": "big-party",
            "date": "2099-12-04T23:00:00",
            "description": "long text " * 200,
        }
    ])
    monkeypatch.setattr(app, "parties_collection", coll)
    monkeypatch.setattr(app, "settings_collection", types.SimpleNamespace(find_one=lambda q: None))

    flask_request = sys.modules["flask"].request
    monkeypatch.setattr(flask_request, "args", {"compact": "1"})
    compact_items, status, _ = app.get_parties()
    assert status == 200
    assert "description" not in compact_items[0]
    assert compact_items[0]["slug"] == "big-party"

    monkeypatch.setattr(flask_request, "args", {})
    full_items, status2, _ = app.get_parties()
    assert status2 == 200
    assert "description" in full_items[0]

