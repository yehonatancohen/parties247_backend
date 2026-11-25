import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import app


def test_indexnow_urls_rehosts_to_public_site_and_dedupes(monkeypatch):
    monkeypatch.setattr(app, "INDEXNOW_SITE", "https://www.parties247.co.il")
    urls = app.indexnow_urls([
        "https://parties247-website.vercel.app/event/abc",
        "/event/abc",
        "event/def",
        "https://www.parties247.co.il/event/ghi?w=1#top",
        "",
        None,
        "https://parties247.co.il",
    ])
    assert urls == [
        "https://www.parties247.co.il/",
        "https://www.parties247.co.il/event/abc",
        "https://www.parties247.co.il/event/def",
        "https://www.parties247.co.il/event/ghi?w=1",
    ]


def test_build_indexnow_payload(monkeypatch):
    monkeypatch.setattr(app, "INDEXNOW_SITE", "https://www.parties247.co.il")
    monkeypatch.setattr(app, "INDEXNOW_KEY", "k123")
    monkeypatch.setattr(app, "INDEXNOW_KEY_LOCATION", None)
    payload = app.build_indexnow_payload(["/event/a", "/event/a", "/event/b"])
    assert payload == {
        "host": "www.parties247.co.il",
        "key": "k123",
        "keyLocation": "https://www.parties247.co.il/k123.txt",
        "urlList": ["https://www.parties247.co.il/event/a", "https://www.parties247.co.il/event/b"],
    }


def test_build_indexnow_payload_skips_when_empty_or_no_key(monkeypatch):
    monkeypatch.setattr(app, "INDEXNOW_KEY", "k123")
    assert app.build_indexnow_payload([]) is None
    monkeypatch.setattr(app, "INDEXNOW_KEY", "")
    assert app.build_indexnow_payload(["/event/a"]) is None


def test_revalidate_parties_pings_event_pages(monkeypatch):
    sent = []
    monkeypatch.setattr(app, "trigger_revalidation", lambda paths: None)
    monkeypatch.setattr(app, "notify_indexers", lambda urls: sent.append(urls))
    monkeypatch.setattr(app, "normalize_event", lambda party: {"slug": party["slug"]})
    app._revalidate_parties([{"slug": "b"}, {"slug": "a"}, {"slug": "a"}])
    assert sent == [["/event/a", "/event/b"]]
