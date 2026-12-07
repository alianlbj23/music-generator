import urllib.error

import pytest

from melody_gen import updater


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/alice/melody-gen", ("alice", "melody-gen")),
        ("https://github.com/alice/melody-gen.git", ("alice", "melody-gen")),
        ("https://github.com/alice/melody-gen/", ("alice", "melody-gen")),
        ("git@github.com:alice/melody-gen.git", ("alice", "melody-gen")),
        ("", None),
        ("https://gitlab.com/alice/x", None),
        ("https://github.com/alice", None),
        ("https://github.com/al ice/x;rm", None),
    ],
)
def test_parse_repo(url, expected):
    assert updater.parse_repo(url) == expected


@pytest.mark.parametrize(
    ("latest", "current", "newer"),
    [
        ("v0.2.0", "0.1.0", True),
        ("melody-gen-v0.1.1", "0.1.0", True),
        ("v0.1.0", "0.1.0", False),
        ("v0.0.9", "0.1.0", False),
        ("v0.10.0", "0.9.0", True),
        ("garbage", "0.1.0", False),
    ],
)
def test_is_newer(latest, current, newer):
    assert updater.is_newer(latest, current) is newer


def test_check_for_update_returns_tag_when_newer():
    result = updater.check_for_update(
        "https://github.com/a/b", current="0.1.0", fetch=lambda owner, repo: "v0.3.0"
    )
    assert result == "v0.3.0"


def test_check_for_update_silent_when_repo_empty():
    def boom(owner, repo):
        raise AssertionError("不應該發出網路請求")

    assert updater.check_for_update("", current="0.1.0", fetch=boom) is None


def test_check_for_update_silent_on_network_error():
    def offline(owner, repo):
        raise urllib.error.URLError("no network")

    assert updater.check_for_update("https://github.com/a/b", "0.1.0", fetch=offline) is None


def test_check_for_update_none_when_up_to_date():
    assert (
        updater.check_for_update("https://github.com/a/b", "0.3.0", fetch=lambda o, r: "v0.3.0")
        is None
    )


def test_fetch_request_sends_no_user_data(monkeypatch):
    captured = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return b'{"tag_name": "v9.9.9"}'

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["data"] = req.data
        captured["timeout"] = timeout
        return FakeResp()

    monkeypatch.setattr(updater.urllib.request, "urlopen", fake_urlopen)
    assert updater.fetch_latest_tag("a", "b") == "v9.9.9"
    assert captured["url"] == "https://api.github.com/repos/a/b/releases/latest"
    assert captured["data"] is None
    assert captured["timeout"] <= 10
    assert set(k.lower() for k in captured["headers"]) <= {"accept", "user-agent"}


def test_check_for_update_silent_on_incomplete_http_read():
    import http.client

    def broken(owner, repo):
        raise http.client.IncompleteRead(b"partial")

    assert updater.check_for_update("https://github.com/a/b", "0.1.0", fetch=broken) is None
