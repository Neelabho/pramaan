from fastapi.testclient import TestClient

from pramaan.api import app
from pramaan.mcp_server import get_section, search_sections


def test_api_endpoints():
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["status"] == "ok" and h["sections"] == 359
        secs = c.get("/api/sections").json()
        assert secs[102]["number"] == "103"
        s = c.get("/api/sections/103").json()
        assert s["title"] == "Punishment for murder."
        assert c.get("/api/sections/999").status_code == 404
        hits = c.get("/api/search", params={"q": "snatching mobile phone", "k": 3}).json()
        assert hits[0]["number"] == "304"
        assert c.get("/").status_code == 200
        assert c.post("/api/ask", json={"question": "x"}).status_code == 422


def test_mcp_tools():
    assert get_section("103")["section"] == "103"
    assert "error" in get_section("999")
    assert search_sections("dowry death", k=3)[0]["section"] == "80"
