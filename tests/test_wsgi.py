from flask import Flask

from rentml import app, wsgi


def test_create_server_serves_pages(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        wsgi, "load_resources", lambda: app.load_resources(tmp_path / "missing.joblib", tmp_path)
    )
    server = wsgi.create_server()
    assert isinstance(server, Flask)
    client = server.test_client()
    for page in ("/", "/mietcheck", "/vermieter", "/karte"):
        assert client.get(page).status_code == 200


def test_create_server_without_model_still_renders_hint(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        wsgi, "load_resources", lambda: app.load_resources(tmp_path / "missing.joblib", tmp_path)
    )
    layout = wsgi.create_server().test_client().get("/_dash-layout")
    assert layout.status_code == 200
