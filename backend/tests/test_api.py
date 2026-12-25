import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from app import config, main  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    async def fake_job(db, analysis_id, *args, **kwargs):
        nb = '{"cells":[{"cell_type":"code","source":"demo.launch()"}],"nbformat":4,"nbformat_minor":4}'
        db.update(analysis_id, status="done", report_md="# r", notebook_json=nb,
                  requirements_txt="gradio\nnotebook\nipykernel\n")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(main, "run_job", fake_job)
    with TestClient(main.app, base_url="http://127.0.0.1") as c:
        c.app.state.deployer.root = tmp_path / "deployments"
        yield c


BODY = {"model_url": "org/name", "llm": {"base_url": "http://x", "model": "m"}}


def test_flow(client):
    h = client.get("/api/health").json()
    assert h["ok"] is True and "tools" in h
    assert client.get("/").status_code == 200
    response = client.post("/api/analyses", json=BODY)
    assert response.status_code == 202
    aid = response.json()["id"]
    url = f"/api/analyses/{aid}"
    for _ in range(50):
        if client.get(url).json()["status"] == "done":
            break
    assert client.get(url + "/files/report.md").text == "# r"
    assert client.get(url + "/files/run.bat").content.startswith(b"@echo off\r\n")
    assert client.get(url + "/files/package.zip").status_code == 200
    colab_nb = client.get(url + "/files/colab_app.ipynb").json()
    assert "!pip install -q gradio" in colab_nb["cells"][1]["source"]
    assert "share=True" in colab_nb["cells"][2]["source"]


def test_deployments(client, monkeypatch):
    from app import colab_auth
    monkeypatch.setattr(colab_auth, "status", lambda: {"configured": True, "authenticated": False})
    specs = client.get("/api/colab/specs").json()["specs"]
    assert any(s["id"] == "T4" for s in specs) and any(s["id"] == "A100" for s in specs)
    oauth = client.post("/api/colab/login").json()
    assert oauth["authorization_url"].startswith("https://accounts.google.com/") and oauth["state_id"]

    aid = client.post("/api/analyses", json=BODY).json()["id"]
    for _ in range(50):
        if client.get(f"/api/analyses/{aid}").json()["status"] == "done":
            break
    # Missing consent is rejected
    bad = client.post("/api/deployments/local", json={"analysis_id": aid, "consent": {}})
    assert bad.status_code == 400 and "missing_consent" in bad.json()

    # Colab deployment succeeds with consent and GPU selection
    good = client.post("/api/deployments/colab", json={
        "analysis_id": aid,
        "consent": {"untrusted_code": True, "colab_provisioning": True, "public_share_url": True},
        "options": {"gpu": "L4"},
    })
    assert good.status_code == 201
    dep_id = good.json()["deployment_id"]
    assert good.json()["gpu"] == "L4"
    assert client.get(f"/api/deployments/{dep_id}/colab_app.ipynb").status_code == 200
    assert client.delete(f"/api/deployments/{dep_id}").json()["deleted"] is True

    # Invalid GPU leaves no orphan deployment
    bad_gpu = client.post("/api/deployments/colab", json={
        "analysis_id": aid,
        "consent": {"untrusted_code": True, "colab_provisioning": True, "public_share_url": True},
        "options": {"gpu": "INVALID"},
    })
    assert bad_gpu.status_code == 400
    assert client.get("/api/deployments?mode=colab").json()["deployments"] == []

    # AST Colab share rewrite handles nested parentheses cleanly
    from app.deployer import _enable_colab_share
    rewritten = _enable_colab_share("demo.launch(theme=gr.themes.Soft())")
    assert rewritten == "demo.launch(theme=gr.themes.Soft(), share=True)"


def test_errors(client):
    assert client.post("/api/analyses", json={**BODY, "model_url": "x"}).status_code == 400
    assert client.get("/api/analyses/999").status_code == 404
    assert client.get("/api/analyses/1/files/data.db").status_code == 404
    assert client.post("/api/openai/models", json={"base_url": "bad"}).status_code == 400
