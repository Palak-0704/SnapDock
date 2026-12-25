import json
import struct
from types import SimpleNamespace as NS

import pytest

from app import config, placeholder
from app.fetcher import fetch_model, parse_model_url


def header(end=16):
    return json.dumps({"__metadata__": {"format": "pt"},
                       "w": {"dtype": "F32", "shape": [2, 2],
                             "data_offsets": [0, end]}}).encode()


def fake_api(files, gated=False):
    info = NS(sha="abc123", private=False, gated=gated, pipeline_tag="text-classification",
              card_data=NS(license="apache-2.0"), security_repo_status=None,
              siblings=[NS(rfilename=f) for f in files])
    return NS(model_info=lambda *a, **k: info)


def url_for(model_id, name, sha):
    return f"{sha}/{name}"


def ranges(url, start, end):
    blob = struct.pack("<Q", len(header())) + header()
    return blob[start:end + 1]


def fetch(files, texts=None, **kw):
    texts = texts or {}
    return fetch_model("org/name", api=fake_api(files, **kw),
                       download=lambda url: texts.get(url.split("/", 1)[1], ""),
                       url_for=url_for)


@pytest.mark.parametrize("value", [
    "org/name", "https://huggingface.co/org/name",
    "https://huggingface.co/org/name/tree/main"])
def test_good_links(value):
    assert parse_model_url(value) == "org/name"


@pytest.mark.parametrize("value", [
    "http://huggingface.co/org/name", "https://evil.com/org/name",
    "https://huggingface.co.evil.com/org/name", "https://x@huggingface.co/org/name",
    "https://huggingface.co/datasets/org", "https://huggingface.co/onlyname",
    "org/..", "../etc", "a/b/c", ""])
def test_bad_links(value):
    with pytest.raises(ValueError):
        parse_model_url(value)


def test_single_file(tmp_path):
    data = fetch(["README.md", "config.json", "model.safetensors"],
                 {"config.json": '{"auto_map": {}}'})
    assert data.sha == "abc123" and data.custom_code
    made = placeholder.make_placeholders(data, tmp_path, url_for, ranges)
    path, head = made["model.safetensors"]
    assert path.stat().st_size == 8 + len(head) + 16


def test_sharded_and_subfolders(tmp_path):
    data = fetch(["a/model.safetensors", "b/model.safetensors"])
    made = placeholder.make_placeholders(data, tmp_path, url_for, ranges)
    paths = {p for p, _ in made.values()}
    assert len(paths) == 2 and all(p.parent == tmp_path for p in paths)


def test_no_safetensors():
    data = fetch(["pytorch_model.bin"])
    assert data.safetensors == [] and data.pickle_files == ["pytorch_model.bin"]


def test_many_shards_are_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_SHARDS", 2)
    data = fetch([f"{i}.safetensors" for i in range(3)])
    assert len(data.safetensors) == 3
    assert len(placeholder.make_placeholders(data, tmp_path, url_for, ranges)) == 2


def test_unreadable_header_is_skipped(tmp_path):
    def broken(url, start, end):
        if "bad" in url:
            raise RuntimeError("Range request not honoured")
        return ranges(url, start, end)
    data = fetch(["bad.safetensors", "good.safetensors"])
    made = placeholder.make_placeholders(data, tmp_path, url_for, broken)
    assert list(made) == ["good.safetensors"]


def test_auto_map_outside_config():
    own = {"tokenizer_config.json": '{"auto_map": {"AutoTokenizer": "tok.T"}}'}
    assert fetch(["tokenizer_config.json", "tok.py"], own).remote_code_allowed
    other = {"config.json": '{"auto_map": {"AutoModel": "a/b--m.M"}}'}
    assert not fetch(["config.json", "m.py"], other).remote_code_allowed


def test_limits(monkeypatch):
    with pytest.raises(ValueError):
        fetch(["model.safetensors"], gated="auto")
    # With a Hugging Face token, gated models are allowed
    data = fetch_model("org/name", api=fake_api(["README.md", "model.safetensors"], gated="auto"),
                       download=lambda u: "", url_for=url_for, token="hf_test_token")
    assert data.model_id == "org/name"
    monkeypatch.setattr(config, "MAX_DATA", 1000)
    with pytest.raises(RuntimeError):
        placeholder.data_size(header(1001))
    with pytest.raises(RuntimeError):
        placeholder.data_size(b'{"w": {"data_offsets": [0, -1]}}')


def test_zip_checkpoint_fetches_only_pickle(tmp_path):
    import io, zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", b"PICKLE_HEADER")
        zf.writestr("archive/data/0", b"W" * 200_000)
    blob = buf.getvalue()
    weight_start = blob.index(b"W" * 1000)
    weight_end = weight_start + 200_000

    def fake_range(url, start, end):
        # Ensure we never request the middle of the weight blob
        if start >= weight_start and end < weight_end - 65536:
            raise AssertionError("Downloaded weight blob!")
        return blob[start:end + 1]

    data = fetch(["pytorch_model.bin"])
    data.sizes["pytorch_model.bin"] = len(blob)
    made = placeholder.make_placeholders(data, tmp_path, url_for, fake_range)
    assert "pytorch_model.bin" in made
    out_path, hdr = made["pytorch_model.bin"]
    assert hdr is None
    with zipfile.ZipFile(out_path, "r") as zf:
        assert zf.namelist() == ["archive/data.pkl"]
        assert zf.read("archive/data.pkl") == b"PICKLE_HEADER"


def test_subfolder_auto_map():
    data = fetch(["unet/config.json", "unet/model.py"],
                 {"unet/config.json": '{"auto_map": {"UNet": "model.U"}}'})
    assert data.custom_code and data.remote_code_allowed


def test_multi_task_detection():
    info = NS(sha="abc123", private=False, gated=False, pipeline_tag="summarization",
              tags=["summarization", "translation", "pytorch"],
              card_data=NS(license="mit"), security_repo_status=None,
              siblings=[NS(rfilename="README.md"), NS(rfilename="model.safetensors")])
    api = NS(model_info=lambda *a, **k: info)
    data = fetch_model("org/name", api=api, download=lambda u: "", url_for=url_for)
    assert data.tasks == ["summarization", "translation"]
