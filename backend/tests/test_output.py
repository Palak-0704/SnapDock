import json

import pytest

from app import writer
from app.agent import Result
from app.validator import validate
from fakes import CELLS, GOOD, model_data

HEADER = b'{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}'


def errors(source, requirements=("gradio",), exists=lambda n: True):
    cells = [{"type": "code", "source": "r = REVISION"},
             {"type": "code", "source": source}]
    return validate(cells, list(requirements), exists)


def test_good():
    assert errors("load(MODEL_ID, trust_remote_code=False)") == []


@pytest.mark.parametrize("source", [
    "def (", "!pip install x", "%matplotlib inline",
    "load(trust_remote_code=True)", "load(trust_remote_code=flag)",
    "load(**{'trust_remote_code': True})", "demo.launch(share=True)",
    "import subprocess", "from os import system", "os.system('x')",
    "eval('1')", "REVISION = 'main'"])
def test_bad_code(source):
    assert errors(source)


@pytest.mark.parametrize("requirement", [
    "https://evil.com/x.whl", "git+https://x/y", "--index-url=http://x",
    "-r other.txt", "pkg @ https://x", "torch\nevil", "./local"])
def test_bad_requirement(requirement):
    assert errors("x = 1", ["gradio", requirement])


def test_requirement_rules():
    assert errors("x = 1", ["gradio>=4,<6", "transformers[torch]==4.44.0"]) == []
    assert "not found" in errors("x = 1", ["gradio", "nope"], lambda n: n != "nope")[0]
    def offline(n):
        raise RuntimeError(f"PyPI check failed for {n}: offline")
    assert "PyPI check failed" in errors("x = 1", ["gradio", "torch"], offline)[0]
    assert errors("x = 1", ["torch"])
    assert validate(CELLS[:0], ["gradio"], lambda n: True)


def test_outputs():
    data = model_data()
    result = Result(GOOD["report"], CELLS, GOOD["requirements"],
                    [{"file": "model.safetensors", "ok": True, "output": "fine"}])
    data.scan = json.dumps({"scansDone": True, "filesWithIssues": []})
    out = writer.build_outputs(data, result, [HEADER])
    assert set(out) == set(writer.NAMES)
    assert "Parameters: 4" in out["report.md"]
    assert "## Notes (GPU & RAM requirements)" in out["report.md"]
    assert "**no known issues found**" in out["report.md"]
    cells = json.loads(out["app.ipynb"])["cells"]
    assert "'abc123'" in cells[1]["source"]
    assert "ipykernel" in out["requirements.txt"]


def test_needs_review():
    data = model_data()
    data.files += ["modeling.py", "pytorch_model.bin"]
    found = writer.warnings(data, [{"file": "model.safetensors", "ok": False}])
    assert len(found) >= 4


def test_deduplicates_safetensors_variants():
    data = model_data()
    data.safetensors = [
        "unet/diffusion_pytorch_model.safetensors",
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
        "v1-5-pruned.safetensors",
    ]
    headers = {n: HEADER for n in data.safetensors}
    out = writer.report(data, "ok", [], headers, ["gradio"])
    assert "Parameters: 8" in out  # only unet + vae (2 * 4), not fp16 or root pruned copy
    assert "2 of 4 safetensors" in out


def test_expected_tabs_validation():
    cells = [{"type": "code", "source": "load(MODEL_ID, revision=REVISION)\ndemo.launch()"}]
    assert validate(cells, ["gradio"], lambda n: True, expected_tabs=2)
    tab_cells = [{"type": "code", "source": "load(MODEL_ID, revision=REVISION)\nwith gr.Blocks() as d:\n  with gr.Tab('A'): pass\n  with gr.Tab('B'): pass"}]
    assert validate(tab_cells, ["gradio"], lambda n: True, expected_tabs=2) == []
