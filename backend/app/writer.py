"""Turn an accepted result into the four output files."""
import json
import math
import re

from . import config, placeholder

NAMES = ("report.md", "app.ipynb", "requirements.txt", "run.bat")

RUN_BAT = "\r\n".join([
    "@echo off",
    'cd /d "%~dp0"',
    "python -m venv .venv || goto :error",
    "echo Packages to be installed:",
    "type requirements.txt",
    "set ANSWER=n",
    'set /p ANSWER="Install these packages? [y/N] "',
    'if /i not "%ANSWER%"=="y" exit /b 1',
    r".venv\Scripts\python -m pip install -r requirements.txt || goto :error",
    r".venv\Scripts\python -m notebook app.ipynb",
    "pause",
    "exit /b 0",
    ":error",
    "echo Setup failed.",
    "pause",
    "exit /b 1",
]) + "\r\n"


def _cell(kind: str, source: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": source}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def notebook(data, cells: list) -> str:
    note = ""
    if data.remote_code_allowed:
        note += ("\n\n**Warning:** this model can run Python code from its repository "
                 "on your computer. Read that code first.")
    if data.pickle_files:
        note += ("\n\n**Warning:** this repository has pickle files. Loading one "
                 "can run hidden code.")
    first = [
        _cell("markdown", f"# {data.model_id}\n\n**Generated, not tested.** "
                          "Read every cell before running it." + note),
        _cell("code", f"MODEL_ID = {data.model_id!r}\nREVISION = {data.sha!r}"),
    ]
    body = [_cell(c["type"], c["source"]) for c in cells]
    return json.dumps({
        "cells": first + body, "nbformat": 4, "nbformat_minor": 4,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                    "language": "python"}}}, indent=1)


def requirements_txt(requirements: list) -> str:
    lines = list(requirements)
    present = {r.split("[")[0].split("=")[0].split("<")[0].split(">")[0]
               .split("~")[0].split("!")[0].strip().lower() for r in lines}
    lines += [p for p in ("notebook", "ipykernel") if p not in present]
    return "\n".join(lines) + "\n"


def warnings(data, rea_runs: list) -> list[str]:
    found = []
    if data.code_files:
        found.append(f"Repository contains Python code: {', '.join(data.code_files[:10])}")
    if data.custom_code:
        found.append("config.json asks for custom code (auto_map)")
    inspected_ok = {r["file"] for r in rea_runs if r["ok"]}
    uninspected_pickles = [f for f in data.pickle_files if f not in inspected_ok]
    if uninspected_pickles:
        found.append(f"Pickle-style files, not inspected: {', '.join(uninspected_pickles[:10])}")
    elif data.pickle_files:
        found.append("Pickle-style files statically inspected by REA (weights not executed): "
                     f"{', '.join(data.pickle_files[:10])}")
    try:
        scan = json.loads(data.scan)
        clean = scan["scansDone"] is True and not scan["filesWithIssues"]
    except (ValueError, KeyError, TypeError):
        clean = False
    if not clean:
        found.append("Hub security scan is unavailable, unfinished or reports issues")
    failed = [r["file"] for r in rea_runs if not r["ok"]]
    if failed:
        found.append(f"REA inspection failed: {', '.join(failed)}")
    if not any(r["ok"] for r in rea_runs):
        found.append("The weights were not inspected")
    missed = set(data.safetensors) - {r["file"] for r in rea_runs if r["ok"]}
    if missed:
        found.append(f"Weights files not successfully inspected: {len(missed)}")
    return found


_VARIANT_RE = re.compile(r"\.(fp16|bf16|non_ema|no_ema)(?=\.safetensors$)", re.I)


def _primary_safetensors(names: list[str]) -> list[str]:
    """Pick one runtime variant per component so duplicate fp16/non_ema/pruned files aren't summed."""
    name_set = set(names)
    kept = []
    for n in names:
        base = _VARIANT_RE.sub("", n)
        if base != n and base in name_set:
            continue
        kept.append(n)
    has_subfolders = any("/" in n for n in kept)
    if has_subfolders:
        sub = [n for n in kept if "/" in n]
        if len(sub) >= 2:
            kept = sub
    return kept


_GPU_ONLY_DEPS = ("flash-attn", "flash_attn", "bitsandbytes", "vllm", "auto-gptq",
                  "exllamav2", "triton", "xformers", "deepspeed")


def _hardware_notes(data, size_gb: float, has_sizes: bool,
                    requirements: list, llm_hw: dict | None = None) -> list[str]:
    llm_hw = llm_hw or {}
    req_text = " ".join(requirements).lower()
    needs_gpu_dep = any(dep in req_text for dep in _GPU_ONLY_DEPS)
    if not has_sizes:
        if needs_gpu_dep or llm_hw.get("gpu_required"):
            status = f"GPU required — {llm_hw.get('reason') or 'model dependencies require a CUDA GPU'}"
        else:
            status = "Unknown from headers (check repository size on Hugging Face before deploying)"
        return [
            f"- Compute: {status}",
            "- RAM (CPU): Unknown (no safetensors headers read)",
            "- GPU VRAM: Unknown (no safetensors headers read)",
        ]

    vram = max(size_gb * config.VRAM_MULTIPLIER, 0.5)
    ram = max(size_gb * config.RAM_MULTIPLIER + config.RAM_OVERHEAD_GB, 2.0)
    gpu_required = bool(needs_gpu_dep or llm_hw.get("gpu_required") or vram > config.GPU_REQUIRED_VRAM_GB)
    if gpu_required:
        reason = llm_hw.get("reason") or (
            "requires CUDA-only packages" if needs_gpu_dep
            else f"~{vram:.2f} GB+ VRAM needed for practical inference")
        if vram <= 14.0:
            tier = "NVIDIA T4 (16 GB) or L4 (24 GB)"
        elif vram <= 36.0:
            tier = "NVIDIA L4 (24 GB, quantized) or A100 (40 GB)"
        else:
            tier = "NVIDIA A100 (80 GB) / H100 (80 GB) or multi-GPU"
        compute_line = f"GPU required — {reason} ({tier} recommended)"
    else:
        tier = "CPU or GPU (both supported)"
        compute_line = "Works on both CPU and GPU — runs on standard CPU or accelerates on a GPU"

    return [
        f"- Compute: {compute_line}",
        f"- RAM (system): ~{ram:.1f} GB+ recommended (model + Python/Gradio runtime)",
        f"- GPU VRAM: ~{vram:.2f} GB+ if running on GPU (activation overhead included)",
        f"- Recommended hardware: {tier}",
        f"- Disk space: ~{size_gb * 1.2 + config.DISK_OVERHEAD_GB:.1f} GB+ for cached weights and packages",
    ]


def report(data, analysis: str, rea_runs: list, headers: list | dict,
           requirements: list, llm_hw: dict | None = None) -> str:
    """headers: raw safetensors headers (list or {filename: bytes}), used for counts computed by code."""
    if isinstance(headers, dict):
        primary_names = _primary_safetensors(list(headers))
        active_headers = [headers[n] for n in primary_names]
        has_sizes = bool(headers and len(headers) == len(data.safetensors))
        variant_note = (f" (primary variant: {len(active_headers)} of {len(headers)} safetensors files)"
                        if len(active_headers) < len(headers) else "")
    else:
        active_headers = list(headers)
        has_sizes = bool(headers and len(headers) == len(data.safetensors))
        variant_note = ""
    params = sum(math.prod(t["shape"]) for h in active_headers for t in placeholder.tensors(h))
    size = sum(placeholder.data_size(h) for h in active_headers) / 1e9
    gguf_bytes = sum(data.sizes.get(g, 0) for g in getattr(data, "gguf", []))
    if not has_sizes and gguf_bytes > 0:
        size = gguf_bytes / 1e9
        has_sizes = True
        size_lines = [
            f"- Weights (GGUF from Hub): {size:.2f} GB",
            f"- Memory to load: roughly {size * 1.2:.2f} GB or more (estimate)",
        ]
    elif has_sizes:
        size_lines = [
            f"- Parameters: {params:,}",
            f"- Weights: {size:.2f} GB{variant_note}",
            f"- Memory to load: roughly {size * 1.2:.2f} GB or more (estimate)",
        ]
    else:
        size_lines = ["- Unknown: not every weights header could be read"
                      if data.safetensors else
                      "- Unknown: there are no safetensors headers to read"]
    found = warnings(data, rea_runs)
    if any("git+" in r for r in requirements):
        found.append("Some packages install directly from GitHub and can run code. "
                     "Check them; Git must be installed")
    lines = [
        f"# {data.model_id}",
        "", "**Generated, not tested.**", "",
        "## Model",
        f"- Task: {data.task or 'not stated'}",
        f"- License: {data.license or 'not stated'}",
        f"- Commit: `{data.sha}`",
        "", "## Size (computed from the file headers)",
        *size_lines,
        "", "## Notes (GPU & RAM requirements)",
        *_hardware_notes(data, size, has_sizes, requirements, llm_hw),
        "", "## Risk level",
        "**needs review**" if found else "**no known issues found**",
        "", "## Warnings",
        *([f"- {w}" for w in found] or ["- none"]),
        f"- Hub scan data: `{data.scan}`",
        "", "## LLM analysis (not verified)", analysis.strip(),
        "", "## REA findings (raw)",
    ]
    for run in rea_runs:
        status = "ok" if run["ok"] else "FAILED"
        lines += [f"### {run['file']} ({status})", "~~~~text",
                  run["output"].replace("~~~~", "~ ~"), "~~~~"]
    inspected_ok = {r["file"] for r in rea_runs if r["ok"]}
    uninspected_pickles = [f for f in data.pickle_files if f not in inspected_ok]
    lines += [
        "", "## Requirements",
        *[f"- {r}" for r in requirements],
        "A package existing on PyPI does not make it safe.",
        "", "## Not checked",
        "- Weight values, training data, hidden backdoors",
        *(["- Uninspected pickle files (weights/values not executed)"] if uninspected_pickles else []),
        "- Whether the notebook runs (static code check is not a runtime sandbox)",
    ]
    if data.skipped:
        lines.append(f"- Files skipped (size or count limit): {', '.join(data.skipped)}")
    return "\n".join(lines) + "\n"


def build_outputs(data, result, headers: list | dict) -> dict:
    reqs = requirements_txt(result.requirements)
    return {
        "report.md": report(data, result.report, result.rea_runs, headers,
                            reqs.splitlines(), getattr(result, "hardware", None)),
        "app.ipynb": notebook(data, result.cells),
        "requirements.txt": reqs,
        "run.bat": RUN_BAT,
    }
