"""Read public facts about a model from the Hugging Face Hub. No weights are downloaded."""
import json
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx

from . import config

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_NOT_MODELS = {"datasets", "spaces", "docs", "blog", "collections", "papers"}
_PICKLE = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".joblib", ".ptl",
           ".pdparams", ".zip", ".mar", ".tar")
# every file with one of these endings is downloaded and can be read by the LLM
_TEXT = (".md", ".json", ".yaml", ".yml", ".py", ".txt", ".toml", ".cfg", ".ini",
         ".jinja")
# never weights; anything that is neither this nor text counts as a weights file
_MEDIA = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".pdf", ".mp3", ".wav",
          ".mp4", ".gitattributes", ".gitignore", "license")
# files where auto_map can ask for the repository's own code
_AUTO_MAP_FILES = ("config.json", "tokenizer_config.json", "preprocessor_config.json")


@dataclass
class ModelData:
    model_id: str
    sha: str
    task: str | None
    license: str | None
    files: list[str]
    texts: dict[str, str] = field(default_factory=dict)  # card, config, .py
    safetensors: list[str] = field(default_factory=list)
    scan: str = "not available"
    custom_code: bool = False
    external_code: bool = False
    tasks: list[str] = field(default_factory=list)
    sizes: dict[str, int] = field(default_factory=dict)  # bytes, from the Hub
    skipped: list[str] = field(default_factory=list)

    @property
    def pickle_files(self) -> list[str]:
        return [f for f in self.files if f.lower().endswith(_PICKLE)]

    @property
    def weight_files(self) -> list[str]:
        return [f for f in self.files if not f.lower().endswith(_TEXT + _MEDIA)]

    @property
    def gguf(self) -> list[str]:
        return [f for f in self.files if f.lower().endswith(".gguf")]

    @property
    def has_details(self) -> bool:
        """Is there anything to tell how the model is loaded?"""
        return any(f == "README.md" or f.lower().endswith((".json", ".yaml", ".yml"))
                   for f in self.files)

    @property
    def remote_code_allowed(self) -> bool:
        # "other/repo--file.py" points at code that the pinned commit does not fix
        return self.custom_code and bool(self.code_files) and not self.external_code

    @property
    def code_files(self) -> list[str]:
        return [f for f in self.files if f.lower().endswith(".py")]


def parse_model_url(value: str) -> str:
    """Accept https://huggingface.co/org/name[/...] or plain org/name."""
    value = value.strip()
    if "://" in value:
        url = urlparse(value)
        if url.scheme != "https" or url.netloc.lower() != "huggingface.co":
            raise ValueError("Only https://huggingface.co links are accepted")
        parts = [p for p in url.path.split("/") if p]
    else:
        parts = value.split("/")
        if len(parts) != 2:
            raise ValueError("Use a huggingface.co link or org/name")
    if (len(parts) < 2 or parts[0].lower() in _NOT_MODELS
            or not all(_NAME.fullmatch(p) for p in parts[:2])):
        raise ValueError("This is not a model link of the form org/name")
    return f"{parts[0]}/{parts[1]}"


def _hub_api(token: str = ""):
    from huggingface_hub import HfApi
    return HfApi(token=token or False)  # never use a saved token unless explicitly provided


def file_url(model_id: str, name: str, sha: str) -> str:
    from huggingface_hub import hf_hub_url
    return hf_hub_url(model_id, name, revision=sha)


def download_text(url: str, token: str = "") -> str | None:
    """Return the file as text, or None if it is over the size limit."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for attempt in range(3):
        data = bytearray()
        try:
            with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60) as r:
                r.raise_for_status()
                for chunk in r.iter_bytes():
                    data.extend(chunk)
                    if config.MAX_TEXT_FILE and len(data) > config.MAX_TEXT_FILE:
                        return None
            return data.decode("utf-8", errors="replace")
        except httpx.HTTPError:
            if attempt == 2:
                raise
            time.sleep(0.5 * (attempt + 1))


def _scan_summary(status) -> str:
    if not status:
        return "not available"
    return json.dumps(status, default=str)[:2000]


def _license(info) -> str | None:
    card = getattr(info, "card_data", None)
    value = getattr(card, "license", None) if card else None
    if isinstance(value, list):
        value = ", ".join(value)
    return value


_KNOWN_TASKS = {
    "text-generation", "text2text-generation", "summarization", "translation",
    "text-classification", "token-classification", "question-answering",
    "fill-mask", "zero-shot-classification", "feature-extraction",
    "sentence-similarity", "automatic-speech-recognition", "audio-classification",
    "text-to-speech", "text-to-audio", "image-classification", "object-detection",
    "image-segmentation", "image-to-text", "text-to-image", "image-to-image",
    "visual-question-answering", "document-question-answering", "depth-estimation",
}


def _tasks(info) -> list[str]:
    found = []
    pt = getattr(info, "pipeline_tag", None)
    if pt:
        found.append(pt)
    for tag in getattr(info, "tags", None) or []:
        if isinstance(tag, str) and tag in _KNOWN_TASKS and tag not in found:
            found.append(tag)
    return found


def fetch_model(value: str, api=None, download=download_text,
                url_for=file_url, token: str = "") -> ModelData:
    model_id = parse_model_url(value)
    api = api or _hub_api(token)
    try:
        info = api.model_info(model_id, securityStatus=True, files_metadata=True)
    except Exception as exc:
        resp = getattr(exc, "response", None)
        code = getattr(resp, "status_code", None)
        name = type(exc).__name__
        if name == "RepositoryNotFoundError" or code == 404:
            raise ValueError(
                f"Hugging Face model '{model_id}' was not found. Check the URL, or add a Hugging Face token if it is private."
            ) from exc
        if name == "GatedRepoError" or code in (401, 403):
            raise ValueError(
                "Private and gated models require a valid Hugging Face token with access approved on Hugging Face"
            ) from exc
        if code is not None:
            raise ValueError(f"Hugging Face returned HTTP {code} while fetching '{model_id}'.") from exc
        raise ValueError(f"Could not fetch model '{model_id}' from Hugging Face. Check the link and your network.") from exc
    if not token and (getattr(info, "private", False) or getattr(info, "gated", False)):
        raise ValueError("Private and gated models require a Hugging Face token")
    sha = info.sha  # every later request uses this commit
    files = [s.rfilename for s in info.siblings or []]

    data = ModelData(
        model_id=model_id, sha=sha, task=getattr(info, "pipeline_tag", None),
        license=_license(info), files=files,
        safetensors=[f for f in files if f.lower().endswith(".safetensors")],
        scan=_scan_summary(getattr(info, "security_repo_status", None)),
        tasks=_tasks(info),
        sizes={s.rfilename: s.size for s in info.siblings or []
               if getattr(s, "size", None)})

    for name in (f for f in files if f.lower().endswith(_TEXT)):
        try:
            url = url_for(model_id, name, sha)
            text = download(url, token=token) if token and download is download_text else download(url)
        except httpx.HTTPError:
            text = None
        if text is None:
            data.skipped.append(name)
        else:
            data.texts[name] = text

    for name, raw in data.texts.items():
        if not name.lower().endswith(_AUTO_MAP_FILES):
            continue
        try:
            cfg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(cfg, dict) and "auto_map" in cfg:
            data.custom_code = True
            if "--" in json.dumps(cfg["auto_map"]):
                data.external_code = True
    return data
