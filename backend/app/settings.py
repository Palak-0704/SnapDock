"""LLM settings sent with each analysis request."""
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, SecretStr, model_validator

from .opencode_llm import MODEL_NAME


class LLMSettings(BaseModel):
    provider: Literal["openai", "opencode"] = "openai"
    base_url: str = ""
    model: str = Field(min_length=1)
    api_key: SecretStr = SecretStr("")

    @model_validator(mode="after")
    def check(self):
        if self.provider == "openai":
            if not self.base_url.startswith(("http://", "https://")):
                raise ValueError("base_url must start with http:// or https://")
            host = (urlparse(self.base_url).hostname or "").lower()
            if self.base_url.startswith("https://") and host not in ("127.0.0.1", "localhost", "::1"):
                if not self.api_key.get_secret_value().strip():
                    raise ValueError("API key is required for external HTTPS providers (optional only for local Ollama)")
        elif not MODEL_NAME.fullmatch(self.model):
            raise ValueError("model must look like provider/model")
        return self
