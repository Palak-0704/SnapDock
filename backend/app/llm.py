"""Any OpenAI-compatible chat endpoint with tool calling."""
import json


class LLMError(RuntimeError):
    pass


def _friendly_llm_error(exc: Exception) -> LLMError:
    if isinstance(exc, LLMError):
        return exc
    code = getattr(exc, "status_code", None)
    name = type(exc).__name__
    if code in (401, 403) or name in ("AuthenticationError", "PermissionDeniedError"):
        return LLMError("Invalid API key or unauthorized for this AI provider.")
    if code == 404 or name == "NotFoundError":
        return LLMError("The selected AI model or Base URL endpoint was not found (HTTP 404). Check your model name and Base URL.")
    if code == 429 or name == "RateLimitError":
        return LLMError("AI provider rate limit or quota exceeded (HTTP 429). Wait a moment or switch models/providers.")
    if code == 400 or name == "BadRequestError":
        low = str(exc).lower()
        if any(k in low for k in ("api key", "api_key_invalid", "invalid_api_key", "incorrect api key")):
            return LLMError("Invalid API key for this AI provider.")
        return LLMError("AI provider rejected the request (HTTP 400). Verify the model name supports tool calling and check your settings.")
    if name in ("APITimeoutError", "TimeoutException", "ReadTimeout"):
        return LLMError("The AI provider timed out before responding. Try again or use a faster model.")
    if name in ("APIConnectionError", "ConnectError"):
        return LLMError("Could not connect to the AI provider. Check the Base URL and your internet connection.")
    if code is not None:
        return LLMError(f"AI provider returned HTTP {code}.")
    return LLMError(str(exc))


class LLM:
    def __init__(self, base_url: str, model: str, api_key: str, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=base_url, api_key=api_key or "not-needed",
                            timeout=120)
        self.client = client
        self.model = model
        self._turns = 0

    def chat(self, messages: list, tools: list) -> dict:
        """Return {"content": str, "tool_calls": [{"id", "name", "arguments"}]}."""
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=tools)
        except Exception as exc:
            raise _friendly_llm_error(exc) from exc
        if not response.choices:
            raise LLMError("The LLM returned no answer")
        message = response.choices[0].message
        calls = [{"id": c.id, "name": c.function.name,
                  "arguments": c.function.arguments or "{}"}
                 for c in message.tool_calls or []]
        content = message.content or ""
        if not calls and content:
            from .opencode_llm import find_call
            found = find_call(content)
            if found:
                self._turns += 1
                return {"content": "", "tool_calls": [{
                    "id": f"call-{self._turns}", "name": found[0],
                    "arguments": json.dumps(found[1])}]}
        raw = message.model_dump(exclude_none=True) if hasattr(message, "model_dump") else None
        out = {"content": content, "tool_calls": calls}
        if raw:
            out["raw_message"] = raw
        return out
