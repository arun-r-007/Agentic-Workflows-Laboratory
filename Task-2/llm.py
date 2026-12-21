"""
llm.py - chat() sends a conversation to the chosen model and returns its text reply.

Built "from scratch": only the Python standard library, no frameworks.
Choose a provider with the LLM_PROVIDER environment variable:

  mock       (default) no model at all: the agent uses its offline rule-based brain
  openrouter needs OPENROUTER_API_KEY and LLM_MODEL (e.g. a ":free" model)
  anthropic  needs ANTHROPIC_API_KEY
  openai     needs OPENAI_API_KEY
  ollama     free local models, needs Ollama running (ollama pull qwen3.5:4b)

Settings are read from Task-2/.env, and if that file is missing, from Task-1/.env,
so the key you set up for Task 1 works here too.
"""
import json
import os
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_env():
    """Read KEY=VALUE lines from .env into os.environ (no extra library needed).
    Variables already set in the terminal win over the file."""
    for path in (os.path.join(HERE, ".env"), os.path.join(HERE, "..", "Task-1", ".env")):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
        return


_load_env()


class LLMError(RuntimeError):
    """A problem talking to the model (bad key, limit reached, ...)."""


PROVIDER = os.getenv("LLM_PROVIDER", "mock").lower()


def _post(url, headers, payload, retries=3):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if "per-day" in body or "free_tier_daily" in body:
                raise LLMError(
                    "OpenRouter free daily limit reached (50 requests/day on a free account).\n"
                    "It resets at 00:00 UTC (5:30 AM India time). Until then use LLM_PROVIDER=mock."
                ) from None
            if e.code in (429, 502, 503) and attempt < retries:
                wait = 5 * (attempt + 1)
                from ui import warn
                warn(f"model busy (HTTP {e.code}), retrying in {wait}s ...")
                time.sleep(wait)
                continue
            raise LLMError(f"LLM request failed: HTTP {e.code}\n{body}") from None
        except urllib.error.URLError as e:
            raise LLMError(f"Could not reach the model: {e.reason}") from None


def model_label() -> str:
    if PROVIDER == "mock":
        return "mock (offline rule-based brain, no API key needed)"
    return f"{os.getenv('LLM_MODEL', 'default')}  ({PROVIDER})"


def chat(messages: list[dict], system: str) -> str:
    """messages = [{"role": "user"|"assistant", "content": "..."}]. Returns the reply text."""
    if PROVIDER == "openrouter":
        model = os.getenv("LLM_MODEL")
        if not model:
            raise LLMError("Set LLM_MODEL in .env, e.g. meta-llama/llama-3.3-70b-instruct:free")
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
            "Content-Type": "application/json",
        }
        payload = {"model": model, "messages": [{"role": "system", "content": system}, *messages]}
        if os.getenv("LLM_REASONING", "off").lower() != "on":
            try:
                data = _post(url, headers, {**payload, "reasoning": {"enabled": False}})
            except LLMError as e:
                if "HTTP 400" not in str(e):
                    raise
                data = _post(url, headers, payload)
        else:
            data = _post(url, headers, payload)
        if "error" in data:
            raise LLMError(f"OpenRouter error: {data['error']}")
        return data["choices"][0]["message"]["content"] or ""

    if PROVIDER == "anthropic":
        data = _post(
            "https://api.anthropic.com/v1/messages",
            {
                "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            {
                "model": os.getenv("LLM_MODEL", "claude-haiku-5-5"),
                "max_tokens": 2048,
                "system": system,
                "messages": messages,
            },
        )
        return data["content"][0]["text"]

    if PROVIDER == "openai":
        data = _post(
            "https://api.openai.com/v1/chat/completions",
            {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
             "Content-Type": "application/json"},
            {"model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
             "messages": [{"role": "system", "content": system}, *messages]},
        )
        return data["choices"][0]["message"]["content"]

    if PROVIDER == "ollama":
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        if not host.startswith("http"):
            host = "http://" + host
        data = _post(
            f"{host}/api/chat",
            {"Content-Type": "application/json"},
            {"model": os.getenv("LLM_MODEL", "qwen3.5:4b"), "stream": False,
             # Qwen "thinks" before answering by default: slow on a laptop, so off unless asked
             "think": os.getenv("LLM_REASONING", "off").lower() == "on",
             # the agent's conversation grows with every tool result: give it room
             "options": {"num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "16384")),
                         "temperature": 0.2},
             "messages": [{"role": "system", "content": system}, *messages]},
        )
        if "error" in data:
            raise LLMError(f"Ollama error: {data['error']}")
        text = data["message"]["content"] or ""
        if "</think>" in text:          # older models put their thinking inline
            text = text.split("</think>", 1)[1]
        return text.strip()

    raise LLMError(f"chat() is not used with LLM_PROVIDER={PROVIDER}")
