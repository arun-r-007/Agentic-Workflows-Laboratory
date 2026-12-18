"""
llm.py - One tiny function, call_llm(), used by every workflow.

Built "from scratch": only the Python standard library, no frameworks.
Choose a provider with the LLM_PROVIDER environment variable:

  mock       (default) fake answers, no internet or API key needed - good for testing
  openrouter needs OPENROUTER_API_KEY and LLM_MODEL (e.g. a ":free" model)
  anthropic  needs ANTHROPIC_API_KEY
  openai     needs OPENAI_API_KEY
  ollama     free local models, needs Ollama running (ollama pull llama3.2)

Settings can also be put in a .env file next to this one (see .env).
"""
import json
import os
import time
import urllib.error
import urllib.request


def _load_env(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")):
    """Read KEY=VALUE lines from .env into os.environ (no extra library needed).
    Variables already set in the terminal win over the file."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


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
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if "per-day" in body or "free_tier_daily" in body:
                # daily quota used up: retrying won't help, so stop with a clear message
                raise LLMError(
                    "OpenRouter free daily limit reached (50 requests/day on a free account).\n"
                    "It resets at 00:00 UTC (5:30 AM India time). Until then use LLM_PROVIDER=mock,\n"
                    "or add $10 credit on openrouter.ai to get 1000 free requests/day."
                ) from None
            # free models are often rate-limited for a moment (429): wait and try again
            if e.code in (429, 502, 503) and attempt < retries:
                wait = 5 * (attempt + 1)
                from ui import warn
                warn(f"model busy (HTTP {e.code}), retrying in {wait}s ...")
                time.sleep(wait)
                continue
            raise LLMError(f"LLM request failed: HTTP {e.code}\n{body}") from None


def model_label() -> str:
    """Short text like 'nvidia/nemotron... (openrouter)' for the screen header."""
    if PROVIDER == "mock":
        return "mock (offline fake replies)"
    return f"{os.getenv('LLM_MODEL', 'default')}  ({PROVIDER})"


def call_llm(prompt: str, system: str = "You are a helpful assistant.") -> str:
    """Send one prompt to the chosen model and return its text reply."""
    if PROVIDER == "openrouter":
        model = os.getenv("LLM_MODEL")
        if not model:
            raise LLMError("Set LLM_MODEL in .env, e.g. meta-llama/llama-3.3-70b-instruct:free")
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        # Many free models "think" (hidden reasoning) before answering. That can be
        # thousands of tokens and 10-20x slower. These workflows don't need it, so it
        # is off unless LLM_REASONING=on is set in .env.
        if os.getenv("LLM_REASONING", "off").lower() != "on":
            try:
                data = _post(url, headers, {**payload, "reasoning": {"enabled": False}})
            except RuntimeError as e:
                if "HTTP 400" not in str(e):
                    raise
                data = _post(url, headers, payload)  # model can't switch it off: plain request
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
                "max_tokens": 1024,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        return data["content"][0]["text"]

    if PROVIDER == "openai":
        data = _post(
            "https://api.openai.com/v1/chat/completions",
            {
                "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                "Content-Type": "application/json",
            },
            {
                "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        return data["choices"][0]["message"]["content"]

    if PROVIDER == "ollama":
        data = _post(
            "http://localhost:11434/api/chat",
            {"Content-Type": "application/json"},
            {
                "model": os.getenv("LLM_MODEL", "llama3.2"),
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        return data["message"]["content"]

    return _mock(prompt, system)


def _mock(prompt: str, system: str) -> str:
    """Predictable fake replies so every workflow runs offline."""
    p = prompt.lower()
    if "classify" in p:
        if "refund" in p or "charged" in p or "invoice" in p:
            return "billing"
        if "error" in p or "crash" in p or "login" in p:
            return "technical"
        return "general"
    if "break this task into" in p:
        return json.dumps([
            {"worker": "researcher", "task": "List the key facts about the topic"},
            {"worker": "writer", "task": "Write a short introduction"},
            {"worker": "critic", "task": "List two risks or limitations"},
        ])
    if "evaluate" in p:
        # pass on the second round so the loop is visible
        return "PASS: looks good" if "revised" in p else "FAIL: add a concrete example"
    if "vote" in p or "is this safe" in p:
        return "SAFE"
    first_line = prompt.strip().splitlines()[0][:70]
    return f"[mock reply] {first_line} ... (revised)" if "improve" in p else f"[mock reply] {first_line}"
