"""Small client for any server that speaks the OpenAI chat API."""
import json
import re

import httpx

from . import config


class LLMError(RuntimeError):
    pass


def available() -> bool:
    return bool(config.LLM_BASE_URL)


def chat(model: str, system: str, user: str, json_mode: bool = False) -> str:
    body = {
        "model": model,
        "temperature": 0,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    try:
        r = httpx.post(f"{config.LLM_BASE_URL}/chat/completions", json=body, timeout=config.LLM_TIMEOUT,
                       headers={"Authorization": f"Bearer {config.LLM_API_KEY}"})
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as e:
        raise LLMError(f"{model}: {e}") from e
    # some local models print their reasoning first
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def chat_json(model: str, system: str, user: str) -> dict:
    text = chat(model, system, user, json_mode=True)
    match = re.search(r"\{.*\}", text, re.S)
    try:
        value = json.loads(match[0]) if match else None
    except json.JSONDecodeError:
        value = None
    if not isinstance(value, dict):
        raise LLMError(f"{model}: did not return a JSON object")
    return value
