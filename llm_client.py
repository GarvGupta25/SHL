import time
import json
import re
import os
import requests


class LLMCallError(Exception):
    """Raised when the LLM call fails after retries or returns unusable output."""
    pass


def call_with_retry(url, payload, retries=2, backoff=1.5, timeout=10, headers=None):
    """
    Bounded retry budget. The evaluator gives each /chat call 30s total, and a
    single turn can make up to two LLM calls (router + generate), so no single
    call can afford long retry sleeps.
    """
    last_error = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout, headers=headers)
        except requests.RequestException as e:
            last_error = e
            if attempt < retries:
                time.sleep(backoff ** attempt)
                continue
            raise LLMCallError(f"Network error calling LLM: {e}") from e

        if resp.status_code == 200:
            return resp.json()

        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            last_error = f"status {resp.status_code}: {resp.text[:200]}"
            if attempt < retries:
                time.sleep(backoff ** attempt)
                continue
            raise LLMCallError(f"LLM call failed after retries ({last_error})")

        raise LLMCallError(f"LLM call failed, status {resp.status_code}: {resp.text[:200]}")

    raise LLMCallError(f"LLM call failed after retries ({last_error})")


def call_json_model(system_prompt: str, user_prompt: str, retries=1, timeout=10) -> dict:
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    if not provider:
        provider = "groq" if groq_key else "gemini"

    if provider == "groq":
        if not groq_key:
            raise LLMCallError("GROQ_API_KEY is required for Groq")
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        response = call_with_retry(
            "https://api.groq.com/openai/v1/chat/completions",
            payload,
            retries=retries,
            timeout=timeout,
            headers={"Authorization": f"Bearer {groq_key}"},
        )
        return safe_parse_json(extract_text(response))

    if provider == "gemini":
        if not gemini_key:
            raise LLMCallError("GEMINI_API_KEY is required for Gemini")
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={gemini_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        response = call_with_retry(url, payload, retries=retries, timeout=timeout)
        return safe_parse_json(extract_text(response))

    raise LLMCallError(f"Unsupported LLM_PROVIDER: {provider}")


def extract_text(response_json: dict) -> str:
    """Pull text out of Gemini or OpenAI-compatible chat responses."""
    try:
        return response_json["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        pass

    try:
        return response_json["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMCallError(f"Unexpected LLM response shape: {response_json}") from e


def safe_parse_json(raw_text: str) -> dict:
    """
    Parse JSON out of an LLM response even if it wraps it in ```json fences
    or adds stray text. Raises ValueError if nothing usable is found, so
    callers can fall back gracefully instead of crashing the turn.
    """
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from LLM output: {raw_text!r}")
