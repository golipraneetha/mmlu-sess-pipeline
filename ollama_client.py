"""
Ollama API wrapper for MMLU SESS pipeline.
Adapted for multiple-choice (A/B/C/D) answer extraction.
"""

import requests
import re
import config


def generate(prompt: str, model: str = None, temperature: float = None,
             max_tokens: int = None, system: str = None) -> str:
    model = model or config.TARGET_MODEL
    temperature = temperature if temperature is not None else config.TEMPERATURE
    max_tokens = max_tokens or config.MAX_TOKENS_ANSWER

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
    }
    if system:
        payload["system"] = system

    try:
        resp = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=300
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        print("\n[ERROR] Cannot connect to Ollama.")
        raise
    except Exception as e:
        print(f"\n[ERROR] Ollama call failed: {e}")
        return ""


def extract_choice(text: str) -> str:
    """Extract A/B/C/D answer from model output."""
    # "The answer is A" / "Answer: B"
    match = re.search(r'(?:answer|correct)\s*(?:is|:)\s*\(?([A-Da-d])\)?', text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # Standalone letter at start or end
    match = re.search(r'(?:^|\n)\s*\(?([A-Da-d])\)?\s*[.\n]', text)
    if match:
        return match.group(1).upper()

    # Last standalone A-D in text
    matches = re.findall(r'\b([A-Da-d])\b', text)
    if matches:
        for m in reversed(matches):
            if m.upper() in "ABCD":
                return m.upper()

    return text.strip()[:1].upper()


def check_answer(model_output: str, ground_truth: str) -> bool:
    extracted = extract_choice(model_output)
    return extracted == ground_truth.strip().upper()


def check_ollama_running():
    try:
        resp = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        available = [m["name"] for m in resp.json().get("models", [])]
        print(f"Ollama is running. Available models: {available}")

        required = {config.SCORER_MODEL, config.TARGET_MODEL, config.OPTIMIZER_MODEL}
        for model in required:
            base = model.split(":")[0]
            found = any(base in m for m in available)
            if not found:
                print(f"  [WARNING] Model '{model}' not found. Run: ollama pull {model}")
                return False
        return True
    except requests.exceptions.ConnectionError:
        print("[ERROR] Ollama is not running. Start it with: ollama serve")
        return False
