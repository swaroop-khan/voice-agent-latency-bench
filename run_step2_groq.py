import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterator, List

from groq import Groq

# Use current free-tier model (effective Dec 14, 2026: 10 RPM / 100 RPD)
CLOUD_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
PROMPTS_FILE = Path("prompts.json")
OUTPUT_CSV = Path("results/groq_gpt_oss_20b.csv")
MAX_TOKENS = 512
# 6.5s delay between requests keeps us safely under Groq's 10 RPM free-tier cap
RATE_LIMIT_SLEEP_S = 6.5

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


def run_stt(text: str) -> str:
    """Fixed STT latency (~180ms) held constant to isolate LLM & pipeline mode."""
    time.sleep(0.18)
    return text


def synthesize_tts(chunk: str) -> bytes:
    """Fixed TTS latency (~140ms) held constant to isolate LLM & pipeline mode."""
    time.sleep(0.14)
    return b"AUDIO_BYTES"


def stream_llm(prompt: str) -> Iterator[str]:
    """Yields tokens in real time from Groq's streaming chat completions API."""
    stream = client.chat.completions.create(
        model=CLOUD_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=MAX_TOKENS,
        reasoning_effort="low",
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def run_mode(item: Dict, mode: str) -> Dict:
    t_start = time.perf_counter()

    # 1. STT
    t_stt = time.perf_counter()
    transcript = run_stt(item["text"])
    stt_ms = (time.perf_counter() - t_stt) * 1000

    # 2. LLM + TTS (sequential vs. sentence-chunked streaming)
    t_llm = time.perf_counter()
    ttft_ms = None
    first_audio_ms = None
    tts_first_chunk_ms = None
    tokens: List[str] = []
    itls: List[float] = []
    buffer = ""
    last_tok = t_llm

    for tok in stream_llm(transcript):
        now = time.perf_counter()
        if ttft_ms is None:
            ttft_ms = (now - t_llm) * 1000
        else:
            itls.append((now - last_tok) * 1000)
        last_tok = now
        tokens.append(tok)

        if mode == "streaming":
            buffer += tok
            if re.search(r"[.?!]\s*$", buffer):
                t_tts = time.perf_counter()
                synthesize_tts(buffer.strip())
                if first_audio_ms is None:
                    tts_first_chunk_ms = (time.perf_counter() - t_tts) * 1000
                    first_audio_ms = (time.perf_counter() - t_start) * 1000
                buffer = ""

    llm_total_ms = (time.perf_counter() - t_llm) * 1000
    full_response = "".join(tokens).strip()

    if mode == "sequential":
        t_tts = time.perf_counter()
        synthesize_tts(full_response)
        tts_first_chunk_ms = (time.perf_counter() - t_tts) * 1000
        first_audio_ms = (time.perf_counter() - t_start) * 1000
    elif buffer.strip() and first_audio_ms is None:
        t_tts = time.perf_counter()
        synthesize_tts(buffer.strip())
        tts_first_chunk_ms = (time.perf_counter() - t_tts) * 1000
        first_audio_ms = (time.perf_counter() - t_start) * 1000

    avg_itl_ms = sum(itls) / len(itls) if itls else 0.0

    return {
        "prompt_id": item["id"],
        "tier": item["tier"],
        "mode": mode,
        "model": CLOUD_MODEL,
        "stt_ms": round(stt_ms, 2),
        "llm_ttft_ms": round(ttft_ms or 0.0, 2),
        "llm_avg_itl_ms": round(avg_itl_ms, 2),
        "llm_total_ms": round(llm_total_ms, 2),
        "tts_ttfa_ms": round(tts_first_chunk_ms or 0.0, 2),
        "e2e_ttfa_ms": round(first_audio_ms or 0.0, 2),
        "total_words": len(full_response.split()),
        "response_text": full_response,
    }


def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    rows = []

    for i, item in enumerate(prompts):
        row = run_mode(item, "streaming")
        rows.append(row)
        print(f"Done: {item['id']} ({item['tier']}) | TTFA={row['e2e_ttfa_ms']} ms [{i+1}/{len(prompts)}]")

        # Save after every prompt so progress is never lost on a rate limit
        with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        if i < len(prompts) - 1:
            time.sleep(RATE_LIMIT_SLEEP_S)

    print(f"\nSaved {len(rows)} rows to {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()