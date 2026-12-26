import csv
import json
import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, List

import openvino_genai as ov_genai

MODEL_PATH = os.environ.get(
    "OV_MODEL_PATH",
    "models/TinyLlama-1.1B-Chat-v1.0-int4-ov",
)
PROMPTS_FILE = Path("prompts.json")
OUTPUT_CSV = Path("results/openvino_tinyllama_int4.csv")
MAX_NEW_TOKENS = 128

print(f"Loading OpenVINO LLMPipeline from: {MODEL_PATH}")
pipe = ov_genai.LLMPipeline(MODEL_PATH, "CPU")

gen_config = ov_genai.GenerationConfig()
gen_config.max_new_tokens = MAX_NEW_TOKENS


def run_stt(text: str) -> str:
    """Fixed STT latency (~180ms) held constant to isolate LLM & pipeline mode."""
    time.sleep(0.18)
    return text


def synthesize_tts(chunk: str) -> bytes:
    """Fixed TTS latency (~140ms) held constant to isolate LLM & pipeline mode."""
    time.sleep(0.14)
    return b"AUDIO_BYTES"


def stream_llm(prompt: str) -> Iterator[str]:
    """Yields tokens in real time from OpenVINO GenAI LLMPipeline on CPU."""
    q: queue.Queue = queue.Queue()

    def streamer_callback(subword: str):
        q.put(subword)
        return ov_genai.StreamingStatus.RUNNING

    def worker():
        try:
            pipe.generate(prompt, gen_config, streamer=streamer_callback)
        finally:
            q.put(None)

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    while True:
        item = q.get()
        if item is None:
            break
        yield item

    t.join()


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
        "model": "tinyllama-1.1b-int4-ov-cpu",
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

    for item in prompts:
        rows.append(run_mode(item, "sequential"))
        rows.append(run_mode(item, "streaming"))
        print(f"Done: {item['id']} ({item['tier']})")

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
