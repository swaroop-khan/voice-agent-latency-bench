import csv
import json
import re
import time
from pathlib import Path
from typing import Dict, Iterator, List

PROMPTS_FILE = Path("prompts.json")
OUTPUT_CSV = Path("results.csv")


# ---------------------------------------------------------
# REPLACE THESE 3 HOOKS WITH YOUR REAL STT / LLM / TTS CALLS
# ---------------------------------------------------------
def run_stt(audio_or_text: str) -> str:
    """Mock STT. Replace with Whisper / Deepgram / AssemblyAI."""
    time.sleep(0.18)  # Simulated ~180ms STT latency
    return audio_or_text


def stream_llm(prompt: str) -> Iterator[str]:
    """
    Mock streaming LLM token generator.
    Replace with OpenAI/Groq stream=True or your OpenVINO streamer.
    """
    words = (
        "This is a structured response addressing your prompt cleanly. "
        "It demonstrates sentence chunking for low-latency streaming playback."
    ).split()
    time.sleep(0.22)  # Simulated Prefill / TTFT delay
    for word in words:
        time.sleep(0.035)  # Simulated ITL (~35ms per token)
        yield word + " "


def synthesize_tts(text_chunk: str) -> bytes:
    """Mock TTS. Replace with Piper / Edge-TTS / ElevenLabs / OpenAI TTS."""
    time.sleep(0.14)  # Simulated ~140ms TTFA per chunk
    return b"AUDIO_BYTES"


# ---------------------------------------------------------
# BENCHMARKING LOGIC
# ---------------------------------------------------------
def run_sequential(prompt_item: Dict) -> Dict:
    """Baseline A: Wait for full STT -> full LLM -> full TTS."""
    t_start = time.perf_counter()

    # 1. STT
    t_stt_start = time.perf_counter()
    transcript = run_stt(prompt_item["text"])
    stt_ms = (time.perf_counter() - t_stt_start) * 1000

    # 2. LLM (collect full text before TTS starts)
    t_llm_start = time.perf_counter()
    ttft_ms = None
    tokens: List[str] = []
    inter_token_gaps: List[float] = []
    last_tok_time = t_llm_start

    for tok in stream_llm(transcript):
        now = time.perf_counter()
        if ttft_ms is None:
            ttft_ms = (now - t_llm_start) * 1000
        else:
            inter_token_gaps.append((now - last_tok_time) * 1000)
        last_tok_time = now
        tokens.append(tok)

    llm_total_ms = (time.perf_counter() - t_llm_start) * 1000
    full_response = "".join(tokens).strip()

    # 3. TTS (runs only after full LLM finishes)
    t_tts_start = time.perf_counter()
    _ = synthesize_tts(full_response)
    ttfa_ms = (time.perf_counter() - t_tts_start) * 1000
    e2e_ttfa_ms = (time.perf_counter() - t_start) * 1000

    avg_itl_ms = sum(inter_token_gaps) / len(inter_token_gaps) if inter_token_gaps else 0.0

    return {
        "prompt_id": prompt_item["id"],
        "tier": prompt_item["tier"],
        "mode": "sequential",
        "stt_ms": round(stt_ms, 2),
        "llm_ttft_ms": round(ttft_ms or 0.0, 2),
        "llm_avg_itl_ms": round(avg_itl_ms, 2),
        "llm_total_ms": round(llm_total_ms, 2),
        "tts_ttfa_ms": round(ttfa_ms, 2),
        "e2e_ttfa_ms": round(e2e_ttfa_ms, 2),
        "total_words": len(full_response.split()),
        "response_text": full_response,
    }


def run_streaming(prompt_item: Dict) -> Dict:
    """Baseline B: Sentence-chunked LLM piped directly into TTS."""
    t_start = time.perf_counter()

    # 1. STT
    t_stt_start = time.perf_counter()
    transcript = run_stt(prompt_item["text"])
    stt_ms = (time.perf_counter() - t_stt_start) * 1000

    # 2. LLM + first-sentence TTS overlap
    t_llm_start = time.perf_counter()
    ttft_ms = None
    first_audio_emitted_ms = None
    tts_first_chunk_ms = None
    tokens: List[str] = []
    inter_token_gaps: List[float] = []
    buffer = ""
    last_tok_time = t_llm_start

    for tok in stream_llm(transcript):
        now = time.perf_counter()
        if ttft_ms is None:
            ttft_ms = (now - t_llm_start) * 1000
        else:
            inter_token_gaps.append((now - last_tok_time) * 1000)
        last_tok_time = now
        tokens.append(tok)
        buffer += tok

        # Flush to TTS on first sentence boundary (. ? !)
        if re.search(r"[.?!]\s*$", buffer):
            t_tts = time.perf_counter()
            _ = synthesize_tts(buffer.strip())
            if first_audio_emitted_ms is None:
                tts_first_chunk_ms = (time.perf_counter() - t_tts) * 1000
                first_audio_emitted_ms = (time.perf_counter() - t_start) * 1000
            buffer = ""

    # Flush any trailing text
    if buffer.strip():
        t_tts = time.perf_counter()
        _ = synthesize_tts(buffer.strip())
        if first_audio_emitted_ms is None:
            tts_first_chunk_ms = (time.perf_counter() - t_tts) * 1000
            first_audio_emitted_ms = (time.perf_counter() - t_start) * 1000

    llm_total_ms = (time.perf_counter() - t_llm_start) * 1000
    full_response = "".join(tokens).strip()
    avg_itl_ms = sum(inter_token_gaps) / len(inter_token_gaps) if inter_token_gaps else 0.0

    return {
        "prompt_id": prompt_item["id"],
        "tier": prompt_item["tier"],
        "mode": "streaming",
        "stt_ms": round(stt_ms, 2),
        "llm_ttft_ms": round(ttft_ms or 0.0, 2),
        "llm_avg_itl_ms": round(avg_itl_ms, 2),
        "llm_total_ms": round(llm_total_ms, 2),
        "tts_ttfa_ms": round(tts_first_chunk_ms or 0.0, 2),
        "e2e_ttfa_ms": round(first_audio_emitted_ms or 0.0, 2),
        "total_words": len(full_response.split()),
        "response_text": full_response,
    }


def main():
    prompts = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    rows = []

    for item in prompts:
        rows.append(run_sequential(item))
        rows.append(run_streaming(item))
        print(f"Done: {item['id']} ({item['tier']})")

    fieldnames = list(rows[0].keys())
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} benchmark rows to {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()