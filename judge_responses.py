import csv
import json
import os
import time
from pathlib import Path

from groq import Groq

JUDGE_MODEL = os.environ.get("GROQ_JUDGE_MODEL", "openai/gpt-oss-120b")
PROMPTS_FILE = Path("prompts.json")
LOCAL_CSV = Path("results/openvino_tinyllama_int4.csv")
CLOUD_CSV = Path("results/groq_gpt_oss_20b.csv")
OUTPUT_CSV = Path("results/judged_scores.csv")
RATE_LIMIT_SLEEP_S = 6.5  # Keeps us under 10 RPM

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

JUDGE_SYSTEM = (
    "You are an impartial technical evaluator for an AI voice assistant benchmark. "
    "Grade the candidate response strictly on a 1 to 5 integer scale for:\n"
    "- coherence: clarity, grammar, and conversational flow\n"
    "- factual_accuracy: correctness and absence of hallucinations\n"
    "- completeness: whether it fully answers the prompt\n"
    "Respond ONLY with valid JSON: "
    '{"coherence": int, "factual_accuracy": int, "completeness": int, "note": "short 1-sentence reason"}'
)


def judge_one(prompt_text: str, response_text: str) -> dict:
    user_msg = f"Prompt:\n{prompt_text}\n\nCandidate Response:\n{response_text}"
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        response_format={"type": "json_object"},
        reasoning_effort="low",
        temperature=0.0,
        max_tokens=800,
    )
    data = json.loads(resp.choices[0].message.content)
    coh = int(data.get("coherence", 0))
    acc = int(data.get("factual_accuracy", 0))
    comp = int(data.get("completeness", 0))
    return {
        "coherence": coh,
        "factual_accuracy": acc,
        "completeness": comp,
        "overall_score": round((coh + acc + comp) / 3.0, 2),
        "judge_note": data.get("note", ""),
    }


def load_streaming_rows(csv_path: Path, label: str) -> list:
    with csv_path.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "streaming"]
    for r in rows:
        r["_label"] = label
    return rows


def main():
    prompts = {p["id"]: p["text"] for p in json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))}
    to_score = (
        load_streaming_rows(LOCAL_CSV, "TinyLlama-1.1B-int4 (CPU)")
        + load_streaming_rows(CLOUD_CSV, "Groq gpt-oss-20b (Cloud)")
    )

    results = []
    done = set()
    if OUTPUT_CSV.exists():
        with OUTPUT_CSV.open("r", encoding="utf-8") as f:
            results = list(csv.DictReader(f))
            done = {(r["system"], r["prompt_id"]) for r in results}

    for i, row in enumerate(to_score):
        pid = row["prompt_id"]
        sys_label = row["_label"]
        if (sys_label, pid) in done:
            continue

        scores = judge_one(prompts[pid], row["response_text"])
        results.append({
            "system": sys_label,
            "prompt_id": pid,
            "tier": row["tier"],
            "e2e_ttfa_ms": row["e2e_ttfa_ms"],
            "llm_ttft_ms": row["llm_ttft_ms"],
            "llm_avg_itl_ms": row["llm_avg_itl_ms"],
            **scores,
        })
        print(f"[{len(results)}/{len(to_score)}] {sys_label} | {pid} -> {scores['overall_score']}/5")

        # Save after every single prompt
        with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

        if i < len(to_score) - 1:
            time.sleep(RATE_LIMIT_SLEEP_S)

    print(f"\nSaved {len(results)} judged rows to {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()