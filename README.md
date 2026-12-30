# Voice Agent Latency Benchmark

Artifacts for **“Latency and Quality in Real-Time Voice Agents: A Benchmark of Local OpenVINO and Cloud Streaming.”** This repository contains the frozen 30-prompt benchmark, scripts, figures, and per-prompt result exports used for the manuscript. The submission-ready paper artifacts are pinned at the [`paper-artifacts-v3` release](https://github.com/swaroop-khan/voice-agent-latency-bench/tree/paper-artifacts-v3).

## Contents

- `prompts.json` — the frozen Simple, Moderate, and Complex prompt set.
- `run_step2_openvino.py` — local TinyLlama INT4 CPU streaming and sequential measurements.
- `run_step2_groq.py` — Groq cloud streaming measurements.
- `judge_responses.py` — response-quality scoring with an LLM judge.
- `analyze_and_plot.py`, `plot_tradeoff.py` — summary statistics and figure generation.
- `results/` — manuscript-run measurements and judge scores. These are included so the tables and figures can be regenerated without rerunning inference.
- `figures/` — paper figures.
- `main.tex` — IEEE conference manuscript source.

## Environment

Use Python 3.14 or a compatible Python version supported by the packages below. Install the analysis and Groq packages:

```bash
python -m pip install -r requirements.txt
```

The local inference runner additionally requires OpenVINO GenAI and a compatible local model export. Set `OV_MODEL_PATH` to the model directory. The cloud runner and judge require a Groq API key in `GROQ_API_KEY`; do not put credentials in this repository. The judge model can be selected with `GROQ_JUDGE_MODEL`, and the cloud model with `GROQ_MODEL`.

## Reproduce analysis and figures

From the repository root, with the included result exports:

```bash
python analyze_and_plot.py
python plot_tradeoff.py
```

These commands regenerate the local latency plots and latency-versus-quality plot from `results/`. The figures depend on the archived result CSVs.

To rerun inference, configure OpenVINO GenAI and `OV_MODEL_PATH`, then run:

```bash
python run_step2_openvino.py
python run_step2_groq.py
python judge_responses.py
python analyze_and_plot.py
python plot_tradeoff.py
```

The Groq scripts make API requests and may incur usage or rate-limit charges. Re-running inference can produce different timings and model responses because cloud service behavior and hardware/runtime conditions vary. The paper reports the archived results in `results/`.

## Measurement scope

The benchmark uses fixed simulated STT and TTS stage delays to isolate the LLM and streaming pipeline behavior. It is not an end-to-end acoustic evaluation with live speech recognition and synthesis. See the paper for the experiment setup, metrics, and limitations.
