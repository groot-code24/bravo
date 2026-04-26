# How to Run MIP — Step-by-Step Guide
## Mechanistic Interpretability Platform (MIP) for Any Open-Source LLM

---

## Table of Contents
1. [Overview](#overview)
2. [System Requirements](#system-requirements)
3. [Installation](#installation)
4. [Quick Start (GPT-2, CPU)](#quick-start-gpt-2-cpu)
5. [Running on Any Open-Source LLM](#running-on-any-open-source-llm)
6. [Using the Web UI Server](#using-the-web-ui-server)
7. [Available Tasks](#available-tasks)
8. [Available Solvers](#available-solvers)
9. [Understanding the Output](#understanding-the-output)
10. [Running Tests](#running-tests)
11. [Troubleshooting](#troubleshooting)
12. [Supported Model List](#supported-model-list)

---

## Overview

MIP is a **Mechanistic Interpretability Platform** that automatically:
- Discovers the minimal causal circuit responsible for a model behavior
- Runs activation patching / causal tracing across all layers and heads
- Computes faithfulness (logit-diff recovery), direct logit attribution (DLA), and logit lens
- Provides PAC-Hoeffding formal guarantees on circuit quality
- Generates a full research report with robustness certificates
- Serves all results via a FastAPI web UI

---

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Python | 3.10+ | 3.11+ |
| RAM | 8 GB | 16 GB+ |
| GPU VRAM | None (CPU ok for GPT-2) | 16 GB for 7B models |
| Disk | 5 GB | 20 GB (for model weights) |
| CUDA | Optional | 11.8+ or 12.x |

---

## Installation

### Step 1 — Clone or extract the project

```bash
# If you have the zip:
unzip mech_interp_lab_enhanced.zip
cd mech_interp_lab

# Or clone from your repo:
git clone <your-repo-url>
cd mech_interp_lab
```

### Step 2 — Create a virtual environment (strongly recommended)

```bash
python -m venv .venv

# Linux / macOS:
source .venv/bin/activate

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
```

### Step 3 — Install core dependencies

```bash
# Install the MIP package itself (no heavy deps yet)
pip install -e .
```

### Step 4 — Install PyTorch + model dependencies

**CPU only (works for GPT-2 and small models):**
```bash
pip install -e ".[torch]"
```

**CUDA 11.8:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -e ".[torch]"
```

**CUDA 12.x:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[torch]"
```

**Apple Silicon (MPS):**
```bash
pip install torch torchvision
pip install -e ".[torch]"
```

### Step 5 — Verify installation

```bash
python -c "import mip; print('MIP OK')"
python -c "import transformer_lens; print('TransformerLens OK')"
```

---

## Quick Start (GPT-2, CPU)

This runs in ~2–5 minutes on any laptop, no GPU needed.

```bash
python examples/run_llm_analysis.py \
  --model gpt2 \
  --task ioi \
  --n 50 \
  --solver greedy \
  --output my_results
```

Expected output:
```
Loading gpt2 on cpu (float16)...
Loaded. Layers=12, Heads=12, dModel=768
[Step 1/14] Loading model gpt2...
[Step 2/14] Loading task 'ioi'...
...
[Step 14/14] Saving results...
Circuit size: 8 components
Faithfulness: 0.847
Results saved to: my_results/
```

Then open `my_results/report.md` to read the full analysis.

---

## Running on Any Open-Source LLM

### General syntax

```bash
python examples/run_llm_analysis.py \
  --model <HuggingFace_model_id> \
  --task <task_name> \
  --n <n_examples> \
  --solver <solver_name> \
  [--4bit]         # enable 4-bit quantization (saves VRAM) \
  [--sae]          # enable SAE feature analysis \
  --output <output_directory>
```

---

### Llama 3 8B / 70B

```bash
# 8B — requires ~16 GB VRAM (or 8 GB with --4bit)
python examples/run_llm_analysis.py \
  --model meta-llama/Meta-Llama-3-8B \
  --task ioi \
  --n 100 \
  --solver beam \
  --output llama3_results

# 8B with 4-bit quantization (8 GB VRAM)
python examples/run_llm_analysis.py \
  --model meta-llama/Meta-Llama-3-8B \
  --task ioi \
  --n 100 \
  --4bit \
  --solver beam \
  --output llama3_4bit_results

# 70B with 4-bit quantization (requires ~40 GB VRAM)
python examples/run_llm_analysis.py \
  --model meta-llama/Meta-Llama-3-70B \
  --task greater_than \
  --n 200 \
  --4bit \
  --solver greedy \
  --output llama3_70b_results
```

> **Note:** You must have access to Llama 3 on HuggingFace. Run `huggingface-cli login` first.

---

### Mistral 7B

```bash
python examples/run_llm_analysis.py \
  --model mistralai/Mistral-7B-v0.1 \
  --task ioi \
  --n 100 \
  --solver beam \
  --output mistral_results
```

---

### Gemma 2 / 7B / 27B

```bash
# Gemma 2B (CPU-capable, ~5 GB RAM)
python examples/run_llm_analysis.py \
  --model google/gemma-2b \
  --task ioi \
  --n 50 \
  --solver greedy \
  --output gemma2b_results

# Gemma 7B (needs ~14 GB VRAM)
python examples/run_llm_analysis.py \
  --model google/gemma-7b \
  --task ioi \
  --n 100 \
  --solver beam \
  --output gemma7b_results
```

---

### Falcon 7B / 40B

```bash
python examples/run_llm_analysis.py \
  --model tiiuae/falcon-7b \
  --task greater_than \
  --n 100 \
  --solver greedy \
  --output falcon_results
```

---

### Pythia (great for research — many model sizes)

```bash
# Pythia 70M (tiny, CPU, ~5 seconds total)
python examples/run_llm_analysis.py \
  --model EleutherAI/pythia-70m \
  --task ioi \
  --n 50 \
  --solver all \
  --output pythia_70m_results

# Pythia 2.8B
python examples/run_llm_analysis.py \
  --model EleutherAI/pythia-2.8b \
  --task ioi \
  --n 100 \
  --solver beam \
  --output pythia_2.8b_results

# Pythia 12B (requires ~24 GB VRAM)
python examples/run_llm_analysis.py \
  --model EleutherAI/pythia-12b \
  --task ioi \
  --n 100 \
  --4bit \
  --solver greedy \
  --output pythia_12b_results
```

---

### GPT-2 variants

```bash
# gpt2-small (117M) — baseline research model
python examples/run_llm_analysis.py --model gpt2 --task ioi --n 100

# gpt2-medium (345M)
python examples/run_llm_analysis.py --model gpt2-medium --task ioi --n 100

# gpt2-large (774M)
python examples/run_llm_analysis.py --model gpt2-large --task ioi --n 100

# gpt2-xl (1.5B)
python examples/run_llm_analysis.py --model gpt2-xl --task ioi --n 100
```

---

### Using the Python API directly

```python
from mip.pipeline import InterpretabilityPipeline, PipelineConfig

config = PipelineConfig(
    model_name="EleutherAI/pythia-2.8b",
    task_name="ioi",
    n_examples=100,
    ablation_mode="mean",       # "mean" or "zero"
    load_in_4bit=False,
    run_sae=False,
    run_logit_lens=True,
    run_dla=True,
    run_patching=True,
    solver="beam",              # "beam", "greedy", "evolutionary", "all"
    faithfulness_threshold=0.90,
    patching_threshold=0.10,
    output_dir="my_results",
    device="auto",              # "auto", "cpu", "cuda", "mps"
)

pipeline = InterpretabilityPipeline(config)
result = pipeline.run()

print(f"Circuit: {len(result.circuit.nodes)} components")
print(f"Faithfulness: {result.faithfulness.mean_recovery:.3f}")
print(result.report.to_markdown())
```

---

### Custom JSONL dataset

If you want to analyse a custom behavior, create a JSONL file with one example per line:

```jsonl
{"clean_prompt": "The Eiffel Tower is located in", "corrupted_prompt": "The Colosseum is located in", "correct_token": " Paris", "incorrect_token": " Rome", "label": "geography"}
{"clean_prompt": "Python was created by", "corrupted_prompt": "Java was created by", "correct_token": " Guido", "incorrect_token": " James", "label": "facts"}
```

Then run:

```bash
python examples/run_llm_analysis.py \
  --model gpt2 \
  --task custom:path/to/my_dataset.jsonl \
  --n 100 \
  --output custom_results
```

---

## Using the Web UI Server

### Start the server

```bash
# Install server deps if not done yet
pip install fastapi uvicorn jinja2

# Start the server (default port 8000)
python -m mip.server.api --host 0.0.0.0 --port 8000 --output-dir mip_results
```

Or via uvicorn directly:

```bash
uvicorn mip.server.api:app --reload --port 8000
```

### Trigger an analysis via the API

```bash
curl -X POST http://localhost:8000/analyse \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "gpt2",
    "task_name": "ioi",
    "n_examples": 50,
    "solver": "greedy",
    "load_in_4bit": false,
    "run_sae": false
  }'
# Returns: {"run_id": "abc12345", "status": "running"}
```

### Poll for status

```bash
curl http://localhost:8000/status/abc12345
```

### Stream progress

```bash
curl -N http://localhost:8000/stream/abc12345
```

### Fetch results

```bash
curl http://localhost:8000/results/abc12345
```

### Open UI in browser

Navigate to `http://localhost:8000` in your browser after running at least one analysis.

---

## Available Tasks

| Task name | Description | Notes |
|-----------|-------------|-------|
| `ioi` | Indirect Object Identification | Default task; well-studied in GPT-2 literature |
| `greater_than` | Predict year greater than input | Tests numerical reasoning circuits |
| `docstring` | Python docstring completion | Tests syntactic/semantic knowledge |
| `custom:<path>` | Load from JSONL file | Bring your own contrastive pairs |

---

## Available Solvers

| Solver | Speed | Quality | Best for |
|--------|-------|---------|----------|
| `greedy` | Fast | Good | Quick iteration, large models |
| `beam` | Medium | Better | Default; balances speed & quality |
| `evolutionary` | Slow | Best | Research quality; small models |
| `all` | Slow | Best | Compares all solvers, picks smallest circuit |

---

## Understanding the Output

After a run, `output_dir/` contains:

```
my_results/
├── config.json          # Run configuration (model, task, n_examples, runtime)
├── circuit.json         # Circuit nodes and edges (UnitID, layer, head)
├── faithfulness.json    # Logit-diff recovery stats + 95% bootstrap CI
├── patching_heatmap.json# Layer × head activation patching scores
├── logit_lens.json      # Per-layer vocabulary projection data
├── dla.json             # Direct logit attribution per component
└── report.md            # Full 11-section research report
```

### Reading report.md

The report contains 11 sections:

1. **Hypothesis** — The circuit discovered and which components it contains
2. **Evidence** — Faithfulness scores, compression ratio, confidence interval
3. **Causal validation** — Activation patching results; which components are causally important
4. **Information analysis** — DLA: which components push the logit toward the correct answer
5. **Confidence** — Meta-reliability score (composite of faithfulness, completeness, robustness)
6. **Limitations** — Honest caveats about the analysis
7. **Completeness** — What fraction of the model's behavior is explained
8. **Robustness** — Worst-case certified bound on circuit faithfulness
9. **Formal guarantee** — PAC-Hoeffding epsilon/delta bound
10. **Residual analysis** — Unexplained signal in the residual stream
11. **Unknown detection** — Components flagged as surprising / not yet understood

---

## Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all non-GPU tests (fast, ~1 second)
python -m pytest tests/ -v

# Run GPU tests (requires torch + transformer_lens installed)
python -m pytest tests/ -v -k "not TestPipeline"

# Run the full end-to-end smoke test on GPT-2 (slow, ~2 min)
python -m pytest tests/test_project.py::TestPipeline -v -s
```

---

## Troubleshooting

### `ModuleNotFoundError: transformer_lens`
```bash
pip install transformer_lens>=2.0
```

### `CUDA out of memory`
Use `--4bit` for 4-bit quantization, or reduce `--n` to fewer examples:
```bash
python examples/run_llm_analysis.py --model meta-llama/Meta-Llama-3-8B --task ioi --n 30 --4bit
```

### `ValueError: Token string ' Paris' encodes to N tokens`
The `correct_token` or `incorrect_token` for your task maps to multiple subword tokens in the model's vocabulary. Try single short tokens like `" yes"` / `" no"` or single-character answers.

### `RuntimeError: Install optional dependencies`
```bash
pip install -e ".[torch]"
```

### Model not loading on MPS (Apple Silicon)
Add `device="cpu"` as a fallback:
```python
config = PipelineConfig(model_name="gpt2", ..., device="cpu")
```

### `PAC bound requires >= 50 examples`
Increase `--n` to at least 50. The PAC bound is mathematically invalid with fewer examples.

### Server `404 Not Found` on `/`
Make sure `apps/research-ui/index.html` exists relative to your working directory, or start the server from the project root.

---

## Supported Model List

These models are confirmed to work with TransformerLens and MIP:

| Model | Size | Task | VRAM needed |
|-------|------|------|-------------|
| `gpt2` | 117M | ioi, greater_than, docstring | CPU |
| `gpt2-medium` | 345M | ioi, greater_than | CPU |
| `gpt2-large` | 774M | ioi | CPU/4GB |
| `gpt2-xl` | 1.5B | ioi | 4 GB |
| `EleutherAI/pythia-70m` | 70M | ioi | CPU |
| `EleutherAI/pythia-160m` | 160M | ioi | CPU |
| `EleutherAI/pythia-410m` | 410M | ioi | CPU |
| `EleutherAI/pythia-1b` | 1B | ioi | 2 GB |
| `EleutherAI/pythia-2.8b` | 2.8B | ioi | 6 GB |
| `EleutherAI/pythia-6.9b` | 6.9B | ioi | 14 GB |
| `EleutherAI/pythia-12b` | 12B | ioi | 24 GB (or 4-bit) |
| `mistralai/Mistral-7B-v0.1` | 7B | ioi | 14 GB |
| `meta-llama/Meta-Llama-3-8B` | 8B | ioi | 16 GB (or 4-bit) |
| `google/gemma-2b` | 2B | ioi | 5 GB |
| `google/gemma-7b` | 7B | ioi | 14 GB |
| `tiiuae/falcon-7b` | 7B | ioi | 14 GB |

> TransformerLens supports 50+ architectures. Any model listed at
> https://transformerlens.readthedocs.io/models should work.
