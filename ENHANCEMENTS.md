# MIP Enhancements Guide
## What Was Fixed, What Was Added, and How to Extend for Deep Mechanistic Interpretability Research

---

## Table of Contents
1. [Bugs Fixed in This Release](#bugs-fixed-in-this-release)
2. [Architecture Overview](#architecture-overview)
3. [What the Platform Can Analyse Today](#what-the-platform-can-analyse-today)
4. [Enhancement Roadmap for Researchers](#enhancement-roadmap-for-researchers)
   - [Tier 1 — Immediate High-Impact Additions](#tier-1--immediate-high-impact-additions)
   - [Tier 2 — Advanced Interpretability Tools](#tier-2--advanced-interpretability-tools)
   - [Tier 3 — Frontier Research Directions](#tier-3--frontier-research-directions)
5. [How to Add a New Analysis Module](#how-to-add-a-new-analysis-module)
6. [How to Add a New Task](#how-to-add-a-new-task)
7. [How to Add a New Solver](#how-to-add-a-new-solver)
8. [Key Concepts for Learning LLM Internals](#key-concepts-for-learning-llm-internals)
9. [Recommended Research Papers](#recommended-research-papers)

---

## Bugs Fixed in This Release

### Bug 1 — Dead code: unused `wildcard_fn` variable
**File:** `src/mip/backend/model_backend.py` line 215  
**Problem:** `wildcard_fn = make_cache_hook` was assigned but never used anywhere. This was leftover from an earlier design where a catch-all caching hook was planned.  
**Fix:** Removed the dead assignment. The hook cache is already populated correctly by individual `make_cache_hook` closures above it.

---

### Bug 2 — SAE enabled by default in CLI (incorrect flag logic)
**File:** `examples/run_llm_analysis.py` line 39  
**Problem:** The argument was `--no-sae` (opt-out), so SAE analysis ran by **default**. SAE analysis requires pre-trained SAE weight files which almost never exist for user models, causing silent failures on every run.  
```python
# BEFORE (broken): SAE was ON unless --no-sae was passed
parser.add_argument("--no-sae", action="store_true")
run_sae=not args.no_sae   # True by default → fails silently
```
**Fix:** Changed to `--sae` (opt-in). SAE now only runs when explicitly requested.
```python
# AFTER (fixed): SAE is OFF unless --sae is passed
parser.add_argument("--sae", action="store_true")
run_sae=args.sae   # False by default → safe
```

---

### Bug 3 — Mean ablation silently fell back to zero ablation (critical correctness bug)
**Files:** `src/mip/backend/ablation_evaluator.py`, `src/mip/pipeline.py`  
**Problem:** This was the most significant correctness bug. When `ablation_mode="mean"` was selected:
1. `_ensure_mean_cache()` correctly computed mean activations over reference prompts
2. But `build_masks()` always returned `{unit: 0.0}` for out-of-circuit units — **completely ignoring the mean cache**
3. The pipeline then called `backend.get_logit_diff(..., masks=circuit_masks)` which **zeroed** the ablated components

Result: every analysis labelled `ablation_mode="mean"` was silently running **zero ablation** instead. This affects the faithfulness score, circuit discovery, and robustness bounds — they were all computed with the wrong ablation baseline.

**Fix — three-part:**

**Part A** — Added `build_interventions()` to `AblationEvaluator` that creates proper `Intervention` objects wrapping the cached mean tensors:
```python
def build_interventions(self, circuit, all_units):
    """Replace ablated units with their mean activation over reference prompts."""
    interventions = {}
    for unit in all_units:
        if unit in circuit.nodes:
            continue  # keep circuit units untouched
        hook_name = f"blocks.{unit.layer}.attn.hook_z"  # or mlp
        mean_tensor = self._mean_cache.get(hook_name)
        interventions[unit] = Intervention(unit=unit, value=make_mean_fn(mean_tensor, ...))
    return interventions
```

**Part B** — Fixed `AblationEvaluator.__call__()` to route through `build_interventions` when `ablation_mode="mean"` and `build_masks` when `ablation_mode="zero"`.

**Part C** — Fixed `pipeline.py` faithfulness and robustness sections to call `evaluator(circuit)` (which respects ablation_mode) instead of directly calling `build_masks` + `backend.get_logit_diff`.

---

### Bug 4 — Missing pytest asyncio configuration
**File:** `pyproject.toml`  
**Problem:** `pytest-asyncio>=0.23` was listed as a dev dependency but no `[tool.pytest.ini_options]` block existed. Running async test functions would error with `PytestUnraisableExceptionWarning` or fail to collect.  
**Fix:** Added:
```toml
[tool.pytest.ini_options]
asyncio_mode = "auto"
filterwarnings = ["ignore::UserWarning", "ignore::DeprecationWarning"]
```

---

### Bug 5 — Unused `import warnings` inside `pipeline.run()`
**File:** `src/mip/pipeline.py`  
**Problem:** `import warnings` was placed inline inside `run()` before a `try/except` block but `warnings` was never called inside that block. The import was harmless but misleading.  
**Fix:** Removed the dead import.

---

### Bug 6 — `pipeline.py` robustness section bypassed ablation_mode
**File:** `src/mip/pipeline.py`  
**Problem:** The `circ_fn` closure used in robustness verification always called `build_masks()` (zero ablation) regardless of `cfg.ablation_mode`, inconsistent with how faithfulness was measured.  
**Fix:** `circ_fn` now uses `build_interventions()` when `ablation_mode="mean"` so the robustness bounds are computed with the same ablation strategy as faithfulness.

---

## Architecture Overview

```
mech_interp_lab/
├── src/mip/
│   ├── pipeline.py              ← Orchestrates all 14 steps
│   ├── backend/
│   │   ├── model_backend.py     ← TransformerLens wrapper (run, mask, intervene)
│   │   └── ablation_evaluator.py← Zero/mean ablation; circuit evaluation
│   ├── patching/
│   │   └── activation_patch.py  ← Causal tracing (activation patching)
│   ├── features/
│   │   ├── logit_lens.py        ← Per-layer vocabulary projections
│   │   ├── direct_logit_attribution.py ← DLA: which heads push correct token
│   │   └── sparse_autoencoder.py← SAE feature decomposition
│   ├── solvers/
│   │   ├── search.py            ← Greedy, Beam, Evolutionary circuit search
│   │   └── differentiable.py    ← Soft-mask gradient-based optimization
│   ├── metrics/
│   │   └── llm_metrics.py       ← Faithfulness, KL divergence
│   ├── completeness/metrics.py  ← Explained fraction of model behavior
│   ├── formal/guarantees.py     ← PAC-Hoeffding bounds
│   ├── robustness/certificates.py← Worst-case circuit robustness
│   ├── tasks/
│   │   ├── task.py              ← IOI, GreaterThan, custom JSONL
│   │   └── dataset_loader.py    ← Caching task loader
│   ├── server/api.py            ← FastAPI + SSE streaming server
│   └── query/report.py          ← 11-section research report generator
└── apps/research-ui/            ← Browser UI (HTML/CSS/JS)
```

---

## What the Platform Can Analyse Today

| Capability | Status | Notes |
|-----------|--------|-------|
| Activation patching (causal trace) | ✅ Full | All heads + MLPs, normalized scores |
| Logit lens (per-layer vocab projection) | ✅ Full | Entropy, target token rank per layer |
| Direct logit attribution (DLA) | ✅ Full | Component-level logit contributions |
| Zero ablation | ✅ Full | Set components to zero |
| Mean ablation | ✅ Fixed | Replace with reference-distribution mean |
| Greedy circuit search | ✅ Full | Prune-by-one greedy |
| Beam search | ✅ Full | Width-5 beam, configurable |
| Evolutionary search | ✅ Full | Population-based, 10 generations |
| Faithfulness (logit-diff) | ✅ Full | With 95% bootstrap CI |
| PAC-Hoeffding guarantee | ✅ Full | Requires ≥50 examples |
| Robustness certificate | ✅ Full | Worst-case finite-domain bound |
| SAE feature analysis | ⚠️ Partial | Requires pre-trained SAE weights |
| KL divergence metric | ✅ Full | For distribution-level faithfulness |
| Research report (11 sections) | ✅ Full | Markdown output |
| Web UI | ✅ Full | FastAPI + SSE streaming |
| Multi-model comparison | ❌ Not yet | See Tier 1 |
| Attention pattern visualization | ❌ Not yet | See Tier 1 |
| Head composition analysis | ❌ Not yet | See Tier 2 |
| Superposition / polysemanticity | ❌ Not yet | See Tier 2 |
| Cross-layer attribution graphs | ❌ Not yet | See Tier 2 |

---

## Enhancement Roadmap for Researchers

---

### Tier 1 — Immediate High-Impact Additions

These can be added in 1–3 days each and significantly increase research utility.

---

#### 1.1 Attention Pattern Visualizer

**Why it matters:** Attention patterns show *where* each head is looking. Combined with DLA, you can determine both *what* a head does and *which positions* it attends to.

**How to implement:**

Create `src/mip/features/attention_patterns.py`:

```python
from dataclasses import dataclass
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import torch
    from mip.backend.model_backend import TransformerBackend

@dataclass
class AttentionPattern:
    layer: int
    head: int
    pattern: list[list[float]]   # [seq_len, seq_len] attention weights
    tokens: list[str]            # decoded token strings

@dataclass
class AttentionAnalysis:
    patterns: list[AttentionPattern]
    prompt: str

class AttentionPatternExtractor:
    def __init__(self, backend: "TransformerBackend") -> None:
        self.backend = backend

    def extract(self, prompt: str) -> AttentionAnalysis:
        import torch
        token_ids = self.backend.tokenize(prompt).unsqueeze(0)
        tokens = self.backend.decode(token_ids.squeeze(0))

        with torch.no_grad():
            _, cache = self.backend.model.run_with_cache(token_ids)

        patterns = []
        cfg = self.backend.model.cfg
        for layer in range(cfg.n_layers):
            # hook_pattern shape: [batch, n_heads, seq, seq]
            attn = cache[f"blocks.{layer}.attn.hook_pattern"]
            for head in range(cfg.n_heads):
                p = attn[0, head].cpu().tolist()
                patterns.append(AttentionPattern(layer, head, p, tokens))

        return AttentionAnalysis(patterns=patterns, prompt=prompt)

    def to_heatmap_data(self, analysis: AttentionAnalysis) -> dict:
        """Return JSON-ready data for the UI attention visualizer."""
        return {
            "tokens": analysis.patterns[0].tokens if analysis.patterns else [],
            "patterns": [
                {"layer": p.layer, "head": p.head, "values": p.pattern}
                for p in analysis.patterns
            ]
        }
```

Add to pipeline step 7.5, save to `attention.json`, add API endpoint `/attention/{run_id}`.

---

#### 1.2 Multi-Model Comparison Pipeline

**Why it matters:** Researchers constantly compare circuits across model sizes (GPT-2 small vs large), model families (GPT-2 vs Pythia), and training checkpoints (Pythia step-1000 vs step-143000).

**How to implement:**

Create `src/mip/comparison/multi_model.py`:

```python
from dataclasses import dataclass
from mip.pipeline import InterpretabilityPipeline, PipelineConfig, PipelineResult

@dataclass
class ComparisonResult:
    results: dict[str, PipelineResult]     # model_name → result
    circuit_overlap: dict[tuple, float]    # (model_a, model_b) → Jaccard similarity
    faithfulness_diff: dict[tuple, float]  # (model_a, model_b) → Δfaithfulness

    def jaccard_similarity(self, a: str, b: str) -> float:
        nodes_a = set(str(u) for u in self.results[a].circuit.nodes)
        nodes_b = set(str(u) for u in self.results[b].circuit.nodes)
        if not nodes_a and not nodes_b:
            return 1.0
        return len(nodes_a & nodes_b) / len(nodes_a | nodes_b)

class MultiModelComparison:
    def __init__(self, model_names: list[str], task_name: str, n_examples: int = 100):
        self.model_names = model_names
        self.task_name = task_name
        self.n_examples = n_examples

    def run(self) -> ComparisonResult:
        results = {}
        for model in self.model_names:
            config = PipelineConfig(
                model_name=model,
                task_name=self.task_name,
                n_examples=self.n_examples,
                solver="greedy",
            )
            results[model] = InterpretabilityPipeline(config).run()
        
        comparison = ComparisonResult(results=results, circuit_overlap={}, faithfulness_diff={})
        for i, a in enumerate(self.model_names):
            for b in self.model_names[i+1:]:
                comparison.circuit_overlap[(a, b)] = comparison.jaccard_similarity(a, b)
                fa = results[a].faithfulness.mean_recovery
                fb = results[b].faithfulness.mean_recovery
                comparison.faithfulness_diff[(a, b)] = abs(fa - fb)
        return comparison
```

---

#### 1.3 Training Checkpoint Analysis (Mechanistic Developmental Interpretability)

**Why it matters:** Pythia provides 154 checkpoints (step 0 to 143000). Analysing how circuits form during training is one of the most important open research questions.

**How to implement:**

```python
# In examples/checkpoint_analysis.py
from transformer_lens import HookedTransformer
from mip.backend.model_backend import TransformerBackend
from mip.pipeline import InterpretabilityPipeline, PipelineConfig

PYTHIA_CHECKPOINTS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000,
                       2000, 4000, 8000, 16000, 32000, 64000, 143000]

results_by_step = {}
for step in PYTHIA_CHECKPOINTS:
    model = HookedTransformer.from_pretrained(
        "EleutherAI/pythia-70m",
        checkpoint_value=step,
    )
    backend = TransformerBackend(model, model.tokenizer)
    config = PipelineConfig(
        model_name=f"pythia-70m-step{step}",
        task_name="ioi",
        n_examples=50,
        solver="greedy",
        output_dir=f"checkpoint_results/step_{step:06d}",
    )
    # Inject custom backend
    # (Add a PipelineConfig.backend field or subclass InterpretabilityPipeline)
    results_by_step[step] = run_with_backend(backend, config)
```

---

#### 1.4 Residual Stream Decomposition Visualizer

**Why it matters:** The residual stream is the "information highway" of a transformer. Decomposing it shows how information accumulates layer by layer.

**How to implement:** Extend `src/mip/residual/decomposition.py`:

```python
def decompose_residual_stream(backend, prompt: str) -> dict:
    """
    Decompose final logit into contributions from each layer's residual stream.
    Returns:
        {
          "layers": [0, 1, ..., N],
          "embed_contrib": float,
          "attn_contribs": [float per layer],
          "mlp_contribs": [float per layer],
          "tokens": [str]
        }
    """
    import torch
    token_ids = backend.tokenize(prompt).unsqueeze(0)
    with torch.no_grad():
        _, cache = backend.model.run_with_cache(token_ids)

    W_U = backend.model.W_U   # unembed matrix [d_model, vocab]
    # Project each component's output through the unembedding
    # to get direct logit contributions
    ...
```

---

### Tier 2 — Advanced Interpretability Tools

These require 1–2 weeks each but unlock deeper research capabilities.

---

#### 2.1 Head Composition Analysis (Q, K, V Circuit Decomposition)

**Why it matters:** "Induction heads" write to the residual stream in a way that later heads read from. Understanding Q-K-V composition reveals *how* information flows between heads — the core of circuit-level understanding.

**What to build:** `src/mip/features/head_composition.py`

- Compute **QK composition score**: how much does head B's query attend to what head A wrote?
- Compute **OV composition score**: how much does head A's output affect head B's value computation?
- Build a **composition graph**: nodes = attention heads, edges = composition scores
- This reveals "virtual heads" — chains of heads that act as a single logical operation

```python
class HeadCompositionAnalyzer:
    """
    Implements the QK and OV composition scores from:
    'A Mathematical Framework for Transformer Circuits' (Elhage et al. 2021)
    """
    def qk_composition_score(self, layer_a: int, head_a: int,
                              layer_b: int, head_b: int) -> float:
        """
        Score = ||W_OV^{a} W_QK^{b}||_F / (||W_OV^{a}||_F * ||W_QK^{b}||_F)
        High score means head B's queries are aligned with head A's outputs.
        """
        W_OV_a = self._get_W_OV(layer_a, head_a)   # [d_model, d_model]
        W_QK_b = self._get_W_QK(layer_b, head_b)   # [d_model, d_model]
        composed = W_OV_a @ W_QK_b
        return float(composed.norm(p='fro') / (W_OV_a.norm(p='fro') * W_QK_b.norm(p='fro')))
```

---

#### 2.2 Superposition & Polysemanticity Detector

**Why it matters:** Anthropic's "Toy Models of Superposition" showed that a single neuron can represent multiple unrelated features simultaneously. Detecting and measuring superposition is critical for understanding why circuits are hard to find.

**What to build:** `src/mip/features/superposition.py`

- **Neuron polysemanticity score**: for each MLP neuron, measure how many distinct semantic concepts activate it (using k-means clustering over activating examples)
- **Feature geometry**: project neuron weights into 2D (PCA/UMAP) and check for the polytope structures predicted by superposition theory
- **Dead neuron detection**: neurons that never activate on the reference corpus

```python
class SuperpositionAnalyzer:
    def polysemanticity_score(self, layer: int, neuron_idx: int,
                               activating_examples: list[str]) -> float:
        """
        Returns a score in [0, 1].
        0 = monosemantic (one concept).
        1 = maximally polysemantic (many unrelated concepts).
        Uses activation clustering to estimate the number of distinct concepts.
        """
        ...

    def detect_dead_neurons(self, layer: int,
                             reference_prompts: list[str]) -> list[int]:
        """Return indices of neurons with zero activation on all reference prompts."""
        ...
```

---

#### 2.3 Token-Level Attribution Heatmap

**Why it matters:** Researchers need to know not just *which components* are important but *which input tokens* those components are attending to and using. This links circuit discovery to token-level interpretations.

**What to build:** `src/mip/features/token_attribution.py`

- **Integrated Gradients** for each token's contribution to the final logit
- **Attention × gradient** attribution (combines attention patterns with gradient magnitudes)
- **Per-token causal importance**: run activation patching per source token position (not just per component)

```python
class TokenAttributor:
    def integrated_gradients(self, prompt: str, target_token: str,
                              n_steps: int = 50) -> list[tuple[str, float]]:
        """
        Returns [(token_string, attribution_score)] for each input token.
        Attribution is the integral of gradients from baseline to input.
        """
        ...

    def attention_attribution(self, prompt: str,
                               layer: int, head: int) -> list[tuple[str, float]]:
        """
        For a specific head, return per-source-token contribution
        weighted by attention × value magnitude.
        """
        ...
```

---

#### 2.4 Automated Feature Description (LLM-as-Critic)

**Why it matters:** Once you discover a circuit, you need to understand what each component *semantically does*. Current approaches require manual inspection of activating examples. Automating this with an LLM-as-critic loop saves enormous researcher time.

**What to build:** `src/mip/semantic/auto_describe.py`

```python
class AutoFeatureDescriber:
    """
    Uses an LLM to generate natural-language descriptions of what a circuit
    component does based on its top activating examples.
    """
    def describe_head(self, layer: int, head: int,
                      top_activating_examples: list[str]) -> str:
        """
        Prompt an LLM: 'Here are the contexts where attention head L{layer}H{head}
        is most active. What pattern does this head appear to detect?'
        Returns a natural-language description like 'induction head' or
        'subject-verb agreement head'.
        """
        ...

    def label_circuit(self, circuit, activating_examples_per_unit: dict) -> dict:
        """Label every circuit component with an auto-generated description."""
        ...
```

---

#### 2.5 Causal Mediation Analysis (Path Patching)

**Why it matters:** Standard activation patching patches a single component. **Path patching** patches a *specific directed path* between two components — it can distinguish between a head that is important *directly* vs one that is only important as an intermediate step.

**What to build:** `src/mip/patching/path_patch.py`

```python
class PathPatcher:
    """
    Implements path patching from:
    'Interpretability in the Wild' (Wang et al. 2022)

    Patches only the signal flowing along a specific edge (source → target)
    in the residual stream graph, while freezing all other paths.
    """
    def patch_path(self,
                   source: UnitID,
                   target: UnitID,
                   clean_example: TaskExample,
                   corrupted_example: TaskExample) -> float:
        """
        Returns the normalized logit-diff change attributable specifically
        to the source → target path, not to either component alone.
        """
        ...
```

---

### Tier 3 — Frontier Research Directions

These are month-scale projects aligned with open research questions in the field.

---

#### 3.1 Universal Circuit Discovery Across Model Families

**Research question:** Are the circuits for IOI, Greater-Than, and factual recall *the same structure* across GPT-2, Pythia, Llama, and Mistral? Or does each family implement them differently?

**How to build:**
- Run the full pipeline on the same task for 5+ model families
- Compute circuit similarity: Jaccard (node overlap), structural isomorphism (edge pattern), functional equivalence (same DLA profile)
- Build a **circuit phylogeny tree** showing which families share circuit structures

---

#### 3.2 Mechanistic Anomaly Detection (Model Editing Safety)

**Research question:** Can we detect when a model has been fine-tuned, backdoored, or RLHF'd by looking at changes to its circuits?

**How to build:**
- Run the pipeline on a base model and its fine-tuned version
- Compute **circuit divergence**: which components changed most?
- Flag components whose DLA scores changed by >X standard deviations
- This is directly applicable to AI safety / model auditing

---

#### 3.3 Cross-Layer Virtual Attention Head Finder

**Research question:** Are there "virtual heads" — combinations of real heads across different layers that together implement a higher-order operation?

**How to build:**
- Extend `HeadCompositionAnalyzer` (Tier 2.1) to find chains: Head A (layer 3) → Head B (layer 7) → Head C (layer 11)
- Use beam search over the composition graph
- Validate by ablating the full chain and measuring faithfulness drop

---

#### 3.4 Formal Circuit Verification with Z3 / SMT Solvers

**Research question:** Can we formally prove that a circuit is *complete* and *minimal* (not just empirically estimate it)?

**How to build:**
- Encode the transformer's linear layers as SMT constraints
- Use Z3 to check: does any proper sub-circuit achieve the same logit difference?
- Extend `src/mip/formal/guarantees.py` with Z3-based completeness certificates

---

#### 3.5 Mechanistic Data Attribution

**Research question:** Which training examples caused a particular circuit component to develop the behavior it has?

**How to build:** Extend `src/mip/data_attribution/influence.py`

- Compute influence functions: which training examples most influenced each circuit head's weights?
- This connects mechanistic interpretability (what the circuit does) to training data interpretability (why it learned to do it)
- Implementation: use `kronfluence` or `trak` for scalable influence estimation

---

## How to Add a New Analysis Module

Follow this pattern to add any new analysis:

### Step 1: Create the module

```
src/mip/features/my_analysis.py
```

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mip.backend.model_backend import TransformerBackend

@dataclass
class MyAnalysisResult:
    # Store your results here
    score: float

    def to_dict(self) -> dict:
        """Required for JSON serialization in pipeline."""
        return {"score": self.score}

    def to_chart_data(self) -> dict:
        """Required for UI rendering."""
        return {"values": [self.score]}

class MyAnalyzer:
    def __init__(self, backend: "TransformerBackend") -> None:
        self.backend = backend

    def analyse(self, prompt: str, target_token: str) -> MyAnalysisResult:
        # Your analysis logic here
        return MyAnalysisResult(score=0.0)
```

### Step 2: Add a config flag to PipelineConfig

```python
# In src/mip/pipeline.py, PipelineConfig class:
run_my_analysis: bool = True
```

### Step 3: Add a pipeline step

```python
# In InterpretabilityPipeline.run(), after step 8:
my_result = None
if cfg.run_my_analysis:
    print("[Step 8.5/14] Running my analysis...")
    from mip.features.my_analysis import MyAnalyzer
    my_result = MyAnalyzer(backend).analyse(
        task.examples[0].clean_prompt,
        task.examples[0].correct_token
    )
```

### Step 4: Save the result

```python
# In PipelineResult.save():
if self.my_result is not None:
    (out / "my_analysis.json").write_text(_safe_json(self.my_result.to_dict()))
```

### Step 5: Add an API endpoint

```python
# In src/mip/server/api.py, get_results():
for fname in ["circuit", "faithfulness", "patching_heatmap",
              "logit_lens", "dla", "my_analysis", "config"]:
    ...
```

---

## How to Add a New Task

```python
# In src/mip/tasks/task.py
@classmethod
def from_subject_verb_agreement(cls, n: int = 100) -> "Task":
    """
    Test: 'The keys to the cabinet [is/are] ...'
    Clean: plural subject -> correct verb is 'are'
    Corrupted: singular subject -> model expects 'is'
    """
    rng = random.Random(5)
    subjects_plural = ["keys", "bags", "books", "people", "results"]
    subjects_singular = ["key", "bag", "book", "person", "result"]
    nouns = ["cabinet", "box", "drawer", "shelf", "table"]
    
    examples = []
    for _ in range(n):
        plural = rng.choice(subjects_plural)
        singular = rng.choice(subjects_singular)
        noun = rng.choice(nouns)
        clean = f"The {plural} to the {noun}"
        corrupted = f"The {singular} to the {noun}"
        examples.append(TaskExample(
            clean_prompt=clean,
            corrupted_prompt=corrupted,
            correct_token=" are",
            incorrect_token=" is",
            label=f"{plural}/{singular}",
        ))
    return cls(
        name="subject_verb_agreement",
        description="Subject-verb number agreement task.",
        examples=examples,
        reference_prompts=[f"The {s} on the table" for s in subjects_plural * 10],
    )
```

Then register in `src/mip/tasks/dataset_loader.py`:
```python
elif task_name == "sva":
    task = Task.from_subject_verb_agreement(n)
```

---

## How to Add a New Solver

```python
# In src/mip/solvers/search.py
class SimulatedAnnealingSearch:
    """
    Simulated annealing circuit search.
    Explores non-monotone paths through circuit space that greedy/beam miss.
    """
    def __init__(self, evaluator, reference_behavior, objective,
                 temperature_start=1.0, temperature_end=0.01, cooling=0.95):
        self.evaluator = evaluator
        self.reference_behavior = reference_behavior
        self.objective = objective
        self.T = temperature_start
        self.T_end = temperature_end
        self.cooling = cooling

    @classmethod
    def for_llm(cls, backend, task, ablation_mode="mean", **kwargs):
        from mip.backend.ablation_evaluator import AblationEvaluator
        evaluator = AblationEvaluator(backend, task, ablation_mode)
        evaluator._ensure_mean_cache()
        instance = cls(lambda c: evaluator(c), [1.0], None, **kwargs)
        instance._ablation_evaluator = evaluator
        return instance

    def run(self, initial: Circuit) -> SearchResult:
        import random, math
        current = initial
        best = current
        T = self.T
        while T > self.T_end:
            # Randomly add or remove a node
            candidate = self._perturb(current)
            delta = self._score(candidate) - self._score(current)
            if delta < 0 or random.random() < math.exp(-delta / T):
                current = candidate
            if self._score(current) < self._score(best):
                best = current
            T *= self.cooling
        return SearchResult(best, self._evaluate(best), [])
```

Register in `pipeline.py` under `elif cfg.solver == "annealing":`.

---

## Key Concepts for Learning LLM Internals

| Concept | What it reveals | MIP module |
|---------|----------------|------------|
| **Residual stream** | The "working memory" between layers; each layer adds to it | `residual/decomposition.py` |
| **Attention head** | Reads from earlier positions; writes a weighted sum to residual stream | `patching/activation_patch.py` |
| **MLP layer** | Non-linear "memory lookup"; stores factual knowledge | `patching/activation_patch.py` |
| **Logit lens** | Project the residual stream at each layer to see what the model "thinks" so far | `features/logit_lens.py` |
| **Direct logit attribution** | Decompose the final prediction into per-component contributions | `features/direct_logit_attribution.py` |
| **Activation patching** | Measure a component's causal importance by swapping in clean/corrupt activations | `patching/activation_patch.py` |
| **Mean ablation** | Remove a component by replacing it with its average over reference corpus | `backend/ablation_evaluator.py` |
| **Induction head** | L[n].head[k] attends to [prev token] → [token that followed it]; implements in-context learning | Add HeadCompositionAnalyzer |
| **OV circuit** | Output (O) × Value (V) matrix: what a head *writes* to the residual stream | Add HeadCompositionAnalyzer |
| **QK circuit** | Query (Q) × Key (K): what a head *attends to* | Add HeadCompositionAnalyzer |
| **Superposition** | One neuron represents multiple features simultaneously | Add SuperpositionAnalyzer |
| **Sparse autoencoder** | Learns a large overcomplete basis to separate superposed features | `features/sparse_autoencoder.py` |
| **PAC bound** | Formal guarantee: with probability ≥ 1-δ, circuit error ≤ ε | `formal/guarantees.py` |

---

## Recommended Research Papers

### Foundational
- **"A Mathematical Framework for Transformer Circuits"** — Elhage et al. (2021) — Introduces OV/QK circuits, induction heads, virtual attention heads
- **"Interpretability in the Wild: a Circuit for Indirect Object Identification"** — Wang et al. (2022) — The IOI task in this codebase; defines path patching
- **"In-context Learning and Induction Heads"** — Olsson et al. (2022) — How induction heads form during training

### Features & Superposition
- **"Toy Models of Superposition"** — Elhage et al. (2022) — Why neurons are polysemantic and what to do about it
- **"Towards Monosemanticity: Decomposing Language Models With Dictionary Learning"** — Bricken et al. (2023) — How SAEs decompose superposed features
- **"Scaling and evaluating sparse autoencoders"** — Gao et al. (2024) — How to train high-quality SAEs

### Methods
- **"Activation Patching in Transformers"** — Meng et al. (2022, ROME) — How causal tracing isolates factual storage
- **"Attribution Patching: Activation Patching At Industrial Scale"** — Kram et al. (2023) — How to do fast approximate patching with gradients
- **"Neuron2Graph"** — Conmy et al. (2023) — Automated circuit discovery at scale

### Applied Research
- **"Successor Heads: Recurring, Interpretable Attention Heads In The Wild"** — Gould et al. (2023) — Finding universal heads across models
- **"Universal and Transferable Adversarial Attacks on Aligned Language Models"** — Zou et al. (2023) — Safety applications of circuits

### Tools
- **TransformerLens** (Neel Nanda) — The backbone of this platform: https://github.com/neelnanda-io/TransformerLens
- **SAELens** (Joseph Bloom) — Pre-trained SAEs for GPT-2 and Gemma: https://github.com/jbloomAus/SAELens
- **CircuitsVis** — Interactive attention / logit lens visualizer: https://github.com/alan-cooney/CircuitsVis
