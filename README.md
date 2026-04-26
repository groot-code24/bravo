# Minimal Interpretability Platform

Research-grade mechanistic interpretability framework for discovering, certifying, and reporting minimal causal circuits in neural networks.

The Python core is dependency-free and includes:

- Solver-based circuit discovery with differentiable masks, greedy pruning, beam search, and evolutionary search.
- Formal PAC-style guarantees and certified behavioral/information bounds.
- Worst-case finite-domain robustness verification and Lipschitz-style bounds.
- Completeness metrics, residual decomposition, circuit hierarchy, unknown detection, and meta-reliability scoring.
- Semantic grounding, reasoning trace alignment, long-context analysis, data attribution, and architecture-agnostic computational graphs.
- A static HTML/CSS/JS research UI in `apps/research-ui`.

## Quick Start

```powershell
cd "C:\Users\palma\Documents\New project\mech_interp_lab"
python -m unittest discover -s tests
python examples\run_synthetic_solver.py
```

## Static UI

No React or Next.js is used.

```powershell
cd "C:\Users\palma\Documents\New project\mech_interp_lab\apps\research-ui"
python -m http.server 3000
```

Then open `http://localhost:3000`.

## Optional TransformerLens Adapter

```powershell
python -m pip install -e .[torch]
```

Then use `mip.instrumentation.transformer_lens.TransformerLensAdapter`.
