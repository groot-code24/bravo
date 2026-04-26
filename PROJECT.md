# Project Usage Guide

This project is a certified mechanistic interpretability research framework. It is built to answer:

```text
What is the minimal, causally valid, provably reliable, and complete decomposition
of a model computation, including uncertainty, worst-case guarantees, residuals,
and unknown structure?
```

## Requirements

- Python 3.10 or newer.
- No required Python dependencies for the core package.
- No Node.js, React, or Next.js required for the UI.

## Verify the Project

```powershell
cd "C:\Users\palma\Documents\New project\mech_interp_lab"
python -m unittest discover -s tests
python examples\run_synthetic_solver.py
python -m compileall src tests examples
```

## Install for Imports

```powershell
python -m pip install -e .
```

Without installation, use:

```powershell
$env:PYTHONPATH="src"
python -c "import mip; print(mip.Circuit.empty())"
```

## Run the Synthetic Solver

```powershell
python examples\run_synthetic_solver.py
```

The example runs:

- Differentiable soft-mask discovery.
- Greedy pruning.
- Beam search.
- Completeness scoring.
- Formal guarantee estimation.
- Worst-case finite-domain robustness verification.
- Unknown residual detection.
- Strict 11-section report generation.

## Use the Static UI

The UI is plain HTML, CSS, and JavaScript.

Open directly:

```text
apps/research-ui/index.html
```

Or serve locally:

```powershell
cd "C:\Users\palma\Documents\New project\mech_interp_lab\apps\research-ui"
python -m http.server 3000
```

Then open:

```text
http://localhost:3000
```

## Important Modules

- `mip.solvers`: circuit discovery search and optimization.
- `mip.formal`: PAC-style guarantees and certified bounds.
- `mip.robustness`: worst-case robustness certificates.
- `mip.completeness`: explained and unexplained computation.
- `mip.residual`: iterative residual decomposition.
- `mip.hierarchy`: micro/meso/macro circuit hierarchy.
- `mip.semantic`: concept probes and semantic grounding.
- `mip.trace_alignment`: reasoning step alignment.
- `mip.unknowns`: unexplained computation detection.
- `mip.query`: strict scientific report contract.

## Required Report Sections

Every scientific result should include:

1. Hypothesis
2. Evidence
3. Causal validation
4. Information analysis
5. Completeness score
6. Robustness, including worst-case bound
7. Formal guarantee, including epsilon and delta
8. Residual analysis
9. Confidence
10. Limitations
11. Unknown detection
