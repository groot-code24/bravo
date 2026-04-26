# Certified Framework Notes

The framework treats unexplained computation as a first-class output.

## Guarantee

The PAC bound uses:

```text
epsilon = empirical_error + (b - a) * sqrt(log(1 / delta) / (2n))
```

This is valid only under the stated bounded-loss and distribution assumptions.

## Robustness

Finite-domain robustness is verified by exhaustive evaluation over the specified domain.

## Completeness

Completeness is:

```text
1 - residual_energy / total_model_energy
```

## Static UI

Use `apps/research-ui/index.html` directly or serve with `python -m http.server`.
