# Architecture

The platform extends circuit discovery into a certified scientific framework.

## Core Solver

`mip.solvers` discovers minimal circuits with soft masks and combinatorial search.

## Certification

`mip.formal` computes PAC-style guarantees with epsilon, delta, and validity domains. `mip.robustness` computes finite-domain worst-case divergence and Lipschitz-style robustness certificates.

## Completeness

`mip.completeness` measures explained and unexplained behavior. `mip.residual` iteratively decomposes unexplained residual signal into additional circuits.

## Hierarchy and Interpretability

`mip.hierarchy` builds micro/meso/macro circuit structures. `mip.compression` produces symbolic approximations. `mip.semantic` grounds features in concepts.

## Unknown Detection

`mip.unknowns` flags residual or activation regions that remain unexplained.

## UI

The research UI is plain HTML/CSS/JS in `apps/research-ui`. It has no React, Next.js, npm, or build dependency.
