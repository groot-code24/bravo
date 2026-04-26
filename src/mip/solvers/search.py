from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Sequence

from mip.core.circuit import Circuit
from mip.core.objective import MinimalCircuitObjective, ObjectiveResult
from mip.core.types import UnitID

CircuitEvaluator = Callable[[Circuit], Sequence[float]]


@dataclass(frozen=True)
class SearchResult:
    circuit: Circuit
    objective: ObjectiveResult
    trace: list[tuple[str, float, int]]


class GreedyPruner:
    def __init__(self, evaluator: CircuitEvaluator, reference_behavior: Sequence[float], objective: MinimalCircuitObjective | None = None) -> None:
        self.evaluator = evaluator
        self.reference_behavior = reference_behavior
        self.objective = objective or MinimalCircuitObjective()

    @classmethod
    def for_llm(
        cls,
        backend: object,
        task: object,
        ablation_mode: str = "mean",
        **solver_kwargs: object,
    ) -> "GreedyPruner":
        from mip.backend.ablation_evaluator import AblationEvaluator

        evaluator = AblationEvaluator(backend, task, ablation_mode)
        evaluator._ensure_mean_cache()
        circuit_evaluator = lambda c: evaluator(c)
        reference_behavior = [1.0]
        instance = cls(
            evaluator=circuit_evaluator,
            reference_behavior=reference_behavior,
            **solver_kwargs,
        )
        instance._ablation_evaluator = evaluator
        return instance

    def run(self, initial: Circuit) -> SearchResult:
        current = initial
        best = self._evaluate(current)
        trace = [("initial", best.score, len(current.nodes))]
        improved = True
        while improved:
            improved = False
            for node in sorted(current.nodes):
                candidate = current.without_node(node)
                result = self._evaluate(candidate)
                if result.feasible and result.score <= best.score:
                    current, best, improved = candidate, result, True
                    trace.append(("prune", best.score, len(current.nodes)))
                    break
        return SearchResult(current, best, trace)

    def solve_with_restarts(
        self,
        all_units: tuple[UnitID, ...],
        epsilon: float,
        n_restarts: int = 5,
        seed: int = 42,
    ) -> SearchResult:
        rng = random.Random(seed)
        best_result: SearchResult | None = None
        for restart in range(n_restarts):
            units_list = list(all_units)
            rng.shuffle(units_list)
            initial = Circuit.from_nodes(units_list)
            result = self.run(initial)
            if best_result is None:
                best_result = result
            else:
                curr_nodes = len(best_result.circuit.nodes)
                new_nodes = len(result.circuit.nodes)
                if result.objective.feasible and (
                    not best_result.objective.feasible or new_nodes < curr_nodes
                ):
                    best_result = result
        return best_result or self.run(Circuit.from_nodes(all_units))

    def _evaluate(self, circuit: Circuit) -> ObjectiveResult:
        divergence = self.objective.behavioral_divergence(self.reference_behavior, self.evaluator(circuit))
        return self.objective.score(circuit, divergence)


class BeamSearch:
    def __init__(
        self,
        units: Sequence[UnitID],
        evaluator: CircuitEvaluator,
        reference_behavior: Sequence[float],
        objective: MinimalCircuitObjective | None = None,
        beam_width: int = 8,
    ) -> None:
        self.units = tuple(units)
        self.evaluator = evaluator
        self.reference_behavior = reference_behavior
        self.objective = objective or MinimalCircuitObjective()
        self.beam_width = beam_width

    @classmethod
    def for_llm(
        cls,
        backend: object,
        task: object,
        ablation_mode: str = "mean",
        **solver_kwargs: object,
    ) -> "BeamSearch":
        from mip.backend.ablation_evaluator import AblationEvaluator

        evaluator = AblationEvaluator(backend, task, ablation_mode)
        evaluator._ensure_mean_cache()
        circuit_evaluator = lambda c: evaluator(c)
        all_units = backend.units
        instance = cls(
            units=all_units,
            evaluator=circuit_evaluator,
            reference_behavior=[1.0],
            **solver_kwargs,
        )
        instance._ablation_evaluator = evaluator
        return instance

    def run(self, max_size: int | None = None) -> SearchResult:
        beam = [Circuit.empty()]
        seen = {beam[0].canonical_key()}
        best = self._result(beam[0], "start")
        for _ in range(max_size or len(self.units)):
            expanded = []
            for circuit in beam:
                for unit in self.units:
                    if unit not in circuit.nodes:
                        candidate = circuit.with_node(unit)
                        if candidate.canonical_key() not in seen:
                            seen.add(candidate.canonical_key())
                            expanded.append(candidate)
            ranked = sorted((self._result(c, "beam") for c in expanded), key=lambda item: item.objective.score)
            if not ranked:
                break
            feasible = [item for item in ranked if item.objective.feasible]
            if feasible:
                return min(feasible, key=lambda item: (len(item.circuit.nodes), item.objective.score))
            best = min([best, ranked[0]], key=lambda item: item.objective.score)
            beam = [item.circuit for item in ranked[: self.beam_width]]
        return best

    def _result(self, circuit: Circuit, label: str) -> SearchResult:
        divergence = self.objective.behavioral_divergence(self.reference_behavior, self.evaluator(circuit))
        result = self.objective.score(circuit, divergence)
        return SearchResult(circuit, result, [(label, result.score, len(circuit.nodes))])


class EvolutionarySearch:
    def __init__(self, units: Sequence[UnitID], evaluator: CircuitEvaluator, reference_behavior: Sequence[float], objective: MinimalCircuitObjective | None = None, seed: int = 0) -> None:
        self.units = tuple(units)
        self.evaluator = evaluator
        self.reference_behavior = reference_behavior
        self.objective = objective or MinimalCircuitObjective()
        self.random = random.Random(seed)

    @classmethod
    def for_llm(
        cls,
        backend: object,
        task: object,
        ablation_mode: str = "mean",
        **solver_kwargs: object,
    ) -> "EvolutionarySearch":
        from mip.backend.ablation_evaluator import AblationEvaluator

        evaluator = AblationEvaluator(backend, task, ablation_mode)
        evaluator._ensure_mean_cache()
        circuit_evaluator = lambda c: evaluator(c)
        all_units = backend.units
        instance = cls(
            units=all_units,
            evaluator=circuit_evaluator,
            reference_behavior=[1.0],
            **solver_kwargs,
        )
        instance._ablation_evaluator = evaluator
        return instance

    def run(self, generations: int = 20, population_size: int = 16) -> SearchResult:
        population = [Circuit.from_nodes(u for u in self.units if self.random.random() < 0.5) for _ in range(population_size)]
        best = self._result(population[0])
        for _ in range(generations):
            ranked = sorted((self._result(c) for c in population), key=lambda item: item.objective.score)
            best = min([best, ranked[0]], key=lambda item: item.objective.score)
            elites = [item.circuit for item in ranked[: max(2, population_size // 4)]]
            population = elites[:]
            while len(population) < population_size:
                nodes = set(self.random.choice(elites).nodes)
                unit = self.random.choice(self.units)
                nodes.remove(unit) if unit in nodes else nodes.add(unit)
                population.append(Circuit.from_nodes(nodes))
        return best

    def _result(self, circuit: Circuit) -> SearchResult:
        divergence = self.objective.behavioral_divergence(self.reference_behavior, self.evaluator(circuit))
        result = self.objective.score(circuit, divergence)
        return SearchResult(circuit, result, [("evolution", result.score, len(circuit.nodes))])
