from __future__ import annotations

from dataclasses import dataclass, field

from mip.core.types import CircuitEdge, UnitID


@dataclass(frozen=True)
class ArchitectureSpec:
    name: str
    family: str
    layers: int
    components: tuple[str, ...]

    @classmethod
    def transformer(cls, layers: int) -> "ArchitectureSpec":
        return cls("transformer", "sequence_model", layers, ("residual", "attention_head", "mlp"))

    @classmethod
    def cnn(cls, layers: int) -> "ArchitectureSpec":
        return cls("cnn", "vision_model", layers, ("conv_channel", "pool", "classifier"))

    @classmethod
    def diffusion(cls, layers: int) -> "ArchitectureSpec":
        return cls("diffusion", "generative_model", layers, ("unet_block", "timestep_embed", "attention"))

    @classmethod
    def rl_policy(cls, layers: int) -> "ArchitectureSpec":
        return cls("rl_policy", "policy_model", layers, ("state_encoder", "policy_head", "value_head"))


@dataclass
class UniversalComputationGraph:
    nodes: set[UnitID] = field(default_factory=set)
    edges: set[CircuitEdge] = field(default_factory=set)

    @classmethod
    def from_spec(cls, spec: ArchitectureSpec, width_by_component: int = 1) -> "UniversalComputationGraph":
        graph = cls()
        previous: list[UnitID] = []
        for layer in range(spec.layers):
            current = []
            for component in spec.components:
                for index in range(width_by_component):
                    unit = UnitID(component, layer, index=index, architecture=spec.name, component=component)
                    graph.nodes.add(unit)
                    current.append(unit)
                    for parent in previous:
                        graph.edges.add(CircuitEdge(parent, unit, "architecture_dependency"))
            previous = current
        return graph

    def units_by_architecture(self, architecture: str) -> list[UnitID]:
        return sorted(unit for unit in self.nodes if unit.architecture == architecture)
