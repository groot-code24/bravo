from __future__ import annotations

import argparse

from mip.pipeline import InterpretabilityPipeline, PipelineConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="MIP LLM Analysis")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument(
        "--task", default="ioi", choices=["ioi", "greater_than", "docstring"]
    )
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--4bit", action="store_true", dest="load_in_4bit")
    parser.add_argument(
        "--solver",
        default="beam",
        choices=["beam", "greedy", "evolutionary", "all"],
    )
    parser.add_argument("--output", default="mip_results")
    parser.add_argument("--sae", action="store_true", help="Enable SAE feature analysis (requires pre-trained SAE weights)")
    args = parser.parse_args()

    config = PipelineConfig(
        model_name=args.model,
        task_name=args.task,
        n_examples=args.n,
        load_in_4bit=args.load_in_4bit,
        solver=args.solver,
        run_sae=args.sae,
        output_dir=args.output,
    )
    pipeline = InterpretabilityPipeline(config)
    result = pipeline.run()
    print(f"\nCircuit size: {len(result.circuit.nodes)} components")
    print(f"Faithfulness: {result.faithfulness.mean_recovery:.3f}")
    print(f"Results saved to: {config.output_dir}/")


if __name__ == "__main__":
    main()
