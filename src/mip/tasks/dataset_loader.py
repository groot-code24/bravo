from __future__ import annotations

import json
import time
from pathlib import Path

from mip.tasks.task import Task


def load_task(
    task_name: str,
    model_name: str,
    n: int = 100,
    cache_dir: str = ".mip_cache",
) -> "Task":
    cache_path = Path(cache_dir) / f"{task_name}_{n}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        age_seconds = time.time() - cache_path.stat().st_mtime
        if age_seconds < 7 * 24 * 3600:
            data = json.loads(cache_path.read_text())
            from mip.tasks.task import TaskExample
            examples = [TaskExample(**ex) for ex in data["examples"]]
            task = Task(
                name=data["name"],
                description=data["description"],
                examples=examples,
                reference_prompts=data["reference_prompts"],
                metric=data.get("metric", "logit_diff"),
            )
            print(
                f"Loaded task '{task_name}': {len(task.examples)} examples, "
                f"{len(task.reference_prompts)} reference prompts."
            )
            return task

    if task_name == "ioi":
        task = Task.from_ioi(n)
    elif task_name == "greater_than":
        task = Task.from_greater_than(n)
    elif task_name == "docstring":
        task = _build_docstring_task(n)
    elif task_name.startswith("custom:"):
        path = task_name[len("custom:"):]
        task = _load_jsonl_task(path, n)
    else:
        raise ValueError(
            f"Unknown task {task_name!r}. "
            "Supported: 'ioi', 'greater_than', 'docstring', 'custom:<path>'."
        )

    _save_task_cache(task, cache_path)

    print(
        f"Loaded task '{task_name}': {len(task.examples)} examples, "
        f"{len(task.reference_prompts)} reference prompts."
    )
    return task


def _build_docstring_task(n: int) -> Task:
    import random
    from mip.tasks.task import TaskExample

    rng = random.Random(2)
    templates = [
        ("def {fn}(x, y):\n    \"\"\"Return the {op} of x and", " y", " z"),
        ("class {fn}:\n    \"\"\"A class that {op} the", " input", " output"),
        ("def {fn}(data):\n    \"\"\"Process {op} from the", " data", " file"),
    ]
    fns = ["compute", "calculate", "process", "evaluate", "transform", "apply"]
    ops = ["sum", "product", "difference", "maximum", "minimum", "average"]
    examples: list[TaskExample] = []
    for _ in range(n):
        tmpl = rng.choice(templates)
        fn = rng.choice(fns)
        op = rng.choice(ops)
        corrupt_fn = rng.choice([f for f in fns if f != fn])
        clean = tmpl[0].format(fn=fn, op=op)
        corrupted = tmpl[0].format(fn=corrupt_fn, op=op)
        examples.append(TaskExample(
            clean_prompt=clean,
            corrupted_prompt=corrupted,
            correct_token=tmpl[1],
            incorrect_token=tmpl[2],
            label=f"fn={fn}, op={op}",
        ))

    reference_prompts = [
        "def helper(x):\n    \"\"\"Helper function for" for _ in range(50)
    ]
    return Task(
        name="docstring",
        description="Python docstring completion task.",
        examples=examples,
        reference_prompts=reference_prompts,
    )


def _load_jsonl_task(path: str, n: int) -> Task:
    import json
    from mip.tasks.task import TaskExample

    file_path = Path(path)
    if not file_path.exists():
        raise ValueError(f"JSONL file not found: {path!r}")

    examples: list[TaskExample] = []
    with file_path.open() as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            row = json.loads(line)
            examples.append(TaskExample(
                clean_prompt=row["clean_prompt"],
                corrupted_prompt=row["corrupted_prompt"],
                correct_token=row["correct_token"],
                incorrect_token=row["incorrect_token"],
                label=row.get("label", ""),
            ))

    return Task(
        name=f"custom:{path}",
        description=f"Custom task from {path}.",
        examples=examples,
        reference_prompts=[ex.clean_prompt for ex in examples[:50]],
    )


def _save_task_cache(task: Task, path: Path) -> None:
    from dataclasses import asdict
    data = {
        "name": task.name,
        "description": task.description,
        "metric": task.metric,
        "examples": [
            {
                "clean_prompt": ex.clean_prompt,
                "corrupted_prompt": ex.corrupted_prompt,
                "correct_token": ex.correct_token,
                "incorrect_token": ex.incorrect_token,
                "label": ex.label,
            }
            for ex in task.examples
        ],
        "reference_prompts": task.reference_prompts,
    }
    path.write_text(json.dumps(data, indent=2))
