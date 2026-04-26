from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class TaskExample:

    clean_prompt: str
    corrupted_prompt: str
    correct_token: str
    incorrect_token: str
    label: str = ""


@dataclass
class Task:

    name: str
    description: str
    examples: list[TaskExample]
    reference_prompts: list[str]
    metric: str = "logit_diff"

    @property
    def evaluation_examples(self) -> list[TaskExample]:
        rng = random.Random(42)
        shuffled = list(self.examples)
        rng.shuffle(shuffled)
        return shuffled

    @classmethod
    def from_ioi(cls, n: int = 100) -> "Task":
        names = [
            "Mary", "John", "Alice", "Bob", "Carol", "David", "Emma", "Frank",
            "Grace", "Henry", "Iris", "James", "Kate", "Liam", "Mia", "Noah",
            "Olivia", "Peter", "Quinn", "Rose",
        ]
        rng = random.Random(0)
        examples: list[TaskExample] = []
        for _ in range(n):
            a, b = rng.sample(names, 2)
            clean = f"When {a} and {b} went to the store, {a} gave a drink to"
            corrupted = f"When {b} and {a} went to the store, {b} gave a drink to"
            examples.append(TaskExample(
                clean_prompt=clean,
                corrupted_prompt=corrupted,
                correct_token=f" {b}",
                incorrect_token=f" {a}",
                label=f"A={a}, B={b}",
            ))

        ref_fragments = [
            "The sky is blue and the clouds are",
            "She walked into the room and noticed the",
            "Yesterday the team finished the project and",
            "After the meeting, everyone went to the",
            "The restaurant on the corner serves the best",
            "In the morning, he always reads the",
            "The children played outside until the sun",
            "She opened the book and began to",
            "The new policy requires all employees to",
            "During the conference, the speaker mentioned that",
        ]
        reference_prompts: list[str] = []
        for i in range(50):
            reference_prompts.append(ref_fragments[i % len(ref_fragments)])

        return cls(
            name="ioi",
            description="Indirect Object Identification: predict the indirect object of the sentence.",
            examples=examples,
            reference_prompts=reference_prompts,
        )

    @classmethod
    def from_greater_than(cls, n: int = 100) -> "Task":
        rng = random.Random(1)
        examples: list[TaskExample] = []
        for _ in range(n):
            yy1 = rng.randint(20, 80)
            yy2 = yy1 + rng.randint(5, 20)
            yy0 = max(1, yy1 - rng.randint(5, 20))
            yy2 = min(yy2, 99)
            clean = f"The war lasted from the year {yy1} to the year 19"
            corrupted = f"The war lasted from the year {yy0} to the year 19"
            examples.append(TaskExample(
                clean_prompt=clean,
                corrupted_prompt=corrupted,
                correct_token=str(yy2 % 100),
                incorrect_token=str(yy0 % 100),
                label=f"yy1={yy1}, yy2={yy2}, yy0={yy0}",
            ))

        reference_prompts = [
            f"The battle took place in the year 19{i:02d} and lasted until"
            for i in range(50)
        ]
        return cls(
            name="greater_than",
            description="Greater-Than: predict a year greater than the input year.",
            examples=examples,
            reference_prompts=reference_prompts,
        )

    @classmethod
    def from_factual_recall(cls, facts: list[dict]) -> "Task":
        examples: list[TaskExample] = []
        for fact in facts:
            subject = fact["subject"]
            relation = fact["relation"]
            correct = fact["correct_object"]
            incorrect = fact["incorrect_object"]
            clean = f"{subject} {relation}"
            corrupted = f"{incorrect} {relation}"
            examples.append(TaskExample(
                clean_prompt=clean,
                corrupted_prompt=corrupted,
                correct_token=f" {correct}",
                incorrect_token=f" {incorrect}",
                label=f"{subject} → {correct}",
            ))

        reference_prompts = [
            "The capital city of the country is known for its",
            "The inventor of the telephone was born in",
            "The largest planet in our solar system is",
            "The author of the famous novel wrote about",
            "The first president of the organization was elected in",
        ] * 10

        return cls(
            name="factual_recall",
            description="Factual recall: predict the correct object for subject-relation pairs.",
            examples=examples,
            reference_prompts=reference_prompts[:50],
        )

    @classmethod
    def from_hf_dataset(cls, dataset_name: str, split: str = "test", n: int = 200) -> "Task":
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("Install datasets with `pip install datasets`.") from exc

        supported = {"wikitext", "EleutherAI/pile"}
        jsonl_fields = {"clean_prompt", "corrupted_prompt", "correct_token", "incorrect_token"}

        if dataset_name not in supported:
            ds = load_dataset(dataset_name, split=split, streaming=True)
            first = next(iter(ds))
            if not jsonl_fields.issubset(set(first.keys())):
                raise ValueError(
                    f"Dataset {dataset_name!r} is not supported. "
                    f"Expected fields: {jsonl_fields}. "
                    f"Got: {set(first.keys())}. "
                    "Supported datasets: wikitext, EleutherAI/pile, or custom JSONL with "
                    "fields {clean_prompt, corrupted_prompt, correct_token, incorrect_token}."
                )
            examples = []
            for i, row in enumerate(ds):
                if i >= n:
                    break
                examples.append(TaskExample(
                    clean_prompt=row["clean_prompt"],
                    corrupted_prompt=row["corrupted_prompt"],
                    correct_token=row["correct_token"],
                    incorrect_token=row["incorrect_token"],
                    label=row.get("label", ""),
                ))
            return cls(
                name=dataset_name,
                description=f"Custom dataset from {dataset_name}.",
                examples=examples,
                reference_prompts=[ex.clean_prompt for ex in examples[:50]],
            )

        raise ValueError(
            f"Automatic task construction for {dataset_name!r} is not yet implemented. "
            "Use from_ioi(), from_greater_than(), from_factual_recall(), or provide a "
            "custom JSONL dataset with fields: clean_prompt, corrupted_prompt, "
            "correct_token, incorrect_token."
        )
