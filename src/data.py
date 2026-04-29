"""Dataset loaders for Easy2Hard benchmark subsets used by probing scripts."""

from typing import Tuple

import numpy as np
from datasets import load_dataset, concatenate_datasets

from src.config import (
    CACHE_DIR,
    DIFFICULTY_FIELD,
    E2H_DATASET_NAME,
    E2H_SUBSET_AMC,
    INPUT_FIELD,
)

"""
Dataset Mapping Summary Table:

| Dataset        | Input Column (Prompt) | Difficulty | Ground Truth | Notes                                           |
| :------------- | :-------------------- | :--------- | :----------- | :---------------------------------------------- |
| E2H-AMC        | `problem`             | `rating`   | `answer`     | Reference (Current Script)                      |
| E2H-GSM8K      | `question`            | `rating`   | `answer`     | Direct swap with AMC.                                    |
| E2H-ARC        | `question`            | `rating`   | `answerKey`  | MUST include `choices` in prompt.               |
| E2H-Codeforces | `problem_main`        | `rating`   | `answers`    | MUST include `input_spec` & `output_spec`.      |
| E2H-Lichess    | `fen`                 | `rating`   | `answer_san` | Input is a chess state string, not plain text.  |
"""


def _load_easy2hard_subset(
    subset: str,
    input_field: str,
    difficulty_field: str,
    answer_field: str,
    cache_dir: str = CACHE_DIR,
    max_examples: int | None = None,
    return_answers: bool = False,
    rename_map: dict[str, str] | None = None,
) -> Tuple[list[str], np.ndarray] | Tuple[list[str], np.ndarray, list[str]]:
    ds = load_dataset(
        E2H_DATASET_NAME,
        subset,
        cache_dir=cache_dir,
    )

    dataset = concatenate_datasets(list(ds.values()))

    if rename_map:
        for old_name, new_name in rename_map.items():
            if old_name in dataset.column_names:
                dataset = dataset.rename_column(old_name, new_name)

    texts = [example[input_field] for example in dataset]
    difficulties = np.array(
        [float(example[difficulty_field]) for example in dataset], dtype=np.float32
    )
    answers = [example[answer_field] for example in dataset]

    if max_examples is not None:
        texts = texts[:max_examples]
        difficulties = difficulties[:max_examples]
        answers = answers[:max_examples]

    # loading n samples out of len(dataset)
    print(f"Loaded {len(texts)}/{len(dataset)} samples from {subset}.")

    if return_answers:
        return texts, difficulties, answers
    return texts, difficulties


def load_easy2hard_amc(
    cache_dir: str = CACHE_DIR,
    max_examples: int | None = None,
    return_answers: bool = False,
) -> Tuple[list[str], np.ndarray] | Tuple[list[str], np.ndarray, list[str]]:
    return _load_easy2hard_subset(
        E2H_SUBSET_AMC,
        INPUT_FIELD,
        DIFFICULTY_FIELD,
        "answer",
        cache_dir,
        max_examples,
        return_answers,
    )


def load_easy2hard_codeforces(
    cache_dir: str = CACHE_DIR,
    max_examples: int | None = None,
    return_answers: bool = False,
) -> Tuple[list[str], np.ndarray] | Tuple[list[str], np.ndarray, list[str]]:
    return _load_easy2hard_subset(
        "E2H-Codeforces",
        "problem_main",
        "rating",
        "answers",
        cache_dir,
        max_examples,
        return_answers,
    )


def load_easy2hard_lichess(
    cache_dir: str = CACHE_DIR,
    max_examples: int | None = None,
    return_answers: bool = False,
) -> Tuple[list[str], np.ndarray] | Tuple[list[str], np.ndarray, list[str]]:
    return _load_easy2hard_subset(
        "E2H-Lichess",
        "pgn",
        "rating",
        "answer_san",
        cache_dir,
        max_examples,
        return_answers,
    )


def load_easy2hard_gsm8k(
    cache_dir: str = CACHE_DIR,
    max_examples: int | None = None,
    return_answers: bool = False,
) -> Tuple[list[str], np.ndarray] | Tuple[list[str], np.ndarray, list[str]]:
    return _load_easy2hard_subset(
        "E2H-GSM8K",
        INPUT_FIELD,
        "rating",
        "answer",
        cache_dir,
        max_examples,
        return_answers,
        rename_map={"question": INPUT_FIELD},
    )


def load_easy2hard_arc(
    cache_dir: str = CACHE_DIR,
    max_examples: int | None = None,
    return_answers: bool = False,
) -> Tuple[list[str], np.ndarray] | Tuple[list[str], np.ndarray, list[str]]:
    return _load_easy2hard_subset(
        "E2H-ARC",
        "question",
        "rating",
        "answerKey",
        cache_dir,
        max_examples,
        return_answers,
    )


def sample_problems(
    texts, ratings, answers, num_prompts, easy_threshold=None, hard_threshold=None
):
    """
    Selects n easy and n hard problems and returns a flat list of dictionaries.
    """
    # Ensure inputs are numpy arrays for easy indexing
    texts = np.array(texts)
    ratings = np.array(ratings)
    answers = np.array(answers)

    # 3. Random Sampling
    rng = np.random.default_rng(42)  # Fixed seed for reproducibility
    samples = []

    # Helper to add problems to the list
    def _add_problems(indices, difficulty_label):
        for idx in indices:
            samples.append(
                {
                    "difficulty_type": difficulty_label,
                    "difficulty_rating": ratings[idx],
                    "problem_text": texts[idx],
                    "correct_answer": answers[idx],
                }
            )

    if easy_threshold is not None:
        # 1. Find indices for Easy pool
        easy_pool = np.where(ratings <= easy_threshold)[0]

        # 2. Validation
        if len(easy_pool) < num_prompts:
            raise ValueError(
                f"Not enough easy problems (found {len(easy_pool)}, need {num_prompts})"
            )

        easy_idx = rng.choice(easy_pool, size=num_prompts, replace=False)
        _add_problems(easy_idx, "easy")

    if hard_threshold is not None:
        # 1. Find indices for Hard pool
        hard_pool = np.where(ratings >= hard_threshold)[0]

        # 2. Validation
        if len(hard_pool) < num_prompts:
            raise ValueError(
                f"Not enough hard problems (found {len(hard_pool)}, need {num_prompts})"
            )

        hard_idx = rng.choice(hard_pool, size=num_prompts, replace=False)
        _add_problems(hard_idx, "hard")

    return samples
