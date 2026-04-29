"""Train linear probes on English AMC data and evaluate translated versions."""

import argparse
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from src.model import load_model, get_residual_activations
from src.probes import (
    compute_regression_metrics,
)
from src.gpu_regressor import TorchRidge

# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_MODEL_NAME          = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_BATCH_SIZE          = 2
DEFAULT_NUM_TRAIN_EXAMPLES  = None
DEFAULT_TOKEN_POS           = -1
DEFAULT_APPLY_CHAT_TEMPLATE = True
DEFAULT_REGRESSOR           = "ridge"
DEFAULT_ALPHA               = 100
DEFAULT_BEST_RIDGE          = True

RIDGE_RANGE    = [10, 100, 1000]
TRAIN_FRACTION = 0.70
DEV_FRACTION   = 0.15
TEST_FRACTION  = 0.15
RANDOM_STATE   = 42

# ── Input / output paths ──────────────────────────────────────────────────────

DATASET_PATH = "data/translation/amc_translations_local_29.csv"
OUTPUT_DIR_TEMPLATE = "artifacts/[MODEL_NAME]/amc_probes"
CACHED_ACTIVATIONS_TEMPLATE = (
    "artifacts/[MODEL_NAME]/amc_probes/multilingual_activations_29.joblib"
)


def build_train_dev_test_split(
    indices: np.ndarray, random_state: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_idx, temp_idx = train_test_split(
        indices, train_size=TRAIN_FRACTION, random_state=random_state
    )
    dev_share_of_temp = DEV_FRACTION / (DEV_FRACTION + TEST_FRACTION)
    dev_idx, test_idx = train_test_split(
        temp_idx, train_size=dev_share_of_temp, random_state=random_state
    )
    return train_idx, dev_idx, test_idx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,  # meta-llama/Llama-3.1-8B-Instruct, Qwen/Qwen3-0.6B
        help="TransformerLens model name to load.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size for computing activations.",
    )
    parser.add_argument(
        "--num-train-examples",
        type=int,
        default=DEFAULT_NUM_TRAIN_EXAMPLES,
        help="Optional cap on the number of examples used from the 70% training split.",
    )
    parser.add_argument(
        "--token-pos",
        type=int,
        default=DEFAULT_TOKEN_POS,
        help="Token position to extract activations from (negative for counting from end).",
    )
    parser.add_argument(
        "--apply-chat-template",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_APPLY_CHAT_TEMPLATE,
        help="Apply the tokenizer chat template to prompts when available.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=OUTPUT_DIR_TEMPLATE,
        help="Directory to save trained probes and results.",
    )
    parser.add_argument(
        "--cached-activations",
        type=str,
        default=CACHED_ACTIVATIONS_TEMPLATE,
        help="Path to cached activations file (joblib). If provided, activations will be loaded from here.",
    )
    parser.add_argument(
        "--regressor",
        type=str,
        default=DEFAULT_REGRESSOR,
        help="Type of regressor to use: 'ridge' or 'linear'.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Regularization strength for Ridge regression.",
    )
    parser.add_argument(
        "--best-ridge",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_BEST_RIDGE,
        help="Run with alpha=10, 100, 1000 and save only the best run.",
    )
    args = parser.parse_args()

    model_alias = args.model_name.split("/")[-1]
    args.output_dir = args.output_dir.replace("[MODEL_NAME]", model_alias)
    if args.cached_activations and "[MODEL_NAME]" in args.cached_activations:
        args.cached_activations = args.cached_activations.replace(
            "[MODEL_NAME]", model_alias
        )
    os.makedirs(args.output_dir, exist_ok=True)

    # Load AMC translations dataset
    print("Loading AMC translations dataset...")
    df = pd.read_csv(DATASET_PATH)

    # Identify languages (columns other than problem, difficulty, answer)
    exclude_cols = {"problem", "difficulty", "answer"}
    languages = [col for col in df.columns if col not in exclude_cols]

    print(f"Found languages: {languages}")

    train_difficulties = df["difficulty"].tolist()
    print(f"Loaded {len(train_difficulties)} samples.")

    labels = np.array(train_difficulties).astype(float)

    # Activations
    activations = {}

    if args.cached_activations and os.path.exists(args.cached_activations):
        print(f"Loading cached activations from {args.cached_activations}...")
        activations = joblib.load(args.cached_activations)

    missing_languages = [lang for lang in languages if lang not in activations]

    if missing_languages:
        print(f"Missing activations for languages: {missing_languages}")
        print(f"Loading model {args.model_name}...")
        model = load_model(args.model_name)

        print("Computing activations for missing languages...")
        for lang in tqdm(missing_languages, desc="Missing Languages"):
            questions = df[lang].tolist()

            acts = get_residual_activations(
                model,
                questions,
                batch_size=args.batch_size,
                apply_chat_template=args.apply_chat_template,
                token_pos=args.token_pos,
            )
            # Convert to numpy and store
            activations[lang] = {layer: t.cpu().numpy() for layer, t in acts.items()}

        # Save activations
        save_path = (
            args.cached_activations
            if args.cached_activations
            else os.path.join(args.output_dir, "multilingual_activations_29.joblib")
        )
        print(f"Saving updated activations to {save_path}...")
        joblib.dump(activations, save_path)

        # Free up model memory if possible, though we might not need to if we have enough RAM
        del model
        import torch

        torch.cuda.empty_cache()

    # Split indices with a fixed 70/15/15 train/dev/test split.
    # We use the same split for all languages to keep examples aligned.
    indices = np.arange(len(labels))
    train_idx, dev_idx, test_idx = build_train_dev_test_split(indices, RANDOM_STATE)
    if args.num_train_examples is not None:
        if args.num_train_examples > len(train_idx):
            raise ValueError(
                f"num_train_examples={args.num_train_examples} exceeds available 70% train split size ({len(train_idx)})."
            )
        train_idx, _ = train_test_split(
            train_idx, train_size=args.num_train_examples, random_state=RANDOM_STATE
        )
    print(
        f"Split sizes -> train: {len(train_idx)}, dev: {len(dev_idx)}, test: {len(test_idx)}"
    )

    alphas_to_try = RIDGE_RANGE if args.best_ridge else [args.alpha]
    best_score = -float("inf")
    best_results_df = None
    best_alpha = None
    alpha_scores = {}

    for current_alpha in alphas_to_try:
        # Optimization: if ridge 100 is worse than 10, don't waste time with 1000
        if current_alpha == 1000 and 10 in alpha_scores and 100 in alpha_scores:
            if alpha_scores[100] < alpha_scores[10]:
                print(
                    f"Skipping alpha=1000 because alpha=100 ({alpha_scores[100]:.4f}) was worse than alpha=10 ({alpha_scores[10]:.4f})"
                )
                continue

        print(f"Training with alpha={current_alpha}...")
        results_list = []

        # Loop over Training Languages
        for train_lang in tqdm(languages, desc="Training Languages"):
            # Prepare training data
            X_train_all = activations[train_lang]
            X_train = {layer: acts[train_idx] for layer, acts in X_train_all.items()}
            y_train = labels[train_idx]

            # Train probes for this language
            probes = {}
            for layer, X in X_train.items():
                if args.regressor == "linear":
                    model = LinearRegression()
                elif args.regressor == "ridge":
                    model = TorchRidge(alpha=current_alpha)
                else:
                    raise ValueError(f"Unknown regressor type: {args.regressor}")

                model.fit(X, y_train)
                probes[layer] = model

            # Loop over Testing Languages
            for test_lang in languages:
                X_test_all = activations[test_lang]

                # 1. Test on All Data
                for layer, model in probes.items():
                    preds = model.predict(X_test_all[layer])
                    metrics = compute_regression_metrics(labels, preds)

                    results_list.append(
                        {
                            "train_lang": train_lang,
                            "test_lang": test_lang,
                            "split": "full",
                            "layer": layer,
                            "r2": metrics["r2"],
                            "mae": metrics["mae"],
                            "rmse": metrics["rmse"],
                            "spearman": metrics["spearman"],
                        }
                    )

                # 2. Validation on dev split (for model selection)
                X_dev = {layer: acts[dev_idx] for layer, acts in X_test_all.items()}
                y_dev = labels[dev_idx]

                for layer, model in probes.items():
                    preds = model.predict(X_dev[layer])
                    metrics = compute_regression_metrics(y_dev, preds)

                    results_list.append(
                        {
                            "train_lang": train_lang,
                            "test_lang": test_lang,
                            "split": "dev",
                            "layer": layer,
                            "r2": metrics["r2"],
                            "mae": metrics["mae"],
                            "rmse": metrics["rmse"],
                            "spearman": metrics["spearman"],
                        }
                    )

                # 3. Test on unseen test split (kept untouched for final reporting)
                X_test_unseen = {
                    layer: acts[test_idx] for layer, acts in X_test_all.items()
                }
                y_test_unseen = labels[test_idx]

                for layer, model in probes.items():
                    preds = model.predict(X_test_unseen[layer])
                    metrics = compute_regression_metrics(y_test_unseen, preds)

                    results_list.append(
                        {
                            "train_lang": train_lang,
                            "test_lang": test_lang,
                            "split": "unseen",
                            "layer": layer,
                            "r2": metrics["r2"],
                            "mae": metrics["mae"],
                            "rmse": metrics["rmse"],
                            "spearman": metrics["spearman"],
                        }
                    )

        current_results_df = pd.DataFrame(results_list)

        # Select alpha only with dev split to avoid tuning on test.
        dev_score = current_results_df[current_results_df["split"] == "dev"][
            "spearman"
        ].mean()
        unseen_score = current_results_df[current_results_df["split"] == "unseen"][
            "spearman"
        ].mean()
        alpha_scores[current_alpha] = dev_score
        print(
            f"Alpha {current_alpha} - Mean Dev Spearman (selection): {dev_score} | Mean Unseen Spearman (report): {unseen_score}"
        )

        if dev_score > best_score:
            best_score = dev_score
            best_results_df = current_results_df
            best_alpha = current_alpha

    # Save results
    effective_train_examples = len(train_idx)
    results_path = os.path.join(
        args.output_dir,
        f"multilingual_eval_results_29_{args.regressor}_{best_alpha}_n_train_{effective_train_examples}.csv",
    )
    best_results_df.to_csv(results_path, index=False)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
