"""Score AMC translations with COMET-Kiwi quality estimation."""

import pandas as pd
import torch
from comet import download_model, load_from_checkpoint
import os

# ── Configuration ─────────────────────────────────────────────────────────────

COMET_MODEL_NAME = "Unbabel/wmt22-cometkiwi-da"
BATCH_SIZE       = 8

EXCLUDE_COLUMNS = ["English", "difficulty", "answer"]

# ── Input / output paths ──────────────────────────────────────────────────────

INPUT_FILE  = "data/translation/amc_translations_local_29.csv"
OUTPUT_FILE = "data/translation/amc_translations_evaluation.csv"


def main():
    # Check if input file exists
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Input file '{INPUT_FILE}' not found.")
        return

    print(f"Loading data from {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)

    # Columns to exclude (non-translation columns)
    languages = [col for col in df.columns if col not in EXCLUDE_COLUMNS]

    print(f"Found languages: {languages}")

    # Load COMET-Kiwi model
    # Using wmt22-cometkiwi-da which is a popular Quality Estimation model
    model_path = download_model(COMET_MODEL_NAME)
    print(f"Loading COMET-Kiwi model from {model_path}...")
    model = load_from_checkpoint(model_path)

    # Use GPU if available
    if torch.cuda.is_available():
        model = model.cuda()
        print("Using GPU.")
    else:
        print("Using CPU.")

    results = {}

    for lang in languages:
        print(f"Evaluating {lang}...")

        # Prepare data for COMET-Kiwi
        # It expects a list of dictionaries with "src" and "mt"
        data = []
        sources = df["English"].tolist()
        translations = (
            df[lang].fillna("").tolist()
        )  # Handle missing translations if any

        for src, mt in zip(sources, translations):
            data.append({"src": src, "mt": mt})

        # Predict
        # batch_size can be adjusted based on GPU memory
        model_output = model.predict(
            data, batch_size=BATCH_SIZE, gpus=1 if torch.cuda.is_available() else 0
        )

        # model_output is usually an object with 'scores' and 'system_score'
        # We want the segment-level scores
        scores = model_output.scores

        # Add to dataframe
        df[f"score_{lang}"] = scores

        avg_score = sum(scores) / len(scores)
        print(f"Average score for {lang}: {avg_score:.4f}")
        results[lang] = avg_score

    print(f"Saving detailed results to {OUTPUT_FILE}...")
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nSummary of Average Scores:")
    for lang, score in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"{lang}: {score:.4f}")


if __name__ == "__main__":
    main()
