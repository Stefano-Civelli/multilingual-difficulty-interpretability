"""Generate multilingual AMC translations with OpenAI models."""

import os
import random
import pandas as pd
import sys
import time
from openai import OpenAI

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from src.data import load_easy2hard_amc

# ── Configuration ─────────────────────────────────────────────────────────────

NUM_SAMPLES    = 1_000
SAVE_INTERVAL  = 100

MODEL_NAME = "gpt-5.1"

LANGUAGES = [
    "Spanish", "French", "German", "Italian", "Portuguese",
    "Russian", "Chinese", "Japanese", "Korean", "Arabic",
    "Thai", "Swahili", "Bengali", "Telugu", "Turkish",
    "Vietnamese", "Dutch", "Greek", "Hebrew", "Polish",
]

# ── Output paths ───────────────────────────────────────────────────────────────

_model_slug = MODEL_NAME.replace("/", "_")
OUTPUT_FILE = f"data/translation/amc_translations_{_model_slug}.csv"


def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found.")
        return
    
    client = OpenAI(api_key=api_key)

    # 1. Load and Sample Data
    print("Loading AMC dataset...")
    problems, difficulties, answers = load_easy2hard_amc(return_answers=True)

    data = [
        {"problem": str(p), "difficulty": float(d), "answer": str(a)}
        for p, d, a in zip(problems, difficulties, answers)
    ]

    # Sample random problems
    if len(data) > NUM_SAMPLES:
        sampled_data = random.sample(data, NUM_SAMPLES)
    else:
        sampled_data = data

    print(f"Selected {len(sampled_data)} problems for translation.")

    # 2. Process Problems
    results = []

    total_problems = len(sampled_data)

    for i, item in enumerate(sampled_data):
        print(f"Processing problem {i+1}/{total_problems}...")
        
        row = item.copy()

        for lang in LANGUAGES:
            prompt = f"Translate the following math problem into {lang}.\n\nProblem:\n{item['problem']}\n\nTranslation:"
            
            try:
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant that translates math problems accurately."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0
                )
                
                translation = response.choices[0].message.content.strip()
                row[lang] = translation
                
            except Exception as e:
                print(f"  Error translating to {lang}: {e}")
                row[lang] = None
                time.sleep(1)

        results.append(row)

        # 3. Save incrementally. The file is overwritten each save, but always with the full accumulated dataset
        if (i + 1) % SAVE_INTERVAL == 0:
            print(f"Saving progress to {OUTPUT_FILE}...")
            df = pd.DataFrame(results)
            df.to_csv(OUTPUT_FILE, index=False)

    # Final Save
    print(f"Finished. Saving final results to {OUTPUT_FILE}...")
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_FILE, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
