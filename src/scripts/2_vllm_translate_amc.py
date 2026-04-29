"""Generate multilingual AMC translations locally with vLLM."""

import os
import json
import random
import pandas as pd
import sys
from vllm import LLM, SamplingParams

# Add project root to path to allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.data import load_easy2hard_amc

# ── Configuration ─────────────────────────────────────────────────────────────

NUM_SAMPLES    = 1_000_000
SAVE_INTERVAL  = 200
MAX_PROMPT_TOKENS = 900

MODEL_NAME = "CohereLabs/aya-expanse-8b"  # "Qwen/Qwen3-32B-AWQ" | "CohereLabs/aya-expanse-32b"

# Languages supported by all models
BASE_LANGUAGES = [
    "Spanish", "French", "German", "Italian", "Portuguese",
    "Russian", "Chinese", "Japanese", "Korean", "Arabic",
    "Turkish", "Vietnamese", "Dutch", "Greek", "Hebrew", "Polish",
]

# Additional languages not supported by Aya
NON_AYA_LANGUAGES = ["Thai", "Swahili", "Bengali", "Telugu"]

LANGUAGES = (
    BASE_LANGUAGES
    if MODEL_NAME.startswith("CohereLabs/aya")
    else BASE_LANGUAGES + NON_AYA_LANGUAGES
)

# ── Output paths ───────────────────────────────────────────────────────────────

_model_slug   = MODEL_NAME.replace("/", "_")
OUTPUT_FILE       = f"data/translation/amc_translations_{_model_slug}.csv"
LONG_PROBLEMS_FILE = f"data/translation/amc_long_problems_{_model_slug}.json"

def main():
    # Load Data
    print("Loading AMC dataset...")
    # We only need the problems, but keeping difficulty/answer is useful context
    problems, difficulties, answers = load_easy2hard_amc(return_answers=True)

    # Combine into a list of dicts
    data = [
        {
            "problem": str(p), 
            "difficulty": float(d), 
            "answer": str(a)
        }
        for p, d, a in zip(problems, difficulties, answers)
    ]

    # Sample random problems
    if len(data) > NUM_SAMPLES:
        sampled_data = random.sample(data, NUM_SAMPLES)
    else:
        sampled_data = data

    print(f"Selected {len(sampled_data)} problems for translation.")

    # Initialize vLLM
    print(f"Initializing vLLM with model {MODEL_NAME}...")
    try:
        llm = LLM(
            model=MODEL_NAME,
            trust_remote_code=True,
            gpu_memory_utilization=0.92,
            enable_prefix_caching=True,
            max_num_seqs=50,
            max_model_len=2000,
        )
        tokenizer = llm.get_tokenizer()
    except Exception as e:
        print(f"Failed to initialize vLLM: {e}")
        return

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1000,
    )

    # 1. Construct prompts and filter by length
    print("Constructing prompts and filtering by length...")
    short_problems_data = []
    long_problems_data = []

    for item in sampled_data:
        problem_text = item["problem"]
        is_long = False
        temp_prompts = {}

        # Check all languages to determine if the problem (plus template) is too long
        for lang in LANGUAGES:
            prompt_content = f"Translate the following math problem into {lang}.\n\nProblem:\n{problem_text}\n\nTranslation:"
            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant that translates math problems accurately.",
                },
                {"role": "user", "content": prompt_content},
            ]

            # Apply chat template
            full_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            # Check length
            token_ids = tokenizer.encode(full_prompt)
            if len(token_ids) > MAX_PROMPT_TOKENS:
                is_long = True
                break

            temp_prompts[lang] = full_prompt

        if is_long:
            long_problems_data.append(item)
        else:
            # Store item with pre-calculated prompts
            item_with_prompts = item.copy()
            item_with_prompts["_prompts"] = temp_prompts
            short_problems_data.append(item_with_prompts)

    # 2. Save long problems
    if long_problems_data:
        print(
            f"Found {len(long_problems_data)} long problems. Saving to {LONG_PROBLEMS_FILE}..."
        )
        os.makedirs(os.path.dirname(LONG_PROBLEMS_FILE), exist_ok=True)
        with open(LONG_PROBLEMS_FILE, "w") as f:
            json.dump(long_problems_data, f, indent=2)
    else:
        print("No long problems found.")

    # 3. Process short problems
    print(f"Processing {len(short_problems_data)} short problems...")
    all_results = []

    # Process in chunks
    chunk_size = SAVE_INTERVAL
    total_chunks = (len(short_problems_data) + chunk_size - 1) // chunk_size

    for i in range(0, len(short_problems_data), chunk_size):
        chunk_idx = i // chunk_size + 1
        print(f"Processing chunk {chunk_idx} / {total_chunks}...")

        chunk = short_problems_data[i : i + chunk_size]
        prompts = []
        metadata = []  # Stores (index_in_chunk, language)

        for j, item in enumerate(chunk):
            for lang in LANGUAGES:
                prompts.append(item["_prompts"][lang])
                metadata.append((j, lang))

        # Generate for the whole chunk
        if prompts:
            print(f"Generating {len(prompts)} translations for this chunk...")
            outputs = llm.generate(prompts, sampling_params)

            # Process outputs
            # Initialize rows for this chunk with original data (removing _prompts)
            chunk_rows = [
                {k: v for k, v in item.items() if k != "_prompts"} for item in chunk
            ]

            for k, output in enumerate(outputs):
                idx_in_chunk, lang = metadata[k]
                generated_text = output.outputs[0].text.strip()
                chunk_rows[idx_in_chunk][lang] = generated_text

            all_results.extend(chunk_rows)

            # Save
            os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
            df = pd.DataFrame(all_results)
            df.to_csv(OUTPUT_FILE, index=False)
            print(f"Saved {len(all_results)} translations to {OUTPUT_FILE}")

    print(f"Finished. Saved all {len(all_results)} translations to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
