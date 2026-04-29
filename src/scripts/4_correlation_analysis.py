"""Analyze correlations between translation features and difficulty ratings."""

import pandas as pd
from scipy import stats
import argparse
import os
import re

# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_DATASET_PATH = "data/translation/amc_translations_local_29.csv"
METADATA_COLUMNS     = {"difficulty", "answer", "problem"}

# ── Output paths ───────────────────────────────────────────────────────────────

OUTPUT_FILE = "results/difficulty_proxies_correlation.csv"


def extract_metrics(text):
    """
    Extracts metrics related to length, symbolic density, and structural complexity.
    """
    if not isinstance(text, str):
        return {
            'char_len': 0, 'word_count': 0, 
            'latex_density': 0.0,
            'number_count': 0, 'operator_count': 0
        }

    # 1. Basic Length
    char_len = len(text)
    word_count = len(text.split())

    # 2. Symbolic Density (LaTeX content)
    # Corrected Regex: Matches literal $...$ OR \[...\] OR \(...\) without capture groups
    latex_matches = re.findall(r'\$.*?\$|\\\[.*?\\\]|\\\(.*?\\\)', text, re.DOTALL)
    latex_char_count = sum(len(m) for m in latex_matches)
    latex_density = latex_char_count / char_len if char_len > 0 else 0

    # 3. Number Count (integers or floats)
    numbers = re.findall(r'\d+(?:\.\d+)?', text)
    number_count = len(numbers)

    # 4. Operator Count (Structural Complexity Proxy)
    # Escaped the hyphen to avoid regex range errors
    operators = re.findall(r'[+\-*/=<>^]', text)
    operator_count = len(operators)

    return {
        'char_len': char_len,
        'word_count': word_count,
        'latex_density': latex_density,
        'number_count': number_count,
        'operator_count': operator_count
    }

def analyze_correlation(dataset_path):
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return

    print(f"Loading dataset from {dataset_path}...")
    try:
        df = pd.read_csv(dataset_path)
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    language_cols = [col for col in df.columns if col not in METADATA_COLUMNS]
    
    if df['difficulty'].isna().any():
        print(f"Warning: Found {df['difficulty'].isna().sum()} NaN values in 'difficulty'. Dropping these rows.")
        df = df.dropna(subset=['difficulty'])

    print(f"Analyzing {len(language_cols)} languages...")
    
    results = []

    for lang in language_cols:
        texts = df[lang].astype(str).tolist()
        difficulties = df['difficulty'].astype(float).tolist()

        metrics_list = [extract_metrics(t) for t in texts]
        
        char_lengths = [m['char_len'] for m in metrics_list]
        word_counts = [m['word_count'] for m in metrics_list]
        latex_densities = [m['latex_density'] for m in metrics_list]
        number_counts = [m['number_count'] for m in metrics_list]
        operator_counts = [m['operator_count'] for m in metrics_list]
        
        # Calculate Spearman correlations AND p-values
        sp_char_corr, sp_char_p = stats.spearmanr(char_lengths, difficulties)
        sp_word_corr, sp_word_p = stats.spearmanr(word_counts, difficulties)
        sp_latex_corr, sp_latex_p = stats.spearmanr(latex_densities, difficulties)
        sp_num_corr, sp_num_p = stats.spearmanr(number_counts, difficulties)
        sp_op_corr, sp_op_p = stats.spearmanr(operator_counts, difficulties)
        
        results.append({
            'Language': lang,
            'Char_Corr': sp_char_corr, 'Char_p': sp_char_p,
            'Word_Corr': sp_word_corr, 'Word_p': sp_word_p,
            'LaTeX_Corr': sp_latex_corr, 'LaTeX_p': sp_latex_p,
            'Num_Corr': sp_num_corr, 'Num_p': sp_num_p,
            'Op_Corr': sp_op_corr, 'Op_p': sp_op_p
        })

    results_df = pd.DataFrame(results)
    
    # Sort by absolute symbolic density correlation
    results_df['Abs_Sym_Density'] = results_df['LaTeX_Corr'].abs()
    results_df = results_df.sort_values('Abs_Sym_Density', ascending=False).drop(columns=['Abs_Sym_Density'])
    
    print("\nCorrelation Analysis Results (Spearman ρ and p-values):")
    print("="*120)
    print(results_df.to_string(index=False, float_format=lambda x: "{:.4f}".format(x)))
    print("="*120)

    # Averages (only averaging the correlations, averaging p-values is statistically unsound)
    print("\nAverage Spearman Correlations across all languages:")
    corr_cols = [c for c in results_df.columns if 'Corr' in c]
    print(results_df[corr_cols].mean(numeric_only=True).to_string(float_format=lambda x: "{:.4f}".format(x)))

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    results_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nDetailed results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze correlation between problem length and difficulty.")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET_PATH, help="Path to the dataset CSV")
    args = parser.parse_args()
    
    analyze_correlation(args.dataset)
