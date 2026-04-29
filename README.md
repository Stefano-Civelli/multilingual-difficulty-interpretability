# A Shared Geometry of Difficulty in Multilingual Language Models

Repository for the ACL short paper **"A Shared Geometry of Difficulty in Multilingual Language Models"**.

This repo contains the code used to translate Easy2Hard AMC problems, extract residual-stream activations from multilingual LLMs, train linear difficulty probes, and reproduce the paper figures. The main result is that problem difficulty is linearly decodable across languages, but the best layer depends on whether the probe is evaluated within-language or cross-lingually: shared cross-lingual difficulty representations peak earlier, while same-language probes peak later.

![Layer-wise cross-lingual transfer](results/paper_results/Llama-3.1-8B-Instruct/3_layer_transfer.png)

## Paper at a Glance

- **Task:** predict continuous Easy2Hard AMC difficulty scores from LLM residual activations.
- **Data:** AMC subset of Easy2Hard, translated from English into 20 additional languages.
- **Models:** LLaMA-3.1-8B-Instruct, LLaMA-3.2-3B-Instruct, LLaMA-3.2-1B-Instruct, and Qwen3-8B.
- **Probe:** one Ridge regression probe per language and transformer layer.
- **Metric:** Spearman correlation between predicted and ground-truth difficulty on a held-out test split.
- **Main finding:** shallow layers support stronger cross-lingual transfer; deeper layers specialize for same-language performance.

## Repository Layout

```text
.
|-- Multilingual_difficulty_probing_ACL2026_short_6Jan2026_New_3_april-3.pdf
|-- src/
|   |-- data.py                         # Easy2Hard loaders
|   |-- model.py                        # TransformerLens model loading + residual extraction
|   |-- probes.py                       # Probe metrics and sklearn probe helpers
|   |-- gpu_regressor.py                # Torch Ridge regressor used in the paper runs
|   `-- scripts/
|       |-- 1_gpt_translate_amc.py      # Generate GPT translations
|       |-- 2_vllm_translate_amc.py     # Generate local/vLLM translations
|       |-- 3_evaluate_translations.py  # COMET-Kiwi translation-quality check
|       |-- 4_correlation_analysis.py   # Surface-feature robustness analysis
|       |-- 5_train_local_multilingual_probes.py
|       `-- paper_results.py            # Recompute paper plots/statistics
|-- results/paper_results/              # Rendered figures from the paper
`-- data/                               # Generated CSVs live here; not tracked
```

## Setup

Use a CUDA machine for the full reproduction. CPU runs are possible for small smoke tests, but activation extraction and probe fitting for the 8B models are intended for GPU execution.

```bash
conda create -n multilingual-difficulty python=3.11 -y
conda activate multilingual-difficulty
python -m pip install --upgrade pip
python -m pip install \
  vllm \
  transformer-lens transformers datasets accelerate sentencepiece \
  pandas numpy scipy scikit-learn seaborn matplotlib tqdm joblib \
  openai unbabel-comet
```

You may also need Hugging Face access for gated LLaMA models:

```bash
huggingface-cli login
```

For GPT-based translation, set:

```bash
export OPENAI_API_KEY=...
```

## Reproducing the Paper

The paper pipeline has four stages. The repo includes final rendered figures in `results/paper_results/`, but the generated translation CSVs and activation caches are intentionally not committed because they are large and/or derived.

### 1. Build the Multilingual AMC CSV

Generate translations with the OpenAI API:

```bash
python -m src.scripts.1_gpt_translate_amc
```

This creates the multilingual AMC translation file used by the rest of the pipeline:

```text
data/translation/amc_translations_<translation-model>.csv
```

Use the same translation CSV for the quality checks, probe training, figure generation, and robustness analysis. The file should contain the original problem metadata plus one column per evaluated language; the paper setup uses English plus 20 translated languages.

Once this translation file is available, the fastest way to reproduce the main paper results is to run `paper_results.py`. It handles the paper model list, probe training, cached activations, figure generation, and summary statistics in one command.

Local translation with vLLM is also available:

```bash
python -m src.scripts.2_vllm_translate_amc
```

Edit `MODEL_NAME` in that script to switch between models such as `CohereLabs/aya-expanse-8b` and Qwen variants.

### 2. Check Translation Quality

Run COMET-Kiwi quality estimation:

```bash
python -m src.scripts.3_evaluate_translations
```

Expected output:

```text
data/translation/amc_translations_evaluation.csv
```

The paper reports high average COMET-Kiwi scores for most target languages and uses this as a sanity check against severe semantic distortion.

### 3. Fast Path: Regenerate Paper Figures and Statistics

Run the paper reproduction driver:

```bash
python -m src.scripts.paper_results
```

This script trains/evaluates local and global probes, then writes the heatmaps and strategy-comparison plots:

```text
1_spearman_matrix.png       # best Spearman for each train/test language pair
2_layer_matrix.png          # layer that maximizes each pair
3_layer_transfer.png        # layer-wise average transfer by test language
4_strategy_comparison.png   # global vs same-language vs English-transfer probes
```

Before running, check the constants at the top of `src/scripts/paper_results.py` if your translation file or output directory uses a different name.

### 4. Optional: Run a Single-Model Probe Experiment

Run one model at a time:

```bash
python -m src.scripts.5_train_local_multilingual_probes \
  --model-name meta-llama/Llama-3.1-8B-Instruct \
  --batch-size 2
```

Repeat for the paper models:

```bash
python -m src.scripts.5_train_local_multilingual_probes --model-name meta-llama/Llama-3.2-3B-Instruct --batch-size 2
python -m src.scripts.5_train_local_multilingual_probes --model-name meta-llama/Llama-3.2-1B-Instruct --batch-size 2
python -m src.scripts.5_train_local_multilingual_probes --model-name Qwen/Qwen3-8B --batch-size 2
```

This script:

1. loads the multilingual AMC CSV,
2. extracts `resid_post` activations at the final prompt token for every layer,
3. caches activations under `artifacts/<model>/amc_probes/`,
4. trains Ridge probes for each train language and layer,
5. selects `alpha` from `{10, 100, 1000}` on the dev split,
6. writes full/dev/unseen Spearman, R2, MAE, and RMSE results.

The train/dev/test split is fixed at `70/15/15` with `RANDOM_STATE = 42`.

For the paper figures shown in the PDF, direct output to `results/paper_results/` or compare against the already committed images there.

## Robustness Analysis

To reproduce the surface-feature control from Appendix E:

```bash
python -m src.scripts.4_correlation_analysis \
  --dataset data/translation/amc_translations_local_29.csv
```

Expected output:

```text
results/difficulty_proxies_correlation.csv
```

This computes Spearman correlations between difficulty and character count, word count, LaTeX density, number count, and operator count. In the paper, these correlations are substantially below the probe correlations, suggesting that the probes are not explained by simple translation-preserved surface cues.

## Expected Paper-Scale Results

The paper reports the following held-out trends across models:

| Model | Same-language Spearman | Cross-language Spearman | Same-language optimal layer | Cross-language optimal layer |
| --- | ---: | ---: | ---: | ---: |
| LLaMA-3.1-8B-Instruct | 0.816 +/- 0.020 | 0.775 +/- 0.021 | 30.14 | 15.73 |
| LLaMA-3.2-3B-Instruct | 0.799 +/- 0.023 | 0.761 +/- 0.025 | 24.10 | 9.16 |
| LLaMA-3.2-1B-Instruct | 0.792 +/- 0.020 | 0.753 +/- 0.025 | 14.24 | 6.49 |
| Qwen3-8B | 0.855 +/- 0.021 | 0.794 +/- 0.026 | 19.86 | 13.02 |

Small numerical differences can occur from dependency versions, GPU kernels, model revisions, and regenerated translations. The qualitative reproduction target is the depth separation: cross-lingual transfer should peak earlier than same-language probing.

## Practical Notes

- `src/model.py` uses TransformerLens `HookedTransformer.from_pretrained_no_processing(..., dtype="float16")`.
- Activations are extracted from `resid_post` at `token_pos = -1`.
- The scripts use chat templates by default where available.
- Large runs write activation caches with `joblib`; these files can be much larger than the CSV results.
- If a run fails because of GPU memory, reduce `--batch-size` first.
- The default paths in the scripts are experiment-specific. For clean reruns, inspect the path constants at the top of each script before launching long jobs.

## Citation

If you use this code or the multilingual AMC difficulty setup, please cite the paper:

```bibtex
@article{civelli2026shared,
  title={A Shared Geometry of Difficulty in Multilingual Language Models},
  author={Civelli, Stefano and Bernardelle, Pietro and Brunello, Nicol{\`o} and Demartini, Gianluca},
  journal={arXiv preprint arXiv:2601.12731},
  year={2026}
}
```
