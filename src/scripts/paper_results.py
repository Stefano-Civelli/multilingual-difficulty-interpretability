"""Train multilingual probes across models and render paper-ready result plots."""

import os
import joblib
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import stats
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from src.model import load_model, get_residual_activations
from src.probes import compute_regression_metrics
from src.gpu_regressor import TorchRidge

# ── Configuration ─────────────────────────────────────────────────────────────

MODELS_TO_PROCESS = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
    "Qwen/Qwen3-8B",
]
ALPHA_CANDIDATES = [10, 100, 1000]
TRAIN_FRACTION   = 0.70
DEV_FRACTION     = 0.15
TEST_FRACTION    = 0.15
RANDOM_STATE     = 42

DATASET_PATH = "data/translation/amc_translations_local_29.csv"  # amc_translations_local_29 | amc_translations_CohereLabs_aya-expanse-8b

# ── Output paths ───────────────────────────────────────────────────────────────

ACTIVATIONS_DIR_TEMPLATE = (
    "artifacts/[MODEL_NAME]/amc_probes/multilingual_activations_CohereLabs_aya-expanse-8b.joblib"
)
OUTPUT_DIR_ROOT = "paper_results_CohereLabs_aya-expanse-8b"

# ── Plot style ────────────────────────────────────────────────────────────────

class PlotStyle:
    FIG_SIZE_MATRIX = (14, 12)
    FIG_SIZE_LAYER_HEATMAP = (12, 6)
    FIG_SIZE_BAR = (16, 8)

    CMAP = "viridis"
    FONT_SIZE_AXIS = 18
    FONT_SIZE_TICKS = 18
    FONT_SIZE_LEGEND = 18  # Size for legend/colorbar numbers
    FONT_SIZE_ANNOT = 16

    BAR_PALETTE = "viridis"

    # Heatmap specific
    NUM_X_TICKS_LAYER = 10  # How many ticks to show on layer axis

    # Highlight box color
    BOX_COLOR = "red"
    BOX_LW = 3
    ANNOT_KWS = {"size": 16, "weight": "bold"}


sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({"font.size": PlotStyle.FONT_SIZE_TICKS})


def fmt_no_zero(val):
    """Formats float to string, removing leading zero (e.g., 0.85 -> .85)."""
    if pd.isna(val):
        return ""
    s = "{:.2f}".format(val)
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    if s == "1.00":  # Optional: save more space if strictly 1
        return "1."
    return s


# ==========================================
# 2. CORE LOGIC
# ==========================================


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


def get_cohens_d(x, y):
    """Calculate Cohen's d for effect size."""
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    return (np.mean(x) - np.mean(y)) / np.sqrt(
        ((nx - 1) * np.std(x, ddof=1) ** 2 + (ny - 1) * np.std(y, ddof=1) ** 2) / dof
    )


def load_data_and_activations(model_name, dataset_path, batch_size=2):
    """Loads dataset and activations (cached or computes them)."""

    # 1. Load Dataset
    df = pd.read_csv(dataset_path)
    exclude_cols = {"problem", "difficulty", "answer"}
    languages = [col for col in df.columns if col not in exclude_cols]
    labels = np.array(df["difficulty"].tolist()).astype(float)

    # 2. Load/Compute Activations
    model_alias = model_name.split("/")[-1]
    act_path = ACTIVATIONS_DIR_TEMPLATE.replace("[MODEL_NAME]", model_alias)

    activations = {}
    if os.path.exists(act_path):
        print(f"[{model_alias}] Loading cached activations...")
        activations = joblib.load(act_path)

    # Check for missing languages
    missing = [l for l in languages if l not in activations]
    if missing:
        print(f"[{model_alias}] Computing missing activations for: {missing}")
        model = load_model(model_name)
        for lang in tqdm(missing, desc="Computing Acts"):
            acts = get_residual_activations(
                model,
                df[lang].tolist(),
                batch_size=batch_size,
                apply_chat_template=True,
                token_pos=-1,
            )
            activations[lang] = {layer: t.cpu().numpy() for layer, t in acts.items()}

        # Cache them
        os.makedirs(os.path.dirname(act_path), exist_ok=True)
        joblib.dump(activations, act_path)
        del model
        torch.cuda.empty_cache()

    return languages, labels, activations


def train_local_probes_for_alpha(languages, labels, activations, train_idx, alpha):
    probes_by_train_lang = {}
    for train_lang in tqdm(languages, desc=f"Local Train (alpha={alpha})"):
        X_train_all = activations[train_lang]
        y_train = labels[train_idx]
        probes = {}
        for layer, acts in X_train_all.items():
            model = TorchRidge(alpha=alpha)
            model.fit(acts[train_idx], y_train)
            probes[layer] = model
        probes_by_train_lang[train_lang] = probes
    return probes_by_train_lang


def eval_local_probes(
    probes_by_train_lang, languages, labels, activations, eval_idx, collect_rows=False
):
    scores = []
    rows = []
    y_eval = labels[eval_idx]
    for train_lang in languages:
        probes = probes_by_train_lang[train_lang]
        for test_lang in languages:
            X_eval_all = activations[test_lang]
            for layer, model in probes.items():
                preds = model.predict(X_eval_all[layer][eval_idx])
                res = compute_regression_metrics(y_eval, preds)
                scores.append(res["spearman"])
                if collect_rows:
                    rows.append(
                        {
                            "probe_type": "Local",
                            "train_lang": train_lang,
                            "test_lang": test_lang,
                            "layer": layer,
                            "spearman": res["spearman"],
                        }
                    )
    return float(np.mean(scores)), rows


def train_global_probes_for_alpha(languages, labels, activations, train_idx, alpha):
    layers = list(activations[languages[0]].keys())
    x_train_global = {}
    for layer in layers:
        x_train_global[layer] = np.concatenate(
            [activations[lang][layer][train_idx] for lang in languages], axis=0
        )
    y_train_global = np.concatenate([labels[train_idx] for _ in languages], axis=0)

    probes = {}
    for layer in tqdm(layers, desc=f"Global Layers (alpha={alpha})"):
        model = TorchRidge(alpha=alpha)
        model.fit(x_train_global[layer], y_train_global)
        probes[layer] = model
    return probes


def eval_global_probes(probes, languages, labels, activations, eval_idx, collect_rows=False):
    scores = []
    rows = []
    y_eval = labels[eval_idx]
    for test_lang in languages:
        x_eval_all = activations[test_lang]
        for layer, model in probes.items():
            preds = model.predict(x_eval_all[layer][eval_idx])
            res = compute_regression_metrics(y_eval, preds)
            scores.append(res["spearman"])
            if collect_rows:
                rows.append(
                    {
                        "probe_type": "Global",
                        "train_lang": "Global",
                        "test_lang": test_lang,
                        "layer": layer,
                        "spearman": res["spearman"],
                    }
                )
    return float(np.mean(scores)), rows


def train_eval_probes(languages, labels, activations):
    """Select alphas on dev and evaluate final local/global probes on test."""
    indices = np.arange(len(labels))
    train_idx, dev_idx, test_idx = build_train_dev_test_split(indices, RANDOM_STATE)
    print(
        f"Split sizes -> train: {len(train_idx)}, dev: {len(dev_idx)}, test: {len(test_idx)}"
    )

    # 1) Select local alpha on dev
    best_local_alpha = None
    best_local_dev_score = -float("inf")
    best_local_probes = None
    print("Selecting Local alpha on dev split...")
    for alpha in ALPHA_CANDIDATES:
        local_probes = train_local_probes_for_alpha(
            languages, labels, activations, train_idx, alpha
        )
        dev_score, _ = eval_local_probes(
            local_probes, languages, labels, activations, dev_idx, collect_rows=False
        )
        print(f"[Local] alpha={alpha} dev mean spearman={dev_score:.4f}")
        if dev_score > best_local_dev_score:
            best_local_dev_score = dev_score
            best_local_alpha = alpha
            best_local_probes = local_probes

    # 2) Select global alpha on dev
    best_global_alpha = None
    best_global_dev_score = -float("inf")
    best_global_probes = None
    print("Selecting Global alpha on dev split...")
    for alpha in ALPHA_CANDIDATES:
        global_probes = train_global_probes_for_alpha(
            languages, labels, activations, train_idx, alpha
        )
        dev_score, _ = eval_global_probes(
            global_probes, languages, labels, activations, dev_idx, collect_rows=False
        )
        print(f"[Global] alpha={alpha} dev mean spearman={dev_score:.4f}")
        if dev_score > best_global_dev_score:
            best_global_dev_score = dev_score
            best_global_alpha = alpha
            best_global_probes = global_probes

    print(
        f"Selected alphas -> local: {best_local_alpha} (dev={best_local_dev_score:.4f}), "
        f"global: {best_global_alpha} (dev={best_global_dev_score:.4f})"
    )

    # 3) Final evaluation on unseen test split with selected alphas
    _, local_rows = eval_local_probes(
        best_local_probes, languages, labels, activations, test_idx, collect_rows=True
    )
    _, global_rows = eval_global_probes(
        best_global_probes, languages, labels, activations, test_idx, collect_rows=True
    )

    selected = {
        "local_alpha": best_local_alpha,
        "global_alpha": best_global_alpha,
        "train_size": len(train_idx),
        "dev_size": len(dev_idx),
        "test_size": len(test_idx),
    }
    return pd.DataFrame(local_rows + global_rows), selected


# ==========================================
# 3. PLOTTING FUNCTIONS
# ==========================================


def plot_transfer_matrix(df_local, output_path):
    """Image 1: Matrix with Spearman accuracies (No leading zeros)."""
    max_scores = (
        df_local.groupby(["train_lang", "test_lang"])["spearman"].max().reset_index()
    )
    pivot = max_scores.pivot(index="train_lang", columns="test_lang", values="spearman")

    # Create custom labels matrix (removing leading zeros)
    annot_labels = pivot.map(fmt_no_zero)

    plt.figure(figsize=PlotStyle.FIG_SIZE_MATRIX)

    # Note: We pass annot_labels to 'annot' and use fmt=""
    ax = sns.heatmap(
        pivot,
        annot=annot_labels,
        fmt="",  # Must be empty string when annot is text
        cmap=PlotStyle.CMAP,
        annot_kws=PlotStyle.ANNOT_KWS,  # Uses the Bold/Size settings
        cbar_kws={"label": "Max Spearman Correlation"},
    )

    # Control tick size
    ax.tick_params(axis="both", which="major", labelsize=PlotStyle.FONT_SIZE_TICKS)

    # Control colorbar size
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=PlotStyle.FONT_SIZE_LEGEND)
    cbar.set_label("Max Spearman Correlation", size=PlotStyle.FONT_SIZE_LEGEND)

    # Draw boxes around column maxima
    rows, cols = pivot.shape
    for j in range(cols):
        max_row_idx = np.argmax(pivot.iloc[:, j].values)
        rect = Rectangle(
            (j + 0.05, max_row_idx + 0.05),
            0.9,
            0.9,
            fill=False,
            edgecolor=PlotStyle.BOX_COLOR,
            lw=PlotStyle.BOX_LW,
            clip_on=False,
        )
        ax.add_patch(rect)

    plt.xlabel("Test Language", fontsize=PlotStyle.FONT_SIZE_AXIS)
    plt.ylabel("Train Language", fontsize=PlotStyle.FONT_SIZE_AXIS)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, "1_spearman_matrix.png"), dpi=300)
    plt.close()


def plot_optimal_layer_matrix(df_local, output_path):
    """Image 2: Matrix with optimal layers."""
    idx = df_local.groupby(["train_lang", "test_lang"])["spearman"].idxmax()
    best_layers = df_local.loc[idx]
    pivot = best_layers.pivot(index="train_lang", columns="test_lang", values="layer")

    plt.figure(figsize=PlotStyle.FIG_SIZE_MATRIX)
    # Using a max correlation matrix just to locate where to put the red boxes
    pivot_score = (
        df_local.groupby(["train_lang", "test_lang"])["spearman"]
        .max()
        .reset_index()
        .pivot(index="train_lang", columns="test_lang", values="spearman")
    )

    ax = sns.heatmap(
        pivot,
        annot=True,
        fmt=".0f",
        cmap=PlotStyle.CMAP,
        annot_kws=PlotStyle.ANNOT_KWS,
        cbar_kws={"label": "Optimal Layer"},
    )

    # Control tick size
    ax.tick_params(axis="both", which="major", labelsize=PlotStyle.FONT_SIZE_TICKS)

    # Control colorbar size
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=PlotStyle.FONT_SIZE_LEGEND)
    cbar.set_label("Optimal Layer", size=PlotStyle.FONT_SIZE_LEGEND)

    # Draw boxes
    rows, cols = pivot.shape
    for j in range(cols):
        max_row_idx = np.argmax(pivot_score.iloc[:, j].values)
        rect = Rectangle(
            (j + 0.05, max_row_idx + 0.05),
            0.9,
            0.9,
            fill=False,
            edgecolor=PlotStyle.BOX_COLOR,
            lw=PlotStyle.BOX_LW,
            clip_on=False,
        )
        ax.add_patch(rect)

    plt.xlabel("Test Language", fontsize=PlotStyle.FONT_SIZE_AXIS)
    plt.ylabel("Train Language", fontsize=PlotStyle.FONT_SIZE_AXIS)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, "2_layer_matrix.png"), dpi=300)
    plt.close()


def plot_layer_transfer_heatmap(df_local, output_path):
    """Image 3: Layer-wise performance transfer (Avg over train langs)."""
    # Avg over train languages for every (test_lang, layer) pair
    avg_transfer = (
        df_local.groupby(["test_lang", "layer"])["spearman"].mean().reset_index()
    )
    pivot = avg_transfer.pivot(index="test_lang", columns="layer", values="spearman")

    plt.figure(figsize=PlotStyle.FIG_SIZE_LAYER_HEATMAP)
    ax = sns.heatmap(
        pivot, annot=False, cmap=PlotStyle.CMAP, cbar_kws={"label": "Avg Spearman"}
    )

    # Control colorbar size
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=PlotStyle.FONT_SIZE_LEGEND)
    cbar.set_label("Avg Spearman", size=PlotStyle.FONT_SIZE_LEGEND)

    # Control Y-tick size (X-ticks are handled below)
    ax.tick_params(axis="y", labelsize=PlotStyle.FONT_SIZE_TICKS)

    # Fix X-Ticks to not be crowded
    all_layers = pivot.columns.tolist()
    tick_indices = np.linspace(
        0, len(all_layers) - 1, PlotStyle.NUM_X_TICKS_LAYER, dtype=int
    )
    plt.xticks(
        ticks=tick_indices + 0.5,
        labels=[all_layers[i] for i in tick_indices],
        fontsize=PlotStyle.FONT_SIZE_TICKS,
        rotation=0,
    )

    plt.ylabel("Test Language", fontsize=PlotStyle.FONT_SIZE_AXIS)
    plt.xlabel("Layer", fontsize=PlotStyle.FONT_SIZE_AXIS)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, "3_layer_transfer.png"), dpi=300)
    plt.close()


def plot_comparison_bars(df_all, output_path):
    """Image 4: Bar plot with Global vs Local vs English."""

    # Extract Max Spearman for each strategy

    # 1. Global
    df_global = df_all[df_all["probe_type"] == "Global"]
    global_max = (
        df_global.groupby("test_lang")["spearman"]
        .max()
        .reset_index()
        .rename(columns={"spearman": "Global Probe"})
    )

    # 2. Local (Same Language)
    df_local = df_all[df_all["probe_type"] == "Local"]
    same_lang = df_local[df_local["train_lang"] == df_local["test_lang"]]
    local_max = (
        same_lang.groupby("test_lang")["spearman"]
        .max()
        .reset_index()
        .rename(columns={"spearman": "Same-Language Probe"})
    )

    # 3. English Transfer
    eng_trans = df_local[df_local["train_lang"] == "English"]
    eng_max = (
        eng_trans.groupby("test_lang")["spearman"]
        .max()
        .reset_index()
        .rename(columns={"spearman": "English Transfer"})
    )

    # Merge
    merged = pd.merge(global_max, local_max, on="test_lang")
    merged = pd.merge(merged, eng_max, on="test_lang")

    melted = merged.melt(
        id_vars="test_lang",
        value_vars=["Global Probe", "Same-Language Probe", "English Transfer"],
        var_name="Strategy",
        value_name="Spearman",
    )

    # Sort by Same-Language performance
    order = local_max.sort_values("Same-Language Probe", ascending=False)["test_lang"]

    plt.figure(figsize=PlotStyle.FIG_SIZE_BAR)
    ax = sns.barplot(
        data=melted,
        x="test_lang",
        y="Spearman",
        hue="Strategy",
        order=order,
        palette=PlotStyle.BAR_PALETTE,
    )

    # Set Y-axis limit starting from 0.5
    ax.set_ylim(0.5, 0.9)

    # Define ticks and bold the 0.5 one
    ticks = [0.5, 0.6, 0.7, 0.8, 0.9]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{x:.1f}" for x in ticks], fontsize=PlotStyle.FONT_SIZE_TICKS)

    # Bold the label corresponding to 0.5
    for label in ax.get_yticklabels():
        if label.get_text() == "0.5":
            label.set_fontweight("bold")

    plt.xticks(rotation=45, ha="right", fontsize=PlotStyle.FONT_SIZE_TICKS)
    plt.xlabel("", fontsize=PlotStyle.FONT_SIZE_AXIS)
    plt.ylabel("Max Spearman Correlation", fontsize=PlotStyle.FONT_SIZE_AXIS)
    plt.legend(fontsize=PlotStyle.FONT_SIZE_ANNOT)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, "4_strategy_comparison.png"), dpi=300)
    plt.close()


# ==========================================
# 4. STATS CALCULATION
# ==========================================

def calculate_and_print_stats(df_local, df_global, model_name):
    print(f"\n{'='*20}\nSTATISTICS FOR {model_name}\n{'='*20}")

    # 1. Prepare Data Matrix
    idx = df_local.groupby(["train_lang", "test_lang"])["spearman"].idxmax()
    df_optimal = df_local.loc[idx].copy()

    # Pivot to create the 2D array (Rows=Train, Cols=Test)
    pivot_matrix = df_optimal.pivot(
        index="train_lang", columns="test_lang", values="spearman"
    )
    array_2d = pivot_matrix.values
    n_langs = array_2d.shape[0]

    # 2. Your Loop Logic (Extract Diag vs Off-Diag Average)
    diag_elems = np.zeros((n_langs,))
    non_diag_elems = np.zeros((n_langs,))

    for i in range(n_langs):
        row = array_2d[i, :]
        diag_elem = row[i]
        non_diag_elem = np.delete(row, i)
        avg_non_diag = np.mean(non_diag_elem)

        diag_elems[i] = diag_elem
        non_diag_elems[i] = avg_non_diag

    print(f"ROW WISE MEAN: {np.mean(diag_elems):.4f} vs {np.mean(non_diag_elems):.4f}")

    # 3. Perform Statistical Tests (Paired)
    print("--- 1. Matrix Spearman Accuracy (Diagonal vs Avg Off-Diagonal) ---")

    # Basic Stats
    print(
        f"Diagonal (In-Lang):       Mean={np.mean(diag_elems):.4f}, Std={np.std(diag_elems):.4f}"
    )
    print(
        f"Off-Diagonal (Transfer):  Mean={np.mean(non_diag_elems):.4f}, Std={np.std(non_diag_elems):.4f}"
    )

    # A. Paired T-Test (Parametric)
    t_stat, p_val_t = stats.ttest_rel(diag_elems, non_diag_elems)
    print(f"\nPaired T-Test:            t={t_stat:.4f}, p={p_val_t:.4e}")

    # B. Wilcoxon Signed-Rank Test (Non-Parametric)
    w_stat, p_val_w = stats.wilcoxon(diag_elems, non_diag_elems)
    print(f"Wilcoxon Signed-Rank:     stat={w_stat:.4f}, p={p_val_w:.4e}")

    # Effect Size (Cohen's d for paired samples)
    diff = diag_elems - non_diag_elems
    d_val = np.mean(diff) / np.std(diff, ddof=1)
    print(f"Effect Size (Paired d):   d={d_val:.4f}")

    if p_val_w < 0.05:
        print(">> RESULT: Statistically Significant Difference (p < 0.05)")
    else:
        print(">> RESULT: NO Statistically Significant Difference")

    diag_elems = np.zeros((n_langs,))
    non_diag_elems = np.zeros((n_langs,))

    for i in range(n_langs):
        col = array_2d[:, i]
        diag_elem = col[i]
        non_diag_elem = np.delete(col, i)
        avg_non_diag = np.mean(non_diag_elem)

        diag_elems[i] = diag_elem
        non_diag_elems[i] = avg_non_diag

    print(
        f"COLUMN WISE MEAN: {np.mean(diag_elems):.4f} vs {np.mean(non_diag_elems):.4f}"
    )

    # 3. Perform Statistical Tests (Paired)
    print("--- 1. Matrix Spearman Accuracy (Diagonal vs Avg Off-Diagonal) ---")

    # Basic Stats
    print(
        f"Diagonal (In-Lang):       Mean={np.mean(diag_elems):.4f}, Std={np.std(diag_elems):.4f}"
    )
    print(
        f"Off-Diagonal (Transfer):  Mean={np.mean(non_diag_elems):.4f}, Std={np.std(non_diag_elems):.4f}"
    )

    # A. Paired T-Test (Parametric)
    t_stat, p_val_t = stats.ttest_rel(diag_elems, non_diag_elems)
    print(f"\nPaired T-Test:            t={t_stat:.4f}, p={p_val_t:.4e}")

    # B. Wilcoxon Signed-Rank Test (Non-Parametric)
    w_stat, p_val_w = stats.wilcoxon(diag_elems, non_diag_elems)
    print(f"Wilcoxon Signed-Rank:     stat={w_stat:.4f}, p={p_val_w:.4e}")

    # Effect Size (Cohen's d for paired samples)
    diff = diag_elems - non_diag_elems
    d_val = np.mean(diff) / np.std(diff, ddof=1)
    print(f"Effect Size (Paired d):   d={d_val:.4f}")

    if p_val_w < 0.05:
        print(">> RESULT: Statistically Significant Difference (p < 0.05)")
    else:
        print(">> RESULT: NO Statistically Significant Difference")

    # 4. Optimal Layer Stats
    # Get optimal layer numbers
    layer_pivot = df_optimal.pivot(
        index="train_lang", columns="test_lang", values="layer"
    )
    layer_vals = layer_pivot.values

    diag_layers = np.diag(layer_vals)
    off_diag_layers = layer_vals[~np.eye(layer_vals.shape[0], dtype=bool)]

    print("\n--- 2. Matrix Optimal Layers ---")
    print(
        f"Diagonal (In-Lang): Mean={np.mean(diag_layers):.2f}, Std={np.std(diag_layers):.2f}"
    )
    print(
        f"Off-Diagonal (Transfer): Mean={np.mean(off_diag_layers):.2f}, Std={np.std(off_diag_layers):.2f}"
    )

    mode_diag = stats.mode(diag_layers, keepdims=True)
    mode_off_diag = stats.mode(off_diag_layers, keepdims=True)

    print(f"Diagonal (In-Lang): Mode={mode_diag.mode[0]}, Count={mode_diag.count[0]}")
    print(
        f"Off-Diagonal (Transfer): Mode={mode_off_diag.mode[0]}, Count={mode_off_diag.count[0]}"
    )

    # 5. Global vs Others Win Margin
    global_max = df_global.groupby("test_lang")["spearman"].max()
    local_max = df_optimal[
        df_optimal["train_lang"] == df_optimal["test_lang"]
    ].set_index("test_lang")["spearman"]

    eng_mask = (df_optimal["train_lang"] == "English") & (
        df_optimal["test_lang"] != "English"
    )
    eng_max = df_optimal[eng_mask].set_index("test_lang")["spearman"]

    # Align indices
    common_langs = global_max.index.intersection(local_max.index)
    diff_vs_local = global_max[common_langs] - local_max[common_langs]

    common_langs_eng = global_max.index.intersection(eng_max.index)
    diff_vs_eng = global_max[common_langs_eng] - eng_max[common_langs_eng]

    print("\n--- 3. Global Probe Win Margins ---")
    print(
        f"Vs Local (Same-Lang): Avg Improvement = {diff_vs_local.mean():.4f} (Global - Local)"
    )
    print(
        f"Vs English Transfer: Avg Improvement = {diff_vs_eng.mean():.4f} (Global - English)"
    )
    print("\n")

    print("--- 4. Transfer Drop using Diagonal-Optimal Layer ---")
    print("(Delta = Best Score for (train, test) - Score for (train, test) using train's best layer)")
    
    # Filter for diagonal entries to find best layer for each language
    df_diag = df_local[df_local["train_lang"] == df_local["test_lang"]]
    
    # Find best layer for each diagonal entry
    idx_diag_best = df_diag.groupby("train_lang")["spearman"].idxmax()
    df_diag_best = df_diag.loc[idx_diag_best]
    
    # Map: train_lang -> optimal_layer_for_diagonal
    best_layer_diag_map = df_diag_best.set_index("train_lang")["layer"].to_dict()
    
    deltas_4 = []
    
    unique_langs = df_local["train_lang"].unique()
    
    for lang in unique_langs:
        if lang not in best_layer_diag_map:
            continue
            
        opt_layer_diag = best_layer_diag_map[lang]
        
        # Get all transfer targets for this train_lang
        mask_trans = (df_local["train_lang"] == lang) & (df_local["test_lang"] != lang)
        df_trans = df_local[mask_trans]
        
        if df_trans.empty:
            continue
            
        # Get unique test langs for this train lang
        test_langs = df_trans["test_lang"].unique()
        
        for t_lang in test_langs:
            # 1. Best score possible for this transfer pair
            pair_data = df_trans[df_trans["test_lang"] == t_lang]
            score_own_best = pair_data["spearman"].max()
            
            # 2. Score using diagonal's optimal layer
            score_at_diag_layer_val = pair_data.loc[pair_data["layer"] == opt_layer_diag, "spearman"]
            if score_at_diag_layer_val.empty:
                continue
            score_at_diag_layer = score_at_diag_layer_val.values[0]
            
            # Delta positive means we lost performance by using the diagonal layer
            deltas_4.append(score_own_best - score_at_diag_layer)
            
    print(f"Mean Delta (Transfer Drop): {np.mean(deltas_4):.4f}")
    if deltas_4:
        print(f"Std Delta: {np.std(deltas_4):.4f}")
    print("\n")


    print("--- 5. Diagonal Drop using Transfer-Mode Layer ---")
    print("(Delta = Best Score for (train, train) - Score for (train, train) using mode of transfer best layers)")
    
    deltas_5 = []
    
    for lang in unique_langs:
        # Diagonal info
        mask_diag = (df_local["train_lang"] == lang) & (df_local["test_lang"] == lang)
        df_l_diag = df_local[mask_diag]
        if df_l_diag.empty:
            continue
            
        score_diag_best = df_l_diag["spearman"].max()
        
        # Transfer info to find mode
        mask_trans = (df_local["train_lang"] == lang) & (df_local["test_lang"] != lang)
        df_lang_trans = df_local[mask_trans]
        
        if df_lang_trans.empty:
            continue
            
        # Find best layer for each transfer language
        idx_best = df_lang_trans.groupby("test_lang")["spearman"].idxmax()
        best_layers_trans = df_lang_trans.loc[idx_best, "layer"].values
        
        if len(best_layers_trans) == 0:
            continue
            
        # Compute Mode of these optimal layers
        mode_res = stats.mode(best_layers_trans, keepdims=True)
        mode_layer = mode_res.mode[0]
        
        # Get diagonal score at this mode layer
        score_at_mode_val = df_l_diag.loc[df_l_diag["layer"] == mode_layer, "spearman"]
        
        if score_at_mode_val.empty:
            continue
        score_at_mode = score_at_mode_val.values[0]
            
        deltas_5.append(score_diag_best - score_at_mode)
            
    print(f"Mean Delta (Diagonal Drop): {np.mean(deltas_5):.4f}")
    if deltas_5:
        print(f"Std Delta: {np.std(deltas_5):.4f}")
    print("\n")


# ==========================================
# 5. MAIN EXECUTION
# ==========================================


def main():
    for model_name in MODELS_TO_PROCESS:
        model_alias = model_name.split("/")[-1]
        print(f"\nProcessing Model: {model_alias}")

        # Setup Output
        model_out_dir = os.path.join(OUTPUT_DIR_ROOT, model_alias)
        os.makedirs(model_out_dir, exist_ok=True)

        # Cache Path
        cache_path = os.path.join(model_out_dir, "probe_results_dev_selection_70_15_15.csv")

        if os.path.exists(cache_path):
            print(f"Loading cached results from {cache_path}...")
            df_results = pd.read_csv(cache_path)
        else:
            # 1. Load Data
            languages, labels, activations = load_data_and_activations(
                model_name, DATASET_PATH
            )

            # 2. Train Probes
            df_results, selected = train_eval_probes(languages, labels, activations)

            # Save to cache
            print(f"Saving results to {cache_path}...")
            df_results.to_csv(cache_path, index=False)
            print(
                f"Saved with selected alphas: local={selected['local_alpha']}, "
                f"global={selected['global_alpha']} (train/dev/test={selected['train_size']}/{selected['dev_size']}/{selected['test_size']})"
            )

        # Split into Local and Global for specific plotting needs
        df_local = df_results[df_results["probe_type"] == "Local"].copy()

        # 3. Generate Images
        print("Generating images...")
        plot_transfer_matrix(df_local, model_out_dir)
        plot_optimal_layer_matrix(df_local, model_out_dir)
        plot_layer_transfer_heatmap(df_local, model_out_dir)
        plot_comparison_bars(df_results, model_out_dir)

        # 4. Print Statistics
        calculate_and_print_stats(
            df_local, df_results[df_results["probe_type"] == "Global"], model_alias
        )


if __name__ == "__main__":
    main()
