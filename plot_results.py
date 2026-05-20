import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

RESULTS_DIR = "results"
OUTPUT_DIR = "plots"
WINDOW_SIZE = 50
MAX_EPISODES = 1000

EXPERIMENTS = {
    "DQN": "dqn_none_1k_v3.csv",
    "Double DQN": "ddqn_none_1k.csv",
    "Dueling DQN": "dueling_dqn_none_1k.csv",
    "Dueling DDQN": "dueling_ddqn_none_1k.csv",
    "Dueling DQN + Safe Mask": "dueling_dqn_safe_1k.csv",
}

COLORS = {
    "DQN": "#1f77b4",
    "Double DQN": "#ff7f0e",
    "Dueling DQN": "#2ca02c",
    "Dueling DDQN": "#d62728",
    "Dueling DQN + Safe Mask": "#9467bd",
}

DEATH_REASONS = ["hit_wall", "hit_self", "starvation"]
DEATH_COLORS = {
    "hit_wall": "#d62728",
    "hit_self": "#ff7f0e",
    "starvation": "#2ca02c",
}


def resolve_csv_path(file_name):
    results_path = os.path.join(RESULTS_DIR, file_name)
    if os.path.exists(results_path):
        return results_path
    if os.path.exists(file_name):
        return file_name
    return results_path


def load_data():
    data = {}
    for label, file_name in EXPERIMENTS.items():
        csv_path = resolve_csv_path(file_name)
        if not os.path.exists(csv_path):
            print(f"[skip] Missing CSV: {csv_path}")
            continue

        df = pd.read_csv(csv_path)
        df.columns = [column.strip() for column in df.columns]
        for column in ["Episode", "Steps", "Avg_Steps", "Score", "Mask_Triggers", "Epsilon"]:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        df = df.dropna(subset=["Episode"]).copy()
        if MAX_EPISODES is not None and len(df) > MAX_EPISODES:
            print(f"[trim] {label}: using last {MAX_EPISODES} of {len(df)} rows")
            df = df.tail(MAX_EPISODES).copy()
            df["Episode"] = np.arange(1, len(df) + 1)

        data[label] = df
        print(f"[load] {label}: {csv_path} ({len(data[label])} episodes)")
    return data


def setup_plot(title, ylabel):
    plt.figure(figsize=(12, 6))
    plt.title(title, fontsize=15, fontweight="bold")
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.35)


def save_plot(filename):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[save] {output_path}")


def plot_curve(data_dict, column, title, ylabel, filename, raw_alpha=0.16):
    setup_plot(title, ylabel)

    for label, df in data_dict.items():
        if column not in df.columns:
            print(f"[skip] {label} has no column: {column}")
            continue

        color = COLORS.get(label)
        episodes = df["Episode"]
        values = df[column]
        smoothed = values.rolling(window=WINDOW_SIZE, min_periods=1).mean()

        plt.plot(episodes, values, color=color, alpha=raw_alpha, linewidth=1.0)
        plt.plot(episodes, smoothed, color=color, linewidth=2.4, label=label)

    plt.legend(loc="upper left", fontsize=10)
    save_plot(filename)


def plot_score_and_steps(data_dict):
    plot_curve(
        data_dict,
        column="Score",
        title=f"Score Comparison (Moving Average Window = {WINDOW_SIZE})",
        ylabel="Score",
        filename="score_comparison.png",
    )
    plot_curve(
        data_dict,
        column="Steps",
        title=f"Survival Steps Comparison (Moving Average Window = {WINDOW_SIZE})",
        ylabel="Steps",
        filename="survival_steps_comparison.png",
    )

    if any("Avg_Steps" in df.columns for df in data_dict.values()):
        plot_curve(
            data_dict,
            column="Avg_Steps",
            title="Average Survival Steps Reported by Training",
            ylabel="Avg Steps",
            filename="avg_survival_steps_comparison.png",
            raw_alpha=0.0,
        )


def plot_death_reasons(data_dict):
    models = []
    percentages = {reason: [] for reason in DEATH_REASONS}

    for label, df in data_dict.items():
        if "Death_Reason" not in df.columns:
            print(f"[skip] {label} has no Death_Reason column")
            continue

        models.append(label)
        counts = df["Death_Reason"].fillna("none").value_counts()
        total = max(len(df), 1)
        for reason in DEATH_REASONS:
            percentages[reason].append(counts.get(reason, 0) / total * 100.0)

    if not models:
        return

    plt.figure(figsize=(12, 6))
    indices = np.arange(len(models))
    bottom = np.zeros(len(models))

    for reason in DEATH_REASONS:
        values = np.array(percentages[reason])
        plt.bar(
            indices,
            values,
            bottom=bottom,
            label=reason,
            color=DEATH_COLORS[reason],
            alpha=0.85,
        )

        for index, value in enumerate(values):
            if value >= 5.0:
                plt.text(
                    index,
                    bottom[index] + value / 2.0,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
        bottom += values

    plt.title("Death Reason Distribution", fontsize=15, fontweight="bold")
    plt.ylabel("Percentage (%)", fontsize=12)
    plt.xticks(indices, models, rotation=15, ha="right")
    plt.ylim(0, 100)
    plt.legend(loc="upper right")
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    save_plot("death_reason_distribution.png")


def get_mask_triggers_per_episode(df):
    triggers = pd.to_numeric(df["Mask_Triggers"], errors="coerce").fillna(0)
    if triggers.empty:
        return triggers
    if triggers.is_monotonic_increasing:
        return triggers.diff().fillna(triggers.iloc[0]).clip(lower=0)
    return triggers.clip(lower=0)


def plot_mask_triggers(data_dict):
    setup_plot(
        title=f"Safe Mask Corrections per Episode (Moving Average Window = {WINDOW_SIZE})",
        ylabel="Mask Corrections",
    )

    plotted = False
    for label, df in data_dict.items():
        if "Mask_Triggers" not in df.columns:
            continue

        per_episode = get_mask_triggers_per_episode(df)
        if per_episode.sum() <= 0:
            continue

        plotted = True
        color = COLORS.get(label)
        episodes = df["Episode"]
        smoothed = per_episode.rolling(window=WINDOW_SIZE, min_periods=1).mean()

        plt.plot(episodes, per_episode, color=color, alpha=0.18, linewidth=1.0)
        plt.plot(episodes, smoothed, color=color, linewidth=2.4, label=label)

    if not plotted:
        plt.close()
        print("[skip] No positive Mask_Triggers data found")
        return

    plt.legend(loc="upper left", fontsize=10)
    save_plot("mask_triggers_per_episode.png")


def plot_final_scores(data_dict):
    labels = []
    best_scores = []
    last100_scores = []
    last100_steps = []

    for label, df in data_dict.items():
        labels.append(label)
        best_scores.append(df["Score"].max() if "Score" in df.columns else 0)
        last100_scores.append(df["Score"].tail(100).mean() if "Score" in df.columns else 0)
        last100_steps.append(df["Steps"].tail(100).mean() if "Steps" in df.columns else 0)

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.28

    plt.figure(figsize=(12, 6))
    plt.bar(x - width, best_scores, width, label="Best Score", color="#4c78a8")
    plt.bar(x, last100_scores, width, label="Last100 Avg Score", color="#f58518")
    plt.bar(x + width, last100_steps, width, label="Last100 Avg Steps", color="#54a24b")
    plt.title("Final Performance Summary", fontsize=15, fontweight="bold")
    plt.ylabel("Value", fontsize=12)
    plt.xticks(x, labels, rotation=15, ha="right")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    save_plot("final_performance_summary.png")


def build_summary(data_dict):
    rows = []
    for label, df in data_dict.items():
        death_counts = df["Death_Reason"].fillna("none").value_counts() if "Death_Reason" in df.columns else {}
        mask_triggers = df["Mask_Triggers"].iloc[-1] if "Mask_Triggers" in df.columns and len(df) else 0

        rows.append(
            {
                "Model": label,
                "Episodes": len(df),
                "Best_Score": df["Score"].max() if "Score" in df.columns else np.nan,
                "Last100_Avg_Score": df["Score"].tail(100).mean() if "Score" in df.columns else np.nan,
                "Last100_Avg_Steps": df["Steps"].tail(100).mean() if "Steps" in df.columns else np.nan,
                "Total_Mask_Triggers": mask_triggers,
                "Hit_Wall": death_counts.get("hit_wall", 0),
                "Hit_Self": death_counts.get("hit_self", 0),
                "Starvation": death_counts.get("starvation", 0),
            }
        )

    summary = pd.DataFrame(rows)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "summary_metrics.csv")
    summary.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[save] {output_path}")
    print(summary.to_string(index=False))


def main():
    print("Loading training result CSV files...")
    data_dict = load_data()
    if not data_dict:
        print("No CSV files were loaded. Please check RESULTS_DIR and EXPERIMENTS.")
        return

    plot_score_and_steps(data_dict)
    plot_death_reasons(data_dict)
    plot_mask_triggers(data_dict)
    plot_final_scores(data_dict)
    build_summary(data_dict)
    print(f"Done. Figures and summary are saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
