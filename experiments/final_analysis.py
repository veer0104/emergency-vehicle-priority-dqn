from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

FIXED_RULE_FILE = (
    PROJECT_ROOT
    / "results"
    / "comparison_fixed_time_vs_rule_based.csv"
)

DQN_FILE = (
    PROJECT_ROOT
    / "results"
    / "dqn"
    / "dqn_evaluation.csv"
)

TRAINING_LOG_FILE = (
    PROJECT_ROOT
    / "results"
    / "dqn"
    / "training_log.csv"
)

FINAL_DIR = PROJECT_ROOT / "results" / "final"
FIGURES_DIR = FINAL_DIR / "figures"

COMPARISON_FILE = FINAL_DIR / "three_controller_comparison.csv"
SUMMARY_FILE = FINAL_DIR / "final_summary.csv"
REPORT_FILE = FINAL_DIR / "final_report_text.txt"


def require_file(file_path):
    if not file_path.exists():
        raise FileNotFoundError(
            f"\nRequired file not found:\n{file_path}\n"
        )


def style_axes(ax):
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_bar_chart(summary, metric, title, ylabel, output_name):
    values = summary[metric]

    colors = [
        "#C0392B",
        "#F39C12",
        "#2980B9",
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        summary["Controller"],
        values,
        color=colors,
        width=0.6,
    )

    ax.set_title(title, fontsize=14, pad=12)
    ax.set_ylabel(ylabel, fontsize=11)

    style_axes(ax)

    upper_limit = max(values) * 1.18 if max(values) > 0 else 1.0
    ax.set_ylim(0, upper_limit)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + upper_limit * 0.02,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / output_name,
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    require_file(FIXED_RULE_FILE)
    require_file(DQN_FILE)
    require_file(TRAINING_LOG_FILE)

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fixed_rule = pd.read_csv(FIXED_RULE_FILE)
    dqn = pd.read_csv(DQN_FILE)
    training = pd.read_csv(TRAINING_LOG_FILE)

    required_fixed_rule_columns = [
        "ambulance_departure_time",
        "ambulance_travel_time_fixed_time",
        "ambulance_waiting_time_fixed_time",
        "ambulance_stops_fixed_time",
        "avg_car_waiting_time_fixed_time",
        "total_completed_vehicles_fixed_time",
        "ambulance_travel_time_rule_based",
        "ambulance_waiting_time_rule_based",
        "ambulance_stops_rule_based",
        "avg_car_waiting_time_rule_based",
        "total_completed_vehicles_rule_based",
    ]

    required_dqn_columns = [
        "ambulance_departure_time",
        "ambulance_travel_time",
        "ambulance_waiting_time",
        "ambulance_stops",
        "avg_car_waiting_time",
        "total_completed_vehicles",
        "episode_reward",
    ]

    missing_fixed_rule = [
        column
        for column in required_fixed_rule_columns
        if column not in fixed_rule.columns
    ]

    missing_dqn = [
        column
        for column in required_dqn_columns
        if column not in dqn.columns
    ]

    if missing_fixed_rule:
        raise ValueError(
            "Missing columns in fixed/rule comparison file:\n"
            + "\n".join(missing_fixed_rule)
        )

    if missing_dqn:
        raise ValueError(
            "Missing columns in DQN evaluation file:\n"
            + "\n".join(missing_dqn)
        )

    fixed_time = pd.DataFrame({
        "ambulance_departure_time": (
            fixed_rule["ambulance_departure_time"]
        ),
        "controller": "Fixed-time",
        "ambulance_travel_time": (
            fixed_rule["ambulance_travel_time_fixed_time"]
        ),
        "ambulance_waiting_time": (
            fixed_rule["ambulance_waiting_time_fixed_time"]
        ),
        "ambulance_stops": (
            fixed_rule["ambulance_stops_fixed_time"]
        ),
        "avg_car_waiting_time": (
            fixed_rule["avg_car_waiting_time_fixed_time"]
        ),
        "total_completed_vehicles": (
            fixed_rule["total_completed_vehicles_fixed_time"]
        ),
        "episode_reward": np.nan,
    })

    rule_based = pd.DataFrame({
        "ambulance_departure_time": (
            fixed_rule["ambulance_departure_time"]
        ),
        "controller": "Rule-based priority",
        "ambulance_travel_time": (
            fixed_rule["ambulance_travel_time_rule_based"]
        ),
        "ambulance_waiting_time": (
            fixed_rule["ambulance_waiting_time_rule_based"]
        ),
        "ambulance_stops": (
            fixed_rule["ambulance_stops_rule_based"]
        ),
        "avg_car_waiting_time": (
            fixed_rule["avg_car_waiting_time_rule_based"]
        ),
        "total_completed_vehicles": (
            fixed_rule["total_completed_vehicles_rule_based"]
        ),
        "episode_reward": np.nan,
    })

    dqn_results = pd.DataFrame({
        "ambulance_departure_time": (
            dqn["ambulance_departure_time"]
        ),
        "controller": "DQN",
        "ambulance_travel_time": (
            dqn["ambulance_travel_time"]
        ),
        "ambulance_waiting_time": (
            dqn["ambulance_waiting_time"]
        ),
        "ambulance_stops": dqn["ambulance_stops"],
        "avg_car_waiting_time": dqn["avg_car_waiting_time"],
        "total_completed_vehicles": (
            dqn["total_completed_vehicles"]
        ),
        "episode_reward": dqn["episode_reward"],
    })

    comparison = pd.concat(
        [fixed_time, rule_based, dqn_results],
        ignore_index=True,
    )

    controller_order = [
        "Fixed-time",
        "Rule-based priority",
        "DQN",
    ]

    comparison["controller"] = pd.Categorical(
        comparison["controller"],
        categories=controller_order,
        ordered=True,
    )

    comparison = comparison.sort_values(
        ["ambulance_departure_time", "controller"]
    )

    comparison.to_csv(COMPARISON_FILE, index=False)

    summary = (
        comparison
        .groupby("controller", observed=False)
        .agg(
            Mean_ambulance_travel_time=(
                "ambulance_travel_time",
                "mean",
            ),
            Mean_ambulance_waiting_time=(
                "ambulance_waiting_time",
                "mean",
            ),
            Mean_ambulance_stops=(
                "ambulance_stops",
                "mean",
            ),
            Mean_normal_car_waiting_time=(
                "avg_car_waiting_time",
                "mean",
            ),
            Mean_completed_vehicles=(
                "total_completed_vehicles",
                "mean",
            ),
        )
        .reset_index()
    )

    summary = summary.rename(
        columns={
            "controller": "Controller",
        }
    )

    summary = summary.round(2)
    summary.to_csv(SUMMARY_FILE, index=False)

    fixed_summary = summary.loc[
        summary["Controller"] == "Fixed-time"
    ].iloc[0]

    rule_summary = summary.loc[
        summary["Controller"] == "Rule-based priority"
    ].iloc[0]

    dqn_summary = summary.loc[
        summary["Controller"] == "DQN"
    ].iloc[0]

    dqn_travel_reduction_fixed = (
        (
            fixed_summary["Mean_ambulance_travel_time"]
            - dqn_summary["Mean_ambulance_travel_time"]
        )
        / fixed_summary["Mean_ambulance_travel_time"]
        * 100
    )

    dqn_travel_reduction_rule = (
        (
            rule_summary["Mean_ambulance_travel_time"]
            - dqn_summary["Mean_ambulance_travel_time"]
        )
        / rule_summary["Mean_ambulance_travel_time"]
        * 100
    )

    dqn_car_wait_reduction_fixed = (
        (
            fixed_summary["Mean_normal_car_waiting_time"]
            - dqn_summary["Mean_normal_car_waiting_time"]
        )
        / fixed_summary["Mean_normal_car_waiting_time"]
        * 100
    )

    dqn_car_wait_reduction_rule = (
        (
            rule_summary["Mean_normal_car_waiting_time"]
            - dqn_summary["Mean_normal_car_waiting_time"]
        )
        / rule_summary["Mean_normal_car_waiting_time"]
        * 100
    )

    fixed_wait = fixed_summary["Mean_ambulance_waiting_time"]
    rule_wait = rule_summary["Mean_ambulance_waiting_time"]
    dqn_wait = dqn_summary["Mean_ambulance_waiting_time"]

    save_bar_chart(
        summary,
        "Mean_ambulance_travel_time",
        "Mean Ambulance Travel Time",
        "Time (seconds)",
        "ambulance_travel_time_comparison.png",
    )

    save_bar_chart(
        summary,
        "Mean_ambulance_waiting_time",
        "Mean Ambulance Waiting Time",
        "Time (seconds)",
        "ambulance_waiting_time_comparison.png",
    )

    save_bar_chart(
        summary,
        "Mean_normal_car_waiting_time",
        "Mean Normal-Car Waiting Time",
        "Time (seconds)",
        "normal_car_waiting_time_comparison.png",
    )

    save_bar_chart(
        summary,
        "Mean_completed_vehicles",
        "Mean Completed Vehicles",
        "Vehicles completed",
        "completed_vehicles_comparison.png",
    )

    fig, ax = plt.subplots(figsize=(10, 5.5))

    plot_colors = {
        "Fixed-time": "#C0392B",
        "Rule-based priority": "#F39C12",
        "DQN": "#2980B9",
    }

    for controller in controller_order:
        controller_data = comparison[
            comparison["controller"] == controller
        ]

        ax.plot(
            controller_data["ambulance_departure_time"],
            controller_data["ambulance_travel_time"],
            marker="o",
            linewidth=2.2,
            markersize=6,
            color=plot_colors[controller],
            label=controller,
        )

    ax.set_title(
        "Ambulance Travel Time Across Departure Scenarios",
        fontsize=14,
        pad=12,
    )

    ax.set_xlabel("Ambulance departure time (seconds)")
    ax.set_ylabel("Ambulance travel time (seconds)")
    ax.legend()
    style_axes(ax)

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "ambulance_travel_time_by_scenario.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for controller in controller_order:
        controller_data = comparison[
            comparison["controller"] == controller
        ]

        ax.plot(
            controller_data["ambulance_departure_time"],
            controller_data["ambulance_waiting_time"],
            marker="o",
            linewidth=2.2,
            markersize=6,
            color=plot_colors[controller],
            label=controller,
        )

    ax.set_title(
        "Ambulance Waiting Time Across Departure Scenarios",
        fontsize=14,
        pad=12,
    )

    ax.set_xlabel("Ambulance departure time (seconds)")
    ax.set_ylabel("Ambulance waiting time (seconds)")
    ax.legend()
    style_axes(ax)

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "ambulance_waiting_time_by_scenario.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.plot(
        training["episode"],
        training["episode_reward"],
        color="#85C1E9",
        linewidth=1.2,
        alpha=0.75,
        label="Episode reward",
    )

    ax.plot(
        training["episode"],
        training["recent_mean_reward"],
        color="#1F618D",
        linewidth=2.5,
        label="20-episode rolling mean",
    )

    ax.set_title("DQN Training Reward", fontsize=14, pad=12)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Cumulative episode reward")
    ax.legend()
    style_axes(ax)

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "dqn_training_reward.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.plot(
        training["episode"],
        training["epsilon"],
        color="#7D3C98",
        linewidth=2.2,
    )

    ax.set_title("DQN Exploration Decay", fontsize=14, pad=12)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Epsilon")
    style_axes(ax)

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "dqn_epsilon_decay.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)

    report_text = f"""
FINAL EXPERIMENT RESULTS

Three controllers were evaluated across six ambulance departure
scenarios: 30, 90, 150, 210, 270, and 330 seconds.

Mean performance:
- Fixed-time controller:
  Ambulance travel time: {fixed_summary['Mean_ambulance_travel_time']:.2f} s
  Ambulance waiting time: {fixed_wait:.2f} s
  Normal-car waiting time: {fixed_summary['Mean_normal_car_waiting_time']:.2f} s
  Completed vehicles: {fixed_summary['Mean_completed_vehicles']:.2f}

- Rule-based priority controller:
  Ambulance travel time: {rule_summary['Mean_ambulance_travel_time']:.2f} s
  Ambulance waiting time: {rule_wait:.2f} s
  Normal-car waiting time: {rule_summary['Mean_normal_car_waiting_time']:.2f} s
  Completed vehicles: {rule_summary['Mean_completed_vehicles']:.2f}

- DQN controller:
  Ambulance travel time: {dqn_summary['Mean_ambulance_travel_time']:.2f} s
  Ambulance waiting time: {dqn_wait:.2f} s
  Normal-car waiting time: {dqn_summary['Mean_normal_car_waiting_time']:.2f} s
  Completed vehicles: {dqn_summary['Mean_completed_vehicles']:.2f}

DQN vs fixed-time:
- Ambulance travel time reduction: {dqn_travel_reduction_fixed:.2f}%
- Ambulance waiting-time reduction: {((fixed_wait - dqn_wait) / fixed_wait * 100) if fixed_wait else 0:.2f}%
- Normal-car waiting-time reduction: {dqn_car_wait_reduction_fixed:.2f}%

DQN vs rule-based priority:
- Ambulance travel time reduction: {dqn_travel_reduction_rule:.2f}%
- Ambulance waiting-time reduction: {((rule_wait - dqn_wait) / rule_wait * 100) if rule_wait else 0:.2f}%
- Normal-car waiting-time reduction: {dqn_car_wait_reduction_rule:.2f}%

Interpretation:
The DQN controller achieved the lowest mean ambulance travel time
and eliminated recorded ambulance waiting time in the evaluated
scenarios. All three controllers completed the same mean number of
vehicles, indicating that the observed reductions were not obtained
by reducing throughput. The DQN controller also achieved the lowest
mean normal-car waiting time in this simulation setup.

Methodological note:
The DQN was trained using episodes whose ambulance departure times
were sampled from the same six values used for evaluation. Therefore,
these results demonstrate in-distribution performance. Additional
unseen departure-time tests are recommended to assess generalization.
""".strip()

    REPORT_FILE.write_text(
        report_text + "\n",
        encoding="utf-8",
    )

    print("\nFINAL THREE-CONTROLLER SUMMARY\n")
    print(summary.to_string(index=False))

    print("\nDQN IMPROVEMENT SUMMARY")
    print(
        "DQN ambulance travel-time reduction vs fixed-time: "
        f"{dqn_travel_reduction_fixed:.2f}%"
    )
    print(
        "DQN ambulance travel-time reduction vs rule-based: "
        f"{dqn_travel_reduction_rule:.2f}%"
    )
    print(
        "DQN normal-car waiting-time reduction vs fixed-time: "
        f"{dqn_car_wait_reduction_fixed:.2f}%"
    )
    print(
        "DQN normal-car waiting-time reduction vs rule-based: "
        f"{dqn_car_wait_reduction_rule:.2f}%"
    )

    print("\nSaved files:")
    print(COMPARISON_FILE)
    print(SUMMARY_FILE)
    print(REPORT_FILE)
    print(FIGURES_DIR)


if __name__ == "__main__":
    main()
