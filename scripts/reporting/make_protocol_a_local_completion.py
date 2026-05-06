import argparse
from pathlib import Path

import pandas as pd

from collision_aware_trajectory_prediction.paths import REPORTS_DIR, RESULTS_DIR

GROUP_TABLE_DIR = REPORTS_DIR / "group_latest_latex" / "tables"

GROUP_EXISTING = {
    ("univ", "baseline"),
    ("zara2", "baseline"),
    ("univ", "hinge"),
    ("zara2", "hinge"),
    ("univ", "exp"),
    ("zara2", "exp"),
    ("univ", "inv"),
    ("zara2", "inv"),
    ("univ", "gauss"),
    ("zara2", "gauss"),
    ("univ", "ecp"),
    ("zara2", "ecp"),
}

DATASET_ORDER = ["eth", "hotel", "univ", "zara1", "zara2"]
LOSS_ORDER = [
    "baseline",
    "hinge",
    "exp",
    "inv",
    "gauss",
    "ecp",
    "analytic",
    "ttc",
    "social_mask",
]
DISPLAY_DATASET = {
    "eth": "ETH",
    "hotel": "HOTEL",
    "univ": "UNIV",
    "zara1": "ZARA1",
    "zara2": "ZARA2",
}
DISPLAY_LOSS = {
    "baseline": "Baseline",
    "hinge": "Hinge",
    "exp": "Exp",
    "inv": "Inv",
    "gauss": "Gauss",
    "ecp": "ECP",
    "analytic": "Analytic",
    "ttc": "TTC",
    "social_mask": "Social-mask",
}


def fmt(value):
    if pd.isna(value):
        return "--"
    return f"{float(value):.3f}"


def note_for(row, baseline_rows):
    loss = row["Method"]
    if loss == "baseline":
        return "Local reference"
    key = row["Dataset"]
    baseline = baseline_rows.loc[key]
    col_delta = float(baseline["ColRate_avg"]) - float(row["ColRate_avg"])
    ade_delta = float(row["ADE"]) - float(baseline["ADE"])
    if col_delta > 0.005 and ade_delta <= 0.02:
        return "ColRate gain"
    if col_delta > 0.005:
        return "Safer, ADE tradeoff"
    if col_delta < -0.005:
        return "ColRate worse"
    return "Similar ColRate"


def latex_escape(text):
    return str(text).replace("_", "\\_")


def make_rows(df, include_losses, baseline_rows):
    rows = []
    for _, row in df.iterrows():
        loss = row["Method"]
        dataset = row["Dataset"]
        if loss not in include_losses:
            continue
        rows.append(
            " & ".join(
                [
                    DISPLAY_DATASET[dataset],
                    DISPLAY_LOSS[loss],
                    "--" if loss == "baseline" else fmt(row["lambda_col"]),
                    "--" if loss == "baseline" else fmt(row["d_min"]),
                    fmt(row["ADE"]),
                    fmt(row["FDE"]),
                    fmt(row["ColRate_avg"]),
                    fmt(row["ColRate_minADE"]),
                    latex_escape(note_for(row, baseline_rows)),
                ]
            )
            + r" \\"
        )
    return rows


def table_block(caption, label, rows):
    body = "\n".join(rows)
    return rf"""
\begin{{table*}}[htbp]
\centering
\tiny
\renewcommand{{\arraystretch}}{{0.98}}
\setlength{{\tabcolsep}}{{2.4pt}}
\begin{{tabular}}{{|l|l|c|c|c|c|c|c|l|}}
\hline
Dataset & Loss & $\lambda$ & $d_{{\min}}$ & ADE & FDE & ColRate$_{{avg}}$ & ColRate$_{{minADE}}$ & Note \\
\hline\hline
{body}
\hline
\end{{tabular}}
\caption{{{caption}}}
\label{{{label}}}
\end{{table*}}
""".strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(RESULTS_DIR / "stageD_final_test_k20_with_methods.csv"),
        help="Local full-run K=20 CSV.",
    )
    parser.add_argument(
        "--output",
        default=str(GROUP_TABLE_DIR / "protocol_a_local_completion.tex"),
        help="Output LaTeX table file.",
    )
    parser.add_argument(
        "--csv-output",
        default=str(GROUP_TABLE_DIR / "protocol_a_local_completion.csv"),
        help="Output audit CSV file.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df["Dataset"] = df["Dataset"].str.lower()
    df["Method"] = df["Method"].str.lower()
    df = df[df["Dataset"].isin(DATASET_ORDER) & df["Method"].isin(LOSS_ORDER)].copy()
    df["dataset_order"] = df["Dataset"].map({v: i for i, v in enumerate(DATASET_ORDER)})
    df["loss_order"] = df["Method"].map({v: i for i, v in enumerate(LOSS_ORDER)})
    df = df.sort_values(["loss_order", "dataset_order"])

    missing = df[
        ~df.apply(lambda row: (row["Dataset"], row["Method"]) in GROUP_EXISTING, axis=1)
    ].copy()
    baseline_rows = df[df["Method"] == "baseline"].set_index("Dataset")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_output = Path(args.csv_output)
    csv_output.parent.mkdir(parents=True, exist_ok=True)

    missing[
        [
            "Dataset",
            "Method",
            "lambda_col",
            "d_min",
            "ADE",
            "FDE",
            "ColRate_avg",
            "ColRate_minADE",
            "MeanPenetration",
            "MinDist_p10",
        ]
    ].to_csv(csv_output, index=False)

    all_rows = make_rows(
        missing,
        set(LOSS_ORDER),
        baseline_rows,
    )

    text = "\n\n".join(
        [
            r"""\noindent\textbf{Local completion of Protocol A.}
The Protocol A table above is kept exactly as in the group draft. Table~\ref{tab:protocol_a_local_completion} only adds missing rows from our local full 250-epoch, K=20, seed-0 runs. Overlapping UNIV/ZARA2 rows already present in the group table are intentionally not replaced.""",
            table_block(
                "Protocol A local completion from local full 250-epoch K=20 runs. This table supplements missing dataset/loss combinations without replacing rows already present in the group draft.",
                "tab:protocol_a_local_completion",
                all_rows,
            ),
        ]
    )
    output.write_text(text + "\n", encoding="utf-8")

    print(f"Wrote {output}")
    print(f"Wrote {csv_output}")
    print(f"Supplement rows: {len(missing)}")
    print(f"Combined table rows: {len(all_rows)}")


if __name__ == "__main__":
    main()
