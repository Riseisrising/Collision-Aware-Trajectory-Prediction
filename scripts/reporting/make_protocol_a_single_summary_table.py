from pathlib import Path

import pandas as pd

from collision_aware_trajectory_prediction.paths import REPORTS_DIR, RESULTS_DIR

GROUP_REPORT_DIR = REPORTS_DIR / "group_latest_latex"
MAIN_TEX = GROUP_REPORT_DIR / "egpaper_for_review.tex"
LOCAL_CSV = RESULTS_DIR / "stageD_final_test_k20_with_methods.csv"
AUDIT_CSV = GROUP_REPORT_DIR / "protocol_a_single_summary_audit.csv"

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


# Values already present in the group draft. These are intentionally preserved.
GROUP_ROWS = {
    ("univ", "baseline"): ("--", "--", 0.474, 0.857, 0.862, 0.859),
    ("zara2", "baseline"): ("--", "--", 0.305, 0.497, 0.432, 0.407),
    ("univ", "hinge"): (1, 0.2, 0.528, 0.961, 0.873, 0.868),
    ("zara2", "hinge"): (1, 0.2, 0.314, 0.501, 0.417, 0.389),
    ("univ", "exp"): (1, 0.2, 0.485, 0.872, 0.871, 0.859),
    ("zara2", "exp"): (1, 0.2, 0.309, 0.499, 0.429, 0.394),
    ("univ", "inv"): (1, 0.2, 0.535, 0.891, 0.847, 0.861),
    ("zara2", "inv"): (1, 0.2, 0.361, 0.559, 0.472, 0.479),
    ("univ", "gauss"): (1, 0.2, 0.486, 0.880, 0.861, 0.866),
    ("zara2", "gauss"): (1, 0.2, 0.312, 0.492, 0.448, 0.426),
    ("univ", "ecp"): (1, 0.2, 0.478, 0.846, 0.883, 0.887),
    ("zara2", "ecp"): (1, 0.2, 0.340, 0.544, 0.440, 0.441),
}


def fmt_num(value):
    if value == "--":
        return "--"
    return f"{float(value):.3f}"


def load_local_rows():
    df = pd.read_csv(LOCAL_CSV)
    df["Dataset"] = df["Dataset"].str.lower()
    df["Method"] = df["Method"].str.lower()
    df = df[df["Dataset"].isin(DATASET_ORDER) & df["Method"].isin(LOSS_ORDER)].copy()
    return {
        (row["Dataset"], row["Method"]): row
        for _, row in df.iterrows()
    }


def build_complete_rows():
    local = load_local_rows()
    rows = []
    for dataset in DATASET_ORDER:
        for loss in LOSS_ORDER:
            key = (dataset, loss)
            if key in GROUP_ROWS:
                lam, d_min, ade, fde, col_avg, col_minade = GROUP_ROWS[key]
                source = "Group"
            else:
                row = local[key]
                lam = "--" if loss == "baseline" else row["lambda_col"]
                d_min = "--" if loss == "baseline" else row["d_min"]
                ade = row["ADE"]
                fde = row["FDE"]
                col_avg = row["ColRate_avg"]
                col_minade = row["ColRate_minADE"]
                source = "Local"
            rows.append(
                {
                    "dataset": dataset,
                    "loss": loss,
                    "lambda": lam,
                    "d_min": d_min,
                    "ADE": ade,
                    "FDE": fde,
                    "ColRate_avg": col_avg,
                    "ColRate_minADE": col_minade,
                    "source": source,
                }
            )
    return rows


def latex_table(rows):
    lines = []
    current_dataset = None
    for row in rows:
        if current_dataset is not None and row["dataset"] != current_dataset:
            lines.append(r"\hline")
        current_dataset = row["dataset"]
        lines.append(
            " & ".join(
                [
                    DISPLAY_DATASET[row["dataset"]],
                    DISPLAY_LOSS[row["loss"]],
                    fmt_num(row["lambda"]),
                    fmt_num(row["d_min"]),
                    fmt_num(row["ADE"]),
                    fmt_num(row["FDE"]),
                    fmt_num(row["ColRate_avg"]),
                    fmt_num(row["ColRate_minADE"]),
                ]
            )
            + r" \\"
        )

    body = "\n".join(lines)
    return rf"""
\subsection{{Protocol A: Full Sweep Evaluation}}
\vspace{{0.2cm}}

\begin{{table*}}[p]
\centering
\tiny
\renewcommand{{\arraystretch}}{{0.92}}
\setlength{{\tabcolsep}}{{2.8pt}}
\begin{{tabular}}{{|l|l|c|c|c|c|c|c|}}
\hline
Dataset & Loss & $\lambda$ & $d_{{\min}}$ & ADE & FDE & ColRate$_{{avg}}$ & ColRate$_{{minADE}}$ \\
\hline\hline
{body}
\hline
\end{{tabular}}
\caption{{Protocol A full sweep summary across eight collision-aware losses and five ETH/UCY scenes. All models are evaluated with K=20 samples; lower collision rates are better.}}
\label{{tab:protocol_a_full_sweep_complete}}
\end{{table*}}

\noindent\textbf{{Key observation.}} \textbf{{Protocol A remains weak overall.}} The completed sweep confirms the group draft's conclusion: training collision-aware objectives from scratch rarely yields a consistent safety improvement without accuracy tradeoff. Sparse scenes such as ETH and HOTEL show some collision-rate reductions for hinge, ECP, analytic, or Gaussian losses, but these gains are scene-dependent and often accompanied by ADE/FDE degradation. UNIV remains structurally difficult because dense group motion makes raw collision rate less diagnostic.
""".strip()


def replace_protocol_a(block):
    text = MAIN_TEX.read_text(encoding="utf-8")
    start_marker = r"\subsection{Protocol A: Full Sweep Evaluation}"
    end_marker = r"\vspace{0.2cm}" + "\n" + r"\subsection{Protocol B: Fine-Tuning Sweep}"
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    new_text = text[:start] + block + "\n\n" + text[end:]
    MAIN_TEX.write_text(new_text, encoding="utf-8")


def main():
    rows = build_complete_rows()
    pd.DataFrame(rows).to_csv(AUDIT_CSV, index=False)
    replace_protocol_a(latex_table(rows))
    print(f"Wrote one-table Protocol A summary into {MAIN_TEX}")
    print(f"Wrote audit CSV to {AUDIT_CSV}")
    print(f"Rows: {len(rows)}")


if __name__ == "__main__":
    main()
