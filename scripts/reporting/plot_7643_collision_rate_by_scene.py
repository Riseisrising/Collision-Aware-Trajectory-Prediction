import argparse
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

from collision_aware_trajectory_prediction.paths import EXTERNAL_INPUTS_DIR, MPLCONFIG_DIR, REPORTS_DIR

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib.pyplot as plt


SHEET_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _cell_col(ref):
    match = re.match(r"([A-Z]+)", ref)
    if not match:
        return 0
    col = 0
    for ch in match.group(1):
        col = col * 26 + ord(ch) - ord("A") + 1
    return col - 1


def _shared_strings(zf):
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    strings = []
    for item in root.findall(f"{SHEET_NS}si"):
        strings.append("".join(t.text or "" for t in item.iter(f"{SHEET_NS}t")))
    return strings


def _sheet_path_by_name(zf, sheet_name):
    workbook = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rid_to_target = {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in rels
        if rel.attrib.get("Target")
    }
    for sheet in workbook.find(f"{SHEET_NS}sheets"):
        if sheet.attrib.get("name") == sheet_name:
            rid = sheet.attrib[f"{REL_NS}id"]
            target = rid_to_target[rid].replace("\\", "/")
            return "xl/" + target.lstrip("/")
    raise KeyError(f"Sheet not found: {sheet_name}")


def _read_sheet_rows(xlsx_path, sheet_name):
    with zipfile.ZipFile(xlsx_path) as zf:
        strings = _shared_strings(zf)
        sheet_path = _sheet_path_by_name(zf, sheet_name)
        root = ET.fromstring(zf.read(sheet_path))
        rows = []
        for row in root.find(f"{SHEET_NS}sheetData").findall(f"{SHEET_NS}row"):
            values = {}
            for cell in row.findall(f"{SHEET_NS}c"):
                col = _cell_col(cell.attrib.get("r", "A"))
                value_node = cell.find(f"{SHEET_NS}v")
                value = "" if value_node is None else value_node.text or ""
                if cell.attrib.get("t") == "s" and value:
                    value = strings[int(value)]
                values[col] = value
            if values:
                rows.append([values.get(i, "") for i in range(max(values) + 1)])
        return rows


def _as_float(value):
    if value in ("", None):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_baseline_collision_rates(xlsx_path):
    rows = _read_sheet_rows(xlsx_path, "baseline")
    header = rows[0]
    col = {name: idx for idx, name in enumerate(header)}
    required = ["Dataset", "Model", "ColRate_avg"]
    missing = [name for name in required if name not in col]
    if missing:
        raise ValueError(f"Missing required columns in baseline sheet: {missing}")

    data = {}
    for row in rows[1:]:
        if len(row) <= max(col[name] for name in required):
            continue
        dataset = row[col["Dataset"]].strip()
        model = row[col["Model"]].strip()
        colrate = _as_float(row[col["ColRate_avg"]])
        if not dataset or not model or colrate is None:
            continue
        data.setdefault(model, {})[dataset] = colrate
    return data


def load_stgcnn_loss_collision_rates(xlsx_path):
    rows = _read_sheet_rows(xlsx_path, "STGCNN-loss")
    header = rows[0]
    col = {name: idx for idx, name in enumerate(header)}
    required = ["Dataset", "Model", "Collision loss", "EPOCHS", "ColRate_avg"]
    missing = [name for name in required if name not in col]
    if missing:
        raise ValueError(f"Missing required columns in STGCNN-loss sheet: {missing}")

    data = {}
    for row in rows[2:]:
        if len(row) <= max(col[name] for name in required):
            continue
        dataset = row[col["Dataset"]].strip()
        model = row[col["Model"]].strip()
        loss = row[col["Collision loss"]].strip()
        epochs = _as_float(row[col["EPOCHS"]])
        colrate = _as_float(row[col["ColRate_avg"]])
        if not dataset or model != "STGCNN" or not loss or colrate is None:
            continue
        # Keep the comparable full-run block. Later rows contain short or warm-start
        # ZARA2-only probes and should not be mixed into a scene-level comparison.
        if epochs != 250:
            continue
        data.setdefault(loss.strip().lower(), {})[dataset] = colrate
    return data


def plot_baseline_collision_rate_by_scene(data, output_png, output_pdf=None):
    datasets = ["eth", "hotel", "univ", "zara1", "zara2"]
    model_order = ["STGCNN", "LSTM", "GAT"]
    colors = {
        "STGCNN": "#1f77b4",
        "LSTM": "#ff7f0e",
        "GAT": "#2ca02c",
    }

    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=220)
    x = list(range(len(datasets)))

    for model in model_order:
        if model not in data:
            continue
        y = [data[model].get(ds) for ds in datasets]
        ax.plot(
            x,
            y,
            marker="o",
            linewidth=2.5,
            markersize=7,
            label=model,
            color=colors.get(model),
        )

    ax.set_title("Collision rate varies strongly by scene", fontsize=18, pad=12)
    ax.set_xlabel("Scene", fontsize=13)
    ax.set_ylabel(r"Collision rate, ColRate$_{avg}$", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(["ETH", "Hotel", "Univ", "Zara1", "Zara2"], fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", color="#dddddd", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03))

    # Annotate the dense scene because it drives the visual conclusion.
    univ_idx = datasets.index("univ")
    stgcnn_univ = data.get("STGCNN", {}).get("univ")
    if stgcnn_univ is not None:
        ax.annotate(
            "Dense scene",
            xy=(univ_idx, stgcnn_univ),
            xytext=(univ_idx + 0.25, min(0.96, stgcnn_univ + 0.08)),
            arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#555555"},
            fontsize=11,
            color="#333333",
        )

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight")
    if output_pdf is not None:
        fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_stgcnn_loss_collision_rate_by_scene(data, output_png, output_pdf=None):
    datasets = ["univ", "zara2"]
    loss_order = ["baseline", "hinge", "exp", "inv", "gauss", "ecp"]
    labels = {
        "baseline": "baseline",
        "hinge": "hinge",
        "exp": "exp",
        "inv": "inv",
        "gauss": "gauss",
        "ecp": "ecp",
    }
    colors = {
        "baseline": "#1f77b4",
        "hinge": "#2ca02c",
        "exp": "#ff7f0e",
        "inv": "#9467bd",
        "gauss": "#8c564b",
        "ecp": "#d62728",
    }

    fig, ax = plt.subplots(figsize=(10.2, 5.5), dpi=220)
    x = list(range(len(datasets)))
    width = 0.12
    offsets = {
        loss: (idx - (len(loss_order) - 1) / 2) * width
        for idx, loss in enumerate(loss_order)
    }

    for loss in loss_order:
        if loss not in data:
            continue
        y = [data[loss].get(ds) for ds in datasets]
        xpos = [base + offsets[loss] for base in x]
        ax.bar(
            xpos,
            y,
            width=width * 0.92,
            label=labels.get(loss, loss),
            color=colors.get(loss),
            edgecolor="white",
            linewidth=0.8,
        )

    ax.set_title("STGCNN collision-aware losses by scene", fontsize=18, pad=12)
    ax.set_xlabel("Scene", fontsize=13)
    ax.set_ylabel(r"Collision rate, ColRate$_{avg}$", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(["Univ", "Zara2"], fontsize=12)
    ax.set_ylim(0.35, 0.91)
    ax.grid(axis="y", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04))

    baseline = data.get("baseline", {})
    hinge = data.get("hinge", {})
    if "zara2" in baseline and "zara2" in hinge:
        improvement = (baseline["zara2"] - hinge["zara2"]) / baseline["zara2"] * 100
        ax.annotate(
            f"hinge reduces\nZara2 by {improvement:.1f}%",
            xy=(1 + offsets["hinge"], hinge["zara2"]),
            xytext=(1.17, 0.55),
            arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#555555"},
            fontsize=10.5,
            color="#333333",
        )

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight")
    if output_pdf is not None:
        fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(EXTERNAL_INPUTS_DIR / "7643-results.xlsx"),
        help="Path to 7643-results.xlsx",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPORTS_DIR / "independent_report" / "figures"),
        help="Directory for generated figures",
    )
    parser.add_argument(
        "--sheet",
        choices=["baseline", "stgcnn-loss"],
        default="stgcnn-loss",
        help="Which workbook sheet to plot",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if args.sheet == "baseline":
        data = load_baseline_collision_rates(Path(args.input))
        output_png = output_dir / "7643_collision_rate_by_scene.png"
        output_pdf = output_dir / "7643_collision_rate_by_scene.pdf"
        plot_baseline_collision_rate_by_scene(data, output_png, output_pdf)
    else:
        data = load_stgcnn_loss_collision_rates(Path(args.input))
        output_png = output_dir / "7643_stgcnn_loss_colrate_by_scene.png"
        output_pdf = output_dir / "7643_stgcnn_loss_colrate_by_scene.pdf"
        plot_stgcnn_loss_collision_rate_by_scene(data, output_png, output_pdf)

    print(f"Wrote {output_png}")
    print(f"Wrote {output_pdf}")
    for model, values in data.items():
        ordered = ", ".join(f"{ds}={values.get(ds, float('nan')):.3f}" for ds in ["eth", "hotel", "univ", "zara1", "zara2"])
        print(f"{model}: {ordered}")


if __name__ == "__main__":
    main()
