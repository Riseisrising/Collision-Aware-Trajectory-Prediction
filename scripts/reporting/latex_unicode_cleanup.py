from pathlib import Path

from collision_aware_trajectory_prediction.paths import REPORTS_DIR


REPLACEMENTS = {
    "\u2014": "---",
    "\u00d7": r"$\times$",
    "\u2192": r"$\rightarrow$",
    "\u201c": "``",
    "\u201d": "''",
    "\u00b0": r"$^\circ$",
    "Mart\u00edn-Mart\u00edn": "Martin-Martin",
    "Daum\u00e9": "Daume",
    "Veli\u010dkovi\u0107": "Velickovic",
    "Li\u00f2": "Lio",
    "\u0107": "c",
    "\u010d": "c",
    "\u00e9": "e",
    "\u00ed": "i",
    "\u00f2": "o",
    "\u2500": "-",
    "\u5b50\u8868": "subtable",
}


def main():
    path = REPORTS_DIR / "group_latest_latex" / "egpaper_for_review.tex"
    text = path.read_text(encoding="utf-8")
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    remaining = sorted({ch for ch in text if ord(ch) > 127})
    print("remaining non-ascii:", [hex(ord(ch)) for ch in remaining])


if __name__ == "__main__":
    main()
