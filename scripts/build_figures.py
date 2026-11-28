#!/usr/bin/env python3
"""Compile the TikZ/pgfplots figures in figures/tikz/ into figures/*.pdf.

The figures read their data from figures/data/ (written by scripts/analyze_v1.py and
scripts/make_diagrams.py). The graphical abstract is also rendered as a 600 dpi PNG, the
format MethodsX asks for. fig_workflow is built first because the graphical abstract includes it.
"""
import os, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIKZ = os.path.join(ROOT, "figures", "tikz")
FIG = os.path.join(ROOT, "figures")
ORDER = ["fig_workflow", "fig_strata", "fig_cv_error", "fig_design", "graphical_abstract"]


def main():
    for name in ORDER:
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                           cwd=TIKZ, capture_output=True, text=True)
        if r.returncode != 0:
            log = open(os.path.join(TIKZ, f"{name}.log"), errors="replace").read()
            i = log.find("\n!")
            sys.exit(f"{name}: LaTeX error\n{log[i:i + 600]}")
        shutil.copy(os.path.join(TIKZ, f"{name}.pdf"), os.path.join(FIG, f"{name}.pdf"))
        for ext in ("aux", "log"):
            p = os.path.join(TIKZ, f"{name}.{ext}")
            if os.path.exists(p):
                os.remove(p)
    subprocess.run(["pdftoppm", "-r", "600", "-png", "-singlefile", os.path.join(FIG, "graphical_abstract.pdf"),
                    os.path.join(FIG, "graphical_abstract")], check=True)
    print("built: " + ", ".join(ORDER))


if __name__ == "__main__":
    main()
