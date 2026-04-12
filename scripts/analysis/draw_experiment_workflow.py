"""
Simplified horizontal experiment workflow for a single Beamer 16:9 slide.
One node per stage, left-to-right.
Output: results/figures/experiment_workflow_horizontal.png  (300 DPI)
"""
from pathlib import Path
import graphviz

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "experiment_workflow_horizontal"

C_BG     = "#FFFFFF"
C_TEXT   = "#1A1A1A"
C_BORDER = "#4C72B0"
C_ARROW  = "#4C72B0"
C_ACCENT = "#DD8452"
C_DEMO   = "#388E3C"


def build():
    dot = graphviz.Digraph("workflow", format="png", engine="dot")

    dot.attr(
        rankdir="LR", bgcolor=C_BG, pad="0.4",
        ranksep="0.7", nodesep="0.5",
        fontname="Helvetica Neue", dpi="300",
        splines="polyline",
    )

    dot.attr("node",
        shape="box", style="rounded,filled", fillcolor="#EDF2FA",
        color=C_BORDER, fontname="Helvetica Neue Bold", fontsize="20",
        fontcolor=C_TEXT, penwidth="2.4", margin="0.30,0.22",
        height="1.0",
    )

    dot.attr("edge",
        color=C_ARROW, penwidth="2.4", arrowsize="1.1", arrowhead="vee",
    )

    stages = [
        ("s1", "① Data\nPreparation",   "#FFF3E6", C_ACCENT),
        ("s2", "② Tokenisation\n& Alignment", "#E6EEF8", C_BORDER),
        ("s3", "③ Joint NLU\nModel",     "#E6EEF8", C_BORDER),
        ("s4", "④ Training\nV1 / V2",    "#FFF3E6", C_ACCENT),
        ("s5", "⑤ Evaluation\n& Analysis", "#EDF2FA", C_BORDER),
        ("s6", "⑥ Demo\nFastAPI + UI",   "#E8F5E9", C_DEMO),
    ]

    for nid, label, bg, bd in stages:
        dot.node(nid, label, fillcolor=bg, color=bd)

    for i in range(len(stages) - 1):
        dot.edge(stages[i][0], stages[i + 1][0])

    out = str(OUTPUT_FILE)
    dot.render(filename=out, cleanup=True)
    final = out if out.endswith(".png") else out + ".png"
    try:
        from PIL import Image
        img = Image.open(final)
        w, h = img.size
        print(f"   Size : {w} x {h} px  ({w/300:.1f} x {h/300:.1f} in @ 300 DPI)")
    except ImportError:
        pass
    print(f"Saved -> {final}")


if __name__ == "__main__":
    build()
