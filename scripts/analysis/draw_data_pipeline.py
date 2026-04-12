"""
Data Processing & Dynamic Label Alignment pipeline diagram.
Sized for half a Beamer 16:9 slide.
Output: results/figures/data_pipeline.png  (300 DPI)
"""
from pathlib import Path
import graphviz

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "data_pipeline"

C_BG      = "#FFFFFF"
C_TEXT    = "#1A1A1A"
C_BORDER  = "#4C72B0"
C_RAW_BG  = "#FFF3E6"
C_RAW_BD  = "#DD8452"
C_PROC_BG = "#E6EEF8"
C_PROC_BD = "#4C72B0"
C_ALIGN_BG= "#E8F5E9"
C_ALIGN_BD= "#388E3C"
C_OUT_BG  = "#F5F0FF"
C_OUT_BD  = "#7B61A6"
C_ARROW   = "#555555"
C_DETAIL  = "#888888"


def build():
    dot = graphviz.Digraph("data_pipeline", format="png", engine="dot")

    dot.attr(
        rankdir="TB", bgcolor=C_BG, pad="0.5",
        ranksep="0.65", nodesep="0.6",
        fontname="Helvetica Neue", dpi="300",
        splines="polyline", newrank="true",
    )
    dot.attr("node",
        shape="box", style="rounded,filled", fillcolor="#FFFFFF",
        fontname="Helvetica Neue Bold", fontsize="18",
        fontcolor=C_TEXT, penwidth="2.0", margin="0.24,0.15",
    )
    dot.attr("edge",
        color=C_ARROW, penwidth="2.0", arrowsize="0.9", arrowhead="vee",
        fontname="Helvetica Neue Bold", fontsize="15",
    )

    # ═══════════════════════════════════════════════════════════
    # RAW DATA
    # ═══════════════════════════════════════════════════════════
    dot.node("raw", "Raw CSV\n38 011 char-level rows",
             fillcolor=C_RAW_BG, color=C_RAW_BD, fontsize="17")

    # ═══════════════════════════════════════════════════════════
    # GROUPING
    # ═══════════════════════════════════════════════════════════
    dot.node("group", "Sentence Grouping\n(by sentence_id)",
             fillcolor=C_PROC_BG, color=C_PROC_BD)

    dot.node("group_out",
             '1 064 sentences\n'
             'Each = text + intent + BIO list',
             shape="box", style="rounded,filled",
             fillcolor="#F5F7FA", color=C_DETAIL,
             fontsize="15", fontcolor=C_DETAIL,
             fontname="Helvetica Neue Bold")

    dot.edge("raw", "group")
    dot.edge("group", "group_out")

    # ═══════════════════════════════════════════════════════════
    # TOKENIZER
    # ═══════════════════════════════════════════════════════════
    dot.node("tok", "Sub-word Tokenizer\n(AutoTokenizer)",
             fillcolor=C_PROC_BG, color=C_PROC_BD)

    dot.edge("group_out", "tok")

    # ═══════════════════════════════════════════════════════════
    # ALIGNMENT  (key step)
    # ═══════════════════════════════════════════════════════════
    with dot.subgraph(name="cluster_align") as s:
        s.attr(
            label="Dynamic BIO Label Alignment  (Core Step)",
            style="rounded,filled", fillcolor="#F0FFF0", color=C_ALIGN_BD,
            penwidth="2.4", fontname="Helvetica Neue Bold", fontsize="18",
            fontcolor=C_ALIGN_BD, labeljust="c", labelloc="t", margin="20",
        )
        s.node("align",
               'For each token:\n'
               'start_char < end_char -> use BIO[start_char]\n'
               'Special token ([CLS],[PAD]) -> label = -100',
               fillcolor="#FFFFFF", color=C_ALIGN_BD,
               fontsize="16", fontname="Helvetica Neue Bold",
               fontcolor=C_TEXT, margin="0.24,0.14")

    dot.edge("tok", "align")

    # ═══════════════════════════════════════════════════════════
    # OUTPUT DATASET
    # ═══════════════════════════════════════════════════════════
    dot.node("dataset", "MaritimeDataset\n(PyTorch)",
             fillcolor=C_OUT_BG, color=C_OUT_BD, fontsize="18")

    dot.node("tensor_detail",
             'input_ids      [128]\n'
             'attention_mask  [128]\n'
             'intent_label    scalar\n'
             'labels (NER)    [128]',
             shape="note", fillcolor="#F5F0FF", color=C_OUT_BD,
             fontname="Courier Bold", fontsize="14", fontcolor="#333333",
             margin="0.20,0.12")

    dot.edge("align", "dataset")
    dot.edge("dataset", "tensor_detail", style="dashed", color=C_OUT_BD,
             arrowhead="none", penwidth="1.2")

    # ── same-rank hints ─────────────────────────────────────────
    with dot.subgraph() as r:
        r.attr(rank="same")
        r.node("dataset"); r.node("tensor_detail")

    # ── render ──────────────────────────────────────────────────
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
