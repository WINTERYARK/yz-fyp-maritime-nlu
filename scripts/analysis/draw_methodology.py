"""
Generate a Methodology / Model Architecture diagram (minimal formulas).
Sized for half a Beamer 16:9 slide.
Output: results/figures/methodology_architecture.png  (300 DPI)
"""
from pathlib import Path
import graphviz

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "methodology_architecture"

C_BG       = "#FFFFFF"
C_BORDER   = "#4C72B0"
C_NODE     = "#FFFFFF"
C_ARROW    = "#4C72B0"
C_ACCENT   = "#DD8452"
C_TEXT     = "#1A1A1A"
C_V1_BG   = "#FFF3E6"
C_V2_BG   = "#E6EEF8"
C_ENC_BG  = "#E6EEF8"
C_LOSS_BG = "#F5F0FF"
C_LOSS_BD = "#7B61A6"
C_FORM    = "#444444"


def build():
    dot = graphviz.Digraph("methodology", format="png", engine="dot")

    dot.attr(
        rankdir="TB", bgcolor=C_BG, pad="0.5",
        ranksep="0.6", nodesep="0.7",
        fontname="Helvetica Neue", dpi="300",
        splines="polyline", newrank="true",
    )
    dot.attr("node",
        shape="box", style="rounded,filled", fillcolor=C_NODE,
        color=C_BORDER, fontname="Helvetica Neue Bold", fontsize="18",
        fontcolor=C_TEXT, penwidth="2.0", margin="0.24,0.16",
    )
    dot.attr("edge",
        color=C_ARROW, penwidth="2.0", arrowsize="0.9", arrowhead="vee",
    )

    # ── Input ───────────────────────────────────────────────────
    dot.node("input", "Input Text  x",
             shape="box", style="rounded,filled,bold",
             fillcolor="#F9F9F9", color="#999999", fontsize="18")

    # ── Tokenizer ───────────────────────────────────────────────
    dot.node("tok", "Sub-word Tokenizer",
             fillcolor="#F9F9F9", color="#888888", fontsize="16",
             style="rounded,filled,dashed")

    dot.edge("input", "tok")

    # ── Encoder ─────────────────────────────────────────────────
    with dot.subgraph(name="cluster_enc") as s:
        s.attr(
            label="Pretrained Encoder  (Unfreeze top-4)",
            style="rounded,filled", fillcolor=C_ENC_BG, color=C_BORDER,
            penwidth="2.2", fontname="Helvetica Neue Bold", fontsize="17",
            fontcolor=C_BORDER, labeljust="c", labelloc="t", margin="20",
        )
        s.node("enc", "H = Encoder(x)",
               fillcolor="#FFFFFF", color=C_BORDER,
               fontname="Helvetica Neue", fontsize="17",
               fontcolor=C_FORM)

    dot.edge("tok", "enc")

    # ── Pooling / Token repr ────────────────────────────────────
    dot.node("pool", "h_cls = Pool(H)",
             fontname="Helvetica Neue", fontsize="16",
             fontcolor=C_FORM, fillcolor="#FFFFFF",
             color=C_ACCENT, penwidth="1.8")

    dot.node("tok_rep", "h1, h2, ..., hn",
             fontname="Helvetica Neue", fontsize="16",
             fontcolor=C_FORM, fillcolor="#FFFFFF",
             color=C_BORDER, penwidth="1.8")

    dot.edge("enc", "pool", label="  CLS  ", fontsize="15",
             fontname="Helvetica Neue Bold", fontcolor=C_ACCENT)
    dot.edge("enc", "tok_rep", label="  Token  ", fontsize="15",
             fontname="Helvetica Neue Bold", fontcolor=C_BORDER)

    with dot.subgraph() as r:
        r.attr(rank="same")
        r.node("pool"); r.node("tok_rep")

    # ── Intent Head ─────────────────────────────────────────────
    dot.node("intent_head", "Intent Head\nsoftmax( W * h_cls + b )",
             fillcolor=C_V1_BG, color=C_ACCENT,
             fontsize="16", fontname="Helvetica Neue Bold")

    # ── NER Head ────────────────────────────────────────────────
    dot.node("ner_head", "NER Head\nsoftmax( W * ht + b )",
             fillcolor=C_V2_BG, color=C_BORDER,
             fontsize="16", fontname="Helvetica Neue Bold")

    dot.edge("pool", "intent_head")
    dot.edge("tok_rep", "ner_head")

    with dot.subgraph() as r:
        r.attr(rank="same")
        r.node("intent_head"); r.node("ner_head")

    # ── Outputs ─────────────────────────────────────────────────
    dot.node("intent_out", "y_intent",
             shape="ellipse", fillcolor=C_V1_BG, color=C_ACCENT,
             fontsize="18", fontname="Helvetica Neue Bold",
             fontcolor=C_ACCENT)

    dot.node("ner_out", "y_ner (1:n)",
             shape="ellipse", fillcolor=C_V2_BG, color=C_BORDER,
             fontsize="18", fontname="Helvetica Neue Bold",
             fontcolor=C_BORDER)

    dot.edge("intent_head", "intent_out")
    dot.edge("ner_head", "ner_out")

    with dot.subgraph() as r:
        r.attr(rank="same")
        r.node("intent_out"); r.node("ner_out")

    # ── Joint Loss ──────────────────────────────────────────────
    dot.node("loss", "Joint Loss\nL = L_intent + L_ner",
             fillcolor=C_LOSS_BG, color=C_LOSS_BD,
             fontsize="17", fontname="Helvetica Neue Bold",
             fontcolor=C_TEXT, penwidth="2.2", margin="0.26,0.16")

    dot.edge("intent_out", "loss", style="dashed", color=C_ACCENT, penwidth="1.8")
    dot.edge("ner_out", "loss", style="dashed", color=C_BORDER, penwidth="1.8")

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
