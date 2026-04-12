"""
Demo system architecture: three-tier (Frontend → API → Backend).
Output: results/figures/demo_architecture.png  (300 DPI)
"""
from pathlib import Path
import graphviz

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "demo_architecture"

C_BG       = "#FFFFFF"
C_TEXT     = "#1A1A1A"
C_FE_BG   = "#E8F5E9"
C_FE_BD   = "#388E3C"
C_API_BG  = "#FFF8E1"
C_API_BD  = "#EF9A08"
C_NLU_BG  = "#E6EEF8"
C_NLU_BD  = "#4C72B0"
C_SMCP_BG = "#FFF3E6"
C_SMCP_BD = "#DD8452"
C_MDL_BG  = "#F5F0FF"
C_MDL_BD  = "#7B61A6"
C_REQ     = "#4C72B0"
C_RES     = "#388E3C"


def build():
    dot = graphviz.Digraph("demo", format="png", engine="dot")

    dot.attr(
        rankdir="TB", bgcolor=C_BG, pad="0.6",
        ranksep="1.0", nodesep="0.9",
        fontname="Helvetica Neue", dpi="300",
        splines="true", newrank="true",
    )
    dot.attr("node",
        shape="box", style="rounded,filled", fillcolor="#FFFFFF",
        fontname="Helvetica Neue Bold", fontsize="17",
        fontcolor=C_TEXT, penwidth="2.0", margin="0.22,0.14",
    )
    dot.attr("edge",
        penwidth="2.0", arrowsize="0.85", arrowhead="vee",
        fontname="Helvetica Neue", fontsize="15",
    )

    ck = dict(
        style="rounded,filled", penwidth="2.2",
        fontname="Helvetica Neue Bold", fontsize="20",
        labeljust="c", labelloc="t", margin="26",
    )

    # ═══════════════════════════════════════════════════════════
    # TIER 1 — Frontend
    # ═══════════════════════════════════════════════════════════
    with dot.subgraph(name="cluster_fe") as s:
        s.attr(label="Frontend  ( HTML + CSS + JavaScript )",
               fillcolor=C_FE_BG, color=C_FE_BD, fontcolor=C_FE_BD, **ck)
        s.node("text_in", "Text Input", color=C_FE_BD)
        s.node("voice_in", "Voice Input\n(MediaRecorder)", color=C_FE_BD)
        s.node("result_ui", "Result Panel\nIntent · NER · SMCP",
               color=C_FE_BD, fillcolor=C_FE_BG)
        s.node("canvas", "Maritime Canvas\n(2D Boat Animation)",
               color=C_FE_BD, fillcolor=C_FE_BG)

    with dot.subgraph() as r:
        r.attr(rank="same")
        r.node("text_in"); r.node("voice_in")
        r.node("result_ui"); r.node("canvas")

    # ═══════════════════════════════════════════════════════════
    # TIER 2 — API
    # ═══════════════════════════════════════════════════════════
    dot.node("api", "FastAPI Server\n( /api/predict )",
             fillcolor=C_API_BG, color=C_API_BD, fontsize="19",
             penwidth="2.4")

    # ═══════════════════════════════════════════════════════════
    # TIER 3 — Backend
    # ═══════════════════════════════════════════════════════════
    with dot.subgraph(name="cluster_be") as s:
        s.attr(label="Backend  ( Python )",
               fillcolor="#F5F7FA", color=C_NLU_BD,
               fontcolor=C_NLU_BD, **ck)
        s.node("nlu", "NLU Inference Service",
               fillcolor=C_NLU_BG, color=C_NLU_BD)
        s.node("model", "MaritimeNLUModel\n(V2: XLM-R Base)",
               fillcolor=C_MDL_BG, color=C_MDL_BD)
        s.node("smcp", "SMCP Generator\nEN / ZH + boat_action",
               fillcolor=C_SMCP_BG, color=C_SMCP_BD)

    with dot.subgraph() as r:
        r.attr(rank="same")
        r.node("model"); r.node("smcp")

    # ═══════════════════════════════════════════════════════════
    # REQUEST  (solid, blue ↓)
    # ═══════════════════════════════════════════════════════════
    dot.edge("text_in", "api", color=C_REQ, fontcolor=C_REQ,
             label="  POST text  ")
    dot.edge("voice_in", "api", color=C_REQ, fontcolor=C_REQ,
             label="  POST audio  ")
    dot.edge("api", "nlu", color=C_REQ, fontcolor=C_REQ,
             label="  text  ")
    dot.edge("nlu", "model", color=C_MDL_BD, fontcolor=C_MDL_BD,
             label="  encode + infer  ")
    dot.edge("nlu", "smcp", color=C_SMCP_BD, fontcolor=C_SMCP_BD,
             label="  intent + entities  ")

    # ═══════════════════════════════════════════════════════════
    # RESPONSE  (dashed, green ↑)
    # ═══════════════════════════════════════════════════════════
    dot.edge("smcp", "api", color=C_SMCP_BD, fontcolor=C_SMCP_BD,
             style="dashed", label="  SMCP + action  ")
    dot.edge("api", "result_ui", color=C_RES, fontcolor=C_RES,
             style="dashed", label="  JSON  ")
    dot.edge("api", "canvas", color=C_RES, fontcolor=C_RES,
             style="dashed", label="  boat_action  ")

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
