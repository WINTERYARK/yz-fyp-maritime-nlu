"""
使用 diagrams 生成整个实验流程图。

输出:
    results/figures/overall_experiment_workflow.png
"""
from pathlib import Path

from diagrams import Cluster, Diagram, Edge
from diagrams.generic.blank import Blank


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    graph_attr = {
        "rankdir": "LR",
        "splines": "ortho",
        "nodesep": "0.7",
        "ranksep": "0.9",
        "pad": "0.4",
        "fontsize": "18",
        "labelloc": "t",
    }

    node_attr = {
        "shape": "box",
        "style": "rounded,filled",
        "fillcolor": "#F7FAFC",
        "color": "#2B6CB0",
        "fontname": "Helvetica",
        "fontsize": "16",
        "margin": "0.25,0.15",
    }

    edge_main = Edge(color="#2B6CB0", penwidth="2.0")
    edge_branch = Edge(color="#4A5568", style="dashed", penwidth="1.4")

    with Diagram(
        name="overall_experiment_workflow",
        filename=str(OUTPUT_DIR / "overall_experiment_workflow"),
        show=False,
        direction="LR",
        graph_attr=graph_attr,
        node_attr=node_attr,
    ):
        start = Blank("Project Problem Definition\nMaritime Joint NLU Task")
        literature = Blank("Literature Review\nTask Scope and Metrics")

        with Cluster("Data Pipeline"):
            data_source = Blank("Raw Maritime Samples\nChinese + English Commands")
            data_clean = Blank("Data Cleaning and Standardization\nSentence Aggregation + Label Unification")
            bio_format = Blank("BIO Conversion\nCharacter-level NER Labels")
            final_dataset = Blank("Final Training Dataset\noriginal.csv")

        with Cluster("Modeling Pipeline"):
            model_design = Blank("Model Design\nJoint Intent + NER Architecture")
            v1 = Blank("V1 Baseline\nChinese RoBERTa-wwm")
            v2 = Blank("V2 Multilingual Model\nXLM-RoBERTa Base")
            training = Blank("Training Strategy\nPartial Unfreeze\nTop 4 Layers")

        with Cluster("Evaluation Pipeline"):
            evaluation = Blank("Model Evaluation\nIntent + NER + Efficiency")
            comparison = Blank("Version Comparison\nV1 vs V2")
            visualization = Blank("Visualization and Analysis\nFigures, Confusion Matrix, Charts")

        conclusion = Blank("Final Conclusion\nBest Model Selection\nand System Summary")

        start >> edge_main >> literature >> edge_main >> data_source
        data_source >> edge_main >> data_clean >> edge_main >> bio_format >> edge_main >> final_dataset
        final_dataset >> edge_main >> model_design

        model_design >> edge_branch >> v1
        model_design >> edge_branch >> v2
        v1 >> edge_main >> training
        v2 >> edge_main >> training

        training >> edge_main >> evaluation >> edge_main >> comparison >> edge_main >> visualization >> edge_main >> conclusion


if __name__ == "__main__":
    main()
