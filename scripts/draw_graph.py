"""导出 LangGraph 当前结构为项目根目录下的 langgraph.png。"""
from pathlib import Path

from app.graph.build import build_graph


def main() -> None:
    output = Path(__file__).resolve().parents[1] / "langgraph.png"
    build_graph().get_graph().draw_mermaid_png(output_file_path=str(output))
    print(f"流程图已导出: {output}")


if __name__ == "__main__":
    main()
