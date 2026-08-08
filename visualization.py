"""Render generated knowledge graphs as interactive HTML with PyVis.

The expected graph format is::

    {
        "nodes": [
            {"id": "n1", "summary": "A node description.", "edges": ["e1"]}
        ],
        "edges": [
            {
                "e1": {
                    "source": "n1",
                    "target": "n2",
                    "summary": "A relationship."
                }
            }
        ],
    }
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from pyvis.network import Network


GraphData = Mapping[str, Any]

def visualize_graph(
    graph: GraphData,
    output_path: str | Path = "visualizations/graph.html",
    *,
    directed: bool = True,
    show: bool = False,
) -> Path:
    """Create an interactive HTML visualization and return its output path.

    Node and edge summaries appear as labels and as hover text. The generated
    HTML is self-contained, so it can be opened directly in a web browser. Set
    ``show`` to true to write and open it using :meth:`pyvis.network.Network.show`.
    """

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    network = Network(
        height="750px",
        width="100%",
        directed=directed,
        bgcolor="#ffffff",
        font_color="#1f2937",
        cdn_resources="in_line",
    )

    for node in graph["nodes"]:
        network.add_node(
            node["id"],
            label=node["summary"],
            title=node["summary"],
            shape="dot",
        )

    for edge_entry in graph["edges"]:
        _, edge = next(iter(edge_entry.items()))
        network.add_edge(
            edge["source"],
            edge["target"],
            label=edge["summary"],
            title=edge["summary"],
            arrows="to" if directed else "",
        )

    network.set_options(
        """
        {
          "nodes": {
            "color": {"background": "#dbeafe", "border": "#2563eb"},
            "font": {"face": "Arial", "size": 16},
            "margin": 12
          },
          "edges": {
            "color": {"color": "#64748b"},
            "font": {"align": "middle", "size": 12},
            "smooth": {"enabled": true, "type": "dynamic"}
          },
          "interaction": {"hover": true, "navigationButtons": true},
          "physics": {
            "barnesHut": {"gravitationalConstant": -5000, "springLength": 180},
            "stabilization": {"iterations": 200}
          }
        }
        """
    )
    if show:
        network.show(str(output), notebook=False)
    else:
        network.write_html(str(output), open_browser=False)
    return output


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a generated knowledge-graph JSON file as interactive HTML."
    )
    parser.add_argument("input", type=Path, help="Path to the graph JSON file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("visualizations/graph.html"),
        help="Output HTML path (default: visualizations/graph.html)",
    )
    parser.add_argument(
        "--undirected",
        action="store_true",
        help="Draw edges without direction arrows",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Write the graph with Network.show and open it in a web browser",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    with args.input.open(encoding="utf-8") as graph_file:
        graph = json.load(graph_file)

    output = visualize_graph(
        graph,
        args.output,
        directed=not args.undirected,
        show=args.show,
    )
    print(f"Graph visualization written to {output}")


if __name__ == "__main__":
    main()
