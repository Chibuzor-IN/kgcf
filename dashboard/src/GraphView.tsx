import { useEffect, useRef } from "react";
import { DataSet } from "vis-data/peer";
import { Network, type Edge, type Node } from "vis-network/peer";
import "vis-network/styles/vis-network.css";
import type { GraphEdge, GraphNode } from "./api";

export type Roles = {
  starts: Set<string>;
  path: Set<string>;
  emittedNodes: Set<string>;
  goldEdges: Set<string>;
  emittedEdges: Set<string>;
  core: Set<string>;
};

export type ViewOptions = { edgeLabels: boolean; context: boolean; physics: boolean };

type Props = {
  nodes: GraphNode[];
  edges: GraphEdge[];
  roles: Roles;
  options: ViewOptions;
  selected: string | null;
  focus: { id: string; tick: number } | null;
  resetKey: string;
  onSelectNode: (id: string | null) => void;
  onSelectEdge: (id: string) => void;
  onExpand: (id: string) => void;
};

const trunc = (s: string, n: number) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

function palette() {
  const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  return dark
    ? {
        context: { background: "#1e293b", border: "#3b82f6" },
        path: { background: "#78350f", border: "#f59e0b" },
        emitted: { background: "#7f1d1d", border: "#ef4444" },
        start: { background: "#14532d", border: "#22c55e" },
        text: "#e5e7eb",
        muted: "#94a3b8",
        edge: "#475569",
        labelBg: "#0f172a",
      }
    : {
        context: { background: "#dbeafe", border: "#2563eb" },
        path: { background: "#fde68a", border: "#f59e0b" },
        emitted: { background: "#fecaca", border: "#ef4444" },
        start: { background: "#bbf7d0", border: "#16a34a" },
        text: "#111827",
        muted: "#4b5563",
        edge: "#cbd5e1",
        labelBg: "#ffffff",
      };
}

export default function GraphView(props: Props) {
  const container = useRef<HTMLDivElement>(null);
  const network = useRef<Network | null>(null);
  const nodeSet = useRef(new DataSet<Node>());
  const edgeSet = useRef(new DataSet<Edge>());
  const lastReset = useRef<string | null>(null);
  const handlers = useRef(props);
  handlers.current = props;

  useEffect(() => {
    const net = new Network(
      container.current!,
      { nodes: nodeSet.current, edges: edgeSet.current },
      {
        physics: {
          enabled: false,
          solver: "forceAtlas2Based",
          forceAtlas2Based: { gravitationalConstant: -90, springLength: 150, damping: 0.7, avoidOverlap: 0.3 },
          minVelocity: 1,
          maxVelocity: 30,
          timestep: 0.4,
          stabilization: { iterations: 300 },
        },
        interaction: { hover: true, navigationButtons: false, keyboard: false, tooltipDelay: 150 },
        edges: { smooth: { enabled: true, type: "continuous", roundness: 0.4 }, arrows: "to" },
        nodes: { shape: "box", margin: { top: 6, bottom: 6, left: 8, right: 8 } },
      },
    );
    net.on("click", (params) => {
      if (params.nodes.length) handlers.current.onSelectNode(String(params.nodes[0]));
      else if (params.edges.length) handlers.current.onSelectEdge(String(params.edges[0]));
      else handlers.current.onSelectNode(null);
    });
    net.on("doubleClick", (params) => {
      if (params.nodes.length) handlers.current.onExpand(String(params.nodes[0]));
    });
    network.current = net;
    return () => net.destroy();
  }, []);

  const settle = (fit: boolean) => {
    const net = network.current;
    if (!net) return;
    net.setOptions({ physics: { enabled: true } });
    net.once("stabilizationIterationsDone", () => {
      if (!handlers.current.options.physics) net.setOptions({ physics: { enabled: false } });
      if (fit) net.fit({ animation: false });
    });
    net.stabilize(300);
  };

  useEffect(() => {
    network.current?.setOptions({ physics: { enabled: props.options.physics } });
  }, [props.options.physics]);

  useEffect(() => {
    const { roles, options, selected } = props;
    const colors = palette();
    const keep = new Set(props.nodes.filter((n) => options.context || roles.core.has(n.id)).map((n) => n.id));

    const nodes: Node[] = props.nodes
      .filter((n) => keep.has(n.id))
      .map((n) => {
        const core = roles.core.has(n.id);
        let color = colors.context;
        if (roles.path.has(n.id)) color = colors.path;
        if (roles.emittedNodes.has(n.id)) color = colors.emitted;
        if (roles.starts.has(n.id)) color = colors.start;
        let label = trunc(n.summary, core ? 60 : 32);
        if (n.hidden) label += `\n(+${n.hidden} more)`;
        return {
          id: n.id,
          label,
          title: `${n.id}\n\n${n.summary}\n\nout-degree: ${n.degree}`,
          color: { ...color, highlight: color, hover: color },
          borderWidth: n.id === selected ? 5 : core ? 3 : 1,
          font: { size: core ? 15 : 11, color: core ? colors.text : colors.muted },
          mass: core ? 3 : 1,
        };
      });

    const edges: Edge[] = props.edges
      .filter((e) => keep.has(e.source) && keep.has(e.target))
      .map((e) => {
        const gold = roles.goldEdges.has(e.id);
        const emitted = roles.emittedEdges.has(e.id);
        const color = emitted ? "#ef4444" : gold ? "#f59e0b" : colors.edge;
        const strong = gold || emitted;
        return {
          id: e.id,
          from: e.source,
          to: e.target,
          label: options.edgeLabels || strong ? trunc(e.summary, 40) : "",
          title: `${e.id}: ${e.summary}`,
          color: { color, highlight: color, hover: color },
          width: strong ? 4 : 1,
          dashes: emitted && !gold,
          font: {
            size: strong ? 13 : 10,
            align: "middle",
            color: strong ? colors.text : colors.muted,
            strokeColor: colors.labelBg,
          },
        };
      });

    const nodeIds = new Set(nodes.map((n) => n.id));
    const edgeIds = new Set(edges.map((e) => e.id));
    const added = nodes.some((n) => !nodeSet.current.get(n.id as string));
    nodeSet.current.remove(nodeSet.current.getIds().filter((id) => !nodeIds.has(String(id))));
    edgeSet.current.remove(edgeSet.current.getIds().filter((id) => !edgeIds.has(String(id))));
    nodeSet.current.update(nodes);
    edgeSet.current.update(edges);

    const reset = lastReset.current !== props.resetKey;
    lastReset.current = props.resetKey;
    if (reset || added) settle(reset);
  }, [props.nodes, props.edges, props.roles, props.options.context, props.options.edgeLabels, props.selected, props.resetKey]);

  useEffect(() => {
    if (props.focus && nodeSet.current.get(props.focus.id)) {
      network.current?.focus(props.focus.id, { scale: 1.2, animation: { duration: 400, easingFunction: "easeInOutQuad" } });
      network.current?.selectNodes([props.focus.id]);
    }
  }, [props.focus]);

  return (
    <div className="graph-wrap">
      <div ref={container} className="graph" />
      <div className="graph-tools">
        <button onClick={() => network.current?.fit({ animation: true })}>Fit</button>
      </div>
    </div>
  );
}
