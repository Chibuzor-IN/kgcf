import { useEffect, useMemo, useRef, useState } from "react";
import { api, type Dataset, type GraphEdge, type GraphNode, type TaskDetail, type TaskSummary } from "./api";
import GraphView, { type Roles, type ViewOptions } from "./GraphView";

type Selection = { kind: "node" | "edge"; id: string } | null;

function readHash() {
  const params = new URLSearchParams(location.hash.slice(1));
  return { dataset: params.get("dataset"), task: params.get("task") };
}

function writeHash(dataset: string, task: string | null) {
  const params = new URLSearchParams({ dataset });
  if (task) params.set("task", task);
  history.replaceState(null, "", "#" + params.toString());
}

function mergeById<T extends { id: string }>(base: T[], extra: T[]): T[] {
  const seen = new Set(base.map((item) => item.id));
  return [...base, ...extra.filter((item) => !seen.has(item.id) && seen.add(item.id))];
}

function HopHistogram({ hops, active, onPick }: { hops: number[]; active: number | null; onPick: (h: number | null) => void }) {
  const counts = new Map<number, number>();
  for (const h of hops) counts.set(h, (counts.get(h) ?? 0) + 1);
  const keys = [...counts.keys()].sort((a, b) => a - b);
  const max = Math.max(1, ...counts.values());
  return (
    <div className="histogram">
      {keys.map((h) => (
        <button
          key={h}
          className={`bar ${active === h ? "active" : ""}`}
          onClick={() => onPick(active === h ? null : h)}
          title={`${counts.get(h)} tasks with ${h} hops`}
        >
          <span className="bar-fill" style={{ height: `${(counts.get(h)! / max) * 100}%` }} />
          <span className="bar-label">{h}</span>
        </button>
      ))}
    </div>
  );
}

export default function App() {
  const initial = useRef(readHash());
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [dataset, setDataset] = useState<string | null>(null);
  const [tasks, setTasks] = useState<TaskSummary[]>([]);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [detail, setDetail] = useState<TaskDetail | null>(null);
  const [extra, setExtra] = useState<{ nodes: GraphNode[]; edges: GraphEdge[] }>({ nodes: [], edges: [] });
  const [filter, setFilter] = useState("");
  const [hopFilter, setHopFilter] = useState<number | null>(null);
  const [context, setContext] = useState(8);
  const [fullThreshold, setFullThreshold] = useState(150);
  const [options, setOptions] = useState<ViewOptions>({ edgeLabels: true, context: true, physics: false });
  const [selection, setSelection] = useState<Selection>(null);
  const [focus, setFocus] = useState<{ id: string; tick: number } | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    api.datasets().then((list) => {
      setDatasets(list);
      const wanted = initial.current.dataset;
      setDataset(list.find((d) => d.name === wanted)?.name ?? list[0]?.name ?? null);
    }, (e) => setError(String(e)));
  }, []);

  useEffect(() => {
    if (!dataset) return;
    setTasks([]);
    setHopFilter(null);
    api.tasks(dataset).then((list) => {
      setTasks(list);
      const wanted = initial.current.task;
      initial.current.task = null;
      setTaskId(list.find((t) => t.id === wanted)?.id ?? list[0]?.id ?? null);
    }, (e) => setError(String(e)));
  }, [dataset]);

  useEffect(() => {
    if (!dataset || !taskId) return;
    writeHash(dataset, taskId);
    setLoading(true);
    setError(null);
    let stale = false;
    api.task(dataset, taskId, context, fullThreshold).then(
      (d) => {
        if (stale) return;
        setDetail(d);
        setExtra({ nodes: [], edges: [] });
        setSelection(null);
        setLoading(false);
      },
      (e) => !stale && (setError(String(e)), setLoading(false)),
    );
    return () => {
      stale = true;
    };
  }, [dataset, taskId, context, fullThreshold]);

  const visibleTasks = useMemo(() => {
    const q = filter.toLowerCase();
    return tasks.filter(
      (t) =>
        (hopFilter === null || t.hops === hopFilter) &&
        (!q || t.id.toLowerCase().includes(q) || t.query.toLowerCase().includes(q)),
    );
  }, [tasks, filter, hopFilter]);

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if ((ev.target as HTMLElement).tagName === "INPUT") return;
      const pos = visibleTasks.findIndex((t) => t.id === taskId);
      const step = ev.key === "ArrowDown" || ev.key === "j" ? 1 : ev.key === "ArrowUp" || ev.key === "k" ? -1 : 0;
      if (!step || !visibleTasks.length) return;
      ev.preventDefault();
      const next = visibleTasks[Math.min(Math.max(pos + step, 0), visibleTasks.length - 1)];
      setTaskId(next.id);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [visibleTasks, taskId]);

  useEffect(() => {
    listRef.current?.querySelector(".task.active")?.scrollIntoView({ block: "nearest" });
  }, [taskId, visibleTasks]);

  const nodes = useMemo(() => mergeById(detail?.nodes ?? [], extra.nodes), [detail, extra]);
  const edges = useMemo(() => mergeById(detail?.edges ?? [], extra.edges), [detail, extra]);
  const nodeById = useMemo(() => new Map(nodes.map((n) => [n.id, n])), [nodes]);
  const edgeById = useMemo(() => new Map(edges.map((e) => [e.id, e])), [edges]);

  const roles: Roles = useMemo(() => {
    const task = detail?.task;
    const starts = new Set(detail?.start_nodes ?? []);
    const path = new Set(task?.optimal_path ?? []);
    const emittedNodes = new Set(task?.emitted_nodes ?? []);
    const goldEdges = new Set(detail?.gold_edges ?? []);
    const emittedEdges = new Set(task?.emitted_edges ?? []);
    const core = new Set([...starts, ...path, ...emittedNodes]);
    for (const e of detail?.edges ?? []) {
      if (goldEdges.has(e.id) || emittedEdges.has(e.id)) {
        core.add(e.source);
        core.add(e.target);
      }
    }
    return { starts, path, emittedNodes, goldEdges, emittedEdges, core };
  }, [detail]);

  const expand = async (nodeId: string) => {
    if (!detail) return;
    try {
      const result = await api.neighbors(detail.task.graph_id, nodeId, 25);
      setExtra((prev) => ({
        nodes: mergeById(prev.nodes, result.nodes),
        edges: mergeById(prev.edges, result.edges),
      }));
      setOptions((o) => ({ ...o, context: true }));
    } catch (e) {
      setError(String(e));
    }
  };

  const focusNode = (id: string) => {
    setSelection({ kind: "node", id });
    setFocus({ id, tick: Date.now() });
  };

  const name = (id: string) => nodeById.get(id)?.summary ?? id;
  const currentDataset = datasets.find((d) => d.name === dataset);
  const task = detail?.task;

  return (
    <div className="app">
      <header className="topbar">
        <h1>KGCF tasks</h1>
        <select value={dataset ?? ""} onChange={(e) => setDataset(e.target.value)}>
          {datasets.map((d) => (
            <option key={d.name} value={d.name}>
              {d.name} ({d.count})
            </option>
          ))}
        </select>
        <div className="controls">
          <label title="Outgoing context edges per core node">
            context <input type="range" min={0} max={40} value={context} onChange={(e) => setContext(+e.target.value)} />
            <span className="num">{context}</span>
          </label>
          <label title="Draw the whole graph when it has at most this many nodes">
            full graph ≤ <input type="number" min={0} step={50} value={fullThreshold} onChange={(e) => setFullThreshold(+e.target.value)} />
          </label>
          {(["edgeLabels", "context", "physics"] as const).map((key) => (
            <label key={key}>
              <input type="checkbox" checked={options[key]} onChange={(e) => setOptions({ ...options, [key]: e.target.checked })} />
              {key === "edgeLabels" ? "edge labels" : key === "context" ? "context nodes" : "live physics"}
            </label>
          ))}
        </div>
      </header>

      <aside className="sidebar">
        <input className="search" placeholder="Filter by id or query…" value={filter} onChange={(e) => setFilter(e.target.value)} />
        {currentDataset && (
          <div className="dataset-stats">
            <div className="muted">
              {visibleTasks.length} / {currentDataset.count} tasks · hops
            </div>
            <HopHistogram hops={currentDataset.hops} active={hopFilter} onPick={setHopFilter} />
          </div>
        )}
        <div className="task-list" ref={listRef}>
          {visibleTasks.map((t) => (
            <button key={t.id} className={`task ${t.id === taskId ? "active" : ""}`} onClick={() => setTaskId(t.id)}>
              <div className="task-query">{t.query}</div>
              <div className="task-meta">
                <span>{t.id}</span>
                <span className="pill">{t.hops} hop</span>
                {t.type && <span className="pill">{t.type}</span>}
              </div>
            </button>
          ))}
        </div>
      </aside>

      <main className="main">
        {task && (
          <section className="task-header">
            <div className="query">{task.query}</div>
            <div className="path">
              {task.optimal_path.map((id, i) => (
                <span key={`${id}-${i}`} className="path-step">
                  {i > 0 && (
                    <span className="arrow" title={detail?.gold_edges[i - 1]}>
                      {edgeById.get(detail?.gold_edges[i - 1] ?? "")?.summary ?? ""} →
                    </span>
                  )}
                  <button
                    className={`chip ${roles.starts.has(id) ? "start" : roles.emittedNodes.has(id) ? "emitted" : "path"}`}
                    onClick={() => focusNode(id)}
                    title={id}
                  >
                    {name(id)}
                  </button>
                </span>
              ))}
            </div>
            <div className="meta">
              <span>
                {task.graph_id}
                {task.type ? ` · ${task.type}` : ""}
              </span>
              <span>
                showing {nodes.length} nodes / {edges.length} edges of {detail!.graph_size[0]} / {detail!.graph_size[1]}
              </span>
              {roles.starts.size > 1 && (
                <span>
                  starts:{" "}
                  {[...roles.starts].map((id) => (
                    <button key={id} className="chip start small" onClick={() => focusNode(id)}>
                      {name(id)}
                    </button>
                  ))}
                </span>
              )}
              <span>
                answer:{" "}
                {task.emitted_nodes.map((id) => (
                  <button key={id} className="chip emitted small" onClick={() => focusNode(id)}>
                    {name(id)}
                  </button>
                ))}
              </span>
            </div>
            <div className="legend">
              <span><i className="sw start" />start</span>
              <span><i className="sw path" />gold path</span>
              <span><i className="sw emitted" />emitted</span>
              <span><i className="sw context" />context</span>
              <span><i className="line gold" />gold edge</span>
              <span><i className="line emitted" />emitted edge</span>
              <span className="muted">click to inspect · double-click to expand · j/k or ↑/↓ to switch tasks</span>
            </div>
          </section>
        )}
        {error && <div className="error">{error}</div>}
        <div className="graph-area">
          {loading && <div className="loading">Loading graph…</div>}
          <GraphView
            nodes={nodes}
            edges={edges}
            roles={roles}
            options={options}
            selected={selection?.kind === "node" ? selection.id : null}
            focus={focus}
            resetKey={`${dataset}/${task?.id}`}
            onSelectNode={(id) => setSelection(id ? { kind: "node", id } : null)}
            onSelectEdge={(id) => setSelection({ kind: "edge", id })}
            onExpand={expand}
          />
        </div>
      </main>

      <aside className="inspector">
        {!selection && <div className="muted">Click a node or edge to inspect it.</div>}
        {selection?.kind === "node" && nodeById.get(selection.id) && (
          <NodeInspector
            node={nodeById.get(selection.id)!}
            edges={edges}
            roles={roles}
            name={name}
            onFocus={focusNode}
            onSelectEdge={(id) => setSelection({ kind: "edge", id })}
            onExpand={expand}
          />
        )}
        {selection?.kind === "edge" && edgeById.get(selection.id) && (
          <EdgeInspector edge={edgeById.get(selection.id)!} roles={roles} name={name} onFocus={focusNode} />
        )}
      </aside>
    </div>
  );
}

function Badges({ id, roles, edge }: { id: string; roles: Roles; edge?: boolean }) {
  const badges = edge
    ? [roles.goldEdges.has(id) && "gold", roles.emittedEdges.has(id) && "emitted"]
    : [roles.starts.has(id) && "start", roles.path.has(id) && "gold path", roles.emittedNodes.has(id) && "emitted"];
  return (
    <div className="badges">
      {badges.filter(Boolean).map((b) => (
        <span key={b as string} className={`badge ${(b as string).replace(" ", "-")}`}>
          {b}
        </span>
      ))}
    </div>
  );
}

function NodeInspector(props: {
  node: GraphNode;
  edges: GraphEdge[];
  roles: Roles;
  name: (id: string) => string;
  onFocus: (id: string) => void;
  onSelectEdge: (id: string) => void;
  onExpand: (id: string) => void;
}) {
  const { node, roles, name } = props;
  const outgoing = props.edges.filter((e) => e.source === node.id);
  const incoming = props.edges.filter((e) => e.target === node.id);
  const edgeRow = (e: GraphEdge, other: string, dir: string) => (
    <li key={e.id} className={roles.goldEdges.has(e.id) ? "gold" : roles.emittedEdges.has(e.id) ? "emitted" : ""}>
      <button className="link" onClick={() => props.onSelectEdge(e.id)}>
        {dir} {e.summary}
      </button>{" "}
      <button className="link strong" onClick={() => props.onFocus(other)}>
        {name(other)}
      </button>
    </li>
  );
  return (
    <div>
      <div className="kind">Node</div>
      <h2>{node.summary}</h2>
      <code className="id">{node.id}</code>
      <Badges id={node.id} roles={roles} />
      <div className="muted">
        out-degree {node.degree}
        {node.hidden > 0 && ` · ${node.hidden} hidden`}
      </div>
      <button className="primary" onClick={() => props.onExpand(node.id)}>
        Expand neighbours
      </button>
      <h3>Outgoing in view ({outgoing.length})</h3>
      <ul className="edge-list">{outgoing.map((e) => edgeRow(e, e.target, "→"))}</ul>
      <h3>Incoming in view ({incoming.length})</h3>
      <ul className="edge-list">{incoming.map((e) => edgeRow(e, e.source, "←"))}</ul>
    </div>
  );
}

function EdgeInspector(props: { edge: GraphEdge; roles: Roles; name: (id: string) => string; onFocus: (id: string) => void }) {
  const { edge, roles, name } = props;
  return (
    <div>
      <div className="kind">Edge</div>
      <h2>{edge.summary}</h2>
      <code className="id">{edge.id}</code>
      <Badges id={edge.id} roles={roles} edge />
      <div className="edge-ends">
        <button className="link strong" onClick={() => props.onFocus(edge.source)}>
          {name(edge.source)}
        </button>
        <span className="muted"> → </span>
        <button className="link strong" onClick={() => props.onFocus(edge.target)}>
          {name(edge.target)}
        </button>
      </div>
    </div>
  );
}
