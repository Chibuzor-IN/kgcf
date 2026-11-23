export type Dataset = { name: string; count: number; hops: number[] };

export type TaskSummary = {
  id: string;
  query: string;
  graph_id: string;
  hops: number;
  emitted: number;
  type: string | null;
};

export type Task = {
  id: string;
  graph_id: string;
  query: string;
  start_node: string;
  start_nodes?: string[];
  emitted_nodes: string[];
  emitted_edges: string[];
  optimal_path: string[];
  type?: string;
  [key: string]: unknown;
};

export type GraphNode = { id: string; summary: string; degree: number; hidden: number };
export type GraphEdge = { id: string; source: string; target: string; summary: string };

export type TaskDetail = {
  task: Task;
  nodes: GraphNode[];
  edges: GraphEdge[];
  gold_edges: string[];
  start_nodes: string[];
  graph_size: [number, number];
};

export type Neighbors = {
  nodes: GraphNode[];
  edges: GraphEdge[];
  out_degree: number;
  in_degree: number;
};

async function get<T>(path: string, params: Record<string, string | number> = {}): Promise<T> {
  const query = new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)]));
  const response = await fetch(`${path}?${query}`);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error ?? response.statusText);
  return body as T;
}

export const api = {
  datasets: () => get<Dataset[]>("/api/datasets"),
  tasks: (dataset: string) => get<TaskSummary[]>("/api/tasks", { dataset }),
  task: (dataset: string, id: string, context: number, fullThreshold: number) =>
    get<TaskDetail>("/api/task", { dataset, id, context, full_threshold: fullThreshold }),
  neighbors: (graphId: string, node: string, limit: number) =>
    get<Neighbors>("/api/neighbors", { graph_id: graphId, node, limit }),
};
