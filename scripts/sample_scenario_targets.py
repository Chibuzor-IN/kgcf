import argparse
import fnmatch
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
GRAPH_DIR = ROOT_DIR / "data" / "graphs"
TARGET_DIR = ROOT_DIR / "data" / "sherpa" / "targets"
REPOS_PATH = ROOT_DIR / "data" / "sherpa" / "repos.json"

SEED = 0
DEFAULT_COUNTS = {
    "ansible-ansible-1733253": 75,
    "internetarchive-openlibrary-cb6c053": 75,
    "Chibuzor-IN-sherpa-a8ec5db": 30,
    "paramiko-paramiko-0e9ccb9": 25,
    "networkx-networkx-6c1a31d": 25,
    "scrapy-scrapy-00acf3f": 25,
    "beetbox-beets-458390e": 25,
    "celery-celery-ebf4be5": 25,
    "healthchecks-healthchecks-ac59dec": 25,
    "mealie-recipes-mealie-083a040": 25,
    "tobymao-sqlglot-089891f": 25,
}
KIND_SHARES = [
    ("single_function", 0.45),
    ("class_method", 0.15),
    ("caller_callee", 0.20),
    ("same_file", 0.10),
    ("community", 0.10),
]
RELATIONS = {
    "single_function": "single",
    "class_method": "class_method",
    "caller_callee": "caller_callee",
    "same_file": "same_file",
    "community": "community",
}
NAME_PREFIXES = {
    "ansible-ansible-1733253": "ansible",
    "internetarchive-openlibrary-cb6c053": "openlibrary",
    "Chibuzor-IN-sherpa-a8ec5db": "sherpa",
    "paramiko-paramiko-0e9ccb9": "paramiko",
    "networkx-networkx-6c1a31d": "networkx",
    "scrapy-scrapy-00acf3f": "scrapy",
    "beetbox-beets-458390e": "beets",
    "celery-celery-ebf4be5": "celery",
    "healthchecks-healthchecks-ac59dec": "healthchecks",
    "mealie-recipes-mealie-083a040": "mealie",
    "tobymao-sqlglot-089891f": "sqlglot",
}
LEGACY_KINDS = {
    "single": "single_function",
    "class_method": "class_method",
    "caller_callee": "caller_callee",
    "same_file": "same_file",
}
LEGACY = {
    "Chibuzor-IN-sherpa-a8ec5db": [
        ("sherpa", "class_method", [
            ("indexer/reference_finder.py", "LSPWorker", 12),
            ("indexer/reference_finder.py", "file_has_symbols", 103),
            ("indexer/reference_finder.py", "find_references", 250),
            ("indexer/reference_finder.py", "clear_worker_state", 313),
        ]),
        ("sherpa-2", "single", [("indexer/authentication.py", "authenticate", 10)]),
        ("sherpa-3", "single", [("indexer/llm.py", "prompt", 56)]),
        ("sherpa-4", "single", [("indexer/llm.py", "aprompt", 79)]),
        ("sherpa-5", "caller_callee", [("indexer/llm.py", "client", 18)]),
        ("sherpa-6", "single", [("indexer/views.py", "query", 73)]),
        ("sherpa-7", "same_file", [
            ("indexer/views.py", "start_new_conversation", 63),
            ("indexer/views.py", "create", 56),
            ("indexer/views.py", "destroy", 59),
        ]),
        ("sherpa-8", "single", [("indexer/models.py", "get_nesting_entity", 605)]),
        ("sherpa-9", "single", [("indexer/models.py", "get_top_level_entities", 638)]),
        ("sherpa-10", "single", [("indexer/models.py", "generate_descriptions", 619)]),
    ],
    "ansible-ansible-1733253": [
        ("ansible", "single", [("lib/ansible/modules/find.py", "pfilter", 225)]),
        ("ansible-2", "single", [("lib/ansible/modules/apt_key.py", "parse_key_id", 133)]),
        ("ansible-3", "caller_callee", [
            ("lib/ansible/modules/apt_key.py", "all_keys", 170),
            ("lib/ansible/modules/apt_key.py", "shorten_key_ids", 189),
        ]),
        ("ansible-4", "single", [("lib/ansible/modules/copy.py", "split_pre_existing_dir", 301)]),
        ("ansible-5", "single", [("lib/ansible/modules/file.py", "get_state", 306)]),
        ("ansible-6", "caller_callee", [
            ("lib/ansible/modules/file.py", "additional_parameter_handling", 260),
            ("lib/ansible/modules/file.py", "get_state", 306),
        ]),
        ("ansible-7", "single", [("lib/ansible/modules/get_url.py", "url_filename", 342)]),
        ("ansible-8", "single", [("lib/ansible/modules/get_url.py", "url_get", 349)]),
        ("ansible-9", "single", [("lib/ansible/modules/git.py", "has_local_mods", 538)]),
        ("ansible-10", "single", [("lib/ansible/modules/git.py", "head_splitter", 315)]),
    ],
    "internetarchive-openlibrary-cb6c053": [
        ("openlibrary", "single", [("openlibrary/utils/dateutil.py", "within_date_range", 122)]),
        ("openlibrary-2", "single", [("openlibrary/utils/isbn.py", "isbn_13_to_isbn_10", 40)]),
        ("openlibrary-3", "caller_callee", [
            ("openlibrary/utils/isbn.py", "check_digit_10", 5),
            ("openlibrary/utils/isbn.py", "check_digit_13", 21),
        ]),
        ("openlibrary-4", "single", [("openlibrary/utils/dateutil.py", "parse_date", 48)]),
        ("openlibrary-5", "single", [("openlibrary/utils/dateutil.py", "get_reading_goals_year", 115)]),
        ("openlibrary-6", "single", [("openlibrary/book_providers.py", "get_provider_order", 294)]),
        ("openlibrary-7", "caller_callee", [
            ("openlibrary/book_providers.py", "get_book_providers", 320),
            ("openlibrary/book_providers.py", "is_non_ia_ocaid", 278),
        ]),
        ("openlibrary-8", "single", [("openlibrary/book_providers.py", "get_best_edition", 351)]),
        ("openlibrary-9", "single", [("openlibrary/book_providers.py", "choose_best_identifier", 69)]),
        ("openlibrary-10", "single", [("openlibrary/book_providers.py", "is_non_ia_ocaid", 278)]),
    ],
}
MIN_ENTITY_LINES = 5
CALL_RELATIONS = {"function_call", "direct_reference"}
TRIVIAL_VARIABLES = {"logger", "log", "logging"}


def index_graph(graph):
    nodes = {node["id"]: node for node in graph["nodes"]}
    edges = {
        edge_id: edge
        for entry in graph["edges"]
        for edge_id, edge in entry.items()
    }
    return nodes, edges


def contains_parents(edges):
    return {
        edge["target"]: edge["source"]
        for edge in edges.values()
        if edge["relation"] == "contains"
    }


def l2_ancestor(node_id, nodes, parents):
    cursor = node_id
    while cursor in parents:
        cursor = parents[cursor]
        if nodes[cursor]["level"] == 2:
            return cursor
    return None


def is_ignored(path, entries):
    if not path:
        return False
    return any(
        fnmatch.fnmatch(path, entry) or path.startswith(entry + "/")
        for entry in entries
    )


def usable_l0(node, ignore):
    if node["level"] != 0 or not node.get("description"):
        return False
    if is_ignored(node.get("path"), ignore):
        return False
    if (node["end_line"] or 0) - (node["start_line"] or 0) + 1 < MIN_ENTITY_LINES:
        return False
    name = node["name"]
    if name.startswith("__") and name.endswith("__") and name != "__init__":
        return False
    if node["kind"] == "variable":
        if name == "__all__" or name.lower() in TRIVIAL_VARIABLES or name.isupper():
            return False
    return True


def build_pools(nodes, edges, parents, ignore):
    pools = defaultdict(lambda: defaultdict(list))
    functions = [
        node for node in nodes.values()
        if node["kind"] == "function" and usable_l0(node, ignore)
    ]
    classes = [
        node for node in nodes.values()
        if node["kind"] == "class" and usable_l0(node, ignore)
    ]
    by_file = defaultdict(list)
    for node in sorted(functions + classes, key=lambda n: (n["path"], n["start_line"])):
        by_file[node["path"]].append(node)
    for node in functions:
        l2 = l2_ancestor(node["id"], nodes, parents)
        if l2:
            pools[l2]["single_function"].append(node)
    for cls in classes:
        methods = [
            f for f in by_file.get(cls["path"], [])
            if f["kind"] == "function"
            and f["start_line"] > cls["start_line"]
            and f["end_line"] <= cls["end_line"]
        ]
        if not methods:
            continue
        l2 = l2_ancestor(cls["id"], nodes, parents)
        if l2:
            pools[l2]["class_method"].append((cls, methods))
    seen_pairs = {}
    for edge_id in sorted(edges):
        edge = edges[edge_id]
        if edge["relation"] not in CALL_RELATIONS:
            continue
        source, target = edge["source"], edge["target"]
        if source == target:
            continue
        if nodes[source]["level"] != 0 or nodes[target]["level"] != 0:
            continue
        if not usable_l0(nodes[source], ignore) or not usable_l0(nodes[target], ignore):
            continue
        key = frozenset((source, target))
        if key in seen_pairs:
            continue
        seen_pairs[key] = edge_id
        l2 = l2_ancestor(source, nodes, parents)
        if l2:
            pools[l2]["caller_callee"].append((edge_id, source, target))
    for path, file_members in by_file.items():
        if is_ignored(path, ignore):
            continue
        by_l2 = defaultdict(list)
        for member in file_members:
            l2 = l2_ancestor(member["id"], nodes, parents)
            if l2:
                by_l2[l2].append(member)
        for l2, members in sorted(by_l2.items()):
            if len(members) >= 2:
                pools[l2]["same_file"].append((path, members))
    for node in nodes.values():
        if node["level"] != 1 or not node.get("description"):
            continue
        if node["kind"] == "file" and is_ignored(node.get("path"), ignore):
            continue
        if node["kind"] not in ("file", "higher_level_entity"):
            continue
        l2 = l2_ancestor(node["id"], nodes, parents)
        if l2:
            pools[l2]["community"].append(node)
    return pools


def file_key(node):
    return node.get("path") or node["id"]


def take_candidate(l2, kind, pools, file_use, seen, rng, nodes):
    pool = pools[l2][kind]
    attempts = len(pool)
    while attempts > 0 and pool:
        attempts -= 1
        if kind == "single_function":
            pool.sort(key=lambda n: (file_use[n["path"]], n["id"]))
            node = pool.pop(0)
            key = frozenset((node["id"],))
            if key in seen:
                continue
            seen.add(key)
            file_use[node["path"]] += 1
            return [node["id"]], []
        if kind == "class_method":
            pool.sort(key=lambda e: (file_use[e[0]["path"]], e[0]["id"]))
            cls, methods = pool.pop(0)
            chosen = sorted(methods, key=lambda m: m["id"])
            chosen = rng.sample(chosen, rng.randint(1, min(2, len(chosen))))
            key = frozenset([cls["id"]] + [m["id"] for m in chosen])
            if key in seen:
                continue
            seen.add(key)
            file_use[cls["path"]] += 1
            return [cls["id"]] + [m["id"] for m in chosen], []
        if kind == "caller_callee":
            pool.sort(key=lambda e: (
                max(file_use[nodes[e[1]]["path"]], file_use[nodes[e[2]]["path"]]), e[0]
            ))
            edge_id, source, target = pool.pop(0)
            key = frozenset((source, target))
            if key in seen:
                continue
            seen.add(key)
            file_use[nodes[source]["path"]] += 1
            file_use[nodes[target]["path"]] += 1
            return [source, target], [edge_id]
        if kind == "same_file":
            pool.sort(key=lambda e: (file_use[e[0]], e[0]))
            path, members = pool.pop(0)
            width = rng.randint(2, min(3, len(members)))
            start = rng.randint(0, len(members) - width)
            chosen = members[start:start + width]
            key = frozenset(m["id"] for m in chosen)
            if key in seen:
                continue
            seen.add(key)
            file_use[path] += 1
            return [m["id"] for m in chosen], []
        pool.sort(key=lambda n: (file_use[file_key(n)], n["id"]))
        node = pool.pop(0)
        key = frozenset((node["id"],))
        if key in seen:
            continue
        seen.add(key)
        file_use[file_key(node)] += 1
        return [node["id"]], []
    return None


def resolve_legacy(repo_id, target, nodes):
    path, name, start_line = target
    matches = [
        node_id for node_id, node in nodes.items()
        if node.get("path") == path and node["name"] == name and node.get("start_line") == start_line
    ]
    if len(matches) != 1:
        raise SystemExit(f"{repo_id}: legacy target {target} matched {matches}")
    return matches[0]


def make_spec(repo_id, batch, index, name, kind, community, emitted, edge_ids, nodes):
    return {
        "id": f"{repo_id}:{batch}:{index}",
        "name": name,
        "kind": kind,
        "relation": RELATIONS[kind],
        "community": community,
        "targets": [
            {
                "path": nodes[node_id]["path"],
                "name": nodes[node_id]["name"],
                "start_line": nodes[node_id]["start_line"],
                "node_id": node_id,
            }
            if nodes[node_id]["level"] == 0
            else {"node_id": node_id}
            for node_id in emitted
        ],
        "edges": edge_ids,
    }


def read_lines(repo_dir, path, start_line, end_line, max_lines):
    try:
        lines = (repo_dir / path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    end = min(end_line, start_line + max_lines - 1)
    code = "\n".join(lines[start_line - 1:end])
    if end < end_line:
        code += f"\n... ({end_line - end} more lines)"
    return code


def writer_record(repo_id, spec, nodes, edges, repo_dir):
    targets = []
    for target in spec["targets"]:
        node = nodes[target["node_id"]]
        entry = {
            "node_id": node["id"],
            "kind": node["kind"],
            "name": node["name"],
            "level": node["level"],
            "description": node.get("description") or "",
        }
        if node["level"] == 0:
            entry.update(
                path=node["path"],
                start_line=node["start_line"],
                end_line=node["end_line"],
                code=read_lines(repo_dir, node["path"], node["start_line"], node["end_line"], 120),
            )
        else:
            entry["members"] = [
                nodes[edges[edge_id]["target"]]["name"]
                for edge_id in node["edges"]
                if edges[edge_id]["relation"] == "contains"
            ][:30]
        targets.append(entry)
    community = nodes[spec["community"]]
    return {
        "name": spec["name"],
        "repo_id": repo_id,
        "relation": spec["relation"],
        "community": {"name": community["name"], "description": community.get("description") or ""},
        "targets": targets,
        "edges": [
            {
                "relation": edges[edge_id]["relation"],
                "from": nodes[edges[edge_id]["source"]]["name"],
                "to": nodes[edges[edge_id]["target"]]["name"],
                "summary": edges[edge_id]["summary"],
            }
            for edge_id in spec["edges"]
        ],
    }


def plan_kinds(count, totals):
    counts = {}
    for kind, share in KIND_SHARES[:-1]:
        counts[kind] = min(round(share * count), totals[kind])
    last = KIND_SHARES[-1][0]
    counts[last] = max(0, min(count - sum(counts.values()), totals[last]))
    remaining = count - sum(counts.values())
    for kind, _ in KIND_SHARES:
        if remaining <= 0:
            break
        extra = min(remaining, totals[kind] - counts[kind])
        counts[kind] += extra
        remaining -= extra
    return counts


def sample_repo(repo_id, count, batch, ignore):
    graph = json.loads((GRAPH_DIR / repo_id / "sherpa.json").read_text(encoding="utf-8"))
    nodes, edges = index_graph(graph)
    parents = contains_parents(edges)
    pools = build_pools(nodes, edges, parents, ignore)
    totals = {
        kind: sum(len(pools[l2][kind]) for l2 in pools)
        for kind, _ in KIND_SHARES
    }
    rng = random.Random(f"{SEED}:{repo_id}")
    kind_order = [kind for kind, _ in KIND_SHARES]
    rng.shuffle(kind_order)
    order = sorted(l2 for l2 in pools if any(pools[l2].values()))
    rng.shuffle(order)
    cap = math.ceil(count / len(order)) + 1 if order else 0
    file_use = Counter()
    seen = set()
    per_l2 = Counter()
    specs = []
    for name, relation, targets in LEGACY.get(repo_id, []):
        emitted = [resolve_legacy(repo_id, target, nodes) for target in targets]
        edge_ids = sorted(
            edge_id for edge_id, edge in edges.items()
            if edge["relation"] in CALL_RELATIONS
            and edge["source"] in emitted and edge["target"] in emitted
            and edge["source"] != edge["target"]
        )
        seen.add(frozenset(emitted))
        for node_id in emitted:
            file_use[nodes[node_id]["path"]] += 1
        community = l2_ancestor(emitted[0], nodes, parents)
        per_l2[community] += 1
        specs.append(make_spec(repo_id, batch, len(specs) + 1, name, LEGACY_KINDS[relation], community, emitted, edge_ids, nodes))
    counts = plan_kinds(max(0, count - len(specs)), totals)
    remaining = dict(counts)
    prefix = NAME_PREFIXES.get(repo_id, repo_id)
    for turn in range(sum(counts.values())):
        placed = False
        for offset in range(len(order)):
            l2 = order[(turn + offset) % len(order)]
            if per_l2[l2] >= cap:
                continue
            for kind in kind_order:
                if remaining[kind] <= 0 or not pools[l2][kind]:
                    continue
                result = take_candidate(l2, kind, pools, file_use, seen, rng, nodes)
                if result is None:
                    continue
                emitted, edge_ids = result
                remaining[kind] -= 1
                per_l2[l2] += 1
                specs.append(make_spec(
                    repo_id, batch, len(specs) + 1, f"{prefix}-{len(specs) + 1}",
                    kind, l2, emitted, edge_ids, nodes,
                ))
                placed = True
                break
            if placed:
                break
        if not placed:
            print(f"{repo_id}: exhausted candidate pools after {len(specs)} scenarios")
            break
    return specs, pools, nodes, edges


def main():
    global SEED
    parser = argparse.ArgumentParser()
    parser.add_argument("--repos", nargs="*")
    parser.add_argument("--count", action="append", default=[])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    SEED = args.seed
    counts = dict(DEFAULT_COUNTS)
    for item in args.count:
        repo_id, value = item.split("=")
        counts[repo_id] = int(value)
    records = json.loads(REPOS_PATH.read_text(encoding="utf-8"))
    ignore_by_repo = {record["id"]: record.get("ignore_list", []) for record in records}
    local_paths = {record["id"]: record["local_path"] for record in records}
    repo_ids = args.repos or [
        repo_id for repo_id in counts
        if (GRAPH_DIR / repo_id / "sherpa.json").exists()
    ]
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for repo_id in repo_ids:
        specs, pools, nodes, edges = sample_repo(repo_id, counts[repo_id], 1, ignore_by_repo.get(repo_id, []))
        output_path = TARGET_DIR / f"{repo_id}.json"
        output_path.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
        repo_dir = ROOT_DIR / local_paths[repo_id]
        writer_path = TARGET_DIR / f"{repo_id}.writer.jsonl"
        with writer_path.open("w", encoding="utf-8") as handle:
            for spec in specs:
                handle.write(json.dumps(writer_record(repo_id, spec, nodes, edges, repo_dir)) + "\n")
        kind_counts = Counter(spec["kind"] for spec in specs)
        l2_count = len({spec["community"] for spec in specs})
        file_count = len({
            target["path"] for spec in specs for target in spec["targets"]
            if "path" in target
        })
        print(
            f"{repo_id}: {len(specs)} specs -> {output_path.name} | "
            f"kinds {dict(kind_counts)} | L2s covered {l2_count}/{len(pools)} | "
            f"distinct files {file_count}"
        )


if __name__ == "__main__":
    main()
