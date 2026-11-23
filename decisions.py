RELEVANCE_PREFIX = "relevance:"
EMIT_NODE_KEY = "emit_node"
EMIT_EDGE_PREFIX = "emit_edge:"


def format_neighbor(neighbor: dict) -> str:
    return f"{neighbor['relation']} | {neighbor['summary']}"


def build_state(query: str, still_needed: str, current: str) -> dict:
    return {
        "query": query,
        "still_needed": still_needed,
        "current_node": current,
    }


def build_questions(neighbors: list[dict], relevance_only: bool = False) -> dict:
    questions = {} if relevance_only else {
        EMIT_NODE_KEY: {
            "type": "noul",
            "instructions": (
                "Is the current node's own data related to the query "
                "or what is still needed?"
            ),
        }
    }
    for neighbor in neighbors:
        questions[f"{RELEVANCE_PREFIX}{neighbor['node_id']}"] = {
            "type": "noul",
            "instructions": (
                f"Node: {neighbor['summary']}\nRelation: {neighbor['relation'].rstrip('.')}. "
                "Is this node relevant to the query or still needed?"
            ),
        }
        if relevance_only:
            continue
        questions[f"{EMIT_EDGE_PREFIX}{neighbor['via_edge']}"] = {
            "type": "noul",
            "instructions": (
                "Is the relation in this edge related to the query? "
                f"Edge: {format_neighbor(neighbor)}"
            ),
        }
    return questions


def build_request(
    query: str,
    still_needed: str,
    current: str,
    neighbors: list[dict],
    relevance_only: bool = False,
) -> dict:
    return {
        "state": build_state(query, still_needed, current),
        "questions": build_questions(neighbors, relevance_only),
    }
