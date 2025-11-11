# My implementation for CEN352 Assignment 1

from heapq import heappush, heappop
from collections import defaultdict


# 1) Campus graph (my custom domain)
# ------------------------------
GRAPH = {
    "Hub": {"A": 5, "B": 7, "C": 9},
    "A":   {"Hub": 5, "D": 6, "C": 3},
    "B":   {"Hub": 7, "C": 2, "E": 8},
    "C":   {"Hub": 9, "A": 3, "B": 2, "F": 4},
    "D":   {"A": 6, "E": 5},
    "E":   {"B": 8, "D": 5, "F": 7},
    "F":   {"C": 4, "E": 7}
}


# 2) Dijkstra to compute all‑pairs shortest paths
# ------------------------------

def dijkstra_all_pairs(graph):
    dist = {u: {v: float('inf') for v in graph} for u in graph}
    for source in graph:
        pq = []
        heappush(pq, (0, source))
        dist[source][source] = 0
        visited = set()
        while pq:
            d, u = heappop(pq)
            if u in visited:
                continue
            visited.add(u)
            for v, w in graph[u].items():
                nd = d + w
                if nd < dist[source][v]:
                    dist[source][v] = nd
                    heappush(pq, (nd, v))
    return dist

ALL_PAIRS = dijkstra_all_pairs(GRAPH)


# 3) Heuristic for A*
# ------------------------------

def heuristic(current, remaining):
    if not remaining:
        return 0
    return max(ALL_PAIRS[current][r] for r in remaining)


# 4) Uniform Cost Search
# ------------------------------

def ucs(start, targets, graph):
    start_state = (start, frozenset())
    goal = frozenset(targets)

    pq = []
    heappush(pq, (0, start_state, [start]))

    best = {start_state: 0}
    nodes_expanded = 0

    while pq:
        g, (u, delivered), path = heappop(pq)
        if delivered == goal:
            return {
                "algorithm": "UCS",
                "cost": g,
                "path": path,
                "nodes_expanded": nodes_expanded
            }

        if g != best.get((u, delivered), float('inf')):
            continue

        nodes_expanded += 1

        for v, w in graph[u].items():
            new_delivered = delivered | (frozenset([v]) if v in goal else frozenset())
            new_state = (v, new_delivered)
            ng = g + w
            if ng < best.get(new_state, float('inf')):
                best[new_state] = ng
                heappush(pq, (ng, new_state, path + [v]))

    return None

# 5) A* Search
# ------------------------------

def astar(start, targets, graph):
    start_state = (start, frozenset())
    goal = frozenset(targets)

    pq = []
    h0 = heuristic(start, goal)
    heappush(pq, (h0, 0, start_state, [start]))

    best_g = {start_state: 0}
    nodes_expanded = 0

    while pq:
        f, g, (u, delivered), path = heappop(pq)
        if delivered == goal:
            return {
                "algorithm": "A*",
                "cost": g,
                "path": path,
                "nodes_expanded": nodes_expanded
            }

        if g != best_g.get((u, delivered), float('inf')):
            continue

        nodes_expanded += 1

        remaining = tuple(sorted(set(goal) - set(delivered)))

        for v, w in graph[u].items():
            new_delivered = set(delivered)
            if v in goal:
                new_delivered.add(v)
            new_delivered = frozenset(new_delivered)

            new_state = (v, new_delivered)
            ng = g + w
            if ng < best_g.get(new_state, float('inf')):
                best_g[new_state] = ng
                rem = tuple(sorted(set(goal) - set(new_delivered)))
                h = 0 if not rem else max(ALL_PAIRS[v][r] for r in rem)
                heappush(pq, (ng + h, ng, new_state, path + [v]))

    return None


# 6) Running my two scenarios
# ------------------------------

def run_experiments():
    scenarios = [
        ("Scenario 1", "Hub", {"A", "C", "E"}),
        ("Scenario 2", "Hub", {"A", "B", "D", "F"})
    ]

    for name, start, targets in scenarios:
        print("===", name, "===")
        print("Targets:", sorted(list(targets)))

        res_ucs = ucs(start, targets, GRAPH)
        res_astar = astar(start, targets, GRAPH)

        for res in (res_ucs, res_astar):
            if res is None:
                print("No solution found.")
            else:
                print(f"{res['algorithm']}: cost={res['cost']} mins, nodes_expanded={res['nodes_expanded']}")
                print(" path:", " -> ".join(res['path']))

if __name__ == "__main__":
    run_experiments()
