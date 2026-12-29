"""Route Agent.

Computes feasible, connected route candidates over the Knowledge Base road
network graph using Dijkstra shortest-path with live congestion weights and
blocked-edge exclusion. Never fabricates routes when no path exists.
"""

from __future__ import annotations

import heapq
from collections import defaultdict

from agents.messages import RouteCandidate, StateSnapshot
from knowledge_base.repository import KnowledgeBaseRepository


class RouteAgent:
    """Deterministic graph router separated from TraCI execution."""

    def __init__(self, kb: KnowledgeBaseRepository) -> None:
        self._kb = kb
        self._adjacency: dict[str, list[str]] = self._build_edge_adjacency()

    def _build_edge_adjacency(self) -> dict[str, list[str]]:
        """Build directed edge-to-edge adjacency from KB junction/edge topology.

        Excludes immediate U-turns back to the same junction (matching --no-turnarounds).
        """
        edges_from_junction: dict[str, list[str]] = defaultdict(list)
        edge_info_map = {}
        for eid in self._kb.get_edge_ids():
            info = self._kb.get_edge_info(eid)
            assert info is not None
            edge_info_map[eid] = info
            edges_from_junction[info["from_junction"]].append(eid)

        adj: dict[str, list[str]] = {}
        for eid, info in edge_info_map.items():
            to_j = info["to_junction"]
            from_j = info["from_junction"]
            next_edges = [
                nxt
                for nxt in sorted(edges_from_junction.get(to_j, []))
                if edge_info_map[nxt]["to_junction"] != from_j
            ]
            adj[eid] = next_edges
        return adj

    def _edge_cost(
        self,
        edge_id: str,
        snapshot: StateSnapshot | None,
        penalty_edges: set[str] | None = None,
    ) -> tuple[float, float, float]:
        """Return (travel_time_s, length_m, congestion_penalty) for an edge."""
        info = self._kb.get_edge_info(edge_id)
        assert info is not None
        length_m = float(info["length_m"])
        speed_limit = max(1.0, float(info["speed_limit_mps"]))
        free_flow_t = length_m / speed_limit

        congestion_score = 0.0
        travel_t = free_flow_t
        if snapshot is not None and edge_id in snapshot.edges:
            es = snapshot.edges[edge_id]
            if es.mean_speed_mps is not None and es.mean_speed_mps > 0.5:
                travel_t = length_m / min(speed_limit, es.mean_speed_mps)
            if es.halting_count is not None and es.halting_count > 0:
                congestion_score = float(es.halting_count) * 2.5
                travel_t += congestion_score

        if penalty_edges and edge_id in penalty_edges:
            travel_t *= 2.0

        return travel_t, length_m, congestion_score

    def _dijkstra(
        self,
        origin_edge: str,
        destination_edge: str,
        blocked_edges: set[str],
        snapshot: StateSnapshot | None,
        penalty_edges: set[str] | None = None,
    ) -> tuple[list[str], float, float, float] | None:
        if origin_edge in blocked_edges or destination_edge in blocked_edges:
            return None

        start_t, start_len, start_cong = self._edge_cost(origin_edge, snapshot, penalty_edges)
        heap: list[tuple[float, str]] = [(start_t, origin_edge)]
        best_cost: dict[str, float] = {origin_edge: start_t}
        parent: dict[str, str | None] = {origin_edge: None}
        totals: dict[str, tuple[float, float]] = {origin_edge: (start_len, start_cong)}

        while heap:
            cost, curr = heapq.heappop(heap)
            if cost > best_cost.get(curr, float("inf")):
                continue
            if curr == destination_edge:
                path: list[str] = []
                node: str | None = curr
                while node is not None:
                    path.append(node)
                    node = parent[node]
                path.reverse()
                total_len, total_cong = totals[curr]
                return path, cost, total_len, total_cong

            for nxt in self._adjacency.get(curr, []):
                if nxt in blocked_edges:
                    continue
                step_t, step_len, step_cong = self._edge_cost(nxt, snapshot, penalty_edges)
                new_cost = cost + step_t
                if new_cost < best_cost.get(nxt, float("inf")):
                    best_cost[nxt] = new_cost
                    parent[nxt] = curr
                    curr_len, curr_cong = totals[curr]
                    totals[nxt] = (curr_len + step_len, curr_cong + step_cong)
                    heapq.heappush(heap, (new_cost, nxt))

        return None

    def find_routes(
        self,
        origin_edge: str,
        destination_edge: str,
        snapshot: StateSnapshot | None = None,
        blocked_edges: set[str] | None = None,
        max_alternatives: int = 2,
    ) -> list[RouteCandidate]:
        """Return validated feasible RouteCandidates, or a single structured infeasible result."""
        if self._kb.get_edge_info(origin_edge) is None:
            return [
                RouteCandidate(
                    route_id="route_infeasible_origin",
                    origin_edge=origin_edge,
                    destination_edge=destination_edge,
                    edges=(),
                    feasible=False,
                    infeasible_reason=f"Unknown origin edge: '{origin_edge}'",
                )
            ]
        if self._kb.get_edge_info(destination_edge) is None:
            return [
                RouteCandidate(
                    route_id="route_infeasible_dest",
                    origin_edge=origin_edge,
                    destination_edge=destination_edge,
                    edges=(),
                    feasible=False,
                    infeasible_reason=f"Unknown destination edge: '{destination_edge}'",
                )
            ]

        blocked = set(blocked_edges or ())
        if snapshot is not None:
            blocked.update(eid for eid, es in snapshot.edges.items() if es.is_blocked)

        primary = self._dijkstra(origin_edge, destination_edge, blocked, snapshot)
        if primary is None:
            return [
                RouteCandidate(
                    route_id="route_infeasible_disconnected",
                    origin_edge=origin_edge,
                    destination_edge=destination_edge,
                    edges=(),
                    feasible=False,
                    infeasible_reason=(
                        f"No feasible path from '{origin_edge}' to '{destination_edge}' "
                        f"avoiding blocked edges {sorted(blocked)}."
                    ),
                )
            ]

        path1, cost1, len1, cong1 = primary
        candidates = [
            RouteCandidate(
                route_id="route_1_primary",
                origin_edge=origin_edge,
                destination_edge=destination_edge,
                edges=tuple(path1),
                estimated_travel_time_s=round(cost1, 2),
                total_length_m=round(len1, 2),
                congestion_score=round(cong1, 2),
                feasible=True,
            )
        ]

        # Attempt one penalized alternative route that avoids internal edges of primary route
        if max_alternatives > 1 and len(path1) > 2:
            internal_edges = set(path1[1:-1])
            alt = self._dijkstra(
                origin_edge,
                destination_edge,
                blocked,
                snapshot,
                penalty_edges=internal_edges,
            )
            if alt is not None:
                path2, _pen_cost, len2, cong2 = alt
                if path2 != path1:
                    # Recompute unpenalized travel time for fair comparison
                    true_cost = sum(self._edge_cost(e, snapshot)[0] for e in path2)
                    candidates.append(
                        RouteCandidate(
                            route_id="route_2_alternative",
                            origin_edge=origin_edge,
                            destination_edge=destination_edge,
                            edges=tuple(path2),
                            estimated_travel_time_s=round(true_cost, 2),
                            total_length_m=round(len2, 2),
                            congestion_score=round(cong2, 2),
                            feasible=True,
                        )
                    )

        return candidates
