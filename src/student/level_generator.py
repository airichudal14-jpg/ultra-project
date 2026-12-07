import random
from collections import deque

from src.api import (
    ArtifactDefinition, CharacterDefinition, EnemyDefinition, GenerationFailure,
    LevelDefinition, LevelSpecification, Position, TerrainGeneratorContract, TerrainTopology,
)

_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_MAX_SEED = 2 ** 31 - 1
_PAIR_CHECK_LIMIT = 5000  # cap on endpoint pairs examined per terrain


class LevelGenerator:
    """Use the supplied TerrainGeneratorContract; do not instantiate a replacement."""

    def __init__(self, terrain_generator: TerrainGeneratorContract) -> None:
        self._terrain_generator = terrain_generator

    # ------------------------------------------------------------------ API
    def generate_level(self, specification: LevelSpecification, seed: int) -> LevelDefinition:
        for attempt in range(specification.max_attempts):
            terrain_seed = seed + attempt
            if terrain_seed > _MAX_SEED:
                break
            try:
                terrain = self._terrain_generator.generate_terrain(specification.terrain_spec, terrain_seed)
            except GenerationFailure:
                continue  # that seed produced no terrain; the next attempt uses the next seed

            rng = random.Random(seed * 1_000_003 + attempt)
            level = self._assemble(specification, seed, terrain, rng)
            if level is not None:
                return level
        raise GenerationFailure("LevelGenerator", "No acceptable level was found within the attempt budget.")

    # ------------------------------------------------------------- assembly
    def _assemble(self, spec, seed, terrain, rng):
        floor = sorted((r, c) for r, row in enumerate(terrain.terrain_rows)
                       for c, symbol in enumerate(row) if symbol == ".")
        floor_set = set(floor)
        graph = {cell: [(cell[0] + dr, cell[1] + dc) for dr, dc in _DELTAS
                        if (cell[0] + dr, cell[1] + dc) in floor_set] for cell in floor}

        # Terrain-only requirements: junction cells (>= 3 neighbours), dead ends (1).
        if sum(len(n) >= 3 for n in graph.values()) < spec.min_branch_tiles:
            return None
        if sum(len(n) == 1 for n in graph.values()) > spec.max_dead_end_tiles:
            return None

        endpoints = self._choose_endpoints(spec, graph, rng)
        if endpoints is None:
            return None
        start, exit_cell, distance = endpoints
        # Leave room for the walk, one engagement per enemy, and EXIT.
        if distance + spec.enemy_count + 1 > spec.max_turns:
            return None

        placed = self._place_entities(spec, floor, start, exit_cell, rng)
        if placed is None:
            return None
        artifacts, enemies = placed
        return LevelDefinition(
            level_id=spec.level_id, profile_id=spec.profile_id, seed=seed,
            terrain=terrain, start=Position(*start), exit=Position(*exit_cell),
            character=CharacterDefinition(spec.agent_id),
            artifacts=tuple(artifacts), enemies=tuple(enemies),
        )

    # ------------------------------------------------------------ endpoints
    def _choose_endpoints(self, spec, graph, rng):
        topology = spec.terrain_spec.topology
        leaves = {cell for cell, n in graph.items() if len(n) == 1}
        # Paths (and the published tree family) end at leaves; for trees we only
        # fall back to other cells if no leaf pair satisfies the route bounds.
        leaf_only = topology in (TerrainTopology.STRAIGHT_PATH, TerrainTopology.BENT_PATH)
        stages = [(leaves, True)] if leaf_only else (
            [(leaves, True), (set(graph), False)] if topology is TerrainTopology.BRANCHING_TREE
            else [(set(graph), False)])

        for allowed, _ in stages:
            candidates = []
            for s in sorted(allowed):
                dist = self._distances(graph, s)
                for e in sorted(allowed):
                    if e != s and spec.min_route_moves <= dist.get(e, -1) <= spec.max_route_moves:
                        candidates.append((s, e, dist[e]))
            # "Opposite" ends: prefer the longest permitted route, random tie-break.
            rng.shuffle(candidates)
            candidates.sort(key=lambda item: -item[2])
            if not spec.require_alternate_path:
                if candidates:
                    return candidates[0]
                continue
            by_start = {}
            for s, e, d in candidates[:_PAIR_CHECK_LIMIT]:
                if s not in by_start:
                    by_start[s] = self._chain_info(graph, s)
                if self._has_alternate(by_start[s], s, e):
                    return (s, e, d)
        return None

    @staticmethod
    def _distances(graph, source):
        dist, queue = {source: 0}, deque([source])
        while queue:
            cell = queue.popleft()
            for n in graph[cell]:
                if n not in dist:
                    dist[n] = dist[cell] + 1
                    queue.append(n)
        return dist

    @staticmethod
    def _chain_info(graph, root):
        """Iterative DFS from root: parent pointers plus the set of bridge edges."""
        discovery, low, parent, bridges = {root: 0}, {root: 0}, {root: None}, set()
        stack = [(root, iter(graph[root]))]
        while stack:
            vertex, neighbours = stack[-1]
            nxt = next(neighbours, None)
            if nxt is not None:
                if nxt == parent[vertex]:
                    continue
                if nxt in discovery:
                    low[vertex] = min(low[vertex], discovery[nxt])
                else:
                    parent[nxt] = vertex
                    discovery[nxt] = low[nxt] = len(discovery)
                    stack.append((nxt, iter(graph[nxt])))
            else:
                stack.pop()
                p = parent[vertex]
                if p is not None:
                    if low[vertex] > discovery[p]:
                        bridges.add((p, vertex))
                    low[p] = min(low[p], low[vertex])
        return parent, bridges

    @staticmethod
    def _has_alternate(info, start, exit_cell):
        """A second route exists iff some edge on the DFS route is not a bridge."""
        parent, bridges = info
        vertex = exit_cell
        while vertex != start:
            if (parent[vertex], vertex) not in bridges:
                return True
            vertex = parent[vertex]
        return False

    # ------------------------------------------------------------ placement
    @staticmethod
    def _place_entities(spec, floor, start, exit_cell, rng):
        artifact_count, enemy_count = spec.artifact_count, spec.enemy_count
        total = artifact_count + enemy_count
        base = [cell for cell in floor
                if spec.allow_entities_on_endpoints or cell not in (start, exit_cell)]
        enemy_pool = [cell for cell in base if cell != start]  # never on the start cell

        # Prefer distinct cells; reuse a cell only when overlap is allowed.
        taken = set()

        def pick(pool):
            free = [cell for cell in pool if cell not in taken]
            if free:
                cell = rng.choice(free)
            elif spec.allow_entity_overlap and pool:
                cell = rng.choice(pool)
            else:
                return None
            taken.add(cell)
            return cell

        if total and not base:
            return None
        # Place the more constrained group (enemies) first.
        enemies, artifacts = [], []
        for i in range(enemy_count):
            cell = pick(enemy_pool)
            if cell is None:
                return None
            enemies.append(EnemyDefinition(
                f"enemy-{i}", Position(*cell),
                rng.randint(spec.enemy_penalty_min, spec.enemy_penalty_max)))
        for i in range(artifact_count):
            cell = pick(base)
            if cell is None:
                return None
            artifacts.append(ArtifactDefinition(
                f"artifact-{i}", Position(*cell),
                rng.randint(spec.artifact_value_min, spec.artifact_value_max)))
        return artifacts, enemies
