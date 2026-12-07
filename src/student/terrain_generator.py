import random

import random

from src.api import GenerationFailure, Terrain, TerrainGenerationSpec, TerrainTopology

_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_TRIES = 400  # private retry budget for the random growth strategies


def _neighbours(cell, rows, columns):
    row, column = cell
    for dr, dc in _DELTAS:
        r, c = row + dr, column + dc
        if 0 <= r < rows and 0 <= c < columns:
            yield (r, c)


def _degrees(cells):
    return {cell: sum((cell[0] + dr, cell[1] + dc) in cells for dr, dc in _DELTAS) for cell in cells}


def _connected(cells):
    if not cells:
        return True
    start = min(cells)
    seen, pending = {start}, [start]
    while pending:
        row, column = pending.pop()
        for dr, dc in _DELTAS:
            nxt = (row + dr, column + dc)
            if nxt in cells and nxt not in seen:
                seen.add(nxt)
                pending.append(nxt)
    return len(seen) == len(cells)


def _matches(cells, topology):
    """Mirror of the public topology definitions, used to vet every candidate."""
    if not _connected(cells):
        return False
    if topology is TerrainTopology.GENERAL:
        return True
    degrees = _degrees(cells)
    if topology in (TerrainTopology.STRAIGHT_PATH, TerrainTopology.BENT_PATH):
        simple_path = (len(cells) >= 2
                       and sum(d == 1 for d in degrees.values()) == 2
                       and all(d in (1, 2) for d in degrees.values()))
        one_axis = len({r for r, _ in cells}) == 1 or len({c for _, c in cells}) == 1
        return simple_path and (one_axis if topology is TerrainTopology.STRAIGHT_PATH else not one_axis)
    # BRANCHING_TREE: connected, |E| = |V| - 1, and some junction of degree >= 3.
    return sum(degrees.values()) // 2 == len(cells) - 1 and any(d >= 3 for d in degrees.values())


class TerrainGenerator:
    """Keep state local; identical inputs must also agree across fresh instances."""

    def __init__(self) -> None:
        pass  # deliberately stateless

    # ------------------------------------------------------------------ API
    def generate_terrain(self, specification: TerrainGenerationSpec, seed: int) -> Terrain:
        rows, columns = specification.rows, specification.columns
        topology = specification.topology
        low, high = specification.min_open_tiles, specification.max_open_tiles
        if topology is TerrainTopology.STRAIGHT_PATH:
            low, high = max(low, 2), min(high, max(rows, columns))
        elif topology is TerrainTopology.BENT_PATH:
            low = max(low, 3)
        elif topology is TerrainTopology.BRANCHING_TREE:
            low = max(low, 4)
        if low > high:
            raise GenerationFailure("TerrainGenerator", "No open-tile count satisfies the specification.")

        rng = random.Random(seed)
        first = rng.randint(low, high)
        # Try the drawn size first, then the others by distance from it.
        sizes = sorted(range(low, high + 1), key=lambda n: (abs(n - first), n))

        for size in sizes:
            cells = self._build(rng, rows, columns, size, topology)
            if cells is not None and _matches(cells, topology):
                return Terrain(tuple(
                    "".join("." if (r, c) in cells else "#" for c in range(columns))
                    for r in range(rows)
                ))
        raise GenerationFailure("TerrainGenerator", "No terrain of the requested shape was found.")

    # ------------------------------------------------------------- builders
    def _build(self, rng, rows, columns, size, topology):
        if size == 0:
            return set()
        if topology is TerrainTopology.GENERAL:
            return self._blob(rng, rows, columns, size)
        if topology is TerrainTopology.STRAIGHT_PATH:
            return self._line(rng, rows, columns, size)
        if topology is TerrainTopology.BENT_PATH:
            return self._bent(rng, rows, columns, size)
        return self._tree(rng, rows, columns, size)

    @staticmethod
    def _blob(rng, rows, columns, size):
        """Grow outward, favouring cells that touch several existing floor cells."""
        cells = {(rng.randrange(rows), rng.randrange(columns))}
        while len(cells) < size:
            frontier = sorted({n for cell in cells for n in _neighbours(cell, rows, columns)} - cells)
            weights = [sum(n in cells for n in _neighbours(c, rows, columns)) ** 2 for c in frontier]
            cells.add(rng.choices(frontier, weights=weights)[0])
        return cells

    @staticmethod
    def _line(rng, rows, columns, size):
        options = []
        if columns >= size:
            options.append("row")
        if rows >= size:
            options.append("column")
        if not options:
            return None
        if rng.choice(options) == "row":
            r, c0 = rng.randrange(rows), rng.randrange(columns - size + 1)
            return {(r, c0 + i) for i in range(size)}
        c, r0 = rng.randrange(columns), rng.randrange(rows - size + 1)
        return {(r0 + i, c) for i in range(size)}

    def _bent(self, rng, rows, columns, size):
        # 1) random induced path: each new cell may touch only the current head.
        for _ in range(_TRIES):
            path = [(rng.randrange(rows), rng.randrange(columns))]
            while len(path) < size:
                used, head = set(path), path[-1]
                options = [n for n in _neighbours(head, rows, columns) if n not in used
                           and not any(m in used and m != head for m in _neighbours(n, rows, columns))]
                if not options:
                    break
                path.append(rng.choice(sorted(options)))
            cells = set(path)
            if len(path) == size and _matches(cells, TerrainTopology.BENT_PATH):
                return cells
        # 2) deterministic L shape, then 3) serpentine for long paths.
        if rows >= 2 and columns >= 2 and size <= rows + columns - 1:
            across = min(columns, size - 1)             # cells in the top row (>= 2)
            down = size - across + 1                    # rows covered by the vertical leg
            if across >= 2 and down >= 2 and down <= rows:
                cells = {(0, c) for c in range(across)} | {(r, across - 1) for r in range(down)}
                if len(cells) == size:
                    return cells
        snake = []
        for r in range(0, rows, 2):
            line = [(r, c) for c in range(columns)]
            snake.extend(line if (r // 2) % 2 == 0 else line[::-1])
            if r + 2 < rows + 1 and r + 1 < rows:
                snake.append((r + 1, columns - 1 if (r // 2) % 2 == 0 else 0))
        return set(snake[:size]) if len(snake) >= size else None

    def _tree(self, rng, rows, columns, size):
        # 1) random growth where each new cell touches exactly one tree cell.
        for _ in range(_TRIES):
            cells = {(rng.randrange(rows), rng.randrange(columns))}
            while len(cells) < size:
                options = sorted({n for cell in cells for n in _neighbours(cell, rows, columns)
                                  if n not in cells
                                  and sum(m in cells for m in _neighbours(n, rows, columns)) == 1})
                if not options:
                    break
                cells.add(rng.choice(options))
            if len(cells) == size and _matches(cells, TerrainTopology.BRANCHING_TREE):
                return cells
        # 2) deterministic comb: a spine with teeth on every other column (or row).
        for transpose in (False, True):
            r_count, c_count = (columns, rows) if transpose else (rows, columns)
            order = [(0, c) for c in range(c_count)]
            order += [(r, c) for r in range(1, r_count) for c in range(0, c_count, 2)]
            cells = {(c, r) if transpose else (r, c) for r, c in order[:size]}
            if len(cells) == size and _matches(cells, TerrainTopology.BRANCHING_TREE):
                return cells
        return None
