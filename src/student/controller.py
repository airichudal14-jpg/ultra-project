from math import lcm

from src.api import Position, WorldAction, WorldActionType, WorldSnapshot

_MOVES = (
    (WorldActionType.MOVE_NORTH, -1, 0),
    (WorldActionType.MOVE_SOUTH, 1, 0),
    (WorldActionType.MOVE_WEST, 0, -1),
    (WorldActionType.MOVE_EAST, 0, 1),
)

# Bounds the 2**n growth of "which subset of objects have I handled".
_MAX_TRACKED_OBJECTS = 10


class AgentController:
    """A new controller is constructed for each run; arrival still needs EXIT."""

    def __init__(self) -> None:
        # Private memory for this run only: remaining actions, each paired with
        # the snapshot signature we expect to see just before taking it.
        self._plan: list[tuple[tuple, WorldAction]] = []

    # ------------------------------------------------------------------ API
    def choose_action(self, state: WorldSnapshot, agent_id: str) -> WorldAction:
        signature = self._signature_of(
            state.agent_position.row, state.agent_position.column, state.turn,
            state.collected_artifact_ids, state.defeated_enemy_ids,
        )
        if not self._plan or self._plan[0][0] != signature:
            self._plan = self._make_plan(state)  # (re)plan from the real snapshot
        if self._plan and self._plan[0][0] == signature:
            return self._plan.pop(0)[1]
        return self._fallback(state)

    @staticmethod
    def _signature_of(row, column, turn, collected_ids, defeated_ids) -> tuple:
        return (row, column, turn, tuple(sorted(collected_ids)), tuple(sorted(defeated_ids)))

    # ------------------------------------------------------------ planning
    def _make_plan(self, state: WorldSnapshot) -> list[tuple[tuple, WorldAction]]:
        level, terrain = state.level, state.terrain
        allowed = set(state.allowed_actions)
        can_collect = WorldActionType.COLLECT in allowed
        can_engage = WorldActionType.ENGAGE in allowed
        can_wait = WorldActionType.WAIT in allowed
        exit_cell = (level.exit.row, level.exit.column)
        t0 = state.turn
        here = state.agent_position

        # Patrols: cannot be engaged, and their cell depends on the turn.
        patrols = {p.enemy_id: p for p in level.patrols}
        phase_now = {o.enemy_id: o.phase for o in state.enemy_observations
                     if o.enemy_id in patrols and o.phase is not None}
        for enemy_id, patrol in patrols.items():
            phase_now.setdefault(enemy_id, (patrol.initial_phase + t0) % patrol.period)

        def patrol_cells(layer: int) -> set:
            cells = set()
            for enemy_id, patrol in patrols.items():
                p = patrol.positions[(phase_now[enemy_id] + layer) % patrol.period]
                cells.add((p.row, p.column))
            return cells

        # Static enemies: block their cell until defeated; ENGAGE from adjacent.
        defeated_ids = set(state.defeated_enemy_ids)
        statics = [e for e in level.enemies if e.enemy_id not in patrols]
        penalty_paid = sum(e.encounter_penalty for e in statics if e.enemy_id in defeated_ids)
        live = sorted((e for e in statics if e.enemy_id not in defeated_ids),
                      key=lambda e: (here.manhattan_distance(e.position), e.enemy_id))

        # Artifacts: a zero-value reward can never help, so ignore it.
        collected_ids = set(state.collected_artifact_ids)
        reward_so_far = sum(a.value for a in level.artifacts if a.artifact_id in collected_ids)
        open_artifacts = sorted(
            (a for a in level.artifacts
             if a.artifact_id not in collected_ids and a.value > 0 and can_collect),
            key=lambda a: (here.manhattan_distance(a.position), a.artifact_id),
        )[:_MAX_TRACKED_OBJECTS]
        tracked = live[:max(_MAX_TRACKED_OBJECTS - len(open_artifacts), 0)]
        permanent_walls = {(e.position.row, e.position.column) for e in live[len(tracked):]}

        artifact_at: dict = {}
        for bit, a in enumerate(open_artifacts):
            artifact_at.setdefault((a.position.row, a.position.column), []).append((bit, a))

        # Limits counted in accepted actions.  A non-EXIT action that ends at
        # turn >= deadline (or >= max_turns) ends the run, so surviving states
        # live strictly below this horizon.  An accepted EXIT always completes.
        horizon = state.max_turns
        if state.deadline_turn is not None:
            horizon = min(horizon, state.deadline_turn)

        # Reward depends only on the artifact mask, penalty only on the enemy mask.
        reward_of = [reward_so_far + sum(a.value for bit, a in enumerate(open_artifacts) if m >> bit & 1)
                     for m in range(1 << len(open_artifacts))]
        penalty_of = [penalty_paid + sum(e.encounter_penalty for bit, e in enumerate(tracked) if m >> bit & 1)
                      for m in range(1 << len(tracked))]

        def score(turns_total: int, cmask: int, dmask: int) -> tuple:
            cost = turns_total + penalty_of[dmask]
            excess = max(0, cost - state.baseline_cost)
            if cost < state.baseline_cost or excess >= state.zero_score_excess:
                return 0, -cost
            return max(0, state.base_points + reward_of[cmask] - state.deduction_rate * excess), -cost

        # Reaching the same state EARLIER (in the same patrol cycle position) is
        # never worse, so each (state, layer mod cycle) is expanded only once.
        cycle = lcm(*(p.period for p in patrols.values())) if patrols else 1

        start = (here.row, here.column, 0, 0)  # (row, column, artifact mask, enemy mask)
        visited = {(start, 0)}
        parents = {0: {start: None}}
        frontier = [start]
        best_key, best_end = None, None
        layer = 0

        while frontier and t0 + layer < horizon:
            now_patrols = patrol_cells(layer)
            next_patrols = patrol_cells(layer + 1)
            turn_next = t0 + layer + 1
            discovered = []
            seen_next = parents.setdefault(layer + 1, {})

            for st in frontier:
                row, col, cmask, dmask = st

                if (row, col) == exit_cell:  # EXIT completes the run right now
                    key = score(turn_next, cmask, dmask)
                    if best_key is None or key > best_key:
                        best_key, best_end = key, (layer, st)

                # Cells that cannot be entered, judged at the START of the action.
                blocked = now_patrols | permanent_walls
                blocked |= {(e.position.row, e.position.column)
                            for bit, e in enumerate(tracked) if not dmask >> bit & 1}

                def push(new_state, action, st=st):
                    survives = (turn_next < horizon
                                and (new_state[0], new_state[1]) not in next_patrols)
                    key = (new_state, (layer + 1) % cycle)
                    if survives and key not in visited:
                        visited.add(key)
                        seen_next[new_state] = (st, action) # type: ignore
                        discovered.append(new_state)

                for kind, dr, dc in _MOVES:
                    nr, nc = row + dr, col + dc
                    if terrain.is_traversable(Position(nr, nc)) and (nr, nc) not in blocked:
                        push((nr, nc, cmask, dmask), WorldAction(kind))
                for bit, a in artifact_at.get((row, col), ()):
                    if not cmask >> bit & 1:
                        push((row, col, cmask | 1 << bit, dmask),
                             WorldAction(WorldActionType.COLLECT, target_id=a.artifact_id))
                if can_engage:
                    for bit, e in enumerate(tracked):
                        if (not dmask >> bit & 1
                                and abs(e.position.row - row) + abs(e.position.column - col) == 1):
                            push((row, col, cmask, dmask | 1 << bit),
                                 WorldAction(WorldActionType.ENGAGE, target_id=e.enemy_id))
                if can_wait:
                    push((row, col, cmask, dmask), WorldAction.wait())

            frontier = discovered
            layer += 1

        # The loop ends once no state can survive another action.  States in the
        # last layer still get their EXIT check here (EXIT needs turn < max_turns).
        for st in frontier:
            if (st[0], st[1]) == exit_cell and t0 + layer < state.max_turns:
                key = score(t0 + layer + 1, st[2], st[3])
                if best_key is None or key > best_key:
                    best_key, best_end = key, (layer, st)

        if best_end is None:
            return []

        # Walk the parent pointers back to the start, then replay forward so each
        # action carries the exact snapshot signature we expect before taking it.
        end_layer, end_state = best_end
        chain, st, k = [], end_state, end_layer
        while k > 0:
            parent = parents[k][st]
            assert parent is not None
            prev, action = parent # type: ignore
            chain.append((prev, action, k - 1))
            st, k = prev, k - 1
        chain.reverse()

        plan = []
        collected, defeated = set(collected_ids), set(defeated_ids)
        for prev, action, prev_layer in chain:
            plan.append((self._signature_of(prev[0], prev[1], t0 + prev_layer, collected, defeated), action))
            if action.action_type is WorldActionType.COLLECT:
                collected.add(action.target_id)
            elif action.action_type is WorldActionType.ENGAGE:
                defeated.add(action.target_id)
        plan.append((self._signature_of(end_state[0], end_state[1], t0 + end_layer, collected, defeated),
                     WorldAction(WorldActionType.EXIT)))
        return plan

    # ------------------------------------------------------------ fallback
    def _fallback(self, state: WorldSnapshot) -> WorldAction:
        """No completing plan exists in this model: stay legal and simple."""
        if state.agent_position == state.exit_position:
            return WorldAction(WorldActionType.EXIT)
        if WorldActionType.WAIT in state.allowed_actions:
            return WorldAction.wait()
        for kind, dr, dc in _MOVES:
            if state.is_traversable(Position(state.agent_position.row + dr,
                                             state.agent_position.column + dc)):
                return WorldAction(kind)
        return WorldAction(WorldActionType.EXIT)