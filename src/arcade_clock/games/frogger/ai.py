"""Joystick-only route planning with progress distributed over each minute."""
from __future__ import annotations

from collections import deque
import math

from arcade_clock.games.contract import Directive
from arcade_clock.games.frogger.sim import (
    COURSE_COMPLETE, DT, HOP_TICKS, FroggerState, Lane, Move, motion_tick,
    hop_lift, occupied, traffic_clear, visual_position, visual_target,
)


def hop_position(
    x: int, row: int, move: Move, frame: int,
    lanes: tuple[Lane, ...], origin: int,
) -> tuple[int, int] | None:
    """Check every frame of the visible hop against the real traffic geometry."""
    old_row = row
    first = motion_tick(x, row, move, frame, lanes, origin)
    if first is None:
        return None
    x, row, age, offset = first
    lane = lanes[row - origin]
    water = lane.kind in ('river', 'turtles')
    end = frame + HOP_TICKS
    final_x = x
    if water:
        final_x += lane.direction * (end // lane.period - (frame + 1) // lane.period)
        # Eight remaining ticks span at most one carry/dive boundary. Carry
        # preserves local support, so its endpoints prove water safety. Traffic
        # is different: keep checking EVERY visible frame of the hop below.
        if not 0 <= final_x <= 8 or not occupied(lane, final_x, end):
            return None
    # Water/forest/bank-only hops need no traffic raster checks. Include the
    # row above the entire hop, because the visible arc can briefly enter it.
    if not any(lanes[r - origin].kind in ('road', 'trucks', 'rail')
               for r in range(min(old_row, row), min(origin + len(lanes) - 1, max(old_row, row) + 1) + 1)):
        return final_x, row
    for tick in range(2, HOP_TICKS + 1):
        at = frame + tick
        carried_x = x + lane.direction * (at // lane.period - (frame + 1) // lane.period) if water else x
        target = visual_target(carried_x, row, at, lanes, origin)
        hop_age = min(HOP_TICKS, age + tick - 1)
        px, py = visual_position(target, hop_age, offset)
        if not traffic_clear(px, py + hop_lift(hop_age), at, lanes, origin):
            return None
    return final_x, row


def route(state: FroggerState, goal_row: int, steps: int, *, earliest: bool = False,
          finish_frame: int | None = None) -> list[Move]:
    """Time-expanded dynamic programming over a short stretch of terrain.

    Unlike an earliest-arrival search, the cost follows a gradual ascent
    over the available time. Waiting on moving supports is fully simulated.
    Only the best path to each (column, row, time) needs to be retained.
    """
    start = (state.x, state.row)
    # A finish is awarded on its first tick, but its visible arc lasts nine.
    # Pick the final bank's column for that whole hop, including next-course
    # traffic, before the deadline leaves no time for a sideways adjustment.
    finish_columns = (set(range(9)) if finish_frame is None else
                      {x for x in range(9) if hop_position(x, goal_row, Move.UP,
                                                         finish_frame, state.lanes, state.origin) is not None})
    costs = {start: 0.0}
    parents: list[dict[tuple[int, int], tuple[tuple[int, int], Move]]] = []
    low_row = max(0, state.row - 2)
    for depth in range(steps):
        next_costs: dict[tuple[int, int], float] = {}
        links: dict[tuple[int, int], tuple[tuple[int, int], Move]] = {}
        ideal = state.row + (goal_row - state.row) * (depth + 1) / steps
        for pos, cost in costs.items():
            for move in (Move.UP, Move.WAIT, Move.LEFT, Move.RIGHT, Move.DOWN):
                result = hop_position(*pos, move, state.frame + depth * HOP_TICKS,
                                      state.lanes, state.origin)
                if result is None or not low_row <= result[1] <= goal_row:
                    continue
                # Arrive near the scheduled checkpoint, not seconds early.
                penalty = (result[1] - ideal) ** 2 + (0.03 if move != Move.WAIT else 0)
                # Prefer a visible gap, but do not make narrow, genuinely safe
                # crossings impossible by inflating every car's collision box.
                end_frame = state.frame + (depth + 1) * HOP_TICKS
                px, py = visual_target(*result, end_frame, state.lanes, state.origin)
                if not traffic_clear(px, py, end_frame, state.lanes, state.origin, clearance=1):
                    penalty += 0.25
                candidate = cost + penalty
                if candidate < next_costs.get(result, math.inf):
                    next_costs[result] = candidate
                    links[result] = (pos, move)
        parents.append(links)
        costs = next_costs
        if not costs:
            return []
        if earliest and any(pos[1] == goal_row and pos[0] in finish_columns for pos in costs):
            break
    goals = [pos for pos in costs if pos[1] == goal_row and pos[0] in finish_columns]
    if not goals:
        return []
    end = min(goals, key=lambda pos: costs[pos] + abs(pos[0] - 4) * .02)
    path = []
    for links in reversed(parents):
        end, move = links[end]
        path.append(move)
    return list(reversed(path))


class FroggerController:
    def __init__(self) -> None:
        self._path: deque[Move] = deque()
        self._next_frame = 0
        self._identity: tuple[int | None, float | None, int, int] | None = None

    def decide(self, state: FroggerState, directive: Directive | None, now: float, dt: float) -> Move:
        identity = (directive.id if directive else None,
                    directive.deadline if directive else None, state.deaths, state.finish_row)
        if identity != self._identity:
            self._path.clear()
            self._next_frame = 0
            self._identity = identity
        if state.cooldown or state.frame < self._next_frame:
            return Move.WAIT
        valid = directive is not None and directive.outcome == COURSE_COMPLETE
        finish_frame = (state.frame + max(0, math.ceil((directive.deadline - now) / DT - 1e-9))
                        if valid and directive is not None else state.frame)
        if state.row == state.finish_row - 1:
            self._path.clear()
            safe_columns = [x for x in range(9) if hop_position(x, state.row, Move.UP,
                                                               finish_frame, state.lanes, state.origin) is not None]
            if safe_columns and state.x not in safe_columns:
                target = min(safe_columns, key=lambda x: abs(x - state.x))
                move = Move.LEFT if target < state.x else Move.RIGHT
                return move if hop_position(state.x, state.row, move, state.frame,
                                             state.lanes, state.origin) is not None else Move.WAIT
            if not valid or (directive is not None and now >= directive.deadline):
                return Move.UP if state.x in safe_columns else Move.WAIT
            # The final bank is safe. During a parked directive, keep
            # exploring it without ever stepping over the finish line.
            if directive is not None and directive.deadline - now > 3:
                self._next_frame = state.frame + HOP_TICKS
                return Move.LEFT if (state.frame // 54) % 2 else Move.RIGHT
            return Move.WAIT
        if not self._path:
            goal = min((state.row // 3 + 1) * 3, state.finish_row - 1)
            remaining = 3.0
            if valid and directive is not None and directive.deadline - now <= 65:
                remaining = directive.deadline - (state.finish_row - goal) - now
            steps = max(3, min(14, round(remaining / (DT * HOP_TICKS)) + 1))
            finishing = finish_frame if goal == state.finish_row - 1 and valid else None
            self._path.extend(route(state, goal, steps, finish_frame=finishing))
            if not self._path:
                # A late start or respawn needs the earliest safe recovery,
                # not another leisurely five-second approach to this bank.
                self._path.extend(route(state, goal, 18, earliest=True, finish_frame=finishing))
            # Once a bank has been reached, let the next route use the spare
            # time. Trailing padding WAITs can miss a narrow traffic opening
            # and force an entire vehicle cycle of delay on the next stretch.
            while self._path and self._path[-1] == Move.WAIT:
                self._path.pop()
        self._next_frame = state.frame + HOP_TICKS
        return self._path.popleft() if self._path else Move.WAIT
