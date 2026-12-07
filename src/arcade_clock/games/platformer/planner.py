"""Pure delivery planning: land the flag on a deadline via inputs.

The frame-grid conversion duplicates Pong's (games/pong/planner.py) on
purpose: content packages must not import each other, and the platform
contract owns only the window constants. If the loop rate ever changes,
this DT is wrong in the same directional way Pong's is — the guard is the
registry entry's required_fps=30. Change one, change both.
"""

from __future__ import annotations

import math

from arcade_clock.games.contract import (
    EDGE_EPSILON as EDGE_EPSILON,
    LANDING_WINDOW_S as LANDING_WINDOW_S,
    Reachability as Reachability,
    in_landing_window as in_landing_window,
    past_landing_window as past_landing_window,
)
from arcade_clock.games.platformer.levelgen import CRUISE_SPEED
from arcade_clock.games.platformer.sim import CEREMONY_S, OUTCOME_FLAG, PlatformerState

DT = 1 / 30
PARK_HORIZON_S = 1800.0   # live boundaries sit <= 600 s out even at 0.1x scale;
                          # parks sit 3600 s out (director _PARK_S)
_FRAME_EPSILON = 1e-9     # absorb arithmetic dust, not real sub-frame time


def ticks_ahead(t_rel: float) -> int:
    return max(0, math.ceil(t_rel / DT - _FRAME_EPSILON) - 1)


def landing_now(now: float, t_rel: float) -> float:
    return now + ticks_ahead(t_rel) * DT


def is_parked(deadline: float, now: float) -> bool:
    return deadline - now > PARK_HORIZON_S


def flag_visible_at(runner_x: float, goal_contact_x: float, now: float) -> float:
    """The frame at which a full-throttle run from here renders the FLAG
    EVENT: contact (CRUISE_SPEED*DT per tick, exact up to tick
    quantization) plus the fixed-length ceremony that ends in the atomic
    flag tick. CEREMONY_S is exactly 60 ticks, so the shift is a constant
    on the same frame grid."""
    ticks = max(1, math.ceil((goal_contact_x - runner_x) / (CRUISE_SPEED * DT)))
    return landing_now(now, ticks * DT) + CEREMONY_S


def may_commit(runner_x: float, goal_contact_x: float, deadline: float, now: float) -> bool:
    """The ACTING window test: hard early edge (dust refused), late edge
    absorbs dust — the contract's acting-vs-judging policy."""
    if now > deadline:
        return True   # expired: deliver ASAP; the director judges the landing
    visible = flag_visible_at(runner_x, goal_contact_x, now)
    return deadline <= visible <= deadline + LANDING_WINDOW_S + EDGE_EPSILON


def assess(state: PlatformerState, outcome: str, deadline: float, now: float) -> Reachability:
    if outcome != OUTCOME_FLAG:
        return "unknown"
    if state.phase == "ceremony":
        # The ceremony cannot be stopped or hurried: the event WILL land at
        # its fixed end. Judge that landing (judging-side window, dust
        # absorbed both edges) — the analog of Pong's committed_exit.
        end = landing_now(now, max(state.ceremony_seconds_remaining, DT))
        return "reachable" if in_landing_window(end, deadline) else "unreachable"
    pause = state.scroll_seconds_remaining + state.respawn_seconds_remaining
    t_min = (
        pause
        + max(0.0, state.goal_contact_x - state.runner_x) / CRUISE_SPEED
        + CEREMONY_S
    )
    if past_landing_window(landing_now(now, max(t_min, DT)), deadline):
        return "unreachable"   # structural: even a straight full-speed run is late
    if state.active_play and state.runner_x >= state.corridor_x:
        # Constructive plan: hold at the fence, then the timed approach —
        # waiting reaches any window that is not already behind us, and the
        # corridor is enemy-free by construction.
        return "reachable"
    return "unknown"
