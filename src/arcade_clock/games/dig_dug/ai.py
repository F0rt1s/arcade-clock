"""Deadline-aware joystick player. The simulation never sees a directive."""
from collections import deque
from arcade_clock.games.contract import Directive
from arcade_clock.games.dig_dug.sim import DigInput, DigState, ROCK_DELIVERY_TICKS, DT, COMPLETE, fire_cells, ROWS, ROCK_ROW, SUPPORT_ROW, FINAL_ROW


def step_to(s: DigState, target: tuple[int, int], finale: bool = False) -> DigInput:
    return route_to(s, target, finale=finale)[0]


def route_to(s: DigState, target: tuple[int, int], *, finale: bool = False,
             start: tuple[int, int] | None = None) -> tuple[DigInput, int]:
    start = (s.x, s.y) if start is None else start
    queue = deque([(start, (0, 0), 0)])
    seen = {start}
    blocked = {(e.x, e.y) for e in s.enemies if e.alive}
    blocked.add((s.trap, ROCK_ROW))
    blocked.update(fire_cells(s))
    blocked.update(s.level.walls)
    for future in range(1, 13):
        blocked.update(fire_cells(s, s.frame+future))
    for i, enemy in enumerate(s.enemies[:-1]):
        if enemy.alive and not enemy.stun and enemy.patrol:
            until_step = (-(s.frame+i*7)) % s.level.patrol_ticks
            if until_step <= 12:
                blocked.add(enemy.patrol[(enemy.patrol_step+1) % len(enemy.patrol)])
    if not finale:
        blocked |= {(s.trap, SUPPORT_ROW), (s.trap, FINAL_ROW)}
    while queue:
        (x, y), first, distance = queue.popleft()
        if (x, y) == target:
            return DigInput(*first), distance
        for dx, dy in ((0, 1), (1, 0), (-1, 0), (0, -1)):
            pos = x + dx, y + dy
            if 0 <= pos[0] < 10 and 0 <= pos[1] < ROWS and pos not in seen and pos not in blocked:
                seen.add(pos)
                queue.append((pos, (dx, dy) if (x, y) == start else first, distance+1))
    return DigInput(), 10000


class DigController:
    def decide(self, state: DigState, directive: Directive | None, now: float, dt: float) -> DigInput:
        s = state
        remaining = directive.deadline - now if directive else 0.0
        if s.celebration or (directive and directive.outcome != COMPLETE):
            return DigInput()
        stage = (s.trap + (1 if s.trap == 2 else -1), SUPPORT_ROW)
        if s.rock_phase != 'rest':
            return step_to(s, stage, True)
        alive = [e for e in s.enemies[:-1] if e.alive]
        if alive:
            enemy = alive[0]
            # Pick a nearby jewel before committing to the next fight.
            # Never interrupt inflation; reserve combat, traversal and the
            # final rock first, and abandon optional treasure when late.
            if not any(e.inflation for e in alive):
                reserve = len(alive)*(3*s.level.pump_ticks*DT + 1.0) + 4
                for jewel in sorted(s.jewels, key=lambda j: abs(j.x-s.x)+abs(j.y-s.y)):
                    if jewel.collected or not s.y-1 <= jewel.y <= enemy.y+1:
                        continue
                    if abs(jewel.x-s.x)+abs(jewel.y-s.y) > 3:
                        continue
                    action, distance = route_to(s, (jewel.x,jewel.y))
                    if distance <= 4 and remaining > reserve + distance*0.4:
                        if action != DigInput():
                            return action
            for dx, dy in ((0, 1), (1, 0), (-1, 0), (0, -1)):
                for distance in (1, 2, 3):
                    if (s.x + dx*distance, s.y + dy*distance) == (enemy.x, enemy.y):
                        if all(s.dug(s.x+dx*k, s.y+dy*k) for k in range(1, distance+1)):
                            return DigInput(pump=(dx, dy))
            targets = [(enemy.x, enemy.y-1), (enemy.x-1, enemy.y), (enemy.x+1, enemy.y)]
            targets.sort(key=lambda p: abs(p[0]-s.x) + abs(p[1]-s.y))
            for target in targets:
                action = step_to(s, target)
                if action != DigInput():
                    return action
        if not alive and remaining > 1.5:
            # Spend genuine spare time on reachable treasure. Budget both
            # legs at the terrain's digging cost plus a rock setup reserve;
            # routes above the final chamber also allow for thick roots.
            for jewel in sorted(s.jewels, key=lambda j: abs(j.x-s.x)+abs(j.y-s.y)):
                if jewel.collected:
                    continue
                action, outward = route_to(s, (jewel.x,jewel.y))
                _, homeward = route_to(s, stage, start=(jewel.x,jewel.y))
                distance = outward + homeward
                travel_cost = max(6, s.level.dig_ticks)*DT if min(s.y,jewel.y) >= 19 else 0.4
                if remaining > distance*travel_cost + 1.0:
                    if action != DigInput():
                        return action
        if not alive and 1.5 < remaining <= 8:
            # A short optional side pocket near the finale. The fixed time
            # reserve covers the round trip, pump recovery and rock travel.
            for jewel in s.jewels:
                if (not jewel.collected and jewel.y == SUPPORT_ROW-1
                        and abs(jewel.x-s.x) + abs(jewel.y-s.y) <= 1):
                    action = step_to(s, (jewel.x, jewel.y))
                    if action != DigInput():
                        return action
        if not alive and remaining <= 5:
            if (s.x, s.y) != stage:
                return step_to(s, stage)
            if remaining <= ROCK_DELIVERY_TICKS * DT and s.cooldown <= 1 and s.pump_cooldown <= 1:
                return DigInput(s.trap - s.x, 0, (0, 1))
            return DigInput()
        # Once combat is finished, approach the final rock. Never shuttle
        # between arbitrary waypoints to make the round last longer.
        return step_to(s, stage)
