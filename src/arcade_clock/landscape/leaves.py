"""Slow autumn leaf fall and bounded piles beneath authored deciduous trees."""
from __future__ import annotations

import math
from dataclasses import dataclass

from PIL import ImageDraw

from arcade_clock.landscape.scenery import Scenery, blend

Point = tuple[int, int]


@dataclass(frozen=True)
class LeafTree:
    canopy: Point
    ground: tuple[Point, ...]


def _pile(x: int, y: int, radius: int = 3) -> tuple[Point, ...]:
    # Scatter along the ground first, then build a shallow second layer.
    return tuple((x+dx, y+dy) for dx, dy in (
        (0,0),(-2,0),(2,0),(-1,0),(1,0),(-3,0),(3,0),(0,-1),(-1,-1),(1,-1),
    ) if abs(dx) <= radius)


# Final scene coordinates, including scenery.py's eight-row foreground offset.
# Anchors follow brown crowns and open ground; palms and coastal shrubs do not
# shed these leaves. The lakeside's right pile follows its sloping bank.
_TREES: dict[str, tuple[LeafTree, ...]] = {
    'lake': (LeafTree((12,36), _pile(8,57)),
             LeafTree((60,37), ((62,56),(63,56),(61,55),(62,55),(63,55),
                               (60,54),(61,54),(62,54),(63,54)))),
    'city': (LeafTree((10,46), _pile(17,52,2)), LeafTree((48,44), _pile(49,52))),
    'suburb': (LeafTree((28,33), _pile(26,48)), LeafTree((59,44), _pile(59,56))),
    'alpine': (LeafTree((25,43), _pile(23,55)),),
    'forest': (LeafTree((10,32), _pile(7,57)), LeafTree((52,35), _pile(56,57))),
    'farmland': (LeafTree((14,34), _pile(12,44)),),
    'harbor': (LeafTree((7,37), _pile(10,45)),),
    'garden': (LeafTree((4,32), _pile(2,48,2)), LeafTree((57,35), _pile(60,51,2))),
    'windmill': (LeafTree((12,37), _pile(12,49)),),
}


class AutumnLeaves:
    def __init__(self) -> None:
        self._context: tuple[str, str, bool] | None = None
        self._since = 0.0
        self._previous = 0.0

    def draw(self, d: ImageDraw.ImageDraw, theme: str, scenery: Scenery) -> None:
        context = (theme, scenery.season, scenery.snow)
        if self._context is not None and (context != self._context or scenery.elapsed < self._previous):
            self._since = scenery.elapsed
        self._context, self._previous = context, scenery.elapsed
        if scenery.season != 'autumn' or scenery.snow:
            return
        age = max(0.0, scenery.elapsed-self._since)
        colors = (scenery.colors[3], blend(scenery.colors[3],scenery.colors[4],.6),
                  blend(scenery.colors[3],scenery.colors[4],.25))
        for index, tree in enumerate(_TREES.get(theme, ())):
            # Stagger trees so only one tiny leaf moves at once. A leaf
            # takes ten seconds to land, followed by a quiet sixteen-second gap.
            local = age-2-index*13
            if local < 0:
                continue
            cycle = int(local//26)
            flight = local % 26
            landed = max(0, int((local-10)//26)+1)
            for slot, point in enumerate(tree.ground[:landed]):
                d.point(point, fill=colors[slot%3])
            if flight >= 10:
                continue
            landing = cycle % len(tree.ground)
            target_x, target_y = tree.ground[landing]
            source_x, source_y = tree.canopy
            source_x += cycle%3-1
            progress = flight/10
            sway = math.sin(progress*math.tau+cycle)*math.sin(progress*math.pi)
            x = round(source_x+(target_x-source_x)*progress
                      + sway*(1+min(scenery.wind,40)/20))
            y = round(source_y+(target_y-source_y)*progress)
            d.point((x,y), fill=colors[landing%3])
            if int(flight/1.2)%3 == 0 and progress < .8:
                d.point((x+1,y-1), fill=colors[(landing+1)%3])
