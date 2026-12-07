from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np
import numpy.typing as npt

from arcade_clock.display.framebuffer import Canvas, Color

Mask = npt.NDArray[np.bool_]
Layer = tuple[Mask, Color]
VisualRole = Literal[
    "hull_dark",
    "hull_light",
    "detail",
    "barrier",
    "core",
    "hot",
]
RoleLayer = tuple[VisualRole, Mask]


@dataclass(frozen=True)
class Sprite:
    width: int
    height: int
    layers: tuple[Layer, ...]


@dataclass(frozen=True)
class RoleSprite:
    """Hard-pixel masks whose colours are supplied by a world palette."""

    width: int
    height: int
    layers: tuple[RoleLayer, ...]


def compile_sprite(rows: tuple[str, ...], palette: dict[str, Color]) -> Sprite:
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"ragged sprite art: {rows!r}")
    unknown = sorted({ch for row in rows for ch in row} - {".", *palette})
    if unknown:
        raise ValueError(f"unknown sprite symbols: {unknown!r}")
    layers: list[Layer] = []
    for symbol, color in palette.items():
        mask = np.array([[ch == symbol for ch in row] for row in rows], dtype=bool)
        if mask.any():
            mask.setflags(write=False)
            layers.append((mask, color))
    return Sprite(len(rows[0]), len(rows), tuple(layers))


def compile_role_sprite(
    rows: tuple[str, ...], symbols: Mapping[str, VisualRole]
) -> RoleSprite:
    """Compile authored symbolic art into frozen, disjoint role masks."""
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"ragged role sprite art: {rows!r}")
    unknown = sorted({ch for row in rows for ch in row} - {".", *symbols})
    if unknown:
        raise ValueError(f"unknown role sprite symbols: {unknown!r}")
    layers: list[RoleLayer] = []
    for symbol, role in symbols.items():
        mask = np.array([[ch == symbol for ch in row] for row in rows], dtype=bool)
        if mask.any():
            mask.setflags(write=False)
            layers.append((role, mask))
    return RoleSprite(len(rows[0]), len(rows), tuple(layers))


def draw_sprite(canvas: Canvas, sprite: Sprite, x: int, y: int) -> None:
    for mask, color in sprite.layers:
        canvas.draw_mask(mask, x, y, color)


HULL: Color = (236, 240, 244)
STEEL: Color = (118, 140, 158)
BLUE: Color = (72, 176, 255)
BLUE_HOT: Color = (190, 236, 255)
ORANGE: Color = (245, 142, 32)
ORANGE_HOT: Color = (255, 232, 128)
AMBER: Color = (224, 174, 58)
CORE_DARK: Color = (54, 66, 78)
CORE_MID: Color = (94, 112, 128)
METER_DIM: Color = (58, 66, 76)

ALLOWED_COLORS = frozenset(
    {HULL, STEEL, BLUE, BLUE_HOT, ORANGE, ORANGE_HOT, AMBER, CORE_DARK, CORE_MID, METER_DIM}
)

PLAYER = compile_sprite(
    (
        "..s......",
        "..sw.....",
        "sswwwow..",
        "bwwwwwwww",
        "sswwwww..",
        "..sww....",
        "...s.....",
    ),
    {"w": HULL, "s": STEEL, "b": BLUE, "o": ORANGE},
)

EXHAUST_A = compile_sprite(("...", "bo.", "..."), {"b": BLUE, "o": BLUE_HOT})
EXHAUST_B = compile_sprite(("...", "obb", "..."), {"b": BLUE, "o": BLUE_HOT})
OPTION = compile_sprite((".o.", "oho", ".o."), {"o": ORANGE, "h": ORANGE_HOT})
SHOT = compile_sprite(("ooh",), {"o": ORANGE, "h": ORANGE_HOT})
ROLLING_MINE_FRAMES = (
    compile_sprite(
        (".h.", "sos", ".s."),
        {"s": STEEL, "o": ORANGE, "h": ORANGE_HOT},
    ),
    compile_sprite(
        (".s.", "soh", ".s."),
        {"s": STEEL, "o": ORANGE, "h": ORANGE_HOT},
    ),
)
MISSILE = ROLLING_MINE_FRAMES[0]
SHIELD = compile_sprite((".b.", "b..", "b..", "b..", "b..", "b..", ".b."), {"b": BLUE_HOT})

CORE_BOSS = compile_sprite(
    (
        "...........msm..........",
        "........dddmsmdsd.......",
        "........ddsmsmsddds.....",
        "...........msm...sddd...",
        "...................dsd..",
        "...sd...............dd..",
        "..sdd.......b.......dds.",
        "pppp.......bbb....mmmmmm",
        "ppppmsmsm.bbhbb...ssssss",
        "pppp.......bbb....mmmmmm",
        "..sdd.......b.......dds.",
        "...dd...............ds..",
        "...................dsd..",
        "...........msm...ddsd...",
        "........ddsmsmsddds.....",
        "........dsdmsmddd.......",
        "...........msm..........",
    ),
    {"d": CORE_DARK, "m": CORE_MID, "s": STEEL, "w": HULL, "b": BLUE, "h": BLUE_HOT, "p": AMBER},
)

METER_ICONS = (
    compile_sprite(("..w..", ".ww..", "wwwww", ".ww..", "..w.."), {"w": HULL}),
    compile_sprite(
        (".sss.", "s...s", "s.o.s", "s...s", ".sss."),
        {"s": STEEL, "o": ORANGE},
    ),
    compile_sprite(("....w", "...w.", "wwwww", "...w.", "....w"), {"w": HULL}),
    compile_sprite((".....", ".....", "bbhhh", ".....", "....."), {"b": BLUE, "h": BLUE_HOT}),
    compile_sprite((".....", ".ooo.", ".oho.", ".ooo.", "....."), {"o": ORANGE, "h": ORANGE_HOT}),
    compile_sprite((".bbb.", "b...b", "b...b", "b...b", ".bbb."), {"b": BLUE_HOT}),
)
