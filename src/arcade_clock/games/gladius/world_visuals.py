"""Immutable code-authored visual masks for all seven Gladius worlds."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterator, Mapping

from arcade_clock.display.framebuffer import Color

from .sprites import (
    AMBER,
    BLUE,
    BLUE_HOT,
    CORE_BOSS,
    CORE_DARK,
    CORE_MID,
    STEEL,
    RoleLayer,
    RoleSprite,
    VisualRole,
    compile_role_sprite,
)
from .stages import StageId


@dataclass(frozen=True)
class BossPalette:
    hull_dark: Color
    hull_light: Color
    detail: Color
    barrier: Color
    core: Color
    hot: Color

    def __iter__(self) -> Iterator[Color]:
        yield self.hull_dark
        yield self.hull_light
        yield self.detail
        yield self.barrier
        yield self.core
        yield self.hot

    def color_for(self, role: VisualRole) -> Color:
        if role == "hull_dark":
            return self.hull_dark
        if role == "hull_light":
            return self.hull_light
        if role == "detail":
            return self.detail
        if role == "barrier":
            return self.barrier
        if role == "core":
            return self.core
        return self.hot


@dataclass(frozen=True)
class WorldVisual:
    stage_id: StageId
    terrain_dark_rgb: Color
    terrain_body_rgb: Color
    terrain_rim_rgb: Color
    star_rgb: Color
    motif: RoleSprite | None
    motif_period: int
    motif_phase: int
    motif_top: bool
    motif_bottom: bool
    boss: RoleSprite
    boss_palette: BossPalette
    use_stage_theme: bool = True


_ROLES: Mapping[str, VisualRole] = MappingProxyType(
    {
        "d": "hull_dark",
        "l": "hull_light",
        "p": "detail",
        "b": "barrier",
        "c": "core",
        "h": "hot",
    }
)


def _art(*rows: str) -> RoleSprite:
    return compile_role_sprite(tuple(rows), _ROLES)


def _broken_halo() -> RoleSprite:
    role_by_color: Mapping[Color, VisualRole] = {
        CORE_DARK: "hull_dark",
        CORE_MID: "hull_light",
        STEEL: "detail",
        AMBER: "barrier",
        BLUE: "core",
        BLUE_HOT: "hot",
    }
    layers: list[RoleLayer] = []
    for mask, color in CORE_BOSS.layers:
        role = role_by_color.get(color)
        if role is not None:
            layers.append((role, mask))
    return RoleSprite(CORE_BOSS.width, CORE_BOSS.height, tuple(layers))


STONE_BLOCK = _art(
    "lllllllll",
    "ldddddddl",
    "ldllllldl",
    "ldllllldl",
    "ldddddddl",
    "llpppppll",
)

MOAI_PROFILE = _art(
    "..llll...",
    ".lldddl..",
    ".lddddl..",
    ".ldplll..",
    ".lddddl..",
    "..llddl..",
    "...lllll.",
    "...ldddll",
)

INVERTED_CONE = _art(
    "hhhhhhhhhhh.",
    ".pllllllllp.",
    "..lddddddl..",
    "...lddddl...",
    "....lddl....",
    ".....ll.....",
)

TENDRIL = _art(
    "l..........",
    "ll.........",
    ".ll........",
    "..lll......",
    "....ll.....",
    ".....lll...",
    ".......llp.",
)

CELL_LATTICE = _art(
    "l...l...l",
    ".l.l.l.l.",
    "..pl.pl..",
    ".l.l.l.l.",
    "l...l...h",
)

FORTRESS_PANEL = _art(
    "llllllllllll",
    "lddddddddddl",
    "ldpddhddpddl",
    "lddddddddddl",
    "llllppllllll",
)


SHARD_HALO = _art(
    ".........pppp...........",
    ".......pllllllp.........",
    ".....plldddddllp........",
    "....lldd......dll.......",
    "...ldd..........dl......",
    "..ll..............lp....",
    ".ll.......c.......ll....",
    "bbbb.....ccc......llllll",
    "bbbbp...cchcc.....pppppp",
    "bbbb.....ccc......llllll",
    ".ll.......c.......ll....",
    "..ll..............lp....",
    "...ldd..........dl......",
    "....lldd......dll.......",
    ".....plldddddllp........",
    ".......pllllllp.........",
    ".........pppp...........",
)

SENTINEL_HALO = _art(
    ".........llll...........",
    "......llllddddlll.......",
    ".....lddddddddddl.......",
    "....ldd..p..p.ddl.......",
    "...ldd........ddll......",
    "...ld...llll...ddl......",
    "bbbb...llccll...lllll...",
    "bbbbp..lcchcl...ppppp...",
    "bbbb...llccll...lllll...",
    "...ld...llll...ddl......",
    "...ldd........ddll......",
    "....ldd..p..p.ddl.......",
    ".....lddddddddddl.......",
    "......llllddddlll.......",
    ".........llll...........",
)

INVERSION_HALO = _art(
    "..hhhhhhpphhhhhh........",
    "...plllllllllllp........",
    "....lldddddddll.........",
    ".....lddddddl...........",
    "......lddddl............",
    ".......llll.............",
    "bbbb....lcl.......llllll",
    "bbbbp...chc.......pppppp",
    "bbbb....lcl.......llllll",
    ".......llll.............",
    "......lddddl............",
    ".....lddddddl...........",
    "....lldddddddll.........",
    "...plllllllllllp........",
    "..hhhhhhpphhhhhh........",
)

TENDRIL_HALO = _art(
    ".......ll...............",
    "......lldl..............",
    "....lldddl....lll.......",
    "...lddddl....lddl.......",
    "..lddl.......ldddl......",
    ".ldd....lll....ddl......",
    "bbbb...llcl.....llllllll",
    "bbbbp..lchcl....pppppppp",
    "bbbb...llcl.....llllllll",
    ".ldd....lll....ddl......",
    "..lddl.......ldddl......",
    "...lddddl....lddl.......",
    "....lldddl....lll.......",
    "......lldl..............",
    ".......ll...............",
)

NUCLEUS = _art(
    ".......p..p..p..........",
    ".....lldlldlldll........",
    "....ldddldddldddl.......",
    "...ldllllllllllldl......",
    "..lddl..lllll..lddl.....",
    ".lld...llcccll...dll....",
    "bbbb..llcccccll..lllllll",
    "bbbbp.lccchcccl..ppppppp",
    "bbbb..llcccccll..lllllll",
    ".lld...llcccll...dll....",
    "..lddl..lllll..lddl.....",
    "...ldllllllllllldl......",
    "....ldddldddldddl.......",
    ".....lldlldlldll........",
    ".......p..p..p..........",
)

COMMAND_REACTOR = _art(
    "....llllllllllllllllllll",
    "....lddddddddddddddddddl",
    "....ldppddddddddddppdddl",
    "....ld..llllllllll..dddl",
    "....ld..lddddddddl..dddl",
    "bbbbld..lddcccdddl..llll",
    "bbbbpd..ldcchcdddl..pppp",
    "bbbbld..lddcccdddl..llll",
    "....ld..lddddddddl..dddl",
    "....ld..llllllllll..dddl",
    "....ldppddddddddddppdddl",
    "....lddddddddddddddddddl",
    "....llllllllllllllllllll",
)


WORLD_VISUALS: Mapping[StageId, WorldVisual] = MappingProxyType(
    {
        "volcano": WorldVisual(
            "volcano",
            (64, 30, 18),
            (118, 50, 22),
            (202, 84, 28),
            (18, 30, 48),
            None,
            32,
            0,
            False,
            False,
            _broken_halo(),
            BossPalette(CORE_DARK, CORE_MID, STEEL, AMBER, BLUE, BLUE_HOT),
            False,
        ),
        "stonehenge": WorldVisual(
            "stonehenge",
            (68, 72, 82),
            (156, 166, 174),
            (236, 76, 202),
            (15, 18, 28),
            STONE_BLOCK,
            32,
            4,
            True,
            True,
            SHARD_HALO,
            BossPalette((60, 66, 76), (156, 166, 174), (210, 218, 224), (236, 76, 202), (148, 214, 255), (235, 246, 255)),
        ),
        "moai": WorldVisual(
            "moai",
            (44, 60, 52),
            (104, 132, 116),
            (230, 166, 60),
            (16, 28, 26),
            MOAI_PROFILE,
            48,
            8,
            True,
            True,
            SENTINEL_HALO,
            BossPalette((42, 58, 50), (104, 132, 116), (154, 174, 154), (230, 166, 60), (246, 196, 88), (255, 236, 150)),
        ),
        "reverse_volcano": WorldVisual(
            "reverse_volcano",
            (62, 20, 22),
            (122, 42, 36),
            (240, 102, 35),
            (30, 10, 16),
            INVERTED_CONE,
            28,
            5,
            True,
            False,
            INVERSION_HALO,
            BossPalette((64, 20, 24), (122, 42, 36), (178, 55, 35), (240, 102, 35), (255, 218, 82), (255, 246, 178)),
        ),
        "tentacle": WorldVisual(
            "tentacle",
            (76, 18, 56),
            (182, 44, 120),
            (238, 86, 52),
            (25, 8, 26),
            TENDRIL,
            40,
            7,
            True,
            True,
            TENDRIL_HALO,
            BossPalette((72, 18, 55), (182, 44, 120), (224, 66, 154), (238, 86, 52), (255, 244, 220), (255, 255, 250)),
        ),
        "cell": WorldVisual(
            "cell",
            (32, 34, 82),
            (82, 90, 170),
            (214, 58, 78),
            (12, 14, 38),
            CELL_LATTICE,
            36,
            2,
            True,
            True,
            NUCLEUS,
            BossPalette((32, 34, 82), (82, 90, 170), (126, 116, 208), (214, 58, 78), (218, 246, 255), (255, 255, 255)),
        ),
        "fortress": WorldVisual(
            "fortress",
            (42, 48, 54),
            (102, 116, 126),
            (194, 58, 56),
            (14, 18, 24),
            FORTRESS_PANEL,
            32,
            0,
            True,
            True,
            COMMAND_REACTOR,
            BossPalette((42, 48, 54), (102, 116, 126), (160, 174, 184), (194, 58, 56), (110, 190, 255), (220, 242, 255)),
        ),
    }
)

WORLD_VISUAL_BY_KEY: Mapping[str, WorldVisual] = MappingProxyType(
    {visual.stage_id: visual for visual in WORLD_VISUALS.values()}
)

BOSS_VISUAL_BY_KEY: Mapping[str, RoleSprite] = MappingProxyType(
    {
        "broken_halo": WORLD_VISUALS["volcano"].boss,
        "shard_halo": WORLD_VISUALS["stonehenge"].boss,
        "sentinel_halo": WORLD_VISUALS["moai"].boss,
        "inversion_halo": WORLD_VISUALS["reverse_volcano"].boss,
        "tendril_halo": WORLD_VISUALS["tentacle"].boss,
        "nucleus": WORLD_VISUALS["cell"].boss,
        "command_reactor": WORLD_VISUALS["fortress"].boss,
    }
)
