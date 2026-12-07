"""SIR PIXEL's look: bright 16-bit side-scroller, all art original.

Per-level bake (the once-a-minute rare-event allocation): a parallax strip
(sky + clouds + hills, scrolled at half camera speed) and a terrain strip
with a boolean occupancy mask. Per frame: copyto parallax slice into the
pre-allocated compose buffer, overlay terrain via copyto-over-where (NOT
boolean-index assignment — display/framebuffer.py's draw_mask documents
the intermediate-array cost), one blit, then a handful of mask draws.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas
from arcade_clock.games.platformer.levelgen import FIELD_H, FIELD_W, TILE, Level
from arcade_clock.games.platformer.sim import CEREMONY_S, SCROLL_IN_S, PlatformerState

STATUS_COLOR = (255, 255, 255)
_PARALLAX_BRIGHTNESS = 20
_SKY_TOP = (52, 108, 228)       # gradient sky: deep blue at the top...
_SKY_HORIZON = (164, 212, 252)  # ...fading pale toward the horizon
# Pit water (docs/water_example.png): foam at the surface, scalloped wave
# bands in three blues below.
_FOAM = (236, 244, 252)
_WATER_LIGHT = (168, 208, 248)
_WATER = (92, 140, 228)
_WATER_DARK = (44, 70, 180)
_CLOUD = (240, 248, 255)        # cloud body
_CLOUD_EDGE = (110, 150, 190)   # muted blue outline (docs/cloud_example.png)
_CLOUD_SHADE = (176, 208, 236)  # light-blue underside shading
# Distant parallax ridges (docs/hill_example.png, pushed back with a haze):
# a pale blue-green back layer and a muted green front layer, two tones each.
_FAR_BACK_EDGE = (108, 156, 192)
_FAR_BACK = (146, 194, 220)
_FAR_FRONT_EDGE = (52, 120, 92)
_FAR_FRONT = (96, 168, 128)
_CASTLE_EDGE = (84, 84, 100)    # rampart greys for :59 levels
_CASTLE_LIGHT = (168, 168, 184)
_CASTLE_FAR_EDGE = (128, 128, 146)
# Trees (docs/tree_examples.png): three-tone canopy, outlined trunk.
_TREE_EDGE = (20, 76, 44)
_TREE_MID = (56, 148, 76)
_TREE_LIGHT = (108, 200, 112)
_TRUNK = (150, 100, 62)
_TRUNK_DARK = (100, 64, 40)
_EARTH = (168, 104, 56)
_GRASS = (40, 200, 80)
_ARMOR = (204, 204, 214)
_PLUME = (72, 128, 255)
_COIN = (255, 200, 40)
_WALKER = (176, 80, 208)
_HOPPER = (88, 220, 128)
_POLE = (224, 224, 224)
_PENNANT = (255, 88, 88)
_CASTLE = (132, 132, 148)
_DOOR = (60, 44, 36)

_STATUS_H = 8
_PLAYFIELD_Y = _STATUS_H  # world y -> canvas y offset: the playfield starts
                          # exactly where the status row ends
_COIN_ICON_X = 52         # status-row layout: icon, then the 2-digit count
_COIN_COUNT_X = 56        # (test_platformer_render asserts against these)


def _mask(rows: tuple[str, ...]) -> npt.NDArray[np.bool_]:
    return np.array([[ch == "X" for ch in row] for row in rows], dtype=bool)


# 4x8 tiny knight: helmet + crest silhouette, two run frames + jump.
_KNIGHT_RUN_A = _mask((".XX.", "XXXX", ".XX.", ".XX.", "XXXX", ".XX.", "X..X", "X..X"))
_KNIGHT_RUN_B = _mask((".XX.", "XXXX", ".XX.", ".XX.", "XXXX", ".XX.", ".XX.", "X.X."))
_KNIGHT_JUMP = _mask((".XX.", "XXXX", ".XX.", "XXXX", "XXXX", ".XX.", "X..X", ".X.X"))
_CREST = _mask((".X..", "XX.."))          # drawn above the helmet in _PLUME
_WALKER_M = _mask(("XXXX", "XXXX", "X..X", "X..X"))
_HOPPER_M = _mask((".XX.", "XXXX", "XXXX", ".XX."))
_BAT_M = _mask(("X..X", "XXXX", ".XX.", "X..X"))
_BEETLE_M = _mask(("X..X", ".XX.", "XXXX", ".XX."))
_COIN_ICON = _mask((".X.", "XXX", ".X."))

_ENEMY_MASKS = {
    "walker": _WALKER_M,
    "hopper": _HOPPER_M,
    "bat": _BAT_M,
    "beetle": _BEETLE_M,
}
_ENEMY_PALETTES = {
    "walker": (_WALKER, (236, 92, 164), (112, 132, 248)),
    "hopper": (_HOPPER, (248, 184, 56), (72, 216, 224)),
    "bat": ((96, 152, 248), (224, 88, 232), (220, 220, 252)),
    "beetle": ((244, 76, 64), (248, 200, 48), (64, 208, 176)),
}


@dataclass(frozen=True)
class _Theme:
    sky_top: tuple[int, int, int]
    sky_horizon: tuple[int, int, int]
    earth: tuple[int, int, int]
    surface: tuple[int, int, int]
    foam: tuple[int, int, int]
    water_light: tuple[int, int, int]
    water: tuple[int, int, int]
    water_dark: tuple[int, int, int]
    cloud: tuple[int, int, int]
    cloud_edge: tuple[int, int, int]
    cloud_shade: tuple[int, int, int]
    far_back_edge: tuple[int, int, int]
    far_back: tuple[int, int, int]
    far_front_edge: tuple[int, int, int]
    far_front: tuple[int, int, int]
    scenery: Literal["trees", "crystals", "spires"]
    scenery_edge: tuple[int, int, int]
    scenery_mid: tuple[int, int, int]
    scenery_light: tuple[int, int, int]
    trunk: tuple[int, int, int]
    trunk_dark: tuple[int, int, int]


_THEMES = {
    "meadow": _Theme(
        _SKY_TOP, _SKY_HORIZON, _EARTH, _GRASS,
        _FOAM, _WATER_LIGHT, _WATER, _WATER_DARK,
        _CLOUD, _CLOUD_EDGE, _CLOUD_SHADE,
        _FAR_BACK_EDGE, _FAR_BACK, _FAR_FRONT_EDGE, _FAR_FRONT,
        "trees", _TREE_EDGE, _TREE_MID, _TREE_LIGHT, _TRUNK, _TRUNK_DARK,
    ),
    "dusk": _Theme(
        (72, 28, 108), (232, 112, 104), (132, 72, 60), (224, 140, 64),
        (252, 204, 160), (216, 116, 160), (128, 72, 152), (64, 36, 96),
        (248, 208, 192), (124, 68, 120), (204, 140, 160),
        (116, 76, 148), (164, 108, 164), (72, 52, 104), (116, 72, 116),
        "spires", (56, 36, 80), (112, 60, 104), (196, 100, 104),
        (116, 72, 60), (68, 40, 52),
    ),
    "frost": _Theme(
        (28, 60, 112), (140, 204, 232), (72, 104, 132), (184, 232, 244),
        (244, 252, 255), (172, 228, 248), (88, 168, 216), (40, 92, 160),
        (232, 248, 255), (96, 148, 188), (176, 220, 240),
        (92, 144, 184), (132, 188, 216), (52, 108, 156), (84, 152, 188),
        "crystals", (64, 124, 172), (104, 192, 224), (204, 248, 255),
        (88, 144, 184), (48, 88, 136),
    ),
    "ember": _Theme(
        (48, 12, 24), (196, 60, 36), (92, 40, 32), (236, 84, 36),
        (255, 232, 120), (255, 172, 52), (224, 76, 28), (112, 24, 28),
        (224, 132, 96), (96, 36, 44), (168, 72, 64),
        (116, 48, 52), (164, 68, 48), (68, 28, 36), (116, 40, 36),
        "spires", (52, 24, 28), (112, 44, 36), (220, 76, 32),
        (100, 48, 32), (56, 28, 28),
    ),
}

_DOOR_W, _DOOR_H = 8, 12
_POLE_W, _POLE_H = 2, 20
_PENNANT_W, _PENNANT_H = 6, 4
# Wind: three pennant wave frames (attached edge constant, tail rippling),
# keyed off the sim's deterministic flag_wave_t — no renderer-side time.
_PENNANT_FRAMES = (
    _mask(("XXXXXX", "XXXXXX", "XXXXXX", "XXXX..")),
    _mask(("XXXX..", "XXXXXX", "XXXXXX", "XXXXXX")),
    _mask(("XXXXXX", "XXXXX.", "XXXXXX", "XXX...")),
)


def _bake_terrain(
    level: Level,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
    """Earth fill for solid cells, grass on the top pixel row of any solid
    cell with air above, goal art (castle door or pole+pennant) baked in at
    the level's last columns. Pure numpy slicing — no per-pixel loops."""
    solid = level.solid
    w = level.width_px
    solid_px = np.repeat(np.repeat(solid, TILE, axis=0), TILE, axis=1)
    above = np.zeros_like(solid)
    above[1:] = solid[:-1]
    surface = solid & ~above
    surface_px = np.repeat(np.repeat(surface, TILE, axis=0), TILE, axis=1)
    row_top = (np.arange(FIELD_H) % TILE) == 0
    grass_px = surface_px & row_top[:, None]
    theme = _THEMES[level.biome]

    terrain: npt.NDArray[np.uint8] = np.zeros((FIELD_H, w, 3), dtype=np.uint8)
    tmask: npt.NDArray[np.bool_] = solid_px.copy()
    np.copyto(terrain, np.array(theme.earth, dtype=np.uint8), where=solid_px[..., None])
    np.copyto(terrain, np.array(theme.surface, dtype=np.uint8), where=grass_px[..., None])
    _paint_goal(terrain, tmask, level)
    _paint_scenery(terrain, tmask, level, theme)
    _paint_water(terrain, tmask, theme)
    return terrain, tmask


def _paint_water(
    terrain: npt.NDArray[np.uint8],
    tmask: npt.NDArray[np.bool_],
    theme: _Theme,
) -> None:
    """World-aligned pit water (docs/water_example.png): every unmasked
    pixel below the base waterline becomes water — foam at the lip, a
    light crest on a dark scalloped wave, a hint of the next wave at the
    bottom — and joins the mask, so pits scroll their water with the
    level instead of the parallax. Bake time, once per level."""
    w = terrain.shape[1]
    for x in range(w):
        dy = (0, 1, 1, 0)[(x // 3) % 4]
        crest = _HILL_BASE + 3 + dy
        for y in range(_HILL_BASE, FIELD_H):
            if tmask[y, x]:
                continue
            if y == _HILL_BASE:
                color = theme.foam if (x * 3) % 5 < 3 else theme.water_light
            elif y == crest:
                color = theme.water_light
            elif y == crest + 1:
                color = theme.water_dark
            elif y == FIELD_H - 1 and (x // 3) % 4 in (1, 2):
                color = theme.water_dark
            else:
                color = theme.water
            terrain[y, x] = color
            tmask[y, x] = True


def _paint_scenery(
    terrain: npt.NDArray[np.uint8],
    tmask: npt.NDArray[np.bool_],
    level: Level,
    theme: _Theme,
) -> None:
    """Full-camera-speed scenery baked into the world-aligned strip,
    each standing on genuinely flat ground (equal top row across its whole
    width — never straddling a pit or a step), clear of the delivery runway.
    Castle levels stay treeless (the rampart skyline carries them). Masked
    painting: existing terrain pixels win, tree pixels join the mask so the
    compose step draws them over the parallax. Bake time, once per level."""
    if level.castle:
        return
    if theme.scenery == "trees":
        arts = _TREE_ARTS
    elif theme.scenery == "crystals":
        arts = _CRYSTAL_ARTS
    else:
        arts = _SPIRE_ARTS
    tones = {
        "#": theme.scenery_edge,
        "l": theme.scenery_light,
        "m": theme.scenery_mid,
        "d": theme.scenery_edge,
        "t": theme.trunk,
        "T": theme.trunk_dark,
    }
    solid = level.solid
    x, i = 24, 0
    while x < level.runway_x - 16:
        art = arts[i % len(arts)]
        c0, c1 = x // TILE, (x + len(art[0]) - 1) // TILE
        tops = []
        for c in range(c0, c1 + 1):
            rows = np.flatnonzero(solid[:, c])
            tops.append(int(rows[0]) if rows.size else -1)
        y = tops[0] * TILE - len(art)
        if all(t == tops[0] for t in tops) and tops[0] > 0 and y >= 0:
            for dy, row in enumerate(art):
                for dx, ch in enumerate(row):
                    color = tones.get(ch)
                    px = x + dx
                    if color is None or px >= terrain.shape[1]:
                        continue
                    if not tmask[y + dy, px]:
                        terrain[y + dy, px] = color
                        tmask[y + dy, px] = True
        x += 64 + (i * 23) % 46          # ~one tree per screen, varied gaps
        i += 1


def _paint_goal(
    terrain: npt.NDArray[np.uint8], tmask: npt.NDArray[np.bool_], level: Level
) -> None:
    solid = level.solid
    last_col = solid.shape[1] - 1
    rows_solid = np.flatnonzero(solid[:, last_col])
    top_row = int(rows_solid[0]) if rows_solid.size else solid.shape[0]
    ground_y = top_row * TILE
    w = level.width_px
    if level.castle:
        x0, x1 = w - _DOOR_W, w
        y0 = max(0, ground_y - _DOOR_H)
        wall_y0 = max(0, y0 - 8)
        wall_x0 = max(0, x0 - 2)
        terrain[wall_y0:y0, wall_x0:x1] = _CASTLE
        tmask[wall_y0:y0, wall_x0:x1] = True
        terrain[y0:ground_y, x0:x1] = _DOOR
        tmask[y0:ground_y, x0:x1] = True
    else:
        x0 = w - (_POLE_W + _PENNANT_W + 2)
        y0 = max(0, ground_y - _POLE_H)
        terrain[y0:ground_y, x0 : x0 + _POLE_W] = _POLE
        tmask[y0:ground_y, x0 : x0 + _POLE_W] = True
        # The pennant is NOT baked: it waves and moves during the flag
        # ceremony, so _draw_flag draws it dynamically each frame.


# Pixel clouds after docs/cloud_example.png: three tones (outline, body,
# underside shade) in three sizes. '.' is transparent sky.
_CLOUD_TONES = {"#": _CLOUD_EDGE, "o": _CLOUD, "~": _CLOUD_SHADE}
_CLOUD_ARTS: tuple[tuple[str, ...], ...] = (
    (
        "....####..###...",
        "..##oooo##ooo#..",
        ".#oooooooooooo#.",
        "#oooooooooooooo#",
        "#~~oooo~~ooo~~o#",
        ".##############.",
    ),
    (
        "..#####....",
        ".#ooooo#...",
        "#ooooooo##.",
        "#~~ooo~~oo#",
        ".#########.",
    ),
    (
        ".####..",
        "#oooo#.",
        "#~oo~o#",
        ".#####.",
    ),
)


# Tree sprites: '#' canopy outline, 'l' light, 'm' mid, 'd' dark speckle,
# 't' trunk, 'T' trunk shadow. Bottom row is the baseline.
_TREE_TONES = {
    "#": _TREE_EDGE, "l": _TREE_LIGHT, "m": _TREE_MID, "d": _TREE_EDGE,
    "t": _TRUNK, "T": _TRUNK_DARK,
}
_TREE_ARTS: tuple[tuple[str, ...], ...] = (
    (   # tall rounded
        ".#####.",
        "#llllm#",
        "#llmmm#",
        "#lmmdm#",
        "#mmmmm#",
        "#mdmmm#",
        "#mmmmm#",
        ".#mmm#.",
        "..#t#..",
        "..#t#..",
        ".#ttT#.",
    ),
    (   # cypress
        "..#..",
        ".#l#.",
        "#llm#",
        "#lmm#",
        "#mdm#",
        "#mmm#",
        ".#m#.",
        ".#m#.",
        ".#t#.",
        ".#t#.",
    ),
    (   # big round bushy
        "..######..",
        ".#llllmm#.",
        "#llllmmmm#",
        "#lllmdmmm#",
        "#llmmmmmd#",
        "#mdmmmmmm#",
        ".#mmmmmm#.",
        "..##mm##..",
        "...#tt#...",
        "...#tt#...",
        "..#tTTt#..",
    ),
    (   # double-blob
        "....#####..",
        "...#lllmm#.",
        ".###llmmmm#",
        "#llmmmdmmm#",
        "#llmmmmmm#.",
        "#mdmmmm##..",
        ".##mmm#....",
        "...#tt#....",
        "...#tt#....",
        "..#ttTt#...",
    ),
)

_CRYSTAL_ARTS: tuple[tuple[str, ...], ...] = (
    (
        "...#...",
        "..#l#..",
        "..#l#..",
        ".#llm#.",
        ".#lmm#.",
        "#llmmd#",
        "##mmm##",
    ),
    (
        ".#.....",
        "#l#..#.",
        "#l#.#l#",
        "#m#.#l#",
        "#m##lm#",
        "##mmm##",
    ),
)

_SPIRE_ARTS: tuple[tuple[str, ...], ...] = (
    (
        "...#...",
        "..#l#..",
        "..#m#..",
        ".#mmm#.",
        ".#mdm#.",
        "#mmmmm#",
        "#m#T#m#",
        "###T###",
    ),
    (
        "#......#",
        "l#....#m",
        "m#.#..#m",
        "m###.#mm",
        "mmmm##mm",
        "##mTTm##",
    ),
)

# Skyline baseline: the distant ridges stand exactly on the base ground's
# top row (2 solid rows of 14 -> row 12 -> y 48), so the skyline tucks
# under the grass lip instead of floating above it. In pits the skyline
# truncates at this line with sky below — the SMB convention.
_HILL_BASE = 48


def _paint_sprite(
    strip: npt.NDArray[np.uint8],
    x: int,
    y: int,
    art: tuple[str, ...],
    tones: dict[str, tuple[int, int, int]],
) -> None:
    """Stamp one char-art sprite onto the strip (bake time — once per level)."""
    for dy, row in enumerate(art):
        for dx, ch in enumerate(row):
            color = tones.get(ch)
            if color is not None and 0 <= x + dx < strip.shape[1]:
                strip[y + dy, x + dx] = color


def _paint_far_hill(
    strip: npt.NDArray[np.uint8],
    cx: int,
    r: int,
    edge: tuple[int, int, int],
    fill: tuple[int, int, int],
) -> None:
    """A wide, low, two-tone ridge mound — distance means less detail:
    just a crest outline over a flat fill, no highlights or speckles."""
    w = strip.shape[1]
    for dx in range(-r, r + 1):
        x = cx + dx
        if not 0 <= x < w:
            continue
        h = int(((r * r - dx * dx) ** 0.5) * 0.4)
        if h <= 0:
            continue
        top = _HILL_BASE - h
        strip[top, x] = edge
        strip[top + 1 : _HILL_BASE, x] = fill


def _bake_parallax(level: Level) -> npt.NDArray[np.uint8]:
    """Gradient sky, SMB-style outlined hills with bushes and trees on the
    row-44 baseline, three-shade pixel clouds staggered over rows 4-18.
    Half-camera-speed strip, so it's TILE_W/2 wider than the world plus one
    screen of margin.

    Castle worlds paint the same skyline in rampart greys and skip the
    trees — the far skyline reads as fortifications, not countryside.
    This is what makes a castle level visually distinct from column 0
    (the goal door itself sits ~1300px away, off the first screen), not
    just at the flag/door end. All loops here run once per level — the
    sanctioned rare-event bake, never per frame."""
    w = level.width_px // 2 + FIELD_W
    parallax: npt.NDArray[np.uint8] = np.zeros((FIELD_H, w, 3), dtype=np.uint8)
    theme = _THEMES[level.biome]
    t = (np.arange(FIELD_H, dtype=float) / (FIELD_H - 1))[:, None]
    top = np.array(theme.sky_top, dtype=float)
    horizon = np.array(theme.sky_horizon, dtype=float)
    parallax[:, :] = (top + (horizon - top) * t).astype(np.uint8)[:, None, :]
    # Rows below the waterline are fully covered by the terrain strip's
    # world-aligned water (see _paint_water), so the sky gradient simply
    # continues underneath, never visible.

    if level.castle:
        back_edge, back_fill = _CASTLE_FAR_EDGE, _CASTLE_LIGHT
        front_edge, front_fill = _CASTLE_EDGE, _CASTLE
    else:
        back_edge, back_fill = theme.far_back_edge, theme.far_back
        front_edge, front_fill = theme.far_front_edge, theme.far_front
    x, i = 0, 0
    while x < w + 40:                    # back ridge: overlapping pale mounds
        _paint_far_hill(parallax, x, 32 + (i * 7) % 15, back_edge, back_fill)
        x += 52 + (i * 19) % 25
        i += 1
    x, i = 26, 0
    while x < w + 20:                    # front ridge: smaller, greener
        _paint_far_hill(parallax, x, 16 + (i * 5) % 11, front_edge, front_fill)
        x += 62 + (i * 13) % 21
        i += 1

    x, i = 6, 0
    cloud_tones = {
        "#": theme.cloud_edge,
        "o": theme.cloud,
        "~": theme.cloud_shade,
    }
    while x < w - 18:
        art = _CLOUD_ARTS[i % len(_CLOUD_ARTS)]
        _paint_sprite(parallax, x, 4 + (i * 5) % 9, art, cloud_tones)
        x += 46 + (i * 17) % 33          # 46-78 px apart: ~1-2 per screen
        i += 1
    parallax = (
        parallax.astype(np.uint16) * _PARALLAX_BRIGHTNESS // 100
    ).astype(np.uint8)
    return parallax


class PlatformerRenderer:
    def __init__(self, font: Font) -> None:
        self._font = font
        self._compose: npt.NDArray[np.uint8] = np.zeros((FIELD_H, FIELD_W, 3), dtype=np.uint8)
        self._level: Level | None = None
        self._terrain: npt.NDArray[np.uint8] | None = None
        self._tmask: npt.NDArray[np.bool_] | None = None
        self._parallax: npt.NDArray[np.uint8] | None = None
        self._outgoing: npt.NDArray[np.uint8] | None = None
        self.camera_x = 0
        # Scalar sentinels (pong/render.py's idiom): comparing two ints per
        # frame allocates nothing, unlike building a (h, m) tuple each draw.
        self._world_h = -1
        self._world_m = -1
        self._world_text = ""
        self._count = -1
        self._count_text = ""
        self._coin_xs: list[float] = []
        self._flag_x = 0          # pennant attach x (world px)
        self._flag_top_y = 0      # pennant y at the pole top / over the door
        self._flag_bottom_y = 0   # pennant y when fully lowered

    def _bake(self, level: Level) -> None:
        self._terrain, self._tmask = _bake_terrain(level)
        self._parallax = _bake_parallax(level)
        # Coins are strictly increasing in x (the schedule invariant), so a
        # per-level x array lets the draw loop bisect to the on-camera range
        # instead of walking all 60 coins every frame.
        self._coin_xs = [c.x for c in level.coins]
        # Flag geometry, mirrored from _paint_goal so the dynamic pennant
        # attaches exactly where the baked pole/door stands.
        last_col = level.solid.shape[1] - 1
        rows = np.flatnonzero(level.solid[:, last_col])
        ground_y = int(rows[0]) * TILE if rows.size else FIELD_H
        if level.castle:
            self._flag_x = level.width_px - _DOOR_W + 1
            self._flag_top_y = max(0, ground_y - _DOOR_H - 8) - _PENNANT_H
        else:
            self._flag_x = level.width_px - (_PENNANT_W + 2)
            self._flag_top_y = max(0, ground_y - _POLE_H)
        self._flag_bottom_y = ground_y - _PENNANT_H

    def draw(self, state: PlatformerState, canvas: Canvas) -> None:
        level = state.level
        if level is not self._level:
            if self._level is not None:
                self._outgoing = self._compose.copy()
            else:
                self._outgoing = None
            self._bake(level)
            self._level = level
        assert self._parallax is not None
        assert self._terrain is not None
        assert self._tmask is not None

        self.camera_x = int(min(max(state.runner_x - 21, 0), level.width_px - 64))
        cx = self.camera_x
        px = cx // 2
        np.copyto(self._compose, self._parallax[:, px : px + FIELD_W])
        np.copyto(
            self._compose,
            self._terrain[:, cx : cx + FIELD_W],
            where=self._tmask[:, cx : cx + FIELD_W, None],
        )

        if state.phase == "scrolling_in" and self._outgoing is not None:
            off = int((1.0 - state.scroll_seconds_remaining / SCROLL_IN_S) * FIELD_W)
            off = max(0, min(FIELD_W, off))
            canvas.buffer[_PLAYFIELD_Y:, : FIELD_W - off] = self._outgoing[:, off:]
            canvas.buffer[_PLAYFIELD_Y:, FIELD_W - off :] = self._compose[:, :off]
        else:
            np.copyto(canvas.buffer[_PLAYFIELD_Y:], self._compose)

        if state.phase != "scrolling_in":
            self._draw_entities(state, canvas, cx)
        self._draw_status(state, canvas)

    def _draw_flag(self, state: PlatformerState, canvas: Canvas, cx: int) -> None:
        """The pennant, waving on the sim's wind clock. During the ceremony
        the red flag lowers over the first half, then the knight's own
        banner (plume-colored) rises over the second — topping out exactly
        as the atomic flag tick fires. Castle levels have no red flag; the
        knight raises his banner over the conquered door instead."""
        sx = self._flag_x - cx
        if sx <= -_PENNANT_W or sx >= FIELD_W:
            return
        frame = _PENNANT_FRAMES[int(state.flag_wave_t * 6.0) % len(_PENNANT_FRAMES)]
        top, bottom = self._flag_top_y, self._flag_bottom_y
        if state.phase == "ceremony":
            p = 1.0 - state.ceremony_seconds_remaining / CEREMONY_S
            if p < 0.5:
                if not state.level.castle:
                    y = top + (bottom - top) * (p * 2.0)
                    canvas.draw_mask(frame, sx, int(y) + _PLAYFIELD_Y, _PENNANT)
            else:
                y = bottom + (top - bottom) * ((p - 0.5) * 2.0)
                canvas.draw_mask(frame, sx, int(y) + _PLAYFIELD_Y, _PLUME)
        elif not state.level.castle:
            canvas.draw_mask(frame, sx, top + _PLAYFIELD_Y, _PENNANT)

    def _draw_entities(self, state: PlatformerState, canvas: Canvas, cx: int) -> None:
        self._draw_flag(state, canvas, cx)
        coin_taken = state.coin_taken
        coins = state.level.coins
        # Generous bisect prefilter to the camera window; the exact per-coin
        # sx test below is unchanged, so visibility is identical.
        lo = bisect_right(self._coin_xs, cx - 3.0)
        hi = bisect_left(self._coin_xs, float(cx + FIELD_W + 1))
        for k in range(lo, hi):
            coin = coins[k]
            if coin_taken[coin.second]:
                continue
            sx = int(coin.x) - cx
            if sx <= -2 or sx >= FIELD_W:
                continue
            canvas.fill_rect(sx, int(coin.y) + _PLAYFIELD_Y, 2, 2, _COIN)
        for enemy in state.enemies:
            if not enemy.alive:
                continue
            sx = int(enemy.x) - cx
            if sx <= -4 or sx >= FIELD_W:
                continue
            mask = _ENEMY_MASKS[enemy.kind]
            palette = _ENEMY_PALETTES[enemy.kind]
            color = palette[enemy.variant % len(palette)]
            canvas.draw_mask(mask, sx, int(enemy.y) + _PLAYFIELD_Y, color)
        if not state.respawning:
            sx = int(state.runner_x) - cx
            sy = int(state.runner_y) + _PLAYFIELD_Y
            if not state.grounded:
                frame = _KNIGHT_JUMP
            else:
                frame = _KNIGHT_RUN_A if int(state.runner_x / 4) % 2 == 0 else _KNIGHT_RUN_B
            canvas.draw_mask(frame, sx, sy, _ARMOR)
            canvas.draw_mask(_CREST, sx, sy - 2, _PLUME)

    def _draw_status(self, state: PlatformerState, canvas: Canvas) -> None:
        canvas.fill_rect(0, 0, FIELD_W, _STATUS_H, (0, 0, 0))
        hour = canvas.clock_hour(state.world_h)
        if hour != self._world_h or state.world_m != self._world_m:
            self._world_h, self._world_m = hour, state.world_m
            self._world_text = f"WORLD {hour:02d}-{state.world_m:02d}"
        canvas.draw_text(self._font, 0, 1, STATUS_COLOR, self._world_text)
        canvas.draw_mask(_COIN_ICON, _COIN_ICON_X, 2, _COIN)
        count = state.coins % 100
        if count != self._count:
            self._count = count
            self._count_text = f"{count:02d}"
        canvas.draw_text(self._font, _COIN_COUNT_X, 1, STATUS_COLOR, self._count_text)
