"""Asteroids' cabinet look: chunky pixel sprites on black, status row on top.

Read at arm's length on a 64x64 panel, not zoomed in, which is what decides
every choice here. The ship is a SOLID white wedge and the rocks are grey
stone with a darker dithered core, so the thing the player follows is the
one bright object on the field — an outline ship among outline rocks is the
same handful of lit pixels and reads as one more asteroid. Bullets are full
bright, the thrust flame is the cabinet orange, and the status row keeps its
own two tones.

Every sprite is a bool mask baked ONCE PER PROCESS in `_sprites` — sixteen
ship rotations rasterized from the hull's own geometry with a flame overlay
each, a rim and a dithered core per rock variant in each stone family, the
fireball strips and the ship's break-apart — so a frame is a fixed number of
clipped blits and allocates nothing. The wave text is a composed mask cached
behind the displayed time; only the kill counter's two digits are picked per
frame, and those come from ten glyph masks the font already owns.

Two rules shape the draw path, and both are about the seam between the
playfield and the status row:

* The playfield is the 64x56 torus BELOW the status row, but the canvas
  clips at its own edges, not the field's. A rock centred a few pixels below
  y=8 therefore hangs into the top band. The band is repainted LAST, over
  everything, which turns that overhang into a non-issue instead of a
  per-sprite clip test.
* A sprite crossing a field edge needs its wrapped image drawn too, and one
  crossing a CORNER needs three: x-shifted, y-shifted, and the diagonal.
  `draw_wrapped` issues all four and lets the canvas clip away whatever
  falls outside.

The renderer is a pure function of the state — no clock, no frame counter.
Both blinks are therefore derived from timers the state already carries:
`respawn_remaining` for the ship coming back, `wave_elapsed_s` for the
opening second of a wave, and the 1 px thrust flame from `state.thrusting`,
which the sim records because thrust is otherwise unobservable from a pose
(drag decays velocity, thrust adds to it; one snapshot cannot separate
them). Nothing here can drift out of step with a replay.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt

from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas, Color
from arcade_clock.games.asteroids.sim import (
    _HEADING_UP,
    CENTER_X,
    CENTER_Y,
    EXPLOSION_LIFETIME_S,
    FIELD_BOTTOM,
    FIELD_HEIGHT,
    FIELD_TOP,
    FIELD_WIDTH,
    N_SHIP_ANGLES,
    RESPAWN_PAUSE_S,
    SHAPE_VARIANTS,
    AsteroidsState,
    Size,
)

if TYPE_CHECKING:
    from arcade_clock.games.contract import Renderer

Mask = npt.NDArray[np.bool_]
# A multi-tone sprite: disjoint masks with the colour each is painted in,
# drawn outermost first. Pre-baked like every other mask here, so an
# animation frame costs a fixed walk over a tuple and allocates nothing.
Layer = tuple[Mask, Color]
Frame = tuple[Layer, ...]

# The palette, ordered the way the eye should rank it: the ship is the
# brightest large object, the rocks are stone two tones below it, and the
# seconds register is dimmer still (spec 2: readable up close, ignorable at
# distance). FLAME is the cabinet orange the other games already use.
BRIGHT: Color = (230, 230, 230)  # the ship, and the wave text
BULLET: Color = (255, 255, 255)  # full bright: the fastest thing on screen
FLAME: Color = (230, 140, 30)
STONE: Color = (150, 150, 155)  # grey rock rim, and the chunks of a wreck
STONE_CORE: Color = (95, 95, 100)  # the dithered inside of a grey rock
RUST: Color = (168, 124, 82)  # the brown family's rim
RUST_CORE: Color = (110, 78, 50)
DIM: Color = (90, 90, 90)  # the seconds register
BLACK: Color = (0, 0, 0)

# A rock's stone, picked by its own id — deterministic, drawn from state
# that already exists, so a replay wears the same rocks and the two children
# of a split (consecutive ids) always come out one grey, one brown.
_STONE_FAMILIES: tuple[tuple[Color, Color], ...] = (
    (STONE, STONE_CORE),
    (RUST, RUST_CORE),
)

# The fireball: a white-hot core cooling out through yellow to a deep
# orange as the ring expands past whatever made it.
BURST_CORE: Color = (255, 250, 235)
BURST_MID: Color = (250, 200, 60)
BURST_EDGE: Color = (235, 110, 25)

# The field, as integer pixels. x wraps over the full canvas width; y wraps
# within the band below the status row, which is why the two shifts differ.
_WRAP_X = int(FIELD_WIDTH)
_WRAP_Y = int(FIELD_HEIGHT)
_TOP = int(FIELD_TOP)
_BOTTOM = int(FIELD_BOTTOM)

# Status row layout (spec 3): a 6 px line centred in the 8 px band, inset
# 2 px, and the kill counter one 2 px gap past the 40 px wave text.
_TEXT_X = 2
_TEXT_Y = 1
_KILLS_X = 44

# The blink groups are counted in loop ticks, and the loop runs at 30 fps
# (registry `required_fps`, planner `DT`). Unlike the planner this renderer
# is not rate-critical — a mismatched rate only changes how fast the ship
# blinks — so the grid is stated locally rather than imported from a module
# whose whole rollout machinery would come with it.
_TICKS_PER_S = 30.0
_BLINK_TICKS = 4

# Ship: a 7 x 9 pixel-art rocket — a 1 px nose tip over a narrow nose, wings
# flaring to the sprite's widest span, and TWO ENGINE PODS split by a notch
# on the centreline.
#
# THE NOTCH IS THE WHOLE DESIGN. Every rock on this field is a convex blob,
# and so was the solid wedge that came before: at a glance it was one more
# blob, only whiter. A notch makes the ship the one CONCAVE silhouette on
# the field, and a needle nose against flared wings makes it the one with
# high-frequency detail. Those two are what the eye picks out at distance —
# not pixel count, which the wedge already won. Protect them above all else
# when touching this geometry, and see `_ship_mask` for how they survive
# rotation.
#
# THE SPRITE IS DELIBERATELY LARGER THAN THE HITBOX: 9 px of hull over the
# sim's unchanged 2.5 px SHIP_RADIUS. That is the standard arcade trade —
# the ship you can see is forgiving to fly. Nothing in the sim, the planner
# or the AI's gates reads a pixel from this file, so the hitbox is untouched.
#
# The cell is 11x11 because a 7x9 rocket turned 45 degrees needs 11 px of
# diagonal; odd on both axes, so `draw_wrapped`'s `// 2` centring is exact.
_SHIP_PX = 11
_SHIP_C = 5.0
_SUBSAMPLES = 8  # per axis, per pixel
_NOSE_REACH = 4.5
# Lateral coordinates carry this epsilon so no hull edge lands exactly on a
# subsample. The outline's edges cross at multiples of 1/16, which is
# exactly where the sample grid sits, and the even-odd rule settles a tie by
# taking the left side and dropping the right: symmetric geometry, lopsided
# raster. Nudged off the grid the ties disappear and the cardinal rotations
# come out mirror-exact, which
# `test_the_cardinal_rotations_are_mirror_exact` is what holds.
_TIE = 0.01

# The hull outline, nose along +x, in pixels from the centre.
_HULL: tuple[tuple[float, float], ...] = (
    (_NOSE_REACH, 0.0),  # the nose tip
    (2.5, 1.0 + _TIE),  # nose shoulder
    (0.5, 1.5 + _TIE),  # body
    (-1.5, 3.5 + _TIE),  # wing tip — the widest span, 7 px across
    (-2.5, 3.5 + _TIE),  # wing trailing edge
    (-4.0, 2.5 + _TIE),  # engine pod, outer corner
    (-4.0, -2.5 - _TIE),
    (-2.5, -3.5 - _TIE),
    (-1.5, -3.5 - _TIE),
    (0.5, -1.5 - _TIE),
    (2.5, -1.0 - _TIE),
)
# The cut-out between the pods, subtracted from the hull. Carved at a
# LENIENT threshold: a notch that survives only where it wins a coverage
# vote is a notch that closes up at the diagonals, and a rocket without it
# is just a blob again.
_NOTCH: tuple[tuple[float, float], ...] = ((-4.0, -1.4), (-4.0, 1.4), (-1.0, 0.0))
_HULL_FILL = 0.5 - 1e-6  # -eps so an exact half-covered edge pixel counts
_NOTCH_CUT = 0.25

_UP_ANGLE = round(_HEADING_UP / (math.tau / N_SHIP_ANGLES)) % N_SHIP_ANGLES

# Twin exhaust, one ember behind each pod, anchored to the pods rather than
# to the centreline so the pair turns with the ship. A cardinal heading puts
# an ember 5 px out, so the overlay needs a 13x13 cell where the hull needs
# 11x11 — both are drawn centred on the ship, so the two line up.
_FLAME_PX = 13
_FLAME_C = 6.0
_FLAME: tuple[tuple[float, float], ...] = ((-4.8, 1.8), (-4.8, -1.8))

# Kill-site fireballs, peak RADIUS by what died. A big rock's burst is 17 px
# across against the 11 px rock that made it: the burst is transient overlay
# art, deliberately larger than any silhouette, so a kill reads across the
# room. Five frames over the sim's EXPLOSION_LIFETIME_S.
_BURST_PEAK: dict[Size, float] = {"big": 8.5, "medium": 5.5, "small": 3.5}
_BURST_FRAMES = 5

# The ship coming apart is the same fireball at ~2.6x the hull, plus eight
# stone chunks drifting out of it — six frames over the respawn pause, the
# fire out well before the chunks are.
_WRECK_FRAMES = 6
_WRECK_PEAK = 8.5  # 17 px of fire over a hull 7 wide and 10 long
_WRECK_FIRE_UNTIL = 0.62  # of the pause
_WRECK_CHUNKS = 8
_CHUNK_DRIFT = (1.5, 8.5)

# SOLID irregular blobs, hand-authored per size (spec 3: big ~11 px,
# medium ~6, small ~3). Filled, not outlined: a hollow 11 px ring and a
# hollow 5 px ship are the same sparse scatter of lit pixels at viewing
# distance, and `_stone_masks` gives the fill its texture back by dithering
# the inside a shade darker. Each blob's silhouette touches all four edges
# of its box, which is what makes a size readable — and testable — from its
# lit extent alone. Three variants per size, indexed by the rock's own
# `shape`: siblings never look like twins.
_ROCK_ART: dict[Size, tuple[tuple[str, ...], ...]] = {
    "big": (
        (
            "...#####...",
            "..#######..",
            ".#########.",
            "###########",
            "##########.",
            "#########..",
            "##########.",
            "###########",
            ".#########.",
            "..#######..",
            "....####...",
        ),
        (
            "..######...",
            ".#########.",
            "###########",
            "###########",
            ".##########",
            ".##########",
            "###########",
            "##########.",
            "#########..",
            "..#######..",
            "...#####...",
        ),
        (
            "....####...",
            "..#######..",
            ".##########",
            "###########",
            "###########",
            "##########.",
            ".##########",
            "###########",
            "##########.",
            ".########..",
            "..#####....",
        ),
    ),
    "medium": (
        (".####.", "######", "######", "#####.", ".#####", "..###."),
        ("..###.", ".#####", "######", "######", "####..", ".####."),
        (".###..", "#####.", "######", ".#####", "######", "..###."),
    ),
    "small": (
        (".##", "###", "##."),
        ("##.", "###", ".##"),
        (".#.", "###", "###"),
    ),
}

def _art_mask(rows: tuple[str, ...]) -> Mask:
    """A hand-authored sprite, as a bool mask. Ragged art is a typo, and a
    typo here would silently shift a blob's centre — so it is loud."""
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError(f"ragged sprite art: {rows!r}")
    return np.array([[c != "." for c in row] for row in rows], dtype=bool)


def _stone_masks(rows: tuple[str, ...]) -> tuple[Mask, ...]:
    """One blob, as the tone masks it is painted in: the lit rim, and the
    dithered core when there is room for one.

    A lit pixel with all four neighbours lit is inside the rock; every other
    lit pixel is rim, border pixels included. The inside is then dithered on
    a checkerboard so the fill reads as stone with shadow in it rather than
    a flat paint bucket, and the two masks are disjoint — the rock is drawn
    in two blits and no pixel is painted twice.

    The checkerboard phase is `(y + x) odd` rather than even on purpose: a
    3 px rock's only interior pixel is its centre, `(1, 1)`, and the other
    phase would punch it dark and leave the smallest rock looking hollow —
    the exact look this art moves away from. That leaves the small blobs
    with no core at all, and the pair is then simply a ONE-tone tuple: a
    rock too small to dither costs one blit, not two, and the draw path
    walks the tones it was given rather than testing for a missing one.
    """
    solid = _art_mask(rows)
    up, down = np.zeros_like(solid), np.zeros_like(solid)
    left, right = np.zeros_like(solid), np.zeros_like(solid)
    up[1:, :] = solid[:-1, :]
    down[:-1, :] = solid[1:, :]
    left[:, 1:] = solid[:, :-1]
    right[:, :-1] = solid[:, 1:]
    ys, xs = np.mgrid[0 : solid.shape[0], 0 : solid.shape[1]]
    core = solid & up & down & left & right & ((ys + xs) % 2 == 1)
    if not core.any():
        return (solid,)
    return solid & ~core, core


def _variant_masks(
    variants: tuple[tuple[str, ...], ...],
) -> tuple[tuple[Mask, ...], ...]:
    """The blobs one rock size wears, each as its tone tuple. A rock carries
    its variant index from the sim, so a short list here would be an
    IndexError mid-flight — the count is checked once, at construction."""
    if len(variants) != SHAPE_VARIANTS:
        raise ValueError(f"want {SHAPE_VARIANTS} blob variants, got {len(variants)}")
    return tuple(_stone_masks(art) for art in variants)


def _turned(
    polygon: tuple[tuple[float, float], ...], heading: float
) -> list[tuple[float, float]]:
    """`polygon`'s nose-along-+x coordinates, turned to `heading` and moved
    into the ship cell."""
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    return [
        (_SHIP_C + x * cos_h - y * sin_h, _SHIP_C + x * sin_h + y * cos_h)
        for x, y in polygon
    ]


def _coverage(
    polygon: tuple[tuple[float, float], ...], heading: float
) -> npt.NDArray[np.float64]:
    """What fraction of each cell pixel the turned `polygon` covers.

    Even-odd ray casting over a subsample grid — the polygon is concave, so
    a convex half-plane test of the kind the old wedge used cannot describe
    it at all.
    """
    verts = _turned(polygon, heading)
    offsets = (np.arange(_SUBSAMPLES) + 0.5) / _SUBSAMPLES - 0.5
    grid_y, grid_x = np.mgrid[0:_SHIP_PX, 0:_SHIP_PX]
    sample_x = np.repeat(grid_x[:, :, None], _SUBSAMPLES, axis=2) + offsets
    sample_y = np.repeat(grid_y[:, :, None], _SUBSAMPLES, axis=2) + offsets
    px = np.repeat(sample_x[:, :, None, :], _SUBSAMPLES, axis=2).reshape(-1)
    py = np.repeat(sample_y[:, :, :, None], _SUBSAMPLES, axis=3).reshape(-1)
    inside = np.zeros(px.shape, dtype=bool)
    for (x0, y0), (x1, y1) in zip(verts, verts[1:] + verts[:1]):
        straddles = (y0 > py) != (y1 > py)
        # A horizontal edge straddles nothing, so its crossing is never
        # read; the substitute divisor only keeps the division quiet. `run`
        # is a Python float here — one edge, not the sample grid — so this
        # is a scalar `or`, not a `np.where` over a million samples.
        run = (y1 - y0) or 1.0
        crossing = np.where(straddles, x0 + (x1 - x0) * (py - y0) / run, np.inf)
        inside ^= straddles & (px < crossing)
    counted: npt.NDArray[np.float64] = inside.reshape(
        _SHIP_PX, _SHIP_PX, _SUBSAMPLES * _SUBSAMPLES
    ).mean(axis=2)
    return counted


def _ship_mask(heading: float) -> Mask:
    """One rotation of the rocket, and the two features that have to survive
    it: the notch between the engine pods, and the 1 px nose tip.

    Neither survives a plain coverage vote at 22.5 degree steps — the notch
    is a pixel wide and the tip is a point, and both round away at the
    diagonals. So both are asserted rather than sampled: the notch is
    subtracted at a lenient threshold, and the tip is stamped at the pixel
    the nose reaches. What comes out is checked, mask by mask, by
    `test_every_rotation_keeps_the_notch_and_the_nose`.
    """
    mask: Mask = _coverage(_HULL, heading) >= _HULL_FILL
    mask &= ~(_coverage(_NOTCH, heading) >= _NOTCH_CUT)
    tip_x = round(_SHIP_C + _NOSE_REACH * math.cos(heading))
    tip_y = round(_SHIP_C + _NOSE_REACH * math.sin(heading))
    mask[tip_y, tip_x] = True
    return mask


def _burst_frame(peak: float, progress: float) -> Frame:
    """One frame of an expanding fireball, as banded tone masks.

    `progress` runs 0..1 over the burst's life. The shell grows from 40% of
    `peak` to all of it and hollows out into a ring on the way; the bands
    cool from the inside out, so the white core is gone by mid-flight and
    the yellow by the end. Past halfway the rim is dithered to embers
    instead of a solid ring — a clean expanding circle looks like a UI
    element, a broken one looks like something blew up.

    The three masks are disjoint by construction, so the frame paints in
    three blits with no pixel touched twice.
    """
    span = 2 * math.ceil(peak) + 1
    centre = span // 2
    ys, xs = np.mgrid[0:span, 0:span]
    distance = np.hypot(xs - centre, ys - centre)
    radius = peak * (0.40 + 0.60 * progress)
    hole = peak * max(0.0, (progress - 0.40) / 0.60) * 0.72
    shell = (distance <= radius) & (distance >= hole)
    white = shell & (distance < radius * max(0.0, 0.60 - 1.2 * progress))
    yellow = shell & ~white & (distance < radius * max(0.0, 0.90 - 0.50 * progress))
    edge = shell & ~white & ~yellow
    if progress > 0.5:
        edge = edge & ((ys + xs) % 2 == 0)
    bands = ((edge, BURST_EDGE), (yellow, BURST_MID), (white, BURST_CORE))
    return tuple((mask, color) for mask, color in bands if mask.any())


def _chunk_mask(radius: float, chunky: bool) -> Mask:
    """The wreck's hull fragments at one moment: eight of them on the
    half-step angles, so none sits on an axis and reads as a cross. Early
    frames pair each with its inward neighbour — a 2 px chunk close in, a
    1 px speck once it has flown."""
    span = 2 * math.ceil(_CHUNK_DRIFT[1]) + 1
    centre = span // 2
    mask = np.zeros((span, span), dtype=bool)
    for index in range(_WRECK_CHUNKS):
        angle = (index + 0.5) * math.tau / _WRECK_CHUNKS
        for step in (radius, radius - 1.0) if chunky else (radius,):
            x = round(centre + step * math.cos(angle))
            y = round(centre + step * math.sin(angle))
            if 0 <= x < span and 0 <= y < span:
                mask[y, x] = True
    return mask


def _wreck_frames() -> tuple[Frame, ...]:
    """The ship's break-apart: fire for the first stretch of the respawn
    pause, stone chunks drifting out of it for all of it."""
    frames: list[Frame] = []
    for index in range(_WRECK_FRAMES):
        progress = index / (_WRECK_FRAMES - 1)
        layers: list[Layer] = []
        if progress <= _WRECK_FIRE_UNTIL:
            layers.extend(_burst_frame(_WRECK_PEAK, progress / _WRECK_FIRE_UNTIL))
        near, far = _CHUNK_DRIFT
        layers.append(
            (_chunk_mask(near + (far - near) * progress, progress < 0.5), STONE)
        )
        frames.append(tuple(layers))
    return tuple(frames)


def _flame_mask(heading: float) -> Mask:
    """The twin exhaust for one rotation (spec 3): one ember behind each
    engine pod, turned with the hull so the pair always trails the pods
    rather than the centreline."""
    mask = np.zeros((_FLAME_PX, _FLAME_PX), dtype=bool)
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    for back, side in _FLAME:
        x = round(_FLAME_C + back * cos_h - side * sin_h)
        y = round(_FLAME_C + back * sin_h + side * cos_h)
        mask[y, x] = True
    return mask


class _Sprites(NamedTuple):
    """Every mask this renderer can draw, in the shapes the draw path wants
    them: sixteen hulls and their exhausts by angle, a rock's tone frame by
    (size, shape, stone family), a fireball strip by size, and the ship's
    break-apart."""

    hulls: tuple[Mask, ...]
    flames: tuple[Mask, ...]
    rocks: dict[Size, tuple[tuple[Frame, ...], ...]]
    bursts: dict[Size, tuple[Frame, ...]]
    wreck: tuple[Frame, ...]


def _frozen(mask: Mask) -> Mask:
    """One baked mask, made read-only.

    THE caching rule, in one place: everything in `_sprites` is a constant
    of the art, it is shared by every renderer instance in the process, and
    nothing in the draw path writes to a mask — so masks are frozen where
    they are baked, and a stray write is an error here rather than a bug in
    somebody else's frame.
    """
    mask.setflags(write=False)
    return mask


def _frozen_frame(frame: Frame) -> Frame:
    """The same rule, applied layer by layer to a multi-tone sprite."""
    for mask, _ in frame:
        _frozen(mask)
    return frame


@functools.cache
def _sprites() -> _Sprites:
    """The whole baked table, built once per process.

    These are constants, and the hulls alone cost ~15 ms of supersampled
    polygon rasterization — which a game rotation would pay again every
    slot, and every renderer instance would pay again on top. Same
    reasoning that put `Font.builtin` behind a cache (the M4 note).
    """
    headings = [index * math.tau / N_SHIP_ANGLES for index in range(N_SHIP_ANGLES)]
    hulls = tuple(_frozen(_ship_mask(heading)) for heading in headings)
    flames = tuple(_frozen(_flame_mask(heading)) for heading in headings)
    # A rock's stone is picked by its id, so the tones are zipped onto the
    # family HERE rather than at every draw: a rim-only blob simply comes
    # out a one-layer frame, which is why the draw path has no sentinel to
    # test — it walks whatever layers the frame holds.
    rocks = {
        size: tuple(
            tuple(
                _frozen_frame(tuple(zip(masks, family))) for family in _STONE_FAMILIES
            )
            for masks in _variant_masks(variants)
        )
        for size, variants in _ROCK_ART.items()
    }
    bursts = {
        size: tuple(
            _frozen_frame(_burst_frame(peak, index / (_BURST_FRAMES - 1)))
            for index in range(_BURST_FRAMES)
        )
        for size, peak in _BURST_PEAK.items()
    }
    return _Sprites(
        hulls=hulls,
        flames=flames,
        rocks=rocks,
        bursts=bursts,
        wreck=tuple(_frozen_frame(frame) for frame in _wreck_frames()),
    )


def _ticks(seconds: float) -> int:
    """`seconds` on the loop's own tick grid, to the nearest whole tick.

    EVERY animation here quantizes before it decides anything, and this is
    the reason, stated once: the timers a state carries are sums (or
    countdowns) of `dt` and carry rounding dust, so a raw float compared
    against a frame or a blink boundary moves that boundary a tick either
    way depending on the arithmetic that produced the timer —
    `int(2.9999999)` and `int(3.0000001)` are a frame apart. On the tick
    grid the strips divide evenly and cannot skip a frame.
    """
    return int(seconds * _TICKS_PER_S + 0.5)


def _frame_index(elapsed: float, span: float, count: int) -> int:
    """Which frame of a `count`-frame strip `elapsed` seconds into a
    `span`-second life.

    Clamped at both ends: a timer can sit at its end for extra ticks — the
    sim holds a respawn until the centre is clear — and that must hold the
    last frame rather than run off the strip.
    """
    total = max(1, _ticks(span))
    return min(count - 1, max(0, _ticks(elapsed) * count // total))


def _blink_visible(seconds: float) -> bool:
    """Whether a blink driven by `seconds` is showing right now — on for
    `_BLINK_TICKS`, off for as many, counted on the tick grid."""
    return (_ticks(seconds) // _BLINK_TICKS) % 2 == 0


def draw_wrapped(canvas: Canvas, mask: Mask, cx: int, cy: int, color: Color) -> None:
    """Blit `mask` CENTRED on the field point (cx, cy), wrap included.

    Up to four clipped blits: the base image, its x-shifted and y-shifted
    images when the sprite crosses those edges, and the diagonal image when
    it crosses both at once — a rock over the field's bottom-right corner
    shows in all four. Shifts point AWAY from the crossed edge, and no
    sprite is wide or tall enough to cross both of one axis' edges, so the
    two shifts are independent.
    """
    height, width = mask.shape
    x = cx - width // 2
    y = cy - height // 2
    canvas.draw_mask(mask, x, y, color)
    shift_x = _WRAP_X if x < 0 else (-_WRAP_X if x + width > _WRAP_X else 0)
    shift_y = _WRAP_Y if y < _TOP else (-_WRAP_Y if y + height > _BOTTOM else 0)
    if shift_x:
        canvas.draw_mask(mask, x + shift_x, y, color)
    if shift_y:
        canvas.draw_mask(mask, x, y + shift_y, color)
    if shift_x and shift_y:
        canvas.draw_mask(mask, x + shift_x, y + shift_y, color)


def _paint(canvas: Canvas, frame: Frame, x: int, y: int) -> None:
    """One multi-tone sprite, centred on the field point (x, y).

    The layers are disjoint by construction, so the order is free and no
    pixel is painted twice; wrapping is `draw_wrapped`'s business.
    """
    for mask, color in frame:
        draw_wrapped(canvas, mask, x, y, color)


class AsteroidsRenderer:
    def __init__(self, font: Font) -> None:
        self._font = font
        self._ship, self._flame, self._rocks, self._burst, self._wreck = _sprites()
        # The kill counter is two digits picked per frame, so the ten masks
        # are taken once — the font owns them read-only.
        self._digits = tuple(font.glyph(chr(ord("0") + d)).mask for d in range(10))
        self._digit_advance = font.glyph("0").advance
        # Sentinel wave: no composed text yet, so the first draw builds one.
        self._wave_h = -1
        self._wave_m = -1
        self._wave_text: Mask = np.zeros((font.height, 0), dtype=bool)

    def draw(self, state: AsteroidsState, canvas: Canvas) -> None:
        # A memset, and the whole background: nothing in the field is
        # static, so there is no pre-rendered image worth copying over it
        # (Canvas.clear documents the memset against the broadcast assign).
        canvas.clear()
        for rock in state.rocks():
            # The lit rim and the darker core dithered into it, already
            # zipped onto this rock's stone — which comes off its id, so it
            # never changes under the rock and a split's two children never
            # match. The smallest blobs are a one-layer frame.
            family = rock.id % len(_STONE_FAMILIES)
            frame = self._rocks[rock.size][rock.shape][family]
            _paint(canvas, frame, round(rock.x), round(rock.y))
        # Over the rocks, under the ship: a fireball is where a rock WAS, and
        # the ship has to stay readable flying through it.
        for burst in state.explosions():
            index = _frame_index(burst.age_s, EXPLOSION_LIFETIME_S, _BURST_FRAMES)
            _paint(
                canvas,
                self._burst[burst.size][index],
                round(burst.x),
                round(burst.y),
            )
        self._draw_ship(state, canvas)
        for bullet in state.bullets():
            canvas.set_pixel(round(bullet.x), round(bullet.y), BULLET)
        # LAST, over everything: this is what keeps a field sprite hanging
        # over y=8 out of the status row.
        self._draw_status(state, canvas)

    def _draw_ship(self, state: AsteroidsState, canvas: Canvas) -> None:
        """The ship, or what is left of it.

        Respawning draws the break-apart at the wreck and then the
        replacement blinking in at the spot the sim will respawn it on —
        classic invulnerability flicker, and no flame: the sim reports a
        wreck as not thrusting, and this branch would not draw one anyway.
        A wave's opening second blinks the ship too (spec 2's extra-life
        flavour) while it stays fully alive and controllable: the AI pays
        nothing for it.
        """
        if state.ship_state == "respawning":
            index = _frame_index(
                RESPAWN_PAUSE_S - state.respawn_remaining,
                RESPAWN_PAUSE_S,
                _WRECK_FRAMES,
            )
            _paint(
                canvas, self._wreck[index], round(state.ship_x), round(state.ship_y)
            )
            if _blink_visible(state.respawn_remaining):
                draw_wrapped(
                    canvas,
                    self._ship[_UP_ANGLE],
                    round(CENTER_X),
                    round(CENTER_Y),
                    BRIGHT,
                )
            return
        if state.phase == "spawn_in" and not _blink_visible(state.wave_elapsed_s):
            return
        angle = round(state.heading / (math.tau / N_SHIP_ANGLES)) % N_SHIP_ANGLES
        x, y = round(state.ship_x), round(state.ship_y)
        # The flame belongs to the ship: it is drawn inside both blink
        # gates above, so a hidden ship never trails a visible exhaust.
        if state.thrusting:
            draw_wrapped(canvas, self._flame[angle], x, y, FLAME)
        draw_wrapped(canvas, self._ship[angle], x, y, BRIGHT)

    def _draw_status(self, state: AsteroidsState, canvas: Canvas) -> None:
        canvas.fill_rect(0, 0, canvas.width, _TOP, BLACK)
        hour = canvas.clock_hour(state.wave_h)
        if hour != self._wave_h or state.wave_m != self._wave_m:
            self._wave_h = hour
            self._wave_m = state.wave_m
            time = f"{self._wave_h:02d}-{self._wave_m:02d}"
            self._wave_text = self._compose(f"WAVE {time}")
        canvas.draw_mask(self._wave_text, _TEXT_X, _TEXT_Y, BRIGHT)
        # The seconds register, small and dim beside the time (spec 2).
        kills = state.kills % 100
        canvas.draw_mask(self._digits[kills // 10], _KILLS_X, _TEXT_Y, DIM)
        canvas.draw_mask(
            self._digits[kills % 10], _KILLS_X + self._digit_advance, _TEXT_Y, DIM
        )

    def _compose(self, text: str) -> Mask:
        """One string, flattened into a single mask — a cache miss costs a
        glyph walk, every hit costs one blit.

        DUPLICATED FROM `games/breakout/render.py`'s `_compose`, which is
        the original, with ONE deliberate difference: that version sizes the
        mask from the glyph extents it actually walks, so a font whose
        glyphs overhang their advance cannot be truncated. This one sizes
        from `text_width`, i.e. from the advances alone, which fits the two
        strings this renderer draws (`WAVE HH-MM` in the 4x6) and is pinned
        pixel for pixel by test_asteroids_render.py's status-row tests. A
        wider glyph set would want breakout's form. Neither belongs in
        `display/` while the milestone's audit is content-only: that is a
        platform file, and this diff may touch only `games/asteroids/**`.
        """
        mask = np.zeros((self._font.height, self._font.text_width(text)), dtype=bool)
        pen = 0
        for char in text:
            glyph = self._font.glyph(char)
            rows = min(glyph.mask.shape[0], mask.shape[0])
            end = min(pen + glyph.mask.shape[1], mask.shape[1])
            if end > pen:
                mask[:rows, pen:end] |= glyph.mask[:rows, : end - pen]
            pen += glyph.advance
        return mask


if TYPE_CHECKING:
    # A real assignment, not a bare annotation: only this makes mypy check
    # the class against the Protocol. It never runs — the branch is
    # typing-only.
    _conforms: Renderer[AsteroidsState] = AsteroidsRenderer(Font.builtin("4x6"))
