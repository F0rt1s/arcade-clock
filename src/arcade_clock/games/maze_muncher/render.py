"""Maze Muncher's renderer: a pure state -> pixels map (spec §3/§9/§10).

Pong's discipline, one maze larger. The wall layer is the expensive part
and the only static one, so it is prerendered per maze into a preallocated
buffer and blitted with `np.copyto`; that blit is also what CLEARS the
frame, because the platform never clears for us. Everything after it is
bounded: at most 61 single-pixel dot writes and four 5x5 sprites.

Nothing here reads a clock or a random number. The animations that look like
time — the pellet's blink, the fright flash, the final-dot anticipation and
the level-complete strobe — are driven by `elapsed_in_level` and
`mode_seconds_remaining`. The ordinary chomp comes from the sim as
`anim_frame`; only the motionless final hold uses level time, so the same
state always draws the same pixels. Caches key on the immutable `maze_id`
and on the colour actually being painted, never on "has anything changed
since last frame".

Two readings the spec leaves open, decided here:

- The build's row mask is the frontier of the BUILT WORLD: it hides the
  walls (spec §9 names it for them) and, with them, the cast standing on
  those walls' corridors. The 61 revealables keep their own rule — the
  row-major prefix — so a dot may lead the frontier by a row or two for a
  fraction of the 1 s build. Clipping them to it as well would make the
  prefix rule unobservable on real mazes, and the prefix is what §9 pins;
  a 1 px dot a row early is invisible at panel scale, while a 5x5 sprite
  in the dark is not, which is why the two are treated differently.
- The LEVEL COMPLETE beat is drawn as what it is: the cleared maze, whose
  dots are simply gone, whose cast is frozen where the sixtieth dot left
  it, and whose counter reads 60. It needs no branch of its own here —
  only the wall colour knows about it, which is the point of putting the
  phase in the sim.
- Sprites are drawn in BOTH phases. The sim places the cast for the build
  (muncher on its spawn, ghosts in the pen), and that placement is only
  meaningful if it is seen; a `respawning` ghost renders like `eyes` —
  two pixels waiting at the pen — because it is the same waiting state
  wearing a different timer. The muncher's `caught_freeze` renders like
  `active`: the freeze is a guard state (spec §6), not a costume.

Sprite ORIENTATION is neither of those: it is a user design ruling from
the visual check, and it supersedes §10's "rotate with heading". Nothing
here is ever upside down — see `_MUNCHER_TURNS`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import numpy as np
import numpy.typing as npt

from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas, Color
from arcade_clock.games.maze_muncher.maze import DOT_COUNT, TILE_COLS, TILE_ROWS, Tile
from arcade_clock.games.maze_muncher.planner import shortest_path
from arcade_clock.games.maze_muncher.sim import (
    ENTITY_COUNT,
    FRIGHT_BLINK_S,
    PLAYFIELD_TOP,
    TILE_PX,
    Direction,
    MazeState,
    heading_to,
)

# --- locked visual assets (spec §10). 5x5, `.` empty, facing EAST.
MUNCHER_CLOSED = (".AAA.", "AEAEA", "AAAAA", "AAAAA", ".AAA.")
MUNCHER_OPEN = (".AAA.", "AEAEA", "AA...", "AAAAA", ".AAA.")
GHOST_F1 = (".X.X.", "XXXXX", "XWXWX", "XXXXX", "XXXXX")
GHOST_F2 = ("X...X", "XXXXX", "XWXWX", "XXXXX", "XXXXX")
AMBER, EYE_DARK = (255, 176, 32), (20, 20, 28)
# The `W` of both ghost frames — white, and the one asset the palette list
# leaves implicit because the matrices name it (spec §10).
EYE_LIGHT = (255, 255, 255)
GHOST_BODY = {1: (62, 240, 122), 2: (164, 77, 240), 3: (240, 86, 110)}
FRIGHT_BODY, FRIGHT_FLASH = (36, 56, 216), (232, 232, 240)
# The level-complete strobe's off-beat: the same near-white the fright
# flashes with, so the panel keeps one flash colour rather than two.
CLEAR_FLASH = FRIGHT_FLASH
DOT_COLOR = PELLET_COLOR = TIME_COLOR = (232, 232, 240)
COUNTER_COLOR = (112, 112, 120)
WALL_PALETTE = ((40, 72, 255), (32, 200, 200), (128, 64, 255),
                (224, 64, 192), (255, 144, 32), (48, 200, 96))

_TILE = int(TILE_PX)
_TOP = int(PLAYFIELD_TOP)
_PLAYFIELD_W = TILE_COLS * _TILE
_PLAYFIELD_H = TILE_ROWS * _TILE
# The 5x5 sprite footprint is blitted from its centre (spec §3).
_SPRITE_HALF = 5 // 2

# Status row (spec §3): the time's left edge, the counter's right edge, and
# the top of the 6 px line box they share.
_TIME_X = 2
_COUNTER_RIGHT = 61
_STATUS_Y = 1

# Both 2 Hz animations are one cycle per half second, so a phase is a
# quarter-second bucket and its parity says which half of the cycle it is.
_BLINK_HZ = 2.0
# The strobe is faster than either: three times the blink, so the ~0.7 s
# celebration carries four full cycles rather than one and a bit.
_STROBE_HZ = 6.0
# ENDGAME's necessary staging hold becomes an anticipation beat rather than
# a frozen sprite. The dot doubles its pulse rate for the last two seconds.
_MINUTE_S = 60.0
_ANTICIPATION_CHOMP_HZ = 2.0
_FINAL_DOT_PULSE_HZ = 1.0
_FINAL_DOT_RUSH_HZ = 2.0
_FINAL_DOT_RUSH_S = 2.0
# An entity this close to a tunnel mouth straddles the seam and is drawn on
# both sides — the wrap is one 4 px edge, so half a sprite is always over it.
_TUNNEL_DUAL_PX = 3.0

# Orientation, as the visual check ruled it (a post-review USER DESIGN
# RULING superseding §10's "sprites face RIGHT and rotate with heading"):
# nothing on this screen is ever upside down. The muncher MIRRORS to walk
# west — its eyes stay on top and only the slot swaps side — and still
# turns for north and south, where a quarter turn leaves the eyes above
# the mouth rather than under it. `np.rot90(m, 1)` sends (dx, dy) ->
# (dy, -dx) in screen coordinates, turning the face from +x to -y: north;
# three of those reach south.
_MUNCHER_TURNS = {Direction.EAST: 0, Direction.NORTH: 1, Direction.SOUTH: 3}

_Grid = npt.NDArray[np.str_]
_Mask = npt.NDArray[np.bool_]
# One sprite frame: the body mask and the eye mask, per heading.
_Frame = dict[Direction, tuple[_Mask, _Mask]]


def _muncher_pose(grid: _Grid, heading: Direction) -> _Grid:
    if heading is Direction.WEST:
        return np.fliplr(grid)
    return np.rot90(grid, _MUNCHER_TURNS[heading])


def _masks(grid: _Grid, glyphs: str) -> tuple[_Mask, _Mask]:
    """One posed 5x5 grid split into its two colour masks."""
    return (
        np.ascontiguousarray(grid == glyphs[0]),
        np.ascontiguousarray(grid == glyphs[1]),
    )


def _frame_masks(
    matrix: tuple[str, ...], glyphs: str, pose: Callable[[_Grid, Direction], _Grid]
) -> _Frame:
    """One 5x5 frame in all four headings, split into per-colour masks."""
    grid: _Grid = np.array([list(row) for row in matrix])
    return {heading: _masks(pose(grid, heading), glyphs) for heading in Direction}


# Indexed by `anim_frame`: the muncher's slot opens on frame 1, and the
# ghosts' antennae wave between their two frames.
_MUNCHER: tuple[_Frame, ...] = tuple(
    _frame_masks(matrix, "AE", _muncher_pose)
    for matrix in (MUNCHER_CLOSED, MUNCHER_OPEN)
)
# The ghosts carry no per-heading table at all: the Boxbot's antennae point
# up whichever way it walks (a USER DESIGN RULING — see the module
# docstring), and its frames are left-right symmetric, so east and west
# never differed either. A four-entry dict of equal arrays, indexed by a
# heading that carries no information, is what that used to be stored as.
_GHOST: tuple[tuple[_Mask, _Mask], ...] = tuple(
    _masks(np.array([list(row) for row in matrix]), "XW")
    for matrix in (GHOST_F1, GHOST_F2)
)


def _blink_phase(seconds: float, hz: float = _BLINK_HZ) -> int:
    """Which half of an `hz` cycle `seconds` falls in — 0 first, 1 second."""
    return int(seconds * 2.0 * hz) % 2


def _wall_color(state: MazeState) -> Color:
    """The wall layer's colour for this frame (spec §3, and §9 as amended).

    One palette entry per minute, except during the level-complete beat,
    where it alternates with white at `_STROBE_HZ`. The beat's time is the
    NEW minute's `elapsed_in_level` — the clear resets it — so the strobe is
    a function of state like everything else here, and the colour it
    alternates with is already the incoming minute's own.
    """
    color = WALL_PALETTE[state.level_m % len(WALL_PALETTE)]
    if state.phase == "clearing" and _blink_phase(state.elapsed_in_level, _STROBE_HZ):
        return CLEAR_FLASH
    return color


def _wall_faces(maze_walls: frozenset[Tile]) -> _Mask:
    """Every wall face that adjoins a corridor, as a playfield-sized mask.

    The line lies inside the WALL tile, so corridors keep their full 4 px
    and a block of walls is drawn as one outline rather than a grid. Faces
    at the screen edge adjoin nothing and are left dark.
    """
    wall = np.zeros((TILE_ROWS, TILE_COLS), dtype=bool)
    for tx, ty in maze_walls:
        wall[ty, tx] = True
    corridor = ~wall
    faces = np.zeros((_PLAYFIELD_H, _PLAYFIELD_W), dtype=bool)
    north = np.zeros_like(wall)
    north[1:] = wall[1:] & corridor[:-1]
    south = np.zeros_like(wall)
    south[:-1] = wall[:-1] & corridor[1:]
    west = np.zeros_like(wall)
    west[:, 1:] = wall[:, 1:] & corridor[:, :-1]
    east = np.zeros_like(wall)
    east[:, :-1] = wall[:, :-1] & corridor[:, 1:]
    faces[0 :: _TILE, :] |= np.repeat(north, _TILE, axis=1)
    faces[_TILE - 1 :: _TILE, :] |= np.repeat(south, _TILE, axis=1)
    faces[:, 0 :: _TILE] |= np.repeat(west, _TILE, axis=0)
    faces[:, _TILE - 1 :: _TILE] |= np.repeat(east, _TILE, axis=0)
    return faces


def _text_mask(font: Font, text: str) -> _Mask:
    """`text` as one bool mask, laid out exactly as `Canvas.draw_text` would.

    Drawn from a mask rather than glyph by glyph so the status row costs one
    `draw_mask` per string instead of one per character, and so the layout
    is computed only when the level changes.
    """
    glyphs = [font.glyph(char) for char in text]
    pens, pen = [], 0
    for glyph in glyphs:
        pens.append(pen)
        pen += glyph.advance
    height = max(glyph.mask.shape[0] for glyph in glyphs)
    width = max(start + glyph.mask.shape[1] for start, glyph in zip(pens, glyphs))
    mask = np.zeros((height, width), dtype=bool)
    for start, glyph in zip(pens, glyphs):
        rows, cols = glyph.mask.shape
        mask[:rows, start : start + cols] |= glyph.mask
    return mask


class MazeMuncherRenderer:
    def __init__(self, font: Font) -> None:
        self._font = font
        # The wall layer, preallocated and rebuilt only when the maze or its
        # colour changes; `_bg_key` carries the canvas geometry too, since a
        # differently sized canvas needs a differently sized layer.
        self._bg: npt.NDArray[np.uint8] | None = None
        self._bg_key: tuple[int, int, int, Color] | None = None
        # The face mask the layer is painted THROUGH, cached per maze: the
        # strobe repaints twelve times a second and the geometry it repaints
        # is the same every time.
        self._faces: _Mask = np.zeros((0, 0), dtype=bool)
        self._faces_id: int | None = None
        # The status row's two caches: the time is rebuilt on level change,
        # the counter is every reading the game has (spec §3).
        self._time_key: tuple[int, int] | None = None
        self._time_mask: _Mask = np.zeros((0, 0), dtype=bool)
        self._counter: dict[int, tuple[int, _Mask]] = {}
        for count in range(DOT_COUNT + 1):
            text = f"{count:02d}"
            right_aligned = _COUNTER_RIGHT + 1 - font.text_width(text)
            self._counter[count] = (right_aligned, _text_mask(font, text))
        # The reveal order of one maze: its 61 revealables, row-major.
        self._revealables: tuple[Tile, ...] = ()
        self._revealables_id: int | None = None
        # The final route is static throughout a staging hold. Keep its first
        # heading rather than breadth-first-searching the maze at 30 fps.
        self._anticipation_maze: object | None = None
        self._anticipation_tiles: tuple[Tile, Tile] | None = None
        self._anticipation_heading: Direction | None = None

    def draw(self, state: MazeState, canvas: Canvas) -> None:
        self._prepare(state, canvas)
        assert self._bg is not None  # `_prepare` builds it or keeps it
        np.copyto(canvas.buffer, self._bg)
        anticipating = self._is_anticipating(state)
        if state.phase == "building":
            # The cast goes down BEFORE the frontier mask, so the unbuilt
            # rows hide it exactly as they hide the walls — nothing stands on
            # ground that has not arrived. It costs nothing to be under the
            # dots painted after: neither the spawn nor a pen tile, where the
            # build parks the cast, ever carries one.
            self._draw_entities(state, canvas, anticipating=False)
            canvas.buffer[self._reveal_row(state.build_progress) :] = 0
            self._draw_reveal(state, canvas)
        else:
            self._draw_pickups(
                state,
                canvas,
                state.dots_remaining,
                state.pellet_alive,
                anticipating=anticipating,
            )
            self._draw_entities(state, canvas, anticipating=anticipating)
        self._draw_status(state, canvas)

    # --- static layers

    def _prepare(self, state: MazeState, canvas: Canvas) -> None:
        """Rebuild whatever the incoming maze has invalidated — and nothing
        else. Both caches key on state alone, never on "since last frame"."""
        maze = state.maze
        if maze.maze_id != self._revealables_id:
            # Row-major over the whole static set: the pellet reveals in its
            # own place in the order, not before or after the dots.
            self._revealables = tuple(
                sorted(set(maze.dots) | {maze.pellet}, key=lambda t: (t[1], t[0]))
            )
            self._revealables_id = maze.maze_id
        color = _wall_color(state)
        key = (canvas.height, canvas.width, maze.maze_id, color)
        if key == self._bg_key:
            return
        if maze.maze_id != self._faces_id:
            self._faces = _wall_faces(maze.walls)
            self._faces_id = maze.maze_id
        if self._bg is None or self._bg.shape[:2] != (canvas.height, canvas.width):
            self._bg = np.zeros((canvas.height, canvas.width, 3), dtype=np.uint8)
        self._bg.fill(0)
        self._paint_walls(self._bg, color)
        self._bg_key = key

    def _paint_walls(self, bg: npt.NDArray[np.uint8], color: Color) -> None:
        """1 px lines along every wall face that adjoins a corridor (spec §3),
        in the colour this frame calls for."""
        height = min(_PLAYFIELD_H, bg.shape[0] - _TOP)
        width = min(_PLAYFIELD_W, bg.shape[1])
        if height <= 0 or width <= 0:
            return
        region = bg[_TOP : _TOP + height, :width]
        region[self._faces[:height, :width]] = color

    # --- the maze

    @staticmethod
    def _reveal_row(progress: float) -> int:
        """The first pixel row the build has not reached: `y > 8 + p * 56`."""
        limit = PLAYFIELD_TOP + progress * _PLAYFIELD_H
        return max(_TOP, math.floor(limit) + 1)

    def _draw_reveal(self, state: MazeState, canvas: Canvas) -> None:
        """The first `floor(progress * 61)` revealables, in row-major order."""
        count = math.floor(state.build_progress * len(self._revealables))
        revealed = set(self._revealables[:count])
        pellet = state.maze.pellet
        self._draw_pickups(
            state, canvas, revealed - {pellet}, state.pellet_alive and pellet in revealed
        )

    def _draw_pickups(
        self,
        state: MazeState,
        canvas: Canvas,
        dots: Iterable[Tile],
        pellet: bool,
        *,
        anticipating: bool = False,
    ) -> None:
        """At most 60 single-pixel dots and one 2x2 pellet (spec §3).

        The pellet's 2 Hz blink STOPS for the level-complete beat: the beat
        is a photograph of the cleared maze (spec §5), and a blinking pellet
        would be the one thing on it still moving — a pellet the minute did
        not spend, drawing the eye while the walls strobe. It is held ON
        rather than frozen mid-cycle because the renderer keeps no history,
        and "on" is the reading that says the pellet is still there.
        """
        dot_color = DOT_COLOR
        if anticipating:
            remaining = max(0.0, _MINUTE_S - state.elapsed_in_level)
            pulse_hz = (
                _FINAL_DOT_RUSH_HZ
                if remaining <= _FINAL_DOT_RUSH_S
                else _FINAL_DOT_PULSE_HZ
            )
            if _blink_phase(state.elapsed_in_level, pulse_hz) == 1:
                dot_color = AMBER
        for tx, ty in dots:
            canvas.set_pixel(_TILE * tx + 1, _TOP + _TILE * ty + 1, dot_color)
        held = state.phase == "clearing"
        if pellet and (held or _blink_phase(state.elapsed_in_level) == 0):
            tx, ty = state.maze.pellet
            canvas.fill_rect(
                _TILE * tx + 1, _TOP + _TILE * ty + 1, 2, 2, PELLET_COLOR
            )

    # --- sprites

    def _draw_entities(
        self, state: MazeState, canvas: Canvas, *, anticipating: bool
    ) -> None:
        self._draw_muncher(state, canvas, anticipating=anticipating)
        for entity in range(1, ENTITY_COUNT):
            self._draw_ghost(state, canvas, entity)

    def _draw_muncher(
        self, state: MazeState, canvas: Canvas, *, anticipating: bool
    ) -> None:
        """Draw travel animation, or the staged final-dot anticipation.

        A held actor accumulates no travel distance, so its ordinary frame
        cannot move. Level time supplies that one deliberate exception, and
        the same shortest route ENDGAME will release down supplies its gaze.
        """
        frame = (
            _blink_phase(state.elapsed_in_level, _ANTICIPATION_CHOMP_HZ)
            if anticipating
            else state.anim_frame(0)
        )
        heading = state.heading(0)
        if anticipating:
            final = next(iter(state.dots_remaining))
            here = state.tile(0)
            key = (here, final)
            if (
                state.maze is not self._anticipation_maze
                or key != self._anticipation_tiles
            ):
                route = shortest_path(state.maze.mgraph, here, final)
                self._anticipation_heading = (
                    heading_to(route[0], route[1])
                    if route is not None and len(route) >= 2
                    else None
                )
                self._anticipation_maze = state.maze
                self._anticipation_tiles = key
            if self._anticipation_heading is not None:
                heading = self._anticipation_heading
        body, eyes = _MUNCHER[frame][heading]
        self._blit(canvas, state, 0, ((body, AMBER), (eyes, EYE_DARK)))

    @staticmethod
    def _is_anticipating(state: MazeState) -> bool:
        return (
            state.phase == "play"
            and len(state.dots_remaining) == 1
            and state.is_held(0)
        )

    def _draw_ghost(self, state: MazeState, canvas: Canvas, entity: int) -> None:
        body, eyes = _GHOST[state.anim_frame(entity)]
        mode = state.mode(entity)
        if mode in ("eyes", "respawning"):
            self._blit(canvas, state, entity, ((eyes, EYE_LIGHT),))
            return
        color, eye_color = GHOST_BODY[entity], EYE_LIGHT
        if mode == "frightened":
            color = FRIGHT_BODY
            remaining = state.mode_seconds_remaining(entity)
            if remaining <= FRIGHT_BLINK_S and _blink_phase(remaining) == 1:
                color, eye_color = FRIGHT_FLASH, EYE_DARK
        self._blit(canvas, state, entity, ((body, color), (eyes, eye_color)))

    def _blit(
        self,
        canvas: Canvas,
        state: MazeState,
        entity: int,
        layers: tuple[tuple[_Mask, Color], ...],
    ) -> None:
        """Paint one entity's layers at every place it is visible."""
        top = round(state.y(entity)) - _SPRITE_HALF
        for left in self._anchors(state.x(entity)):
            for mask, color in layers:
                _draw_clipped(canvas, mask, left, top, color)

    @staticmethod
    def _anchors(x: float) -> tuple[int, ...]:
        """The sprite's left edge(s): two while it straddles the tunnel."""
        left = round(x) - _SPRITE_HALF
        if x < _TUNNEL_DUAL_PX:
            return (left, left + _PLAYFIELD_W)
        if x > _PLAYFIELD_W - _TUNNEL_DUAL_PX:
            return (left, left - _PLAYFIELD_W)
        return (left,)

    # --- status row

    def _draw_status(self, state: MazeState, canvas: Canvas) -> None:
        level = (canvas.clock_hour(state.level_h), state.level_m)
        if level != self._time_key:  # rebuild only on a level change
            self._time_key = level
            self._time_mask = _text_mask(
                self._font, f"{level[0]:02d}:{level[1]:02d}"
            )
        canvas.draw_mask(self._time_mask, _TIME_X, _STATUS_Y, TIME_COLOR)
        # A maze holds 60 dots and the clear resets the count, so the cached
        # set covers every reading there is; the clamp keeps a count outside
        # it from taking the whole frame down over a soft display.
        count = min(max(state.dots_eaten, 0), DOT_COUNT)
        x, mask = self._counter[count]
        canvas.draw_mask(mask, x, _STATUS_Y, COUNTER_COLOR)


def _draw_clipped(canvas: Canvas, mask: _Mask, x: int, y: int, color: Color) -> None:
    """`draw_mask`, with the playfield's top edge added to its clipping.

    The canvas clips at its own bounds, but the status row is not the
    renderer's to paint from here: a sprite that reaches above `y = 8` loses
    the rows that would land in it.
    """
    if y < _TOP:
        cut = _TOP - y
        if cut >= mask.shape[0]:
            return
        mask, y = mask[cut:], _TOP
    canvas.draw_mask(mask, x, y, color)
