"""Hard-pixel, state-only renderer for all seven Gladius worlds."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas, Color

from .debris import STAGE_SPARK_COLORS
from .sim import (
    BOSS_START_S,
    DT,
    PLAYER_X,
    SCROLL_SPEED,
    GladiusState,
    PowerSlot,
)
from .stage_runtime import StageHazardView
from .sprites import (
    ALLOWED_COLORS,
    AMBER,
    BLUE,
    BLUE_HOT,
    EXHAUST_A,
    EXHAUST_B,
    HULL,
    METER_DIM,
    METER_ICONS,
    OPTION,
    ORANGE,
    ORANGE_HOT,
    PLAYER,
    ROLLING_MINE_FRAMES,
    SHIELD,
    SHOT,
    STEEL,
    Sprite,
    compile_sprite,
)
from .stages import ALL_STAGES, VOLCANO, StageDefinition
from .world_visuals import (
    BOSS_VISUAL_BY_KEY,
    WORLD_VISUAL_BY_KEY,
    WORLD_VISUALS,
    BossPalette,
    WorldVisual,
)

if TYPE_CHECKING:
    from arcade_clock.games.contract import Renderer

Mask = npt.NDArray[np.bool_]
Layer = tuple[Mask, Color]

_SCREEN_W = 64
_STATUS_H = 7
_PLAY_H = 49
_METER_Y = 56
_METER_H = 8
_TERRAIN_W = 256
_STATUS_X = 1
_STATUS_Y = 0
_METER_INDICES = range(6)
_ARENA_EXIT_TAPER_W = 12
_SHIP_INTRO_S = 1.25

STAR: Color = (18, 30, 48)
TERRAIN_DARK: Color = (64, 30, 18)
TERRAIN_BODY: Color = (118, 50, 22)
TERRAIN_RIM: Color = (202, 84, 28)
METER_ACTIVE: Color = (72, 176, 255)
HOSTILE_BEAM: Color = (255, 64, 96)
HIT_BARRIER: Color = (255, 246, 192)
HIT_CORE: Color = (232, 248, 255)

_PARTICLE_COLORS: tuple[Color, ...] = (
    (255, 120, 24),
    (255, 184, 48),
    (224, 72, 24),
    (120, 184, 255),
)

_ENEMY = compile_sprite(
    (".ss.", "swws", "owwo", ".ss."),
    {"s": STEEL, "w": HULL, "o": ORANGE},
)
_CARRIER = compile_sprite(
    (".oo.", "ohho", "osso", ".oo."),
    {"o": ORANGE, "h": ORANGE_HOT, "s": STEEL},
)
_CAPSULE = compile_sprite(
    (".h.", "hoh", ".h."),
    {"h": ORANGE_HOT, "o": ORANGE},
)


def _ship_render_x(elapsed_s: float) -> float:
    if elapsed_s >= _SHIP_INTRO_S:
        return PLAYER_X
    progress = max(0.0, elapsed_s / _SHIP_INTRO_S)
    eased = 1.0 - (1.0 - progress) ** 2
    start_x = -float(PLAYER.width)
    return start_x + (PLAYER_X - start_x) * eased


def _frozen(mask: Mask) -> Mask:
    mask.setflags(write=False)
    return mask


_PARTICLE_MASKS = (
    _frozen(np.array([[True]], dtype=bool)),
    _frozen(
        np.array(
            [[False, True, False], [True, True, True], [False, True, False]],
            dtype=bool,
        )
    ),
    _frozen(
        np.array(
            [[True, False, True], [False, True, False], [True, False, True]],
            dtype=bool,
        )
    ),
)


@dataclass(frozen=True)
class _BossArt:
    base: tuple[Layer, ...]
    barrier_frames: tuple[Mask, ...]
    core_frames: tuple[tuple[Layer, ...], ...]
    destruction_frames: tuple[tuple[Layer, ...], ...]
    width: int
    height: int
    barrier_hp: int
    core_hp: int
    barrier_color: Color


@dataclass(frozen=True)
class _WorldCache:
    background_wrap: npt.NDArray[np.uint8]
    arena_wrap: npt.NDArray[np.uint8]
    arena_exit_frames: npt.NDArray[np.uint8]
    boss: _BossArt
    boss_entry_s: float
    hazard_mask: Mask
    hazard_material: Color
    hazard_accent: Color
    hazard_core: Color


def _paint_motif(
    tile: npt.NDArray[np.uint8],
    terrain: Mask,
    visual: WorldVisual,
    *,
    x: int,
    y: int,
    flipped: bool,
) -> None:
    motif = visual.motif
    if motif is None:
        return
    width = min(motif.width, _TERRAIN_W - x)
    height = min(motif.height, _PLAY_H - y)
    if width <= 0 or height <= 0:
        return
    for role, mask in motif.layers:
        source = mask[::-1] if flipped else mask
        clipped = source[:height, :width] & terrain[y : y + height, x : x + width]
        np.copyto(
            tile[y : y + height, x : x + width],
            np.asarray(visual.boss_palette.color_for(role), dtype=np.uint8),
            where=clipped[:, :, None],
        )


def _compile_background_wrap(
    stage: StageDefinition, visual: WorldVisual
) -> npt.NDArray[np.uint8]:
    """Build one doubled star/terrain strip during renderer construction."""
    tile = np.zeros((_PLAY_H, _TERRAIN_W, 3), dtype=np.uint8)
    columns = np.arange(_TERRAIN_W)
    star_columns = columns[(columns * 37 + 11) % 17 == 0]
    star_rows = 1 + (star_columns * 23 + 7) % (_PLAY_H - 2)
    tile[star_rows, star_columns] = visual.star_rgb

    rows = np.arange(_PLAY_H, dtype=np.int16)[:, None]
    top = stage.terrain_top[None, :]
    bottom = stage.terrain_bottom[None, :]
    terrain = (rows < top) | (rows >= bottom)
    rim = (rows == top - 1) | (rows == bottom)
    shadow = terrain & ((rows + columns[None, :]) % 5 == 0)
    np.copyto(
        tile,
        np.asarray(visual.terrain_body_rgb, dtype=np.uint8),
        where=terrain[:, :, None],
    )
    np.copyto(
        tile,
        np.asarray(visual.terrain_dark_rgb, dtype=np.uint8),
        where=shadow[:, :, None],
    )
    np.copyto(
        tile,
        np.asarray(visual.terrain_rim_rgb, dtype=np.uint8),
        where=rim[:, :, None],
    )

    motif = visual.motif
    if motif is not None:
        for x in range(visual.motif_phase, _TERRAIN_W, visual.motif_period):
            sample_x = min(_TERRAIN_W - 1, x + motif.width // 2)
            if visual.motif_top:
                top_y = max(0, int(stage.terrain_top[sample_x]) - motif.height)
                _paint_motif(
                    tile,
                    terrain,
                    visual,
                    x=x,
                    y=top_y,
                    flipped=False,
                )
            if visual.motif_bottom:
                bottom_y = min(
                    _PLAY_H - motif.height,
                    int(stage.terrain_bottom[sample_x]),
                )
                _paint_motif(
                    tile,
                    terrain,
                    visual,
                    x=x,
                    y=bottom_y,
                    flipped=True,
                )
    wrapped = np.empty((_PLAY_H, _TERRAIN_W * 2, 3), dtype=np.uint8)
    wrapped[:, :_TERRAIN_W] = tile
    wrapped[:, _TERRAIN_W:] = tile
    wrapped.setflags(write=False)
    return wrapped


def _compile_arena_wrap(visual: WorldVisual) -> npt.NDArray[np.uint8]:
    """Build one doubled, terrain-free boss starfield."""
    tile = np.zeros((_PLAY_H, _TERRAIN_W, 3), dtype=np.uint8)
    columns = np.arange(_TERRAIN_W)
    star_columns = columns[(columns * 37 + 11) % 17 == 0]
    star_rows = 1 + (star_columns * 23 + 7) % (_PLAY_H - 2)
    tile[star_rows, star_columns] = visual.star_rgb
    wrapped = np.empty((_PLAY_H, _TERRAIN_W * 2, 3), dtype=np.uint8)
    wrapped[:, :_TERRAIN_W] = tile
    wrapped[:, _TERRAIN_W:] = tile
    wrapped.setflags(write=False)
    return wrapped


def _compile_arena_exit_frames(
    stage: StageDefinition,
    visual: WorldVisual,
    background: npt.NDArray[np.uint8],
    arena: npt.NDArray[np.uint8],
) -> npt.NDArray[np.uint8]:
    """Precompile one scrolling terrain end-cap into open boss space."""
    frame_count = round(stage.boss.entry_s / DT)
    frames = np.empty(
        (frame_count + 1, _PLAY_H, _SCREEN_W, 3),
        dtype=np.uint8,
    )
    tick = 0
    while tick <= frame_count:
        elapsed_s = BOSS_START_S + tick * DT
        offset = int(math.floor(SCROLL_SPEED * elapsed_s)) % _TERRAIN_W
        frame = frames[tick]
        np.copyto(frame, arena[:, offset : offset + _SCREEN_W])
        boundary = round(
            _SCREEN_W * (1.0 - tick / frame_count)
        )
        x = 0
        while x < boundary:
            taper_distance = boundary - x
            if taper_distance > 0:
                scale = min(1.0, taper_distance / _ARENA_EXIT_TAPER_W)
                world_x = (offset + x) % _TERRAIN_W
                top = math.ceil(int(stage.terrain_top[world_x]) * scale)
                bottom_depth = math.ceil(
                    (_PLAY_H - int(stage.terrain_bottom[world_x])) * scale
                )
                bottom = _PLAY_H - bottom_depth
                if top > 0:
                    frame[:top, x] = background[:top, offset + x]
                    frame[top - 1, x] = visual.terrain_rim_rgb
                if bottom < _PLAY_H:
                    frame[bottom:, x] = background[bottom:, offset + x]
                    frame[bottom, x] = visual.terrain_rim_rgb
            x += 1
        tick += 1
    frames.setflags(write=False)
    return frames


def _joined_mask(sprite: Sprite) -> Mask:
    mask = np.zeros((sprite.height, sprite.width), dtype=bool)
    for layer, _ in sprite.layers:
        np.logical_or(mask, layer, out=mask)
    return _frozen(mask)


def _joined_motif_mask(visual: WorldVisual) -> Mask:
    motif = visual.motif
    if motif is None:
        return _PARTICLE_MASKS[0]
    mask = np.zeros((motif.height, motif.width), dtype=bool)
    for _, layer in motif.layers:
        np.logical_or(mask, layer, out=mask)
    return _frozen(mask)


@functools.cache
def _meter_masks() -> tuple[Mask, ...]:
    return tuple(_joined_mask(icon) for icon in METER_ICONS)


def _color_arrays(
    extra_colors: tuple[Color, ...],
) -> MappingProxyType[Color, npt.NDArray[np.uint8]]:
    colors = (
        *ALLOWED_COLORS,
        *STAGE_SPARK_COLORS,
        *_PARTICLE_COLORS,
        HOSTILE_BEAM,
        HIT_BARRIER,
        HIT_CORE,
        *(
            color
            for visual in WORLD_VISUALS.values()
            for color in visual.boss_palette
        ),
        *extra_colors,
    )
    converted: dict[Color, npt.NDArray[np.uint8]] = {}
    for color in colors:
        value = np.asarray(color, dtype=np.uint8)
        value.setflags(write=False)
        converted[color] = value
    return MappingProxyType(converted)


def _compile_boss_art(stage: StageDefinition, visual: WorldVisual) -> _BossArt:
    """Precompile boss base, HP frames, and destruction silhouettes."""
    boss = visual.boss
    palette = visual.boss_palette
    role_masks = {role: mask for role, mask in boss.layers}
    base = tuple(
        (role_masks[role], palette.color_for(role))
        for role in ("hull_dark", "hull_light", "detail")
    )
    barrier = role_masks["barrier"]
    core_layers = tuple(
        (role_masks[role], palette.color_for(role))
        for role in ("core", "hot")
    )

    xs = np.arange(boss.width)[None, :]
    barrier_columns = np.flatnonzero(barrier.any(axis=0))
    barrier_start = int(barrier_columns[0])
    barrier_width = int(barrier_columns[-1]) - barrier_start + 1
    barrier_frames: list[Mask] = []
    for hp in range(stage.boss.barrier_hp + 1):
        plate_count = min(
            barrier_width,
            math.ceil(hp * barrier_width / stage.boss.barrier_hp),
        )
        barrier_frames.append(
            _frozen(barrier & (xs < barrier_start + plate_count))
        )

    core_columns = np.flatnonzero(
        role_masks["core"].any(axis=0) | role_masks["hot"].any(axis=0)
    )
    core_center_x = (int(core_columns[0]) + int(core_columns[-1])) // 2
    core_frames: list[tuple[Layer, ...]] = []
    for hp in range(stage.boss.core_hp + 1):
        radius = math.ceil(hp * 3 / stage.boss.core_hp)
        keep = np.abs(xs - core_center_x) < radius
        core_frames.append(
            tuple((_frozen(mask & keep), color) for mask, color in core_layers)
        )

    destruction_frames: list[tuple[Layer, ...]] = []
    for frame in range(6):
        cut = math.ceil(boss.width * frame / 5)
        keep = xs >= cut
        destruction_frames.append(
            tuple(
                (_frozen(mask & keep), color)
                for mask, color in (*base, *core_layers)
            )
        )
    return _BossArt(
        base=base,
        barrier_frames=tuple(barrier_frames),
        core_frames=tuple(core_frames),
        destruction_frames=tuple(destruction_frames),
        width=boss.width,
        height=boss.height,
        barrier_hp=stage.boss.barrier_hp,
        core_hp=stage.boss.core_hp,
        barrier_color=palette.barrier,
    )


def _resolve_visual(stage: StageDefinition) -> WorldVisual:
    visual = WORLD_VISUAL_BY_KEY[stage.render_theme.visual_key]
    boss = BOSS_VISUAL_BY_KEY[stage.boss.visual_key]
    if stage is VOLCANO and not visual.use_stage_theme:
        return replace(visual, boss=boss)
    theme = stage.render_theme
    palette = visual.boss_palette
    return replace(
        visual,
        terrain_body_rgb=theme.material_rgb,
        terrain_rim_rgb=theme.accent_rgb,
        star_rgb=theme.background_rgb,
        boss=boss,
        boss_palette=BossPalette(
            hull_dark=palette.hull_dark,
            hull_light=theme.material_rgb,
            detail=palette.detail,
            barrier=theme.accent_rgb,
            core=theme.core_rgb,
            hot=palette.hot,
        ),
    )


def _compile_world(stage: StageDefinition) -> _WorldCache:
    visual = _resolve_visual(stage)
    background = _compile_background_wrap(stage, visual)
    arena = _compile_arena_wrap(visual)
    return _WorldCache(
        background_wrap=background,
        arena_wrap=arena,
        arena_exit_frames=_compile_arena_exit_frames(
            stage, visual, background, arena
        ),
        boss=_compile_boss_art(stage, visual),
        boss_entry_s=stage.boss.entry_s,
        hazard_mask=_joined_motif_mask(visual),
        hazard_material=stage.render_theme.material_rgb,
        hazard_accent=stage.render_theme.accent_rgb,
        hazard_core=stage.render_theme.core_rgb,
    )


class GladiusRenderer:
    """Compose one deterministic 64×64 frame from a read-only state."""

    def __init__(self, font: Font, stage: StageDefinition = VOLCANO) -> None:
        self._font = font
        self._stage = stage
        self._status_hour = -1
        self._status_minute = -1
        self._status_text = ""
        self._status_mask: Mask = np.zeros((font.height, 0), dtype=bool)
        self._status_progress = -1
        self._progress_mask: Mask = np.zeros((font.height, 0), dtype=bool)

        self._field_canvas = Canvas(width=_SCREEN_W, height=_PLAY_H)
        self._playfield = self._field_canvas.buffer
        stages = tuple(
            stage if candidate.id == stage.id else candidate
            for candidate in ALL_STAGES
        )
        self._world_caches = MappingProxyType(
            {candidate.id: _compile_world(candidate) for candidate in stages}
        )

        self._enemy = _ENEMY
        self._carrier = _CARRIER
        self._capsule = _CAPSULE
        self._particle_masks = _PARTICLE_MASKS
        self._meter_masks = _meter_masks()
        self._hazard_ring_mask = self._meter_masks[5]
        self._hazard_amoeba_mask = self._meter_masks[4]
        self._hazard_turret_mask = self._meter_masks[1]
        self._hazard_spray_mask = _joined_mask(SHOT)
        self._hazard_void_mask = self._particle_masks[2]
        self._hazard_ember_mask = self._particle_masks[1]
        self._colors = _color_arrays(
            tuple(
                color
                for candidate in stages
                for color in (
                    candidate.render_theme.material_rgb,
                    candidate.render_theme.accent_rgb,
                    candidate.render_theme.core_rgb,
                    candidate.render_theme.background_rgb,
                    candidate.render_theme.beam_rgb,
                )
            )
        )

    def draw(self, state: GladiusState, canvas: Canvas) -> None:
        canvas.clear()
        self._draw_status(state, canvas)

        cache = self._world_caches[state.stage_id]
        offset = int(math.floor(state.scroll_x)) % _TERRAIN_W
        if state.boss_active and state.elapsed_s < BOSS_START_S + cache.boss_entry_s:
            last_exit_frame = cache.arena_exit_frames.shape[0] - 1
            exit_tick = min(
                last_exit_frame,
                max(
                    0,
                    round((state.elapsed_s - BOSS_START_S) / DT),
                ),
            )
            np.copyto(self._playfield, cache.arena_exit_frames[exit_tick])
        else:
            background = (
                cache.arena_wrap if state.boss_active else cache.background_wrap
            )
            np.copyto(
                self._playfield,
                background[:, offset : offset + _SCREEN_W],
            )
        self._draw_world(state, cache)
        np.copyto(
            canvas.buffer[_STATUS_H:_METER_Y, :_SCREEN_W],
            self._playfield,
        )
        self._draw_meter(state, canvas)

    def _draw_status(self, state: GladiusState, canvas: Canvas) -> None:
        hour = canvas.clock_hour(state.display_hour)
        if (
            hour != self._status_hour
            or state.display_minute != self._status_minute
        ):
            self._status_hour = hour
            self._status_minute = state.display_minute
            self._status_text = (
                f"1P {self._status_hour:02d}:{self._status_minute:02d}"
            )
            self._status_mask = self._compose(self._status_text)
        progress = (
            60 if state.phase == "destruction" else min(54, int(state.elapsed_s))
        )
        if progress != self._status_progress:
            self._status_progress = progress
            self._progress_mask = self._compose(f"{progress:02d}")
        self._draw_mask(
            canvas,
            self._status_mask,
            _STATUS_X,
            _STATUS_Y,
            HULL,
        )
        self._draw_mask(
            canvas,
            self._progress_mask,
            _SCREEN_W - self._progress_mask.shape[1],
            _STATUS_Y,
            AMBER,
        )

    def _draw_world(self, state: GladiusState, cache: _WorldCache) -> None:
        field = self._field_canvas
        self._draw_stage_hazards(state, cache)
        for enemy in state.enemies:
            sprite = self._carrier if enemy.carrier else self._enemy
            self._draw_sprite(field, sprite, round(enemy.x), round(enemy.y))
        for capsule in state.capsules:
            self._draw_sprite(
                field, self._capsule, round(capsule.x), round(capsule.y)
            )
        for projectile in state.projectiles:
            x, y = round(projectile.x), round(projectile.y)
            if projectile.kind == "missile":
                mine_frame = x & 1 if projectile.vy == 0.0 else 0
                self._draw_sprite(field, ROLLING_MINE_FRAMES[mine_frame], x, y)
            elif projectile.kind == "laser":
                self._fill_rect(field, x, y, 5, 1, BLUE_HOT)
            else:
                self._draw_sprite(field, SHOT, x, y)
        for spark in state.stage_sparks:
            self._fill_rect(field, round(spark.x), round(spark.y), 1, 1, spark.color)
        for beam in state.hostile_beams:
            self._fill_rect(field, round(beam.x), round(beam.y), 6, 1, beam.color)

        if state.phase == "destruction":
            self._draw_particles(state)
        else:
            for option in state.options:
                self._draw_sprite(
                    field, OPTION, round(option.x), round(option.y)
                )
            player_x = round(_ship_render_x(state.elapsed_s))
            player_y = round(state.player_y) - 1
            exhaust = (
                EXHAUST_A
                if int(state.elapsed_s * 30.0 + 0.5) % 2 == 0
                else EXHAUST_B
            )
            self._draw_sprite(
                field, exhaust, player_x - exhaust.width, player_y + 2
            )
            self._draw_sprite(field, PLAYER, player_x, player_y)
            if state.shield_active:
                self._draw_sprite(
                    field, SHIELD, player_x + PLAYER.width - 1, player_y
                )

        if state.boss_active:
            self._draw_boss(state, cache.boss)

    def _draw_stage_hazards(
        self, state: GladiusState, cache: _WorldCache
    ) -> None:
        index = 0
        while index < len(state.stage_hazards):
            hazard = state.stage_hazards[index]
            color = self._hazard_color(hazard, cache)
            x = round(hazard.x)
            y = round(hazard.y)
            if hazard.kind == "gate":
                self._draw_mask(
                    self._field_canvas, cache.hazard_mask, x, y, color
                )
                self._draw_mask(
                    self._field_canvas,
                    cache.hazard_mask,
                    x,
                    y + cache.hazard_mask.shape[0],
                    color,
                )
            else:
                mask = self._hazard_mask(hazard, cache)
                self._draw_mask(self._field_canvas, mask, x, y, color)
            index += 1

    def _hazard_mask(
        self, hazard: StageHazardView, cache: _WorldCache
    ) -> Mask:
        if hazard.kind == "moai_ring":
            return self._hazard_ring_mask
        if hazard.kind == "amoeba":
            return self._hazard_amoeba_mask
        if hazard.kind == "wall_turret":
            return self._hazard_turret_mask
        if hazard.kind == "tentacle_spray":
            return self._hazard_spray_mask
        if hazard.kind == "void_ambush":
            return self._hazard_void_mask
        if hazard.kind == "ember":
            return self._hazard_ember_mask
        return cache.hazard_mask

    @staticmethod
    def _hazard_color(hazard: StageHazardView, cache: _WorldCache) -> Color:
        if hazard.color_role == "hit":
            return HIT_CORE
        if hazard.color_role == "accent":
            return cache.hazard_accent
        if hazard.color_role == "core":
            return cache.hazard_core
        return cache.hazard_material

    def _draw_particles(self, state: GladiusState) -> None:
        tick = int(state.destruction_elapsed_s * 30.0 + 0.5)
        for particle in state.particles:
            frame = (tick + particle.index) % len(self._particle_masks)
            mask = self._particle_masks[frame]
            self._draw_mask(
                self._field_canvas,
                mask,
                round(particle.x) - mask.shape[1] // 2,
                round(particle.y) - mask.shape[0] // 2,
                particle.color,
            )

    def _draw_boss(self, state: GladiusState, boss: _BossArt) -> None:
        x = round(state.boss_x)
        y = round(state.boss_y) - boss.height // 2
        barrier_hp = min(boss.barrier_hp, max(0, state.barrier_hp))
        core_hp = min(boss.core_hp, max(0, state.core_hp))
        if state.phase == "destruction":
            frame = min(5, int(state.destruction_progress * 5.0))
            self._paint_layers(boss.destruction_frames[frame], x, y)
        else:
            self._paint_layers(boss.base, x, y)
            self._draw_mask(
                self._field_canvas,
                boss.barrier_frames[barrier_hp], x, y, boss.barrier_color
            )
            self._paint_layers(boss.core_frames[core_hp], x, y)
        if state.boss_hit_flash_ticks <= 0:
            return
        if state.boss_hit_target == "barrier":
            self._draw_mask(
                self._field_canvas,
                boss.barrier_frames[max(1, barrier_hp)],
                x,
                y,
                HIT_BARRIER,
            )
        elif state.boss_hit_target == "core":
            for mask, _ in boss.core_frames[max(1, core_hp)]:
                self._draw_mask(self._field_canvas, mask, x, y, HIT_CORE)
        impact_y = round(state.boss_y)
        self._fill_rect(self._field_canvas, x - 2, impact_y, 3, 1, ORANGE_HOT)
        self._fill_rect(self._field_canvas, x - 1, impact_y - 1, 1, 3, ORANGE_HOT)

    def _paint_layers(self, layers: tuple[Layer, ...], x: int, y: int) -> None:
        for mask, color in layers:
            self._draw_mask(self._field_canvas, mask, x, y, color)

    def _draw_meter(self, state: GladiusState, canvas: Canvas) -> None:
        for index in _METER_INDICES:
            icon = METER_ICONS[index]
            mask = self._meter_masks[index]
            is_active = self._slot_active(state, index)
            start = 2 + 10 * index
            slot = PowerSlot(index + 1)
            frame_color = (
                AMBER
                if state.meter_cursor == slot
                else METER_ACTIVE if is_active else METER_DIM
            )
            self._fill_rect(canvas, start, _METER_Y, 8, 1, frame_color)
            self._fill_rect(
                canvas, start, _METER_Y + _METER_H - 1, 8, 1, frame_color
            )
            self._fill_rect(canvas, start, _METER_Y, 1, _METER_H, frame_color)
            self._fill_rect(
                canvas, start + 7, _METER_Y, 1, _METER_H, frame_color
            )
            if is_active:
                self._draw_sprite(canvas, icon, start + 1, _METER_Y + 2)
            else:
                self._draw_mask(
                    canvas, mask, start + 1, _METER_Y + 2, METER_DIM
                )

    @staticmethod
    def _slot_active(state: GladiusState, index: int) -> bool:
        if index == 0:
            return state.speed_level > 0
        if index == 1:
            return state.missile_active
        if index == 2:
            return state.double_active
        if index == 3:
            return state.laser_active
        if index == 4:
            return state.option_count > 0
        return state.shield_active

    def _draw_sprite(
        self, canvas: Canvas, sprite: Sprite, x: int, y: int
    ) -> None:
        for mask, color in sprite.layers:
            self._draw_mask(canvas, mask, x, y, color)

    def _draw_mask(
        self,
        canvas: Canvas,
        mask: Mask,
        x: int,
        y: int,
        color: Color,
    ) -> None:
        """Clipped mask blit using a color converted outside the hot path."""
        height, width = mask.shape
        dst_x0 = max(0, x)
        dst_y0 = max(0, y)
        dst_x1 = min(canvas.width, x + width)
        dst_y1 = min(canvas.height, y + height)
        if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
            return
        src_x0 = dst_x0 - x
        src_y0 = dst_y0 - y
        src_x1 = dst_x1 - x
        src_y1 = dst_y1 - y
        region = canvas.buffer[dst_y0:dst_y1, dst_x0:dst_x1]
        clipped = mask[src_y0:src_y1, src_x0:src_x1]
        np.copyto(
            region,
            self._colors[color],
            where=clipped[:, :, None],
        )

    def _fill_rect(
        self,
        canvas: Canvas,
        x: int,
        y: int,
        width: int,
        height: int,
        color: Color,
    ) -> None:
        """Clipped solid fill sharing the same preconverted color cache."""
        dst_x0 = max(0, x)
        dst_y0 = max(0, y)
        dst_x1 = min(canvas.width, x + width)
        dst_y1 = min(canvas.height, y + height)
        if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
            return
        np.copyto(
            canvas.buffer[dst_y0:dst_y1, dst_x0:dst_x1],
            self._colors[color],
        )

    def _compose(self, text: str) -> Mask:
        mask = np.zeros(
            (self._font.height, self._font.text_width(text)), dtype=bool
        )
        pen = 0
        for char in text:
            glyph = self._font.glyph(char)
            rows = min(mask.shape[0], glyph.mask.shape[0])
            end = min(mask.shape[1], pen + glyph.mask.shape[1])
            if end > pen:
                mask[:rows, pen:end] |= glyph.mask[:rows, : end - pen]
            pen += glyph.advance
        return _frozen(mask)


if TYPE_CHECKING:
    _conforms: Renderer[GladiusState] = GladiusRenderer(Font.builtin("4x6"))
