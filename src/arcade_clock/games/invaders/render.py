"""Original Neon Fleet pixel art for the 64×64 Pixel Invasion face."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas, Color
from arcade_clock.games.invaders.sim import (
    SAUCER_PARTICLE_COLORS,
    InvadersState,
    Rank,
    Theme,
)

if TYPE_CHECKING:
    from arcade_clock.games.contract import Renderer

BLACK: Color = (0, 0, 0)
HUD_LABEL_COLOR: Color = (146, 92, 214)
TIME_COLOR: Color = (72, 226, 255)
POINTS_COLOR: Color = (255, 176, 0)
DIVIDER_COLOR: Color = (20, 70, 78)
ALIEN_COLORS: dict[Rank, Color] = {
    "scout": (174, 86, 255),
    "striker": (255, 105, 48),
    "brute": (160, 244, 65),
}
PLAYER_COLOR: Color = (52, 239, 255)
PLAYER_DIM_COLOR: Color = (22, 112, 126)
BUNKER_COLOR: Color = (35, 181, 151)
SAUCER_COLOR: Color = (255, 55, 186)
PLAYER_SHOT_COLOR: Color = (242, 247, 255)
ENEMY_SHOT_COLOR: Color = (255, 72, 92)
EXPLOSION_COLOR: Color = (255, 216, 72)


class ThemePalette(NamedTuple):
    aliens: dict[Rank, Color]
    bunker: Color
    saucer: Color
    player_shot: Color
    enemy_shot: Color
    explosion: Color


THEME_PALETTES: dict[Theme, ThemePalette] = {
    "classic_patrol": ThemePalette(
        ALIEN_COLORS,
        BUNKER_COLOR,
        SAUCER_COLOR,
        PLAYER_SHOT_COLOR,
        ENEMY_SHOT_COLOR,
        EXPLOSION_COLOR,
    ),
    "bio_swarm": ThemePalette(
        {
            "scout": (105, 255, 92),
            "striker": (247, 225, 64),
            "brute": (255, 116, 54),
        },
        (42, 196, 112),
        (255, 68, 185),
        (235, 255, 220),
        (255, 72, 101),
        (255, 245, 92),
    ),
    "mech_armada": ThemePalette(
        {
            "scout": (76, 154, 255),
            "striker": (255, 70, 82),
            "brute": (194, 222, 235),
        },
        (65, 116, 166),
        (255, 184, 62),
        (222, 242, 255),
        (255, 62, 67),
        (255, 213, 86),
    ),
    "void_phantoms": ThemePalette(
        {
            "scout": (184, 92, 255),
            "striker": (61, 224, 211),
            "brute": (161, 220, 255),
        },
        (88, 74, 171),
        (255, 70, 218),
        (205, 250, 255),
        (222, 86, 255),
        (116, 248, 255),
    ),
}

APPROVED_NEON_PALETTE: set[Color] = {
    BLACK,
    HUD_LABEL_COLOR,
    TIME_COLOR,
    POINTS_COLOR,
    DIVIDER_COLOR,
    *ALIEN_COLORS.values(),
    PLAYER_COLOR,
    PLAYER_DIM_COLOR,
    BUNKER_COLOR,
    SAUCER_COLOR,
    PLAYER_SHOT_COLOR,
    ENEMY_SHOT_COLOR,
    EXPLOSION_COLOR,
    *SAUCER_PARTICLE_COLORS,
}


def _mask(*rows: str) -> np.ndarray:
    mask = np.array([[pixel == "#" for pixel in row] for row in rows], dtype=bool)
    mask.setflags(write=False)
    return mask


class _FleetSprites(NamedTuple):
    aliens: dict[Rank, tuple[np.ndarray, np.ndarray]]
    saucer: tuple[np.ndarray, np.ndarray]


class _Sprites(NamedTuple):
    fleets: dict[Theme, _FleetSprites]
    player: np.ndarray
    player_dim: np.ndarray
    life: np.ndarray
    burst: tuple[np.ndarray, np.ndarray]


@functools.cache
def _sprites() -> _Sprites:
    return _Sprites(
        fleets={
            "classic_patrol": _FleetSprites(
                aliens={
                    "scout": (
                        _mask("#...#", ".###.", "##.##"),
                        _mask(".#.#.", "#####", "#...#"),
                    ),
                    "striker": (
                        _mask("#.#.#", ".###.", "#.#.#"),
                        _mask(".#.#.", "#####", ".#.#."),
                    ),
                    "brute": (
                        _mask(".###.", "#####", "#...#"),
                        _mask("#####", "#.###", ".#.#."),
                    ),
                },
                saucer=(
                    _mask(
                        "...#####...", ".##.#.#.##.", "###########", ".#..#.#..#."
                    ),
                    _mask(
                        "...#####...", ".#.#.#.#.#.", "###########", "..##...##.."
                    ),
                ),
            ),
            "bio_swarm": _FleetSprites(
                aliens={
                    "scout": (
                        _mask(".###.", "#.#.#", ".#.#."),
                        _mask("#.#.#", ".###.", "#...#"),
                    ),
                    "striker": (
                        _mask(".###.", "##.##", "#.#.#"),
                        _mask("##.##", ".###.", ".#.#."),
                    ),
                    "brute": (
                        _mask("##.##", "#####", ".###."),
                        _mask(".###.", "#####", "##.##"),
                    ),
                },
                saucer=(
                    _mask(
                        "...#####...", ".##.###.##.", "###########", "..#.#.#.#.."
                    ),
                    _mask(
                        "..#######..", ".#.#.#.#.#.", "###########", "...#.#.#..."
                    ),
                ),
            ),
            "mech_armada": _FleetSprites(
                aliens={
                    "scout": (
                        _mask("..#..", ".###.", "#.#.#"),
                        _mask(".#.#.", "#####", "..#.."),
                    ),
                    "striker": (
                        _mask("#...#", "#####", ".#.#."),
                        _mask(".#.#.", "#####", "#...#"),
                    ),
                    "brute": (
                        _mask("#####", "##.##", "#...#"),
                        _mask("#####", "#.#.#", ".###."),
                    ),
                },
                saucer=(
                    _mask(
                        "..#######..", "###.#.#.###", ".#########.", "..##...##.."
                    ),
                    _mask(
                        ".#########.", "##..###..##", "###########", ".#.#...#.#."
                    ),
                ),
            ),
            "void_phantoms": _FleetSprites(
                aliens={
                    "scout": (
                        _mask("#....", ".###.", "..#.#"),
                        _mask("....#", ".###.", "#.#.."),
                    ),
                    "striker": (
                        _mask(".##..", "#####", "...##"),
                        _mask("..##.", "#####", "##..."),
                    ),
                    "brute": (
                        _mask("#..##", ".###.", "##..#"),
                        _mask("##..#", ".###.", "#..##"),
                    ),
                },
                saucer=(
                    _mask(
                        "#...###....", ".##.#.#.##.", "###########", "..#.....#.."
                    ),
                    _mask(
                        "....###...#", ".##.#.#.##.", "###########", "..#.....#.."
                    ),
                ),
            ),
        },
        player=_mask("...#...", ".#####.", "##.#.##"),
        player_dim=_mask("...#...", ".#.#.#.", "#.....#"),
        life=_mask(".#.", "###"),
        burst=(
            _mask(".#.", "###", ".#."),
            _mask("#.#", ".#.", "#.#"),
        ),
    )


class InvadersRenderer:
    def __init__(self, font: Font) -> None:
        self._font = font
        self._sprites = _sprites()
        self._boss_bursts = tuple(
            np.repeat(np.repeat(mask, 3, axis=0), 3, axis=1)
            for mask in self._sprites.burst
        )
        self._hud_key: tuple[int, int, int] | None = None
        self._hud = np.zeros((15, 64, 3), dtype=np.uint8)
        self._bunker_masks: dict[frozenset[tuple[int, int]], np.ndarray] = {}

    def draw(self, state: InvadersState, canvas: Canvas) -> None:
        canvas.clear()
        animation = int(state.elapsed_s * 3.0) & 1
        fleet = self._sprites.fleets[state.theme]
        palette = THEME_PALETTES[state.theme]
        for alien in state.aliens():
            canvas.draw_mask(
                fleet.aliens[alien.rank][animation],
                round(alien.x),
                round(alien.y),
                palette.aliens[alien.rank],
            )
        for bunker in state.bunkers():
            canvas.draw_mask(
                self._bunker_mask(bunker.pixels),
                bunker.x,
                bunker.y,
                palette.bunker,
            )
        if state.saucer_x is not None:
            canvas.draw_mask(
                fleet.saucer[animation],
                round(state.saucer_x),
                round(state.saucer_y),
                palette.saucer,
            )
        for shot in state.projectiles():
            color = (
                palette.player_shot if shot.owner == "player" else palette.enemy_shot
            )
            if shot.kind == "laser":
                canvas.fill_rect(round(shot.x), round(shot.y), 1, 4, color)
            elif shot.kind == "bomb":
                canvas.fill_rect(round(shot.x) - 1, round(shot.y), 3, 3, color)
            else:
                canvas.fill_rect(round(shot.x), round(shot.y), 1, 2, color)
        for explosion in state.explosions():
            frame = min(1, int(explosion.age_s * 8.0))
            burst = self._sprites.burst[frame]
            color = palette.explosion
            if explosion.kind == "saucer":
                burst = self._boss_bursts[frame]
                color = SAUCER_PARTICLE_COLORS[min(3, int(explosion.age_s * 9))]
            canvas.draw_mask(
                burst,
                round(explosion.x) - burst.shape[1] // 2,
                round(explosion.y) - burst.shape[0] // 2,
                color,
            )
        for particle in state.particles():
            canvas.fill_rect(
                round(particle.x), round(particle.y), 1, 1, particle.color
            )
        self._draw_player(state, canvas)
        self._draw_lives(state, canvas)
        self._draw_hud(state, canvas)

    def _draw_player(self, state: InvadersState, canvas: Canvas) -> None:
        if state.player_mode != "alive":
            return
        blink = state.invulnerable_s > 0.0 and int(state.invulnerable_s * 10.0) & 1
        sprite = self._sprites.player_dim if blink else self._sprites.player
        color = PLAYER_DIM_COLOR if blink else PLAYER_COLOR
        canvas.draw_mask(
            sprite,
            round(state.player_x) - sprite.shape[1] // 2,
            round(state.player_y) - 2,
            color,
        )

    def _draw_lives(self, state: InvadersState, canvas: Canvas) -> None:
        for index in range(state.lives):
            canvas.draw_mask(self._sprites.life, 1 + index * 4, 61, PLAYER_DIM_COLOR)

    def _draw_hud(self, state: InvadersState, canvas: Canvas) -> None:
        hour = canvas.clock_hour(state.wave_h)
        key = (hour, state.wave_m, state.points)
        if key != self._hud_key:
            layer = Canvas(64, 15)
            layer.draw_text(self._font, 0, 0, HUD_LABEL_COLOR, "WAVE")
            layer.draw_text(
                self._font,
                0,
                7,
                TIME_COLOR,
                f"{hour:02d}:{state.wave_m:02d}",
            )
            layer.draw_text(self._font, 52, 0, HUD_LABEL_COLOR, "PTS")
            layer.draw_text(
                self._font,
                56,
                7,
                POINTS_COLOR,
                f"{state.points:02d}",
            )
            layer.fill_rect(0, 14, 64, 1, DIVIDER_COLOR)
            self._hud = layer.buffer
            self._hud_key = key
        np.copyto(canvas.buffer[:15], self._hud)

    def _bunker_mask(self, pixels: frozenset[tuple[int, int]]) -> np.ndarray:
        cached = self._bunker_masks.get(pixels)
        if cached is not None:
            return cached
        mask = np.zeros((4, 7), dtype=bool)
        for x, y in pixels:
            mask[y, x] = True
        mask.setflags(write=False)
        self._bunker_masks[pixels] = mask
        return mask


if TYPE_CHECKING:
    _conforms: Renderer[InvadersState] = InvadersRenderer(Font.builtin("4x6"))
