"""Immutable authored profiles for the six non-Volcano Gladius worlds."""

from .stages import (
    BossAttackCue,
    BossProfile,
    CarrierCue,
    FormationCue,
    FormationPath,
    PowerPlan,
    RenderTheme,
    StageDefinition,
    _profile,
)


def _formations(
    seconds: tuple[float, ...],
    ys: tuple[int, ...],
    counts: tuple[int, ...],
    paths: tuple[FormationPath, ...],
) -> tuple[FormationCue, ...]:
    return tuple(
        FormationCue(second, y, count, 8, path)
        for second, y, count, path in zip(seconds, ys, counts, paths)
    )


def _carriers(ys: tuple[int, ...]) -> tuple[CarrierCue, ...]:
    return tuple(
        CarrierCue(1.0 + 1.55 * index, y) for index, y in enumerate(ys)
    )


def _boss(
    boss_id: str,
    visual_key: str,
    *,
    hit_y: float,
    hit_height: float,
    amplitude: float,
    period_s: float,
    cue_lanes: tuple[tuple[int, ...], ...],
) -> BossProfile:
    return BossProfile(
        id=boss_id,
        barrier_hp=18,
        core_hp=9,
        hit_x=42.0,
        hit_y=hit_y,
        hit_height=hit_height,
        patrol_amplitude=amplitude,
        patrol_period_s=period_s,
        entry_s=2.0,
        attack_cues=tuple(
            BossAttackCue(second, lanes)
            for second, lanes in zip((43.0, 46.0, 49.0, 52.0), cue_lanes)
        ),
        visual_key=visual_key,
    )


STONEHENGE = StageDefinition(
    id="stonehenge",
    name="Stonehenge",
    terrain_top=_profile((3, 3, 6, 6, 14, 14, 7, 5, 4, 5, 12, 12, 6, 4, 3, 3, 3)),
    terrain_bottom=_profile((48, 48, 45, 45, 38, 38, 46, 49, 50, 49, 40, 40, 46, 49, 50, 50, 48)),
    formations=_formations(
        (3, 7, 12, 17, 23, 29, 35),
        (14, 32, 19, 29, 12, 34, 21),
        (4, 5, 4, 5, 4, 5, 4),
        ("row", "vee", "sine", "row", "vee", "sine", "row"),
    ),
    carriers=_carriers(
        (
            14, 20, 31, 22, 14, 30, 18, 33, 24, 14, 28,
            19, 34, 21, 14, 29, 18, 32, 23, 15, 27, 20,
        )
    ),
    power_plan=PowerPlan(
        targets=("speed", "double", "option", "option", "shield"),
        required_target_count=4,
    ),
    boss=_boss("shard_halo", "shard_halo", hit_y=21.0, hit_height=20.0, amplitude=4.0, period_s=6.0, cue_lanes=((13, 35), (18, 30), (11, 37), (20, 28))),
    render_theme=RenderTheme((156, 166, 174), (236, 76, 202), (148, 214, 255), (15, 18, 28), (236, 76, 202), "stonehenge"),
)

MOAI = StageDefinition(
    id="moai",
    name="Moai",
    terrain_top=_profile((4, 4, 8, 13, 15, 8, 5, 4, 7, 12, 16, 11, 5, 4, 8, 10, 4)),
    terrain_bottom=_profile((49, 49, 44, 39, 39, 44, 48, 50, 47, 41, 40, 40, 48, 50, 45, 42, 49)),
    formations=_formations(
        (2, 8, 13, 18, 24, 30, 35),
        (13, 31, 19, 28, 11, 34, 22),
        (4, 4, 5, 4, 5, 4, 5),
        ("sine", "row", "vee", "sine", "row", "vee", "sine"),
    ),
    carriers=_carriers(
        (
            16, 27, 18, 34, 16, 30, 22, 16, 33, 19, 28,
            16, 35, 20, 16, 29, 17, 32, 24, 18, 31, 21,
        )
    ),
    power_plan=PowerPlan(
        targets=("speed", "double", "option", "option", "shield"),
        required_target_count=4,
    ),
    boss=_boss("sentinel_halo", "sentinel_halo", hit_y=21.0, hit_height=21.0, amplitude=5.0, period_s=5.5, cue_lanes=((12, 35), (19, 29), (10, 38), (17, 32))),
    render_theme=RenderTheme((104, 132, 116), (230, 166, 60), (246, 196, 88), (16, 28, 26), (230, 166, 60), "moai"),
)

REVERSE_VOLCANO = StageDefinition(
    id="reverse_volcano",
    name="Reverse Volcano",
    terrain_top=_profile((6, 10, 16, 22, 18, 14, 25, 20, 12, 17, 24, 19, 12, 18, 23, 14, 7)),
    terrain_bottom=_profile((49, 47, 43, 46, 44, 41, 49, 46, 42, 45, 50, 46, 42, 45, 49, 46, 49)),
    formations=_formations(
        (3, 6, 11, 16, 22, 27, 33),
        (14, 31, 20, 29, 12, 34, 22),
        (4, 5, 4, 5, 4, 5, 4),
        ("vee", "sine", "row", "vee", "sine", "row", "vee"),
    ),
    carriers=_carriers(
        (
            25, 25, 30, 25, 34, 25, 25, 31, 25, 35, 25,
            25, 29, 25, 33, 25, 25, 32, 27, 36, 26, 30,
        )
    ),
    power_plan=PowerPlan(
        targets=("speed", "missile", "laser", "option", "option", "shield"),
        required_target_count=5,
    ),
    boss=_boss("inversion_halo", "inversion_halo", hit_y=20.0, hit_height=20.0, amplitude=7.0, period_s=4.5, cue_lanes=((11, 36), (19, 29), (9, 39), (17, 32))),
    render_theme=RenderTheme((122, 42, 36), (240, 102, 35), (255, 218, 82), (30, 10, 16), (240, 102, 35), "reverse_volcano"),
)

TENTACLE = StageDefinition(
    id="tentacle",
    name="Tentacle",
    terrain_top=_profile((3, 3, 4, 5, 3, 3, 6, 3, 3, 5, 3, 3, 4, 6, 3, 3, 3)),
    terrain_bottom=_profile((50, 50, 49, 48, 50, 50, 47, 50, 50, 48, 50, 50, 49, 47, 50, 50, 50)),
    formations=_formations(
        (4, 9, 14, 20, 26, 32, 36),
        (15, 20, 20, 27, 12, 34, 22),
        (3, 4, 3, 4, 3, 4, 3),
        ("sine", "vee", "sine", "vee", "sine", "vee", "sine"),
    ),
    carriers=_carriers(
        (
            13, 28, 18, 33, 11, 30, 21, 35, 16, 26, 12,
            32, 20, 34, 15, 29, 19, 31, 23, 14, 27, 17,
        )
    ),
    power_plan=PowerPlan(
        targets=("speed", "double", "option", "option", "shield"),
        required_target_count=4,
    ),
    boss=_boss("tendril_halo", "tendril_halo", hit_y=21.0, hit_height=22.0, amplitude=5.0, period_s=3.8, cue_lanes=((14, 34), (19, 29), (12, 36), (17, 31))),
    render_theme=RenderTheme((182, 44, 120), (238, 86, 52), (255, 244, 220), (25, 8, 26), (238, 86, 52), "tentacle"),
)

CELL = StageDefinition(
    id="cell",
    name="Cell",
    terrain_top=_profile((5, 9, 6, 14, 8, 5, 12, 7, 5, 13, 8, 6, 15, 9, 5, 11, 5)),
    terrain_bottom=_profile((48, 44, 47, 39, 45, 48, 41, 46, 49, 40, 45, 48, 39, 43, 48, 42, 48)),
    formations=_formations(
        (3, 7, 12, 17, 22, 28, 34),
        (14, 32, 18, 28, 11, 34, 21),
        (4, 5, 4, 5, 4, 5, 4),
        ("row", "sine", "vee", "row", "sine", "vee", "row"),
    ),
    carriers=_carriers(
        (
            15, 29, 19, 34, 15, 31, 22, 15, 33, 18, 28,
            15, 35, 21, 15, 30, 17, 32, 24, 16, 27, 20,
        )
    ),
    power_plan=PowerPlan(
        targets=("speed", "missile", "laser", "option", "option", "shield"),
        required_target_count=5,
    ),
    boss=_boss("nucleus", "nucleus", hit_y=21.0, hit_height=20.0, amplitude=4.5, period_s=5.2, cue_lanes=((13, 35), (20, 28), (11, 37), (18, 31))),
    render_theme=RenderTheme((82, 90, 170), (214, 58, 78), (218, 246, 255), (12, 14, 38), (214, 58, 78), "cell"),
)

FORTRESS = StageDefinition(
    id="fortress",
    name="Fortress",
    terrain_top=_profile((8, 8, 11, 11, 14, 14, 10, 10, 13, 13, 9, 9, 12, 12, 8, 8, 8)),
    terrain_bottom=_profile((45, 45, 42, 42, 39, 39, 44, 44, 40, 40, 46, 46, 41, 41, 45, 45, 45)),
    formations=_formations(
        (3, 8, 13, 18, 23, 29, 35),
        (15, 30, 20, 28, 13, 33, 21),
        (4, 4, 5, 4, 5, 4, 5),
        ("row", "vee", "row", "vee", "row", "vee", "row"),
    ),
    carriers=_carriers(
        (
            14, 27, 19, 32, 14, 30, 22, 34, 16, 25, 14,
            31, 20, 33, 15, 28, 18, 35, 23, 17, 29, 21,
        )
    ),
    power_plan=PowerPlan(
        targets=("speed", "missile", "laser", "option", "option", "shield"),
        required_target_count=5,
    ),
    boss=_boss("command_reactor", "command_reactor", hit_y=21.0, hit_height=19.0, amplitude=3.0, period_s=6.0, cue_lanes=((15, 33), (20, 28), (13, 35), (18, 30))),
    render_theme=RenderTheme((102, 116, 126), (194, 58, 56), (110, 190, 255), (14, 18, 24), (194, 58, 56), "fortress"),
)
