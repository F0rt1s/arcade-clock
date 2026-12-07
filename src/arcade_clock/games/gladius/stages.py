from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping, cast

import numpy as np
import numpy.typing as npt


StageId = Literal[
    "volcano",
    "stonehenge",
    "moai",
    "reverse_volcano",
    "tentacle",
    "cell",
    "fortress",
]
PowerTarget = Literal["speed", "missile", "double", "laser", "option", "shield"]
FormationPath = Literal["row", "sine", "vee"]


@dataclass(frozen=True)
class FormationCue:
    appear_s: float
    y: int
    count: int
    spacing: int
    path: FormationPath


@dataclass(frozen=True)
class CarrierCue:
    appear_s: float
    y: int


@dataclass(frozen=True)
class PowerPlan:
    """Ordered legal meter activations for one world's minute."""

    targets: tuple[PowerTarget, ...]
    required_target_count: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.required_target_count, bool)
            or not isinstance(self.required_target_count, int)
            or not 1 <= self.required_target_count <= len(self.targets)
        ):
            raise ValueError(
                "required target count must be between 1 and target count"
            )


@dataclass(frozen=True)
class BossAttackCue:
    """A fixed boss attack with explicit playable lanes."""

    appear_s: float
    lanes: tuple[float, ...]


@dataclass(frozen=True)
class BossProfile:
    """Immutable common-combat parameters for a world finale."""

    id: str
    barrier_hp: int
    core_hp: int
    hit_x: float
    hit_y: float
    hit_height: float
    patrol_amplitude: float
    patrol_period_s: float
    entry_s: float
    attack_cues: tuple[BossAttackCue, ...]
    visual_key: str


@dataclass(frozen=True)
class RenderTheme:
    """Code-native palette roles and the visual-family lookup key."""

    material_rgb: tuple[int, int, int]
    accent_rgb: tuple[int, int, int]
    core_rgb: tuple[int, int, int]
    background_rgb: tuple[int, int, int]
    beam_rgb: tuple[int, int, int]
    visual_key: str


@dataclass(frozen=True)
class StageDefinition:
    id: StageId
    name: str
    terrain_top: npt.NDArray[np.int16]
    terrain_bottom: npt.NDArray[np.int16]
    formations: tuple[FormationCue, ...]
    carriers: tuple[CarrierCue, ...]
    power_plan: PowerPlan
    boss: BossProfile
    render_theme: RenderTheme


_TOP = (2, 4, 6, 5, 8, 10, 7, 12, 9, 5, 6, 10, 8, 4, 6, 2, 2)
_BOTTOM = (46, 44, 43, 45, 41, 39, 42, 36, 40, 44, 43, 39, 41, 45, 43, 46, 46)
_CONTROL_X = np.arange(0, 257, 16)
_PATHS: tuple[FormationPath, ...] = (
    "row",
    "sine",
    "vee",
    "row",
    "sine",
    "vee",
    "row",
    "sine",
)


def _profile(control_points: tuple[int, ...]) -> npt.NDArray[np.int16]:
    profile = cast(
        npt.NDArray[np.int16],
        np.rint(np.interp(np.arange(256), _CONTROL_X, control_points)).astype(np.int16),
    )
    profile.flags.writeable = False
    return profile


_TERRAIN_TOP = _profile(_TOP)
_TERRAIN_BOTTOM = _profile(_BOTTOM)

_FORMATIONS = tuple(
    FormationCue(appear_s, y, count, 8, path)
    for appear_s, y, count, path in zip(
        (2, 6, 10, 14, 18, 23, 28, 34),
        (12, 31, 18, 27, 10, 34, 21, 15),
        (4, 5, 4, 5, 6, 4, 5, 6),
        _PATHS,
    )
)
_CARRIERS = tuple(
    CarrierCue(1.0 + 2.0 * i, y)
    for i, y in enumerate((10, 18, 26, 34, 26, 18, 10, 18, 26, 34, 26, 18, 10, 18, 26, 34, 26))
)

_VOLCANO_POWER_PLAN = PowerPlan(
    targets=("speed", "missile", "laser", "option", "option", "shield"),
    required_target_count=5,
)
_VOLCANO_BOSS = BossProfile(
    id="broken_halo",
    barrier_hp=18,
    core_hp=9,
    hit_x=42.0,
    hit_y=20.0,
    hit_height=21.0,
    patrol_amplitude=6.0,
    patrol_period_s=5.0,
    entry_s=2.0,
    attack_cues=(
        BossAttackCue(40.75, (14.0, 26.0)),
        BossAttackCue(43.15, (19.952688207886865, 31.952688207886865)),
        BossAttackCue(45.55, (8.18850103322822, 20.18850103322822)),
        BossAttackCue(47.95, (19.578658915329516, 31.578658915329516)),
        BossAttackCue(50.35, (8.74215991973681, 20.74215991973681)),
        BossAttackCue(52.75, (18.854101966249683, 30.854101966249683)),
    ),
    visual_key="broken_halo",
)
_VOLCANO_THEME = RenderTheme(
    material_rgb=(132, 62, 36),
    accent_rgb=(244, 130, 42),
    core_rgb=(120, 202, 255),
    background_rgb=(20, 12, 18),
    beam_rgb=(255, 64, 96),
    visual_key="volcano",
)

VOLCANO = StageDefinition(
    id="volcano",
    name="Volcano",
    terrain_top=_TERRAIN_TOP,
    terrain_bottom=_TERRAIN_BOTTOM,
    formations=_FORMATIONS,
    carriers=_CARRIERS,
    power_plan=_VOLCANO_POWER_PLAN,
    boss=_VOLCANO_BOSS,
    render_theme=_VOLCANO_THEME,
)


# Concrete non-Volcano content imports only after every shared type above exists.
from .worlds import CELL, FORTRESS, MOAI, REVERSE_VOLCANO, STONEHENGE, TENTACLE


ALL_STAGES: tuple[StageDefinition, ...] = (
    VOLCANO,
    STONEHENGE,
    MOAI,
    REVERSE_VOLCANO,
    TENTACLE,
    CELL,
    FORTRESS,
)
STAGE_BY_ID: Mapping[StageId, StageDefinition] = MappingProxyType(
    {stage.id: stage for stage in ALL_STAGES}
)


def stage_for_display(hour: int, minute: int) -> StageDefinition:
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        raise ValueError("display time must be a valid 24-hour HH:MM")
    return ALL_STAGES[(hour * 60 + minute) % len(ALL_STAGES)]


def terrain_top(world_x: int) -> int:
    return int(VOLCANO.terrain_top[world_x % 256])


def terrain_bottom(world_x: int) -> int:
    return int(VOLCANO.terrain_bottom[world_x % 256])
