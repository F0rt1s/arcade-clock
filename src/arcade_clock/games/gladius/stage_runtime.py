"""Bounded deterministic stage-phase hazards for Gladius worlds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .stages import StageDefinition


MAX_STAGE_HAZARDS = 32
HazardKind = Literal[
    "break_block",
    "void_ambush",
    "moai_ring",
    "ember",
    "spiked_pod",
    "spiked_pod_breakable",
    "tentacle_arm",
    "tentacle_spray",
    "tissue_cell",
    "amoeba",
    "gate",
    "wall_turret",
]
HazardColorRole = Literal["material", "accent", "core", "hit"]


@dataclass(slots=True)
class _StageHazard:
    index: int
    active: bool = False
    kind: HazardKind = "break_block"
    x: float = 0.0
    y: float = 0.0
    phase: int = 0
    hp: int = 0
    color_role: HazardColorRole = "material"
    base_x: float = 0.0
    base_y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    appear_s: float = 0.0
    duration_s: float = 0.0
    cue_index: int = 0
    group: int = 0
    base_color_role: HazardColorRole = "material"
    hit_flash_ticks: int = 0


@dataclass(frozen=True, slots=True)
class _HazardCue:
    appear_s: float
    duration_s: float
    kind: HazardKind
    x: float
    y: float
    vx: float
    vy: float
    hp: int
    color_role: HazardColorRole
    group: int = 0


_EMPTY_CUES: tuple[_HazardCue, ...] = ()
_STONEHENGE_CUES = (
    _HazardCue(8.5, 6.5, "break_block", 68.0, 8.0, -12.0, 0.0, 2, "core"),
    _HazardCue(9.5, 4.0, "void_ambush", 68.0, 31.0, -18.0, 0.0, -1, "accent"),
    _HazardCue(14.0, 6.5, "break_block", 68.0, 34.0, -12.0, 0.0, 2, "core"),
    _HazardCue(15.0, 4.0, "void_ambush", 68.0, 14.0, -18.0, 0.0, -1, "accent"),
    _HazardCue(20.0, 6.5, "break_block", 68.0, 15.0, -12.0, 0.0, 2, "core"),
    _HazardCue(21.0, 4.0, "void_ambush", 68.0, 34.0, -18.0, 0.0, -1, "accent"),
    _HazardCue(26.0, 6.5, "break_block", 68.0, 32.0, -12.0, 0.0, 2, "core"),
    _HazardCue(27.0, 4.0, "void_ambush", 68.0, 12.0, -18.0, 0.0, -1, "accent"),
    _HazardCue(32.0, 6.5, "break_block", 68.0, 9.0, -12.0, 0.0, 2, "core"),
    _HazardCue(33.0, 4.0, "void_ambush", 68.0, 30.0, -18.0, 0.0, -1, "accent"),
)
_MOAI_CUES = (
    _HazardCue(8.5, 4.5, "moai_ring", 64.0, 14.0, -16.0, 0.0, 1, "accent"),
    _HazardCue(9.5, 4.5, "moai_ring", 64.0, 30.0, -16.0, 0.0, 1, "accent"),
    _HazardCue(13.5, 4.5, "moai_ring", 64.0, 30.0, -16.0, 0.0, 1, "accent"),
    _HazardCue(14.5, 4.5, "moai_ring", 64.0, 14.0, -16.0, 0.0, 1, "accent"),
    _HazardCue(18.5, 4.5, "moai_ring", 64.0, 14.0, -16.0, 0.0, 1, "accent"),
    _HazardCue(19.5, 4.5, "moai_ring", 64.0, 30.0, -16.0, 0.0, 1, "accent"),
    _HazardCue(23.5, 4.5, "moai_ring", 64.0, 30.0, -16.0, 0.0, 1, "accent"),
    _HazardCue(24.5, 4.5, "moai_ring", 64.0, 14.0, -16.0, 0.0, 1, "accent"),
    _HazardCue(28.5, 4.5, "moai_ring", 64.0, 14.0, -16.0, 0.0, 1, "accent"),
    _HazardCue(29.5, 4.5, "moai_ring", 64.0, 30.0, -16.0, 0.0, 1, "accent"),
    _HazardCue(33.5, 4.5, "moai_ring", 64.0, 30.0, -16.0, 0.0, 1, "accent"),
    _HazardCue(34.5, 4.5, "moai_ring", 64.0, 14.0, -16.0, 0.0, 1, "accent"),
)
_REVERSE_VOLCANO_CUES = (
    _HazardCue(9.0, 7.0, "spiked_pod", 68.0, 10.0, -10.0, 0.0, -1, "material"),
    _HazardCue(10.0, 7.0, "spiked_pod_breakable", 68.0, 34.0, -10.0, 0.0, 2, "accent"),
    _HazardCue(10.5, 3.5, "ember", 50.0, 0.0, -2.0, 12.0, -1, "core"),
    _HazardCue(15.5, 3.5, "ember", 38.0, 0.0, 2.0, 13.0, -1, "core"),
    _HazardCue(16.0, 7.0, "spiked_pod", 68.0, 33.0, -10.0, 0.0, -1, "material"),
    _HazardCue(17.0, 7.0, "spiked_pod_breakable", 68.0, 12.0, -10.0, 0.0, 2, "accent"),
    _HazardCue(21.5, 3.5, "ember", 56.0, 0.0, -1.0, 14.0, -1, "core"),
    _HazardCue(23.0, 7.0, "spiked_pod", 68.0, 9.0, -10.0, 0.0, -1, "material"),
    _HazardCue(24.0, 7.0, "spiked_pod_breakable", 68.0, 34.0, -10.0, 0.0, 2, "accent"),
    _HazardCue(27.5, 3.5, "ember", 42.0, 0.0, 1.0, 13.0, -1, "core"),
    _HazardCue(30.0, 7.0, "spiked_pod", 68.0, 32.0, -10.0, 0.0, -1, "material"),
    _HazardCue(31.0, 7.0, "spiked_pod_breakable", 68.0, 11.0, -10.0, 0.0, 2, "accent"),
    _HazardCue(33.5, 3.5, "ember", 54.0, 0.0, -2.0, 14.0, -1, "core"),
    _HazardCue(36.5, 3.0, "ember", 34.0, 0.0, 2.0, 13.0, -1, "core"),
)
_TENTACLE_CUES = (
    _HazardCue(9.0, 5.0, "tentacle_arm", 52.0, 0.0, -2.0, 0.0, -1, "material"),
    _HazardCue(9.0, 5.0, "tentacle_arm", 52.0, 42.0, -2.0, 0.0, -1, "material"),
    _HazardCue(10.5, 3.0, "tentacle_spray", 60.0, 12.0, -18.0, 0.0, 1, "accent"),
    _HazardCue(10.9, 3.0, "tentacle_spray", 60.0, 36.0, -18.0, 0.0, 1, "accent"),
    _HazardCue(17.0, 5.0, "tentacle_arm", 52.0, 42.0, -2.0, 0.0, -1, "material"),
    _HazardCue(17.0, 5.0, "tentacle_arm", 52.0, 0.0, -2.0, 0.0, -1, "material"),
    _HazardCue(18.5, 3.0, "tentacle_spray", 60.0, 35.0, -18.0, 0.0, 1, "accent"),
    _HazardCue(18.9, 3.0, "tentacle_spray", 60.0, 11.0, -18.0, 0.0, 1, "accent"),
    _HazardCue(25.0, 5.0, "tentacle_arm", 52.0, 0.0, -2.0, 0.0, -1, "material"),
    _HazardCue(25.0, 5.0, "tentacle_arm", 52.0, 42.0, -2.0, 0.0, -1, "material"),
    _HazardCue(26.5, 3.0, "tentacle_spray", 60.0, 13.0, -18.0, 0.0, 1, "accent"),
    _HazardCue(26.9, 3.0, "tentacle_spray", 60.0, 36.0, -18.0, 0.0, 1, "accent"),
    _HazardCue(33.0, 5.0, "tentacle_arm", 52.0, 42.0, -2.0, 0.0, -1, "material"),
    _HazardCue(33.0, 5.0, "tentacle_arm", 52.0, 0.0, -2.0, 0.0, -1, "material"),
    _HazardCue(34.5, 3.0, "tentacle_spray", 60.0, 35.0, -18.0, 0.0, 1, "accent"),
    _HazardCue(34.9, 3.0, "tentacle_spray", 60.0, 12.0, -18.0, 0.0, 1, "accent"),
)
_CELL_CUES = (
    _HazardCue(9.0, 9.0, "tissue_cell", 68.0, 9.0, -8.0, 0.0, 2, "material", 1),
    _HazardCue(9.0, 9.0, "tissue_cell", 68.0, 35.0, -8.0, 0.0, 2, "material", 1),
    _HazardCue(10.0, 7.0, "amoeba", 62.0, 22.0, -8.0, 0.0, 1, "accent", 1),
    _HazardCue(17.0, 9.0, "tissue_cell", 68.0, 34.0, -8.0, 0.0, 2, "material", 2),
    _HazardCue(17.0, 9.0, "tissue_cell", 68.0, 10.0, -8.0, 0.0, 2, "material", 2),
    _HazardCue(18.0, 7.0, "amoeba", 62.0, 22.0, -8.0, 0.0, 1, "accent", 2),
    _HazardCue(25.0, 9.0, "tissue_cell", 68.0, 8.0, -8.0, 0.0, 2, "material", 3),
    _HazardCue(25.0, 9.0, "tissue_cell", 68.0, 35.0, -8.0, 0.0, 2, "material", 3),
    _HazardCue(26.0, 7.0, "amoeba", 62.0, 22.0, -8.0, 0.0, 1, "accent", 3),
    _HazardCue(33.0, 7.0, "tissue_cell", 68.0, 34.0, -8.0, 0.0, 2, "material", 4),
    _HazardCue(33.0, 7.0, "tissue_cell", 68.0, 9.0, -8.0, 0.0, 2, "material", 4),
    _HazardCue(34.0, 6.0, "amoeba", 62.0, 22.0, -8.0, 0.0, 1, "accent", 4),
)
_FORTRESS_CUES = (
    _HazardCue(9.0, 6.0, "wall_turret", 68.0, 8.0, -12.0, 0.0, 2, "accent"),
    _HazardCue(10.0, 6.0, "wall_turret", 68.0, 36.0, -12.0, 0.0, 2, "accent"),
    _HazardCue(18.0, 6.5, "gate", 68.0, -10.0, -12.0, 0.0, -1, "material", 1),
    _HazardCue(18.0, 6.5, "gate", 68.0, 49.0, -12.0, 0.0, -1, "material", 1),
    _HazardCue(19.0, 6.0, "wall_turret", 68.0, 8.0, -12.0, 0.0, 2, "accent"),
    _HazardCue(19.0, 6.0, "wall_turret", 68.0, 36.0, -12.0, 0.0, 2, "accent"),
    _HazardCue(27.0, 6.0, "wall_turret", 68.0, 9.0, -12.0, 0.0, 2, "accent"),
    _HazardCue(28.0, 6.0, "wall_turret", 68.0, 35.0, -12.0, 0.0, 2, "accent"),
    _HazardCue(34.0, 6.0, "wall_turret", 68.0, 8.0, -12.0, 0.0, 2, "accent"),
    _HazardCue(35.0, 5.0, "wall_turret", 68.0, 36.0, -12.0, 0.0, 2, "accent"),
)


def _cues_for(stage: StageDefinition) -> tuple[_HazardCue, ...]:
    if stage.id == "stonehenge":
        return _STONEHENGE_CUES
    if stage.id == "moai":
        return _MOAI_CUES
    if stage.id == "reverse_volcano":
        return _REVERSE_VOLCANO_CUES
    if stage.id == "tentacle":
        return _TENTACLE_CUES
    if stage.id == "cell":
        return _CELL_CUES
    if stage.id == "fortress":
        return _FORTRESS_CUES
    return _EMPTY_CUES


def hazard_width(kind: HazardKind) -> float:
    if kind == "break_block":
        return 9.0
    if kind == "void_ambush":
        return 3.0
    if kind == "moai_ring" or kind == "amoeba" or kind == "wall_turret":
        return 5.0
    if kind == "ember":
        return 3.0
    if kind == "spiked_pod" or kind == "spiked_pod_breakable":
        return 12.0
    if kind == "tentacle_arm":
        return 11.0
    if kind == "tentacle_spray":
        return 3.0
    if kind == "tissue_cell":
        return 9.0
    return 12.0


def hazard_height(kind: HazardKind) -> float:
    if kind == "break_block" or kind == "spiked_pod" or kind == "spiked_pod_breakable":
        return 6.0
    if kind == "void_ambush":
        return 3.0
    if kind == "moai_ring" or kind == "amoeba" or kind == "wall_turret":
        return 5.0
    if kind == "ember":
        return 3.0
    if kind == "tentacle_arm":
        return 7.0
    if kind == "tentacle_spray":
        return 1.0
    if kind == "tissue_cell":
        return 5.0
    return 10.0


class StageHazardView:
    """Read-only cached view over one preallocated hazard record."""

    __slots__ = ("_record",)

    def __init__(self, record: _StageHazard) -> None:
        self._record = record

    @property
    def kind(self) -> HazardKind:
        return self._record.kind

    @property
    def x(self) -> float:
        return self._record.x

    @property
    def y(self) -> float:
        return self._record.y

    @property
    def phase(self) -> int:
        return self._record.phase

    @property
    def hp(self) -> int:
        return self._record.hp

    @property
    def color_role(self) -> HazardColorRole:
        return self._record.color_role


class StageHazardPool:
    """One fixed-capacity pool shared by every stage hazard family."""

    def __init__(self, stage: StageDefinition, seed: int) -> None:
        self._stage = stage
        self._seed = seed
        self._records = [
            _StageHazard(index) for index in range(MAX_STAGE_HAZARDS)
        ]
        self._views = tuple(StageHazardView(record) for record in self._records)
        self._view_buckets = tuple(
            self._views[:count] for count in range(MAX_STAGE_HAZARDS + 1)
        )
        self._active_count = 0
        self._visible_views = self._view_buckets[0]
        self._cues = _cues_for(stage)
        self._next_cue_index = 0
        self._elapsed_s = 0.0

    @property
    def views(self) -> tuple[StageHazardView, ...]:
        return self._visible_views

    def reset(self, stage: StageDefinition | None = None) -> None:
        if stage is not None:
            self._stage = stage
            self._cues = _cues_for(stage)
        index = 0
        while index < self._active_count:
            self._reset_record(self._records[index])
            index += 1
        self._active_count = 0
        self._visible_views = self._view_buckets[0]
        self._next_cue_index = 0
        self._elapsed_s = 0.0

    def reconstruct(self, elapsed_s: float) -> None:
        self.reset()
        tick = 0
        full_ticks = int(elapsed_s * 30.0 + 1e-9)
        while tick < full_ticks:
            next_elapsed_s = (tick + 1) / 30.0
            self.advance(next_elapsed_s, 1.0 / 30.0)
            tick += 1
        reconstructed_s = full_ticks / 30.0
        if reconstructed_s + 1e-9 < elapsed_s:
            self.advance(elapsed_s, elapsed_s - reconstructed_s)

    def advance(self, elapsed_s: float, dt: float) -> None:
        grid_elapsed_s = round(elapsed_s * 30.0) / 30.0
        if abs(grid_elapsed_s - elapsed_s) <= 1e-8:
            elapsed_s = grid_elapsed_s
        if elapsed_s < 8.0 or elapsed_s >= 40.0:
            self.reset()
            self._elapsed_s = elapsed_s
            return
        if elapsed_s + 1e-9 < self._elapsed_s:
            self.reset()
        self._elapsed_s = elapsed_s

        while self._next_cue_index < len(self._cues):
            cue = self._cues[self._next_cue_index]
            if cue.appear_s > elapsed_s + 1e-9:
                break
            self._activate(cue, self._next_cue_index)
            self._next_cue_index += 1

        index = 0
        while index < self._active_count:
            record = self._records[index]
            if record.hit_flash_ticks > 0:
                record.hit_flash_ticks -= 1
                if record.hit_flash_ticks == 0:
                    if record.hp == 0:
                        self._retire(index)
                        continue
                    record.color_role = record.base_color_role
            age_s = max(0.0, elapsed_s - record.appear_s)
            record.x = record.base_x + record.vx * age_s
            record.y = record.base_y + record.vy * age_s
            record.phase = (int(age_s * 6.0) + self._seed + record.cue_index) & 3
            if record.kind == "tentacle_arm":
                if record.base_y < 20.0:
                    record.y = record.base_y + record.phase
                else:
                    record.y = record.base_y - record.phase
            elif record.kind == "gate":
                closure = min(16, int(age_s * 4.0))
                record.phase = closure
                if record.base_y < 0.0:
                    record.y = record.base_y + closure
                else:
                    record.y = record.base_y - closure
            if (
                age_s >= record.duration_s
                or record.x + hazard_width(record.kind) < 0.0
                or record.kind != "gate"
                and (
                    record.y + hazard_height(record.kind) < 0.0
                    or record.y >= 49.0
                )
            ):
                self._retire(index)
                continue
            index += 1

    def collides(self, x: float, y: float, width: float, height: float) -> bool:
        index = 0
        while index < self._active_count:
            record = self._records[index]
            if record.hp != 0 and self._overlaps(
                x,
                y,
                width,
                height,
                record.x,
                record.y,
                hazard_width(record.kind),
                hazard_height(record.kind),
            ):
                return True
            index += 1
        return False

    def projectile_hit(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        damage: int = 1,
    ) -> bool:
        if damage != 1:
            raise ValueError(f"stage hazards take fixed one-point damage, got {damage}")
        index = 0
        while index < self._active_count:
            record = self._records[index]
            if record.hp != 0 and self._overlaps(
                x,
                y,
                width,
                height,
                record.x,
                record.y,
                hazard_width(record.kind),
                hazard_height(record.kind),
            ):
                if record.hp > 0:
                    record.hp = max(0, record.hp - 1)
                if record.kind == "amoeba" and record.hp == 0:
                    group = record.group
                    self._retire(index)
                    self._clear_tissue_group(group)
                    return True
                record.color_role = "hit"
                record.hit_flash_ticks = 1
                return True
            index += 1
        return False

    def _clear_tissue_group(self, group: int) -> None:
        index = 0
        while index < self._active_count:
            record = self._records[index]
            if record.kind == "tissue_cell" and record.group == group:
                self._retire(index)
                continue
            index += 1

    def _activate(self, cue: _HazardCue, cue_index: int) -> None:
        if self._active_count >= MAX_STAGE_HAZARDS:
            return
        record = self._records[self._active_count]
        record.active = True
        record.kind = cue.kind
        record.x = cue.x
        record.y = cue.y
        record.phase = (self._seed + cue_index) & 3
        record.hp = cue.hp
        record.color_role = cue.color_role
        record.base_x = cue.x
        record.base_y = cue.y
        record.vx = cue.vx
        record.vy = cue.vy
        record.appear_s = cue.appear_s
        record.duration_s = cue.duration_s
        record.cue_index = cue_index
        record.group = cue.group
        record.base_color_role = cue.color_role
        record.hit_flash_ticks = 0
        self._active_count += 1
        self._visible_views = self._view_buckets[self._active_count]

    def _retire(self, index: int) -> None:
        last_index = self._active_count - 1
        removed = self._records[index]
        if index != last_index:
            self._copy_record(removed, self._records[last_index])
        self._reset_record(self._records[last_index])
        self._active_count = last_index
        self._visible_views = self._view_buckets[last_index]

    @staticmethod
    def _copy_record(target: _StageHazard, source: _StageHazard) -> None:
        target.active = source.active
        target.kind = source.kind
        target.x = source.x
        target.y = source.y
        target.phase = source.phase
        target.hp = source.hp
        target.color_role = source.color_role
        target.base_x = source.base_x
        target.base_y = source.base_y
        target.vx = source.vx
        target.vy = source.vy
        target.appear_s = source.appear_s
        target.duration_s = source.duration_s
        target.cue_index = source.cue_index
        target.group = source.group
        target.base_color_role = source.base_color_role
        target.hit_flash_ticks = source.hit_flash_ticks

    @staticmethod
    def _reset_record(record: _StageHazard) -> None:
        record.active = False
        record.kind = "break_block"
        record.x = 0.0
        record.y = 0.0
        record.phase = 0
        record.hp = 0
        record.color_role = "material"
        record.base_x = 0.0
        record.base_y = 0.0
        record.vx = 0.0
        record.vy = 0.0
        record.appear_s = 0.0
        record.duration_s = 0.0
        record.cue_index = 0
        record.group = 0
        record.base_color_role = "material"
        record.hit_flash_ticks = 0

    @staticmethod
    def _overlaps(
        left_x: float,
        left_y: float,
        left_width: float,
        left_height: float,
        right_x: float,
        right_y: float,
        right_width: float,
        right_height: float,
    ) -> bool:
        return (
            left_x < right_x + right_width
            and left_x + left_width > right_x
            and left_y < right_y + right_height
            and left_y + left_height > right_y
        )
