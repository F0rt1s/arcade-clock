import math
from dataclasses import dataclass

from arcade_clock.games.gladius.stages import VOLCANO, StageDefinition

MAX_STAGE_SPARKS = 48
STAGE_SPARK_GRAVITY = 28.0
STAGE_SPARK_COLORS = (
    (255, 255, 255),
    (255, 224, 64),
    (255, 128, 24),
    (255, 48, 16),
)
STAGE_SPARK_GROUND_FRAMES = 6
_YELLOW_FRAMES = (6, 7, 8, 9)
_ORANGE_FRAMES = (14, 16, 18, 20)
_X_SPEEDS = (-9.0, -6.0, -3.0, 3.0, 6.0, 9.0, -7.0, 7.0, -4.0, 4.0)
_Y_SPEEDS = (-10.0, -8.0, -12.0, -7.0, -11.0, -9.0, -6.0, -13.0, -5.0, -8.0)
Color = tuple[int, int, int]


@dataclass(slots=True)
class _StageSpark:
    index: int
    active: bool = False
    settled: bool = False
    world_x: float = 0.0
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    flight_frames: int = 0
    ground_frames: int = 0
    cooling_profile: int = 0
    color: Color = STAGE_SPARK_COLORS[0]


class StageSparkView:
    __slots__ = ("_spark",)

    def __init__(self, spark: _StageSpark) -> None:
        self._spark = spark

    @property
    def index(self) -> int:
        return self._spark.index

    @property
    def active(self) -> bool:
        return self._spark.active

    @property
    def settled(self) -> bool:
        return self._spark.settled

    @property
    def world_x(self) -> float:
        return self._spark.world_x

    @property
    def x(self) -> float:
        return self._spark.x

    @property
    def y(self) -> float:
        return self._spark.y

    @property
    def vx(self) -> float:
        return self._spark.vx

    @property
    def vy(self) -> float:
        return self._spark.vy

    @property
    def color(self) -> Color:
        return self._spark.color


class StageSparkPool:
    def __init__(
        self, seed: int = 0, *, stage: StageDefinition = VOLCANO
    ) -> None:
        self._seed = seed
        self._stage = stage
        self._records = [_StageSpark(index) for index in range(MAX_STAGE_SPARKS)]
        self._views = tuple(StageSparkView(spark) for spark in self._records)
        self._view_buckets = tuple(
            self._views[:count] for count in range(MAX_STAGE_SPARKS + 1)
        )
        self._active_count = 0
        self._visible_views = self._view_buckets[0]

    @property
    def views(self) -> tuple[StageSparkView, ...]:
        return self._visible_views

    def _set_stage(self, stage: StageDefinition) -> None:
        self._stage = stage

    def emit(
        self,
        enemy_id: int,
        carrier: bool,
        origin_world_x: float,
        origin_y: float,
        scroll_x: float,
    ) -> None:
        requested = 10 if carrier else 6
        phase = (self._seed + enemy_id * 3) % 10
        ordinal = 0
        while ordinal < requested and self._active_count < MAX_STAGE_SPARKS:
            pattern = (phase + ordinal) % 10
            spark = self._records[self._active_count]
            spark.active = True
            spark.settled = False
            spark.world_x = origin_world_x + float(pattern % 3 - 1)
            spark.x = spark.world_x - scroll_x
            spark.y = origin_y + float((pattern // 3) % 3 - 1)
            spark.vx = _X_SPEEDS[pattern]
            spark.vy = _Y_SPEEDS[pattern]
            spark.flight_frames = 0
            spark.ground_frames = 0
            spark.cooling_profile = ordinal & 3
            spark.color = STAGE_SPARK_COLORS[0]
            self._active_count += 1
            ordinal += 1
        self._visible_views = self._view_buckets[self._active_count]

    def advance(self, scroll_x: float, dt: float) -> None:
        index = 0
        while index < self._active_count:
            spark = self._records[index]
            if spark.settled:
                spark.ground_frames += 1
                spark.x = spark.world_x - scroll_x
                if spark.x < 0.0 or spark.ground_frames >= STAGE_SPARK_GROUND_FRAMES:
                    self._retire(index)
                    continue
            else:
                spark.flight_frames += 1
                spark.vy += STAGE_SPARK_GRAVITY * dt
                spark.world_x += spark.vx * dt
                spark.y += spark.vy * dt
                spark.x = spark.world_x - scroll_x
                if spark.flight_frames >= _ORANGE_FRAMES[spark.cooling_profile]:
                    spark.color = STAGE_SPARK_COLORS[2]
                elif spark.flight_frames >= _YELLOW_FRAMES[spark.cooling_profile]:
                    spark.color = STAGE_SPARK_COLORS[1]
                world_x = math.floor(spark.world_x) % 256
                bottom = int(self._stage.terrain_bottom[world_x]) - 1.0
                if spark.y >= bottom:
                    spark.y = bottom
                    spark.settled = True
                    spark.vx = 0.0
                    spark.vy = 0.0
                    spark.ground_frames = 0
                    spark.color = STAGE_SPARK_COLORS[3]
                if spark.x < 0.0 or spark.x >= 64.0 or spark.y >= 49.0:
                    self._retire(index)
                    continue
            index += 1

    def clear(self) -> None:
        index = 0
        while index < self._active_count:
            self._reset_record(self._records[index])
            index += 1
        self._active_count = 0
        self._visible_views = self._view_buckets[0]

    def _retire(self, index: int) -> None:
        last_index = self._active_count - 1
        removed = self._records[index]
        if index != last_index:
            source = self._records[last_index]
            removed.active = source.active
            removed.settled = source.settled
            removed.world_x = source.world_x
            removed.x = source.x
            removed.y = source.y
            removed.vx = source.vx
            removed.vy = source.vy
            removed.flight_frames = source.flight_frames
            removed.ground_frames = source.ground_frames
            removed.cooling_profile = source.cooling_profile
            removed.color = source.color
        self._reset_record(self._records[last_index])
        self._active_count = last_index
        self._visible_views = self._view_buckets[self._active_count]

    @staticmethod
    def _reset_record(spark: _StageSpark) -> None:
        spark.active = False
        spark.settled = False
        spark.world_x = 0.0
        spark.x = 0.0
        spark.y = 0.0
        spark.vx = 0.0
        spark.vy = 0.0
        spark.flight_frames = 0
        spark.ground_frames = 0
        spark.cooling_profile = 0
        spark.color = STAGE_SPARK_COLORS[0]
