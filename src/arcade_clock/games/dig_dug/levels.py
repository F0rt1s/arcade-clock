"""Five authored stages: terrain and enemy rules belong to the game."""
from dataclasses import dataclass

Colour = tuple[int, int, int]
CLASSIC_ROWS = (1, 2, 4, 5, 6, 9, 10, 12, 13, 14, 17, 18, 20, 21)

@dataclass(frozen=True)
class Level:
    name: str
    palette: tuple[Colour, ...]
    rows: tuple[int, ...] = CLASSIC_ROWS
    pump_ticks: int = 27
    patrol_ticks: int = 24
    dig_ticks: int = 6
    walls: frozenset[tuple[int, int]] = frozenset()
    roots: frozenset[tuple[int, int]] = frozenset()
    vents: frozenset[tuple[int, int]] = frozenset()
    dragon_stride: int = 3

LEVELS = (
    Level('Deep Earth', ((133,69,31),(172,81,36),(150,61,41),(118,47,48),
          (102,47,72),(87,44,82),(63,49,86),(48,55,91),
          (41,67,84),(37,76,79),(35,84,78),(29,66,67))),
    Level('Crystal Grotto', ((67,39,108),(78,44,135),(43,48,116),(33,37,86)),
          rows=(1,3,4,5,7,8,10,11,13,14,16,18,20,21), pump_ticks=27,
          walls=frozenset({(4,3),(4,4),(5,7),(5,8),(4,11),(4,12),(5,15),(5,16),(4,19)})),
    Level('Frozen Vault', ((116,177,194),(88,146,180),(63,110,157),(44,76,125)),
          rows=(1,2,3,5,6,8,9,11,12,14,16,18,20,21), pump_ticks=21, dig_ticks=9),
    Level('Ember Mines', ((107,44,37),(129,43,28),(91,31,35),(61,24,31)),
          rows=(1,2,4,6,7,9,10,11,13,15,16,18,20,21), pump_ticks=27,
          vents=frozenset({(4,3),(5,7),(4,11),(5,15),(4,19)}), dragon_stride=2),
    Level('Overgrown Ruins', ((110,118,56),(86,104,46),(58,85,47),(38,65,44)),
          rows=(1,3,4,6,7,8,10,12,13,15,16,18,20,21), pump_ticks=26, patrol_ticks=18,
          walls=frozenset({(4,5),(5,10),(4,15)}),
          roots=frozenset({(3,2),(4,2),(5,6),(6,6),(3,10),(4,10),
                           (5,14),(6,14),(3,18),(4,18)})),
)
