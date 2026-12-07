"""Stable theme keys shared by configuration and the options website."""

from datetime import date
from functools import lru_cache
from hashlib import sha256

THEMES: dict[str, str] = {
    'lake': 'Lakeside · original',
    'city': 'City Skyline',
    'ocean': 'Ocean Coast',
    'suburb': 'Suburb',
    'alpine': 'Alpine Village',
    'forest': 'Deep Forest',
    'farmland': 'Farmland',
    'desert': 'Desert Oasis',
    'harbor': 'Harbor',
    'garden': 'Japanese Garden',
    'windmill': 'Windmill Meadow',
}

# Keep automatic modes out of the concrete renderer/preview catalogue.
THEME_OPTIONS: dict[str, str] = {**THEMES, 'random': 'Random · daily'}


@lru_cache(maxsize=8)
def daily_theme(day: date) -> str:
    """A restart-stable daily shuffle, with no consecutive repeats.

    Each cycle visits all eleven landscapes. Hash-based ordering is independent
    of process RNG state; the small cache keeps hashing out of the frame loop.
    """
    cycle, index = divmod(day.toordinal(), len(THEMES))

    def shuffled(number: int) -> list[str]:
        return sorted(THEMES, key=lambda key: sha256(
            f'weather-landscape/{number}/{key}'.encode('ascii')).digest())

    choices = shuffled(cycle)
    if choices[0] == shuffled(cycle - 1)[-1]:
        # Swapping the first two leaves the final entry intact for the next
        # cycle's boundary check (the catalogue contains more than two themes).
        choices[0], choices[1] = choices[1], choices[0]
    return choices[index]
