"""Date-driven lunar phases and a six-pixel moon for the landscape sky."""

from __future__ import annotations

import math
from datetime import datetime

from PIL import ImageDraw


def lunar_phase(civil: datetime) -> float:
    """Return the cycle at this instant: new=0, first=.25, full=.5, last=.75.

    Meeus's short phase-angle approximation is more than sufficient for this
    tiny disk. Unlike a fixed 29.53-day cycle, it accounts for orbital variation.
    See https://pymeeus.readthedocs.io/en/stable/bodies/Moon.html
    (illuminated_fraction_disk). UTC rather than TT is adequate at this scale.
    The caller supplies the displayed, timezone-aware time, including previews.
    """
    julian_day = civil.timestamp() / 86400 + 2440587.5
    t = (julian_day - 2451545.0) / 36525
    # Mean elongation and solar/lunar mean anomalies, in degrees.
    elongation = (297.8501921 + 445267.1114034*t - .0018819*t*t
                  + t**3/545868 - t**4/113065000) % 360
    sun_anomaly = (357.5291092 + 35999.0502909*t - .0001536*t*t
                   + t**3/24490000) % 360
    moon_anomaly = (134.9633964 + 477198.8675055*t + .0087414*t*t
                    + t**3/69699 - t**4/14712000) % 360
    d, m, mp = map(math.radians, (elongation, sun_anomaly, moon_anomaly))
    correction = (6.289*math.sin(mp) - 2.1*math.sin(m)
                  + 1.274*math.sin(2*d-mp) + .658*math.sin(2*d)
                  + .214*math.sin(2*mp) + .11*math.sin(d))
    return ((elongation + correction) % 360) / 360


def draw_moon(d: ImageDraw.ImageDraw, phase: float, latitude: float) -> None:
    """Draw the illuminated disk, preserving the sky on its unlit side.

    The icon uses a conventional upright view: waxing is lit on the right in
    the north and on the left in the south. Its sky position stays decorative.
    """
    phase %= 1
    illuminated = (1 - math.cos(math.tau * phase)) / 2
    if illuminated < .01:
        return  # A new moon has no visible illuminated disk.
    bright_right = (phase < .5) != (latitude < 0)
    # The row spans retain the existing six-pixel circular outline. Moving the
    # terminator across each chord gives crescents, halves and gibbous phases.
    for row, (left, right) in enumerate(((2,3), (1,4), (0,5), (0,5), (1,4), (2,3))):
        width = right - left + 1
        count = round(width * illuminated)
        if width == 6:
            count = max(1, count)  # Keep very thin crescents legible.
        if count:
            start = right-count+1 if bright_right else left
            d.line((44+start, 18+row, 44+start+count-1, 18+row), fill=(222,220,185))
