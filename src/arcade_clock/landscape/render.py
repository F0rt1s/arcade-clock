"""A quiet authored 64-pixel landscape driven only by immutable observations."""

from __future__ import annotations

import math
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw

from arcade_clock.display.framebuffer import Canvas, Color
from arcade_clock.landscape.birds import draw_birds
from arcade_clock.landscape.environment import Daylight, daylight, season_for
from arcade_clock.landscape.leaves import AutumnLeaves
from arcade_clock.landscape.moon import draw_moon, lunar_phase
from arcade_clock.landscape.scene_clock import SceneClock
from arcade_clock.landscape.models import LandscapeSnapshot, WeatherReading
from arcade_clock.landscape.scenery import Scenery, draw_scenery
from arcade_clock.landscape.windows import WindowLights

_INK: Color = (14, 24, 33)
_TEXT: Color = (223, 232, 218)
_MUTED: Color = (113, 142, 149)
_AMBER: Color = (227, 157, 70)
_GREEN: Color = (113, 182, 129)
_RED: Color = (205, 100, 91)

# Land, grass highlights, foliage shadows, leaves, leaf highlights, bark.
_SEASONS: dict[str, tuple[Color, ...]] = {
    "spring": ((64,100,69),(133,164,98),(53,98,71),(105,153,82),(165,188,113),(85,77,63)),
    "summer": ((48,87,63),(104,141,75),(30,72,60),(61,116,66),(107,153,76),(78,69,54)),
    "autumn": ((92,91,59),(150,135,77),(103,66,47),(174,98,49),(220,154,70),(83,66,53)),
    "winter": ((87,96,90),(125,134,117),(75,88,82),(101,112,99),(145,151,130),(83,78,72)),
}
_SKIES: dict[str, tuple[Color, Color]] = {
    "day": ((73,129,155),(166,193,174)),
    "dawn": ((85,100,138),(231,168,133)),
    "sunset": ((105,104,138),(237,158,111)),
    "night": ((19,33,58),(55,74,93)),
}
_TINY = {
    "0": ("111","101","101","101","111"), "1": ("010","110","010","010","111"),
    "2": ("111","001","111","100","111"), "3": ("111","001","111","001","111"),
    "4": ("101","101","111","001","001"), "5": ("111","100","111","001","111"),
    "6": ("111","100","111","101","111"), "7": ("111","001","010","010","010"),
    "8": ("111","101","111","101","111"), "9": ("111","101","111","001","111"),
    "-": ("000","000","111","000","000"), "P": ("110","101","110","100","100"),
    "m": ("000","111","111","101","101"), "s": ("000","011","010","001","110"),
    ">": ("100","010","001","010","100"), " ": ("000",)*5,
}


def _mix(a: Color, b: Color, amount: float) -> Color:
    return tuple(round(x + (y-x)*amount) for x, y in zip(a, b))  # type: ignore[return-value]


def _tiny(canvas: Canvas, x: int, y: int, text: str, color: Color) -> None:
    for char in text:
        for dy, row in enumerate(_TINY.get(char, _TINY["-"])):
            for dx, bit in enumerate(row):
                if bit == "1":
                    canvas.set_pixel(x+dx, y+dy, color)
        x += 4


class LandscapeRenderer:
    def __init__(self) -> None:
        self._clock = SceneClock()
        self._leaves = AutumnLeaves()
        self._windows = WindowLights()

    def draw(
        self, canvas: Canvas, snapshot: LandscapeSnapshot, civil: datetime,
        elapsed: float, latitude: float, longitude: float,
        clock_style: str = "digital", season: str = "auto", theme: str = "lake",
        *, show_ping: bool = True,
    ) -> None:
        weather = snapshot.weather
        local = civil if weather is None else civil.astimezone(ZoneInfo(weather.location.timezone))
        selected = season_for(local, latitude, season)
        sun = daylight(civil, latitude, longitude, weather)
        image, water_mask = self._landscape(weather, selected, sun, elapsed, theme, civil, latitude)
        canvas.buffer[:] = np.asarray(image)
        self._clock.draw(canvas, snapshot, civil, elapsed, clock_style, theme, water_mask,
                         sky_phase=sun.phase)
        self._network(canvas, snapshot, show_ping)

    def _landscape(self, weather: WeatherReading | None, season: str, sun: Daylight,
                   elapsed: float, theme: str, civil: datetime,
                   latitude: float) -> tuple[Image.Image, np.ndarray | None]:
        image = Image.new("RGB", (64,64), _INK)
        d = ImageDraw.Draw(image)
        sky_top, sky_bottom = _SKIES[sun.phase]
        cover = 0.0 if weather is None else max(0.0, min(100.0, weather.cloud_cover))
        # Missing measurements get a quiet sky, never fabricated rain or snow.
        cloud_tint: Color = (99,120,129) if sun.phase != "night" else (43,56,75)
        sky_top = _mix(sky_top, cloud_tint, cover / 190)
        sky_bottom = _mix(sky_bottom, cloud_tint, cover / 200)
        for y in range(58):
            d.line((0,y,63,y), fill=_mix(sky_top, sky_bottom, min(1.0,y/33)))
        night = sun.phase == "night"
        shade = 0.52 if night else 0.13 if sun.phase in ("dawn", "sunset") else 0.0
        colors = tuple(_mix(c, (24,38,51), shade) for c in _SEASONS[season])

        if night:
            if cover < 70:
                for x,y in ((7,15),(23,12),(33,20),(51,13),(59,22),(17,25),(43,16)):
                    d.point((x,y), fill=(141,160,173))
            draw_moon(d, lunar_phase(civil), latitude)
        elif cover < 85:
            sx = round(15 + 37 * sun.progress)
            sy = round(27 - 7 * math.sin(math.pi * sun.progress))
            warm: Color = (244,210,134) if sun.phase == "day" else (244,180,111)
            d.ellipse((sx-3,sy-3,sx+3,sy+3), fill=_mix(sky_bottom,warm,0.3))
            d.ellipse((sx-2,sy-2,sx+2,sy+2), fill=warm)
            if int(elapsed / 1.5) % 5 == 0:
                for dx,dy in ((-5,0),(4,-3),(1,5)):
                    d.point((sx+dx,sy+dy), fill=_mix(warm,sky_top,0.45))

        if cover > 8:
            wind = 0.0 if weather is None else weather.wind_speed_kmh
            direction = 1.0 if weather is None else -math.sin(math.radians(weather.wind_direction_deg))
            drift = int(elapsed * (0.08 + min(wind,60) / 180) * direction)
            cloud: Color = _mix((202,215,207), (61,77,92), 0.75 if night else cover/240)
            shadow = _mix(cloud, sky_top,0.32)
            count = max(1, int(cover / 23))
            for i in range(count):
                x = ((i*27 + 5 + drift) % 88)-13
                y = 15 + (i*7)%10
                d.rectangle((x,y+2,x+16,y+4), fill=shadow)
                d.rectangle((x+2,y,x+12,y+3), fill=cloud)
                d.rectangle((x+5,y-1,x+9,y), fill=cloud)

        draw_birds(d, elapsed, sun.phase, weather)

        snow_cover = weather is not None and (weather.snow_depth_m > 0 or weather.snowfall_cm > 0)
        self._windows.update(theme, night, elapsed)
        scenery = Scenery(season, sun.phase, colors, sky_bottom, cover, elapsed,
                          snow_cover, 0.0 if weather is None else weather.wind_speed_kmh,
                          self._windows)
        water_mask = None
        if theme == "lake":
            self._lake(d, scenery)
        else:
            draw_scenery(image, theme, scenery)
        self._leaves.draw(d, theme, scenery)
        if theme != 'lake':
            # Only unobstructed water receives reflections; scenery has already
            # covered the water beneath bridges, boats and vegetation.
            water_mask = np.all(np.asarray(image) == scenery.water, axis=2)

        if season == "spring" and not snow_cover:
            phase = int(elapsed / 2)
            if phase % 12 < 7:
                x,y = 13 + phase%8, 37 + phase%12
                d.point((x,y),fill=(224,171,177))
        if weather is not None:
            self._precipitation(d, weather, elapsed, night)
            if weather.weather_code in (45,48):
                # Thin drifting veils leave the clock and foreground legible.
                for y in (30,33,37,40):
                    for x in range(64):
                        rgb = image.getpixel((x,y))
                        if isinstance(rgb, tuple):
                            d.point((x,y),fill=_mix((rgb[0],rgb[1],rgb[2]),(155,174,173),0.42))
        d.rectangle((0,58,63,63),fill=_INK)
        return image, water_mask

    def _lake(self, d: ImageDraw.ImageDraw, scenery: Scenery) -> None:
        season, colors, sky_bottom = scenery.season, scenery.colors, scenery.sky
        night, cover, elapsed = scenery.night, scenery.cover, scenery.elapsed
        snow_cover = scenery.snow
        shade = 0.52 if night else 0.13 if scenery.phase in ("dawn", "sunset") else 0.0
        land, grass, leaf_dark, leaf, leaf_light, bark = colors
        # The same silhouette and winding lakeshore hold through all seasons.
        distant = _mix((91,129,122),sky_bottom,0.34)
        mid = _mix(land,sky_bottom,0.35)
        d.polygon([(0,37),(5,35),(11,31),(15,30),(23,34),(31,32),(38,29),(43,30),(50,34),(58,31),(63,33),(63,57),(0,57)], fill=distant)
        d.polygon([(0,39),(8,35),(14,36),(20,40),(28,38),(36,36),(43,37),(52,35),(63,38),(63,57),(0,57)], fill=mid)
        water = _mix((71,133,149),(29,52,76),0.62 if night else cover/260)
        d.polygon([(27,38),(43,38),(48,41),(45,43),(53,48),(60,57),(10,57),(18,52),(26,47),(29,44),(25,41)], fill=water)
        bank = [(0,40),(10,38),(17,40),(28,42),(30,43),(24,47),(17,52),(13,57),(0,57)]
        right = [(63,39),(55,38),(47,39),(43,41),(46,44),(53,47),(56,53),(63,57)]
        d.polygon(bank, fill=land)
        d.polygon(right, fill=land)
        d.line(bank[:-1], fill=grass)
        d.line(right[:-1], fill=grass)
        # Rock clusters and short uneven grass make the banks authored, not flat.
        for x,y in ((3,43),(13,42),(8,49),(22,44),(59,42),(58,48),(4,56)):
            d.line((x,y,x+2,y),fill=grass)
            d.point((x+1,y-1),fill=grass)
        rock = _mix((143,148,125), (47,59,68),shade)
        d.line((20,48,22,48),fill=rock)
        d.line((48,42,50,42),fill=rock)
        ripple = _mix(water,sky_bottom,0.4)
        step = int(elapsed / 1.8)
        for i, (x,y,length) in enumerate(((31,40,7),(33,44,4),(28,48,8),(39,54,10),(21,55,4),(32,56,5))):
            dx = (step+i)%3 - 1
            d.line((x+dx,y,x+length+dx,y),fill=ripple)
        if snow_cover:
            snow = _mix((201,215,208),(80,103,123),0.65 if night else 0.0)
            d.polygon(bank,fill=snow)
            d.polygon(right,fill=snow)
            d.line((3,55,10,55),fill=_mix(snow,land,0.25))

        self._tree(d, 8, 53, False, season, colors, snow_cover)
        self._tree(d, 58, 55, True, season, colors, snow_cover)
        # Foreground tufts frame the lake but keep its reflection open.
        for x,y in ((1,57),(12,57),(61,57)):
            d.line((x,y,x-1,y-3),fill=leaf_dark)
            d.line((x,y,x+1,y-2),fill=leaf_dark)


    @staticmethod
    def _tree(d: ImageDraw.ImageDraw, x: int, y: int, mirrored: bool, season: str, colors: tuple[Color,...], snow: bool) -> None:
        _,_,dark,leaf,light,bark = colors
        sign = -1 if mirrored else 1
        def point(dx: int, dy: int) -> tuple[int,int]:
            return x+dx*sign,y+dy
        d.line([point(0,0),point(-1,-8),point(0,-17),point(-2,-23)], fill=bark,width=2)
        for branch in (((-1,-9),(5,-14),(6,-19)),((0,-15),(-5,-19),(-7,-22)),((0,-18),(4,-22),(4,-25)),((-1,-8),(-5,-12),(-6,-16))):
            d.line([point(dx,dy) for dx,dy in branch],fill=bark)
        if season != "winter":
            for dx,dy,w,h in ((-8,-26,9,6),(-3,-29,9,7),(3,-25,8,6),(-10,-21,9,5),(-3,-23,10,7),(1,-18,8,5)):
                px,py = point(dx,dy)
                if mirrored:
                    px -= w
                d.polygon([(px+2,py),(px+w-2,py),(px+w-2,py+1),(px+w,py+1),(px+w,py+h-2),(px+w-2,py+h-2),(px+w-2,py+h),(px+1,py+h),(px+1,py+h-1),(px,py+h-1),(px,py+2),(px+2,py+2)],fill=dark)
                d.rectangle((px+2,py+1,px+w-2,py+h-2),fill=leaf)
                d.line((px+2,py+1,px+w-3,py+1),fill=light)
                if season == "spring":
                    d.point((px+3,py+2),fill=(222,168,173))
                    d.point((px+w-2,py+3),fill=(235,197,187))
        if snow:
            for dx,dy in ((-5,-19),(3,-22),(-1,-23)):
                px,py = point(dx,dy)
                d.line((px,py-1,px+2,py-1),fill=(179,199,201))

    @staticmethod
    def _precipitation(d: ImageDraw.ImageDraw, weather: WeatherReading, elapsed: float, night: bool,
                       top: int = 0, bottom: int = 57) -> None:
        snowing = weather.snowfall_cm > 0
        raining = weather.precipitation_mm > 0 and not snowing
        if not (snowing or raining):
            return
        wind = -math.sin(math.radians(weather.wind_direction_deg)) * min(weather.wind_speed_kmh,40)/25
        speed = 1.3 if snowing else 7.0
        count = 14 if snowing else min(28,10+int(weather.precipitation_mm*4))
        for i in range(count):
            y = top + int((i*11 + elapsed*speed)%(bottom-top))
            x = int((i*19 + elapsed*wind + (math.sin(elapsed/3+i)*2 if snowing else 0))%64)
            color: Color = (167,187,190) if night else (194,213,210)
            if snowing:
                d.point((x,y),fill=color)
                if i%4 == 0:
                    d.point((x+1,y),fill=color)
            else:
                d.line((x,y,x+round(wind),min(bottom,y+1)),fill=_mix(color,(70,121,143),0.35))

    @staticmethod
    def _network(canvas: Canvas, snapshot: LandscapeSnapshot, show_ping: bool = True) -> None:
        canvas.fill_rect(0,58,64,6,_INK)
        network = snapshot.network
        color = _MUTED if network.internet is None else _GREEN if network.internet else _RED
        canvas.fill_rect(1,60,2,2,color)
        if not show_ping:
            return
        ping = "--" if network.ping_ms is None else ">999" if round(network.ping_ms)>999 else str(round(network.ping_ms))
        _tiny(canvas,6,59,"P"+ping,_MUTED if network.ping_ms is None else _TEXT)
        _tiny(canvas,26,59,"ms",_MUTED)
        for i,value in enumerate(network.history[-13:]):
            x = 38+i*2
            if value is None:
                canvas.set_pixel(x,63,_MUTED)
            else:
                height = max(1,min(5,round(value/20)))
                canvas.fill_rect(x,64-height,1,height,_AMBER if value>100 else _GREEN)
