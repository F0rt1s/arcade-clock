"""Native pixel scenery composed beneath the shared sky clock."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image, ImageDraw

from arcade_clock.display.framebuffer import Color
from arcade_clock.landscape.windows import WindowLights


def blend(a: Color, b: Color, amount: float) -> Color:
    return (round(a[0] + (b[0]-a[0])*amount),
            round(a[1] + (b[1]-a[1])*amount),
            round(a[2] + (b[2]-a[2])*amount))


@dataclass(frozen=True)
class Scenery:
    season: str
    phase: str
    colors: tuple[Color, ...]
    sky: Color
    cover: float
    elapsed: float
    snow: bool
    wind: float
    windows: WindowLights | None = None

    @property
    def night(self) -> bool:
        return self.phase == 'night'

    def tint(self, color: Color) -> Color:
        shade = .60 if self.night else .15 if self.phase in ('dawn', 'sunset') else 0
        return blend(color, (23,37,54), shade)

    @property
    def ground(self) -> Color:
        return self.tint((203,217,212)) if self.snow else self.colors[0]

    @property
    def water(self) -> Color:
        return self.tint(blend((57,127,147), (83,108,116), self.cover/180))

    @property
    def light(self) -> Color:
        return (237,186,103) if self.night else self.tint((95,132,139))

    def window_light(self, x: int, y: int, initially_lit: bool = True,
                     *, glass: Color = (95,132,139), glow: Color = (237,186,103)) -> Color:
        if not self.night:
            return self.tint(glass)
        lit = initially_lit if self.windows is None else self.windows.is_lit(x, y, initially_lit)
        return glow if lit else self.tint(glass)


def ground(d: ImageDraw.ImageDraw, s: Scenery, y: int = 42) -> None:
    d.rectangle((0,y,63,49), fill=s.ground)
    color = s.tint((173,193,194)) if s.snow else s.colors[1]
    for x,dy in ((2,1),(12,5),(23,2),(35,6),(48,3),(58,5)):
        d.line((x,min(49,y+dy),x+2,min(49,y+dy)), fill=color)


def hills(d: ImageDraw.ImageDraw, s: Scenery, y: int = 32) -> None:
    d.polygon([(0,y+5),(7,y),(17,y-2),(29,y+3),(41,y-1),(52,y),(63,y+4),(63,49),(0,49)],
              fill=blend(s.colors[0], s.sky, .40))
    d.polygon([(0,y+8),(12,y+3),(23,y+4),(33,y+8),(46,y+2),(58,y+4),(63,y+6),(63,49),(0,49)],
              fill=blend(s.colors[0], s.sky, .18))


def ripples(d: ImageDraw.ImageDraw, s: Scenery, y: int, bottom: int = 49) -> None:
    step = int(s.elapsed * (.3 + min(s.wind, 50)/100))
    color = blend(s.water, s.sky, .40)
    for i in range(8):
        x = ((i*17 + step*(1 if i%2 else -1)) % 74)-7
        row = y + (i*7) % max(1, bottom-y+1)
        d.line((x,row,x+3+i%5,row), fill=color)


def tree(d: ImageDraw.ImageDraw, s: Scenery, x: int, y: int, height: int = 15) -> None:
    top = y-height
    bark = s.colors[5]
    d.line((x,y,x,top+3), fill=bark, width=2)
    d.line((x,top+8,x-4,top+4), fill=bark)
    d.line((x,top+6,x+4,top+2), fill=bark)
    if s.season != 'winter':
        dark, leaf, light = s.colors[2:5]
        d.rectangle((x-5,top+2,x+5,top+7), fill=dark)
        d.rectangle((x-3,top,x+3,top+8), fill=leaf)
        d.rectangle((x-5,top+3,x+4,top+5), fill=leaf)
        d.line((x-2,top,x+2,top), fill=light)
        if s.season == 'spring':
            for dx,dy in ((-2,2),(3,4),(-4,5)):
                d.point((x+dx,top+dy), fill=s.tint((233,180,188)))
    if s.snow:
        d.line((x-4,top+4,x-1,top+4), fill=s.tint((211,224,221)))
        d.line((x+1,top+2,x+4,top+2), fill=s.tint((211,224,221)))


def pine(d: ImageDraw.ImageDraw, s: Scenery, x: int, y: int, height: int = 20) -> None:
    d.line((x,y,x,y-height+2), fill=s.colors[5], width=2)
    dark = s.tint((36,76,64))
    leaf = s.tint((72,109,80))
    for offset,width in ((0,4),(5,6),(10,8)):
        top = y-height+offset
        d.polygon([(x,top),(x+width,top+9),(x-width,top+9)], fill=dark)
        d.line((x,top+1,x-width+2,top+7), fill=s.tint((201,219,215)) if s.snow else leaf)


def house(d: ImageDraw.ImageDraw, s: Scenery, x: int, y: int, w: int = 14, h: int = 8,
          wall: Color = (180,165,127), roof: Color = (144,82,61)) -> None:
    d.rectangle((x,y-h,x+w,y), fill=s.tint(wall))
    d.rectangle((x+w-2,y-h,x+w,y), fill=s.tint(blend(wall,(63,71,72),.25)))
    peak = y-h-5
    d.polygon([(x-2,y-h),(x+w//2,peak),(x+w+2,y-h)], fill=s.tint(roof))
    d.line((x-2,y-h,x+w//2,peak,x+w+2,y-h), fill=s.tint((218,227,218)) if s.snow else s.tint((191,124,83)))
    d.rectangle((x+2,y-h+3,x+4,y-h+5), fill=s.window_light(x+2, y-h+3))
    d.rectangle((x+w-5,y-h+3,x+w-3,y-h+5), fill=s.window_light(x+w-5, y-h+3))
    d.rectangle((x+w//2,y-4,x+w//2+2,y), fill=s.tint((69,79,78)))


def smoke(d: ImageDraw.ImageDraw, s: Scenery, x: int, y: int) -> None:
    phase = int(s.elapsed/2) % 4
    color = blend(s.sky, s.tint((187,190,174)), .40)
    for i in range(3):
        dx = (phase+i)%3-1
        d.line((x+dx,y-i*3,x+dx+1,y-i*3), fill=color)


def city(d: ImageDraw.ImageDraw, s: Scenery) -> None:
    distant = blend(s.tint((67,94,108)), s.sky, .32)
    for x,top,w in ((0,30,8),(10,25,7),(20,29,8),(31,21,7),(43,28,7),(53,24,10)):
        d.rectangle((x,top,x+w,43), fill=distant)
    for i,(x,top,w,color) in enumerate(((2,29,9,(107,137,135)),(14,23,11,(161,142,123)),
        (29,17,9,(78,113,124)),(42,27,8,(180,149,114)),(53,21,9,(93,123,126)))):
        d.rectangle((x,top,x+w,43), fill=s.tint(color))
        d.rectangle((x+w-2,top,x+w,43), fill=s.tint(blend(color,(30,56,65),.25)))
        d.line((x,top,x+w,top), fill=s.tint((204,217,211)) if s.snow else s.tint((160,171,158)))
        for row in range(top+3,41,4):
            for col in range(x+2,x+w-1,3):
                light = s.window_light(col, row, (col+row+i)%4 != 0,
                                       glass=(52,82,97), glow=(227,177,99))
                d.rectangle((col,row,col+1,row+1), fill=light)
    d.line((33,17,33,12), fill=s.tint((111,134,143)))
    d.rectangle((31,15,35,17), fill=s.tint((100,126,133)))
    d.rectangle((0,44,63,49), fill=s.water)
    ripples(d,s,45)
    d.rectangle((0,42,63,44), fill=s.ground)
    tree(d,s,6,44,10)
    tree(d,s,49,44,11)
    if s.night:
        for x in (19,35,56):
            d.line((x,46,x+1,46), fill=s.tint((207,157,92)))


def ocean(d: ImageDraw.ImageDraw, s: Scenery) -> None:
    d.rectangle((0,29,63,49), fill=s.water)
    d.line((0,29,63,29), fill=blend(s.water,s.sky,.55))
    ripples(d,s,32,46)
    sand = s.tint((210,190,137)) if s.season != 'winter' else s.tint((169,165,145))
    if s.snow:
        sand = s.ground
    d.polygon([(0,39),(8,41),(18,45),(38,48),(63,46),(63,49),(0,49)], fill=sand)
    d.polygon([(0,33),(8,34),(14,41),(0,44)], fill=s.ground)
    d.polygon([(3,35),(4,23),(8,23),(10,35)], fill=s.tint((217,216,185)))
    d.rectangle((4,29,8,31), fill=s.tint((168,90,72)))
    d.rectangle((3,22,9,24), fill=s.tint((63,89,95)))
    d.rectangle((5,22,7,23), fill=s.light)
    d.polygon([(2,22),(6,19),(10,22)], fill=s.tint((151,78,60)))
    # A small dune shrub makes the selected season visible without moving the coast.
    for x,y in ((51,48),(56,47),(60,47)):
        d.line((x,y,x-2,y-4), fill=s.colors[5])
        if s.season != 'winter':
            d.rectangle((x-3,y-4,x+1,y-2), fill=s.colors[3])
            if s.season == 'spring':
                d.point((x-1,y-4), fill=s.tint((236,183,179)))
    phase = int(s.elapsed/.9)%4
    foam = blend(s.water,s.tint((209,219,203)),.65)
    d.line((22+phase,45,33+phase,45), fill=foam)
    d.line((42-phase,43,49-phase,43), fill=foam)


def suburb(d: ImageDraw.ImageDraw, s: Scenery) -> None:
    hills(d,s,32)
    ground(d,s,39)
    d.polygon([(30,35),(34,35),(45,49),(23,49)], fill=s.tint((91,101,103)))
    d.line((32,39,33,41), fill=s.tint((209,200,150)))
    d.line((35,45,37,48), fill=s.tint((209,200,150)))
    house(d,s,3,38,17,9,(203,177,137),(123,100,88))
    house(d,s,44,36,15,8,(171,184,163),(132,76,58))
    tree(d,s,29,35,16)
    tree(d,s,59,45,13)
    d.rectangle((8,25,10,29), fill=s.tint((137,107,87)))
    smoke(d,s,9,23)
    fence = s.tint((220,221,191))
    for left,right,y in ((0,20,43),(44,54,40)):
        d.line((left,y,right,y),fill=fence)
        for x in range(left,right+1,4):
            d.line((x,y-2,x,y+2),fill=fence)
    d.rectangle((17,45,22,47),fill=s.colors[3])


def alpine(d: ImageDraw.ImageDraw, s: Scenery) -> None:
    far = s.tint((119,146,148))
    near = s.tint((92,120,123))
    d.polygon([(0,36),(14,14),(29,36),(40,18),(63,38)],fill=far)
    d.polygon([(14,14),(16,31),(29,36)],fill=near)
    d.polygon([(40,18),(44,33),(63,38)],fill=near)
    cap = s.tint((215,224,209)) if s.snow else s.tint((162,178,165))
    d.polygon([(9,22),(14,14),(20,23),(16,21),(14,23),(12,21)],fill=cap)
    d.polygon([(36,24),(40,18),(46,25),(41,23),(39,25)],fill=cap)
    ground(d,s,37)
    d.polygon([(31,36),(34,36),(42,49),(27,49)],fill=s.water)
    ripples(d,s,43)
    # Banks cover ripples outside the narrow glacial stream.
    d.polygon([(0,37),(30,37),(26,49),(0,49)],fill=s.ground)
    d.polygon([(35,37),(63,37),(63,49),(43,49)],fill=s.ground)
    house(d,s,6,42,15,8,(169,137,99),(86,75,70))
    house(d,s,43,40,12,7,(187,163,119),(107,80,60))
    pine(d,s,59,45,21)
    tree(d,s,23,44,13)
    d.rectangle((10,28,12,33),fill=s.tint((112,104,89)))
    smoke(d,s,11,26)
    d.rectangle((27,43,39,45),fill=s.tint((147,119,85)))


def forest(d: ImageDraw.ImageDraw, s: Scenery) -> None:
    hills(d,s,33)
    for x,y,h in ((7,39,23),(21,38,19),(44,38,21),(58,40,26)):
        pine(d,s,x,y,h)
    ground(d,s,41)
    d.polygon([(32,34),(35,34),(37,38),(32,42),(39,49),(21,49),(29,42),(32,38)],
              fill=s.tint((183,171,131)) if not s.snow else s.tint((174,195,192)))
    tree(d,s,7,47,29)
    tree(d,s,56,47,27)
    d.rectangle((42,44,52,46),fill=s.colors[5])
    d.rectangle((42,43,44,47),fill=s.tint((151,126,87)))
    for x in (2,14,48,61):
        d.line((x,49,x-2,46),fill=s.colors[2])
        d.line((x,49,x+2,45),fill=s.colors[2])
    if s.season == 'spring':
        for x,y in ((17,44),(40,41),(20,48)):
            d.point((x,y),fill=s.tint((190,174,221)))


def farmland(d: ImageDraw.ImageDraw, s: Scenery) -> None:
    hills(d,s,31)
    ground(d,s,36)
    crops: dict[str, Color] = {'spring':(121,154,87),'summer':(193,174,79),
                             'autumn':(157,117,60),'winter':(121,117,96)}
    crop = s.ground if s.snow else s.tint(crops[s.season])
    d.polygon([(0,37),(31,34),(25,49),(0,49)],fill=crop)
    for x in range(-13,31,7):
        d.line((26,36,x,49),fill=s.tint((174,195,192)) if s.snow else s.colors[0])
    d.polygon([(36,35),(63,34),(63,49),(29,49)],fill=s.colors[3] if not s.snow else s.ground)
    for y in (39,43,47):
        d.line((37,y,63,y-3),fill=s.colors[1] if not s.snow else s.tint((172,195,190)))
    house(d,s,42,35,15,8,(162,88,67),(87,96,95))
    d.line((48,31,52,35),fill=s.tint((211,200,164)))
    d.line((52,31,48,35),fill=s.tint((211,200,164)))
    d.rectangle((35,27,39,36),fill=s.tint((165,176,160)))
    d.ellipse((35,24,39,28),fill=s.tint((192,198,177)))
    tree(d,s,12,35,15)
    d.line((28,48,34,36),fill=s.tint((195,180,139)))
    # A few wheat heads shift one pixel together with a slow gust.
    if s.season in ('summer','autumn') and not s.snow:
        lean = int(s.elapsed/3)%3-1
        for x,y in ((4,43),(9,47),(18,42)):
            d.line((x,y,x+lean,y-2),fill=s.tint((220,196,108)))


def desert(d: ImageDraw.ImageDraw, s: Scenery) -> None:
    dunes: dict[str, Color] = {'spring':(187,159,108),'summer':(213,178,112),
                              'autumn':(192,149,90),'winter':(157,148,126)}
    sand = s.ground if s.snow else s.tint(dunes[s.season])
    d.polygon([(0,32),(13,28),(27,34),(41,28),(56,30),(63,34),(63,49),(0,49)],
              fill=blend(sand,s.sky,.30))
    d.polygon([(0,39),(13,34),(22,35),(33,41),(49,35),(63,37),(63,49),(0,49)],fill=sand)
    d.line([(0,39),(13,34),(22,35),(33,41),(49,35),(63,37)],fill=blend(sand,s.sky,.25))
    d.ellipse((21,39,50,48),fill=s.water)
    d.line((27,43,42,43),fill=blend(s.water,s.sky,.4))
    dx = int(s.elapsed/2)%3
    d.line((31+dx,46,37+dx,46),fill=blend(s.water,s.sky,.35))
    for x,y,h in ((20,41,18),(46,40,14)):
        d.line((x,y,x+2,y-h),fill=s.tint((123,98,60)),width=2)
        green = s.tint((78,119,76))
        if s.season == 'winter':
            green = s.tint((91,111,85))
        top = y-h
        for tip in ((x-7,top+3),(x-4,top-1),(x+7,top),(x+9,top+4)):
            d.line([(x+2,top),(tip[0],top-2),tip],fill=green,width=2)
        if s.snow:
            d.line((x-3,top-2,x+3,top-2),fill=s.ground)
    for x,y in ((6,44),(13,48),(55,44),(60,47)):
        d.line((x,y,x+3,y),fill=s.colors[1])
    if s.season == 'spring' and not s.snow:
        d.point((7,43),fill=s.tint((222,160,183)))
        d.point((56,43),fill=s.tint((222,160,183)))


def harbor(d: ImageDraw.ImageDraw, s: Scenery) -> None:
    d.rectangle((0,33,63,49),fill=s.water)
    ripples(d,s,37)
    d.rectangle((0,34,63,37),fill=s.ground)
    for x,color in ((4,(159,102,77)),(18,(174,166,124)),(33,(105,139,138))):
        house(d,s,x,34,10,7,color,(81,88,86))
    d.line((55,34,55,19,40,19),fill=s.tint((196,160,88)),width=2)
    d.line((41,19,55,26),fill=s.tint((128,126,98)))
    d.line((43,20,43,27),fill=s.tint((120,130,121)))
    d.line((43,27,45,27),fill=s.tint((120,130,121)))
    bob = int(s.elapsed/2)%4//2
    d.polygon([(18,43+bob),(35,43+bob),(32,46+bob),(21,46+bob)],fill=s.tint((177,95,75)))
    d.rectangle((22,40+bob,29,42+bob),fill=s.tint((214,206,168)))
    d.rectangle((24,40+bob,27,41+bob),fill=s.window_light(24, 40))
    d.line((29,40+bob,29,32+bob),fill=s.tint((153,155,129)))
    d.polygon([(29,33+bob),(34,39+bob),(30,39+bob)],fill=s.tint((200,202,174)))
    d.rectangle((0,44,13,46),fill=s.tint((142,117,86)))
    for x in (2,10):
        d.line((x,43,x,49),fill=s.tint((88,83,69)))
    tree(d,s,4,36,12)


def garden(d: ImageDraw.ImageDraw, s: Scenery) -> None:
    hills(d,s,32)
    ground(d,s,38)
    d.ellipse((12,35,56,49),fill=s.water)
    dx = int(s.elapsed/3)%3
    d.line((30+dx,46,39+dx,46),fill=blend(s.water,s.sky,.4))
    # Stepped arched bridge, visible at native pixel size.
    red = s.tint((160,77,60))
    d.line([(21,43),(24,40),(29,38),(35,38),(40,40),(43,43)],fill=red,width=2)
    d.line([(21,39),(24,36),(29,34),(35,34),(40,36),(43,39)],fill=red)
    for x,y in ((23,38),(28,35),(35,35),(40,38)):
        d.line((x,y,x,y+4),fill=red)
    if s.snow:
        d.line([(24,36),(29,34),(35,34),(40,36)],fill=s.ground)
    tree(d,s,9,43,24)
    tree(d,s,55,40,21)
    # Stone lantern and mossy stepping stones.
    stone = s.tint((157,164,145))
    d.rectangle((5,44,10,45),fill=stone)
    d.rectangle((7,39,8,44),fill=stone)
    d.rectangle((5,36,10,39),fill=stone)
    d.rectangle((7,37,8,38),fill=s.light)
    d.polygon([(3,36),(7,33),(12,36)],fill=s.ground if s.snow else stone)
    for x,y in ((15,47),(10,49),(50,43),(56,46),(60,49)):
        d.line((x,y,x+3,y),fill=stone)


def windmill(d: ImageDraw.ImageDraw, s: Scenery) -> None:
    hills(d,s,32)
    ground(d,s,39)
    d.polygon([(0,46),(26,40),(45,42),(63,40),(63,44),(25,43),(0,49)],
              fill=s.water)
    d.line((4,47,18,44),fill=blend(s.water,s.sky,.35))
    stone = s.tint((188,177,137))
    d.polygon([(35,41),(38,23),(44,23),(47,41)],fill=stone)
    d.polygon([(44,23),(47,41),(43,41)],fill=s.tint((151,142,113)))
    d.polygon([(36,24),(41,18),(46,24)],fill=s.tint((119,85,63)))
    d.rectangle((39,36,42,41),fill=s.tint((78,87,83)))
    d.rectangle((40,30,42,32),fill=s.window_light(40, 30))
    if s.snow:
        d.line((36,24,41,18,46,24),fill=s.ground)
    # Quantized, slow blades; wind increases their speed without frantic motion.
    angle = math.floor(s.elapsed*(.10+min(s.wind,40)/250)*12)/12
    blade = s.tint((217,207,166))
    frame = s.tint((113,105,85))
    for i in range(4):
        a = angle+i*math.pi/2
        ux,uy = math.cos(a),math.sin(a)
        vx,vy = -uy,ux
        points = [(round(41+ux*r+vx*w),round(28+uy*r+vy*w)) for r,w in ((2,-1),(11,-1),(11,1),(2,1))]
        d.polygon(points,fill=blade)
        d.line((41,28,round(41+ux*11),round(28+uy*11)),fill=frame)
    d.rectangle((40,27,42,29),fill=frame)
    tree(d,s,10,40,17)
    flowers = s.tint((225,179,155)) if s.season == 'spring' else s.colors[4]
    for x,y in ((3,41),(18,46),(25,44),(52,47),(58,40)):
        d.point((x,y),fill=s.ground if s.snow else flowers)


_DRAWERS: dict[str, Callable[[ImageDraw.ImageDraw, Scenery], None]] = {
    'city':city, 'ocean':ocean, 'suburb':suburb, 'alpine':alpine, 'forest':forest,
    'farmland':farmland, 'desert':desert, 'harbor':harbor, 'garden':garden, 'windmill':windmill,
}


def draw_scenery(image: Image.Image, theme: str, scenery: Scenery) -> None:
    # Place the authored foreground eight rows lower. Its native pixel shapes
    # stay crisp while the sky expands above it and terrain reaches the ping strip.
    layer = Image.new('RGBA', (64, 50))
    _DRAWERS[theme](ImageDraw.Draw(layer),scenery)
    image.paste(layer, (0, 8), layer)
    if scenery.night and scenery.cover < 70:
        # These two existing stars sit above every setting's silhouette. Their
        # slow shimmer keeps calm scenes alive without inventing precipitation.
        phase = int(scenery.elapsed/3)
        d = ImageDraw.Draw(image)
        for index,(x,y) in enumerate(((7,15),(51,13))):
            amount = (.30,.12,0,.12)[(phase+index)%4]
            d.point((x,y),fill=blend((141,160,173),scenery.sky,amount))
