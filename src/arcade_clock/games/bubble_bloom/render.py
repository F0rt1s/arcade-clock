"""Crisp original pixel art for the smoothly scrolling Bubble Bloom garden."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas, Color
from arcade_clock.games.bubble_bloom.sim import PLATFORMS, BUBBLE_RIPE

if TYPE_CHECKING:
    from arcade_clock.games.bubble_bloom.sim import BubbleState

# Rose-led variations with deep plum backgrounds for LED contrast.
THEMES: tuple[tuple[Color, Color, Color, Color], ...] = (
    ((32, 16, 30), (165, 91, 125), (255, 190, 216), (255, 231, 218)),
    ((35, 19, 30), (181, 107, 134), (255, 204, 216), (255, 234, 192)),
    ((29, 17, 37), (148, 103, 163), (238, 191, 237), (255, 210, 229)),
    ((31, 18, 34), (171, 102, 151), (255, 183, 218), (222, 213, 255)),
    ((35, 15, 29), (166, 81, 121), (255, 180, 206), (255, 237, 214)),
)
DRAGON = (
    '..gg.g.',
    '.gggggg',
    '.ggwegw',
    'ggggggg',
    'ggggcc.',
    '.ggccc.',
    '.ggcc..',
    '.gg.gg.',
)
DRAGON_COLORS: dict[str, Color] = {
    'g': (255, 163, 205), 'c': (255, 237, 225),
    'w': (255, 250, 253), 'e': (57, 25, 55),
}


def dragon(c: Canvas, x: int, feet: int, facing: int, frame: int = 0) -> None:
    """Blush dragon with a cream tummy and tiny lilac hair bow."""
    for row, line in enumerate(DRAGON):
        for col, pixel in enumerate(line):
            if pixel == '.':
                continue
            px = x - 3 + (col if facing >= 0 else 6-col)
            py = feet - 8 + row
            if row == 7 and frame // 5 % 2 and col in (1, 5):
                py -= 1
            c.set_pixel(px, py, DRAGON_COLORS[pixel])
    c.set_pixel(x + 2*facing, feet-4, (232, 92, 154))
    bow_x=x-2*facing
    c.set_pixel(bow_x-1, feet-8, (204, 172, 249))
    c.set_pixel(bow_x+1, feet-8, (204, 172, 249))
    c.set_pixel(bow_x, feet-8, (255, 242, 232))


def bubble(c: Canvas, x: int, y: int, radius: int, frame: int, *, ready: bool = False) -> None:
    """Thin outlined bubbles retain the monster silhouette inside."""
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            d = dx*dx+dy*dy
            if (radius-.8)**2 <= d <= (radius+.35)**2:
                color = ((255, 248, 195) if dx+dy < 0 else (255, 202, 156)) if ready else ((255, 227, 245) if dx+dy < 0 else (223, 170, 233))
                c.set_pixel(x+dx, y+dy, color)
    c.set_pixel(x-radius+2, y-radius+1, (248, 255, 255))
    if frame//8 % 2:
        c.set_pixel(x+radius-1, y+radius-2, (251, 222, 244))


class BubbleRenderer:
    def __init__(self, font: Font) -> None:
        self.font = font

    def draw(self, state: BubbleState, canvas: Canvas) -> None:
        c, w = canvas, state.world
        dark, soil, grass, flower = THEMES[w.level % len(THEMES)]
        c.clear(dark)

        def screen(x: float, y: float) -> tuple[int, int]:
            return round(x-w.camera_x), 9+round(y-w.camera_y)

        # Dim distant stems and fireflies move at half camera speed.
        for i in range(11):
            x = round(i*13-w.camera_x*.45) % 76 - 6
            y = round((i*23+11)%119-w.camera_y*.45)
            stem = (dark[0]+12, dark[1]+12, dark[2]+12)
            c.fill_rect(x, y+9, 1, 15, stem)
            c.fill_rect(x-2, y+12, 5, 1, stem)
            c.set_pixel(x+2, y+10, (dark[0]+25, dark[1]+25, dark[2]+25))
        for p in PLATFORMS:
            x, y = screen(p.left, p.y)
            width = round(p.right-p.left)+1
            c.fill_rect(x, y, width, 4, soil)
            c.fill_rect(x, y, width, 1, grass)
            for tx in range(int(p.left)+2, int(p.right), 6):
                sx, _ = screen(tx, p.y)
                c.set_pixel(sx, y+2, dark)
                c.set_pixel(sx+2, y+4, soil)
            for tx in range(int(p.left)+5, int(p.right)-2, 18):
                sx, _ = screen(tx, p.y)
                c.set_pixel(sx, y-1, grass)
                c.set_pixel(sx, y-2, flower)
                c.set_pixel(sx-1, y-2, flower)
                c.set_pixel(sx+1, y-2, flower)
                c.set_pixel(sx, y-3, (255, 237, 174))
        for fruit in w.fruits:
            if fruit.collected:
                continue
            x, y = screen(fruit.x, fruit.y)
            if fruit.kind % 3 == 0:  # Strawberry.
                c.fill_rect(x-2, y-4, 5, 2, (255, 111, 151))
                c.fill_rect(x-1, y-2, 3, 1, (247, 85, 130))
                c.set_pixel(x, y-1, (247, 85, 130))
                c.set_pixel(x, y-5, grass)
                c.set_pixel(x-1, y-3, (255, 237, 183))
            elif fruit.kind % 3 == 1:  # Golden pear.
                c.fill_rect(x-1, y-4, 3, 4, (250, 220, 118))
                c.fill_rect(x-2, y-2, 5, 2, (250, 220, 118))
                c.set_pixel(x, y-5, grass)
                c.set_pixel(x-1, y-2, (255, 250, 195))
            else:  # Wrapped lavender sweet.
                c.fill_rect(x-1, y-4, 3, 3, (203, 168, 255))
                c.set_pixel(x-2, y-3, (250, 203, 249))
                c.set_pixel(x+2, y-3, (250, 203, 249))
                c.set_pixel(x, y-3, (255, 249, 255))
        for enemy in w.enemies:
            if not enemy.alive:
                continue
            x, feet = screen(enemy.x, enemy.y)
            color = ((185, 230, 213), (255, 221, 165), (208, 183, 248))[enemy.kind % 3]
            c.fill_rect(x-1, feet-5, 3, 1, color)
            c.fill_rect(x-2, feet-4, 5, 3, color)
            c.set_pixel(x-1, feet-1, color)
            c.set_pixel(x+1, feet-1, color)
            c.set_pixel(x-1, feet-3, (26, 29, 51))
            c.set_pixel(x+1, feet-3, (26, 29, 51))
            if enemy.captured:
                bubble(c, x, feet-3, 5, w.frame, ready=enemy.captured >= BUBBLE_RIPE)
                if enemy.captured >= BUBBLE_RIPE and w.frame//5 % 2:
                    c.set_pixel(x+6, feet-5, (255, 248, 175))
                    c.set_pixel(x-6, feet-1, (255, 248, 175))
        for shot in w.shots:
            x, y = screen(shot.x, shot.y)
            bubble(c, x, y, 3, w.frame+shot.age)
        x, y = screen(w.x, w.y)
        if w.celebration:
            blend=min(1.0,(75-w.celebration)/15)
            x=round(x+(32-x)*blend)
            y=round(y+(39-abs(math.sin(w.frame/5))*5-y)*blend)
        dragon(c, x, y, w.facing, w.frame if abs(w.vy) < .1 else 0)
        for burst in w.bursts:
            x, y = screen(burst.x, burst.y)
            for i in range(10):
                angle = i*math.tau/10
                radius = 1+burst.age*.35
                px = x+round(math.cos(angle)*radius)
                py = y+round(math.sin(angle)*radius+burst.age*burst.age*.007)
                color = (grass, flower, (255, 241, 175))[i%3]
                fade = max(.15, 1-burst.age/32)
                c.set_pixel(px, py, (int(color[0]*fade), int(color[1]*fade), int(color[2]*fade)))
        if w.celebration:
            for i in range(20):
                px = (i*17+w.frame//3)%64
                py = 10+(i*11+w.frame//2)%53
                c.set_pixel(px, py, (grass, flower, (255, 241, 175))[i%3])
                if i%5==0:
                    c.set_pixel(px-1, py-1, flower)
                    c.set_pixel(px+1, py-1, flower)
                    c.set_pixel(px, py+1, flower)
        # Paint the HUD last: scenery and effects never touch the fixed clock.
        c.fill_rect(0, 0, 64, 9, (24, 12, 25))
        hour = c.clock_hour(state.hour)
        c.draw_text(self.font, 22, 1, (239, 248, 255), f'{hour:02}:{state.minute:02}')
        c.set_pixel(2, 3, flower)
        c.fill_rect(1, 4, 3, 2, flower)
        c.set_pixel(2, 2, grass)
        c.draw_text(self.font, 6, 1, grass, str(w.score//100).zfill(2)[-2:])
        c.draw_text(self.font, 58, 1, flower, str(w.level+1))
        c.fill_rect(0, 8, 64, 1, soil)
        self.draw_garland(state,c)

    def draw_garland(self, state: BubbleState, c: Canvas) -> None:
        """Twelve bubbles track the fraction of enemies popped this garden."""
        w=state.world
        c.fill_rect(0,60,64,4,(24,12,25))
        progress=12*sum(not e.alive for e in w.enemies)/max(1,len(w.enemies))
        for i in range(12):
            x=2+i*5
            amount=max(0.0,min(1.0,progress-i))
            outline=(int(91+142*amount),int(49+100*amount),int(79+116*amount))
            for dx,dy in ((1,0),(2,0),(0,1),(3,1),(0,2),(3,2),(1,3),(2,3)):
                c.set_pixel(x+dx,60+dy,outline)
            # Bottom then top; partial filling makes every enemy pop visible.
            for j,(dx,dy) in enumerate(((1,2),(2,2),(1,1),(2,1))):
                fill=max(0.0,min(1.0,amount*4-j))
                c.set_pixel(x+dx,60+dy,
                            (int(24+231*fill),int(12+165*fill),int(25+185*fill)))
            if w.celebration>57 and (i+w.frame//3)%4==0:
                c.set_pixel(x+1,60,(255,239,249))
                c.set_pixel(x+2,61,(255,215,237))
