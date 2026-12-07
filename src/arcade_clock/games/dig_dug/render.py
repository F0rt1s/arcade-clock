"""Original pixel artwork for the 64 × 64 underground stage."""
import numpy as np
from arcade_clock.display.fonts import Font
from arcade_clock.display.framebuffer import Canvas, Color
from arcade_clock.games.dig_dug.sim import DigState, fire_cells, ROWS, JewelKind

SOIL = ((133, 69, 31), (172, 81, 36), (150, 61, 41), (118, 47, 48),
        (102, 47, 72), (87, 44, 82), (63, 49, 86), (48, 55, 91),
        (41, 67, 84), (37, 76, 79), (35, 84, 78), (29, 66, 67))

# Distinct cuts as well as colours make each 5x5 stone readable on the matrix.
GEM_SHAPES: dict[JewelKind, tuple[str, ...]] = {
    'ruby': ('01110', '11111', '11111', '01110', '00100'),
    'emerald': ('01110', '11111', '11111', '11111', '01110'),
    'sapphire': ('00100', '01110', '11111', '01110', '00100'),
    'diamond': ('11111', '11111', '01110', '01110', '00100'),
}
GEM_COLOURS: dict[JewelKind, tuple[Color, Color, Color]] = {
    'ruby': ((242, 61, 104), (255, 191, 205), (162, 34, 80)),
    'emerald': ((44, 208, 113), (180, 255, 197), (20, 128, 86)),
    'sapphire': ((75, 126, 251), (190, 220, 255), (46, 66, 179)),
    'diamond': ((126, 231, 244), (244, 255, 255), (64, 159, 201)),
}

class DigRenderer:
    def __init__(self, font: Font) -> None:
        self.font = font
        self.gems = {kind: np.array([[pixel == "1" for pixel in row] for row in shape],
                                    dtype=np.bool_) for kind, shape in GEM_SHAPES.items()}
        self.bodies = []
        for radius in (2, 3, 4, 5, 5):
            yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
            self.bodies.append(xx*xx + yy*yy <= radius*radius + 1)

    def draw(self, s: DigState, canvas: Canvas) -> None:
        c = canvas
        camera = int(s.camera)
        c.clear((10, 14, 29))
        c.fill_rect(0, 9-camera, 64, 2, (25, 48, 67))
        c.fill_rect(0, 10-camera, 64, 2, (96, 167, 80))
        for x in (7, 8, 51, 52, 53):
            c.set_pixel(x, (8 if x % 2 else 9)-camera, (165, 205, 114))
        for row in range(max(0, (camera-3)//6), min(ROWS, (camera+48)//6+1)):
            for col in range(10):
                x, y = 2 + col*6, 12 + row*6-camera
                colour = s.level.palette[row*len(s.level.palette)//ROWS]
                c.fill_rect(x, y, 6, 6, colour)
                if s.dug(col, row):
                    c.fill_rect(x, y, 6, 6, (20, 17, 29))
                    c.set_pixel(x+1, y+5, (45, 28, 37))
                else:
                    c.set_pixel(x+(col*3+row+s.seed)%5, y+2, (min(255, colour[0]+22), min(255, colour[1]+22), min(255, colour[2]+22)))
                    c.set_pixel(x+4, y+5, (max(0, colour[0]-18), max(0, colour[1]-18), max(0, colour[2]-18)))
        # Each stage has its own terrain silhouettes, not just recoloured dirt.
        for col, row in s.level.walls:
            x, y = 2+col*6, 12+row*6-camera
            if s.level_id == 1:
                c.fill_rect(x+1, y+1, 4, 5, (83, 169, 208))
                c.fill_rect(x+2, y, 2, 5, (174, 239, 247))
                c.set_pixel(x+4, y+3, (85, 108, 200))
            else:
                c.fill_rect(x, y, 6, 6, (114, 119, 87))
                c.fill_rect(x+1, y+1, 4, 1, (179, 172, 113))
                c.fill_rect(x+2, y+4, 4, 1, (53, 73, 46))
        for col, row in s.level.roots:
            if not s.dug(col, row):
                x, y = 2+col*6, 12+row*6-camera
                c.fill_rect(x+2, y, 2, 6, (153, 106, 57))
                c.fill_rect(x, y+2, 6, 1, (191, 146, 74))
                c.set_pixel(x+1, y, (156, 186, 77))
        if s.level_id == 2:
            for row in range(max(0,(camera-3)//6), min(ROWS,(camera+48)//6+1)):
                for col in (0, 3, 6, 9):
                    if not s.dug(col,row):
                        x, y = 3+col*6, 13+row*6-camera
                        c.fill_rect(x, y, 3, 1, (188, 230, 239))
                        c.set_pixel(x+1, y+1, (139, 203, 223))
        for col, row in s.level.vents:
            x, y = 2+col*6, 12+row*6-camera
            phase = (s.frame+row*11)%180
            c.fill_rect(x, y+1, 6, 4, (39, 23, 31))
            c.fill_rect(x+1, y+2, 4, 2,
                        (255, 117, 30) if phase>=100 else (130, 57, 37))
            if phase>=75:
                c.set_pixel(x+2, y, (255, 206, 86))
        for jewel in s.jewels:
            if jewel.collected:
                continue
            jx, jy = 5+jewel.x*6, 15+jewel.y*6-camera
            self.draw_jewel(c, jewel.kind, jx, jy, (s.frame//8+jewel.y)%5 == 0)
        px, py = 2+s.x*6+3, 12+s.y*6+3-camera
        if s.hose_timer:
            dx, dy = s.hose
            # Pump hits stop at the nearest living target. Draw up to its
            # centre; the body drawn below covers the attached hose tip.
            reach = 17
            for enemy in s.enemies:
                ex, ey = enemy.x-s.x, enemy.y-s.y
                distance = ex*dx + ey*dy
                if enemy.alive and ex*dy == ey*dx and 0 < distance <= 3:
                    reach = min(reach, distance*6)
            for k in range(1, reach+1):
                tx, ty = s.x + dx*((k+2)//6), s.y + dy*((k+2)//6)
                if not (0 <= tx < 10 and 0 <= ty < ROWS) or not s.dug(tx, ty):
                    break
                c.set_pixel(px+dx*k, py+dy*k, (226, 235, 206))
                if k % 4 == s.frame % 4:
                    c.set_pixel(px+dx*k, py+dy*k, (255, 196, 76))
        for fx, fy in fire_cells(s):
            x, y = 2+fx*6, 12+fy*6-camera
            c.fill_rect(x, y+2, 6, 2, (246, 109, 43))
            c.fill_rect(x+1, y+3, 4, 1, (255, 220, 108))
            c.set_pixel(x+(s.frame%3), y+1, (249, 163, 56))
        for enemy in s.enemies:
            if not enemy.alive:
                continue
            ex, ey = 5+enemy.x*6, 15+enemy.y*6-camera
            radius = min(5, 2+enemy.inflation)
            body = (92, 204, 120) if enemy.dragon else (236, 95, 119)
            c.draw_mask(self.bodies[enemy.inflation], ex-radius, ey-radius, body)
            if enemy.dragon:
                c.set_pixel(ex-2, ey-2, (218, 231, 98))
                c.set_pixel(ex+2, ey-2, (218, 231, 98))
            c.fill_rect(ex-2, ey-1, 5, 2, (245, 225, 198))
            c.set_pixel(ex-1, ey-1, (25, 30, 45))
            c.set_pixel(ex+1, ey-1, (25, 30, 45))
            c.set_pixel(ex-1, ey+2, (46, 34, 61))
            c.set_pixel(ex+1, ey+2, (46, 34, 61))
        for burst in s.bursts:
            age = burst.age
            ex, ey = 5+burst.x*6, 15+burst.y*6-camera
            base = (92, 232, 145) if burst.dragon else (255, 113, 151)
            colour = (base[0]*(24-age)//24, base[1]*(24-age)//24,
                      base[2]*(24-age)//24)
            for i, (dx, dy) in enumerate(((1,0),(-1,0),(0,1),(0,-1),
                                         (1,1),(-1,1),(1,-1),(-1,-1))):
                particle_radius = 2 + age*(3 if i < 4 else 2)/6
                tx = ex + round(dx*particle_radius)
                ty = ey + round(dy*particle_radius + age*age/90)
                c.set_pixel(tx, ty, colour)
                if age < 7:
                    c.set_pixel(tx-dx, ty-dy, (255, 239, 192))
            if age < 3:
                c.fill_rect(ex-1, ey-1, 3, 3, (255, 248, 218))
        rx = 2+s.trap*6 + (s.frame % 2 if s.rock_phase == 'shake' else 0)
        ry = 12+s.rock_y-camera
        c.fill_rect(rx-1, ry+1, 8, 4, (113, 134, 158))
        c.fill_rect(rx, ry, 6, 6, (143, 158, 170))
        c.fill_rect(rx+1, ry, 3, 1, (210, 218, 210))
        c.set_pixel(rx+4, ry+3, (63, 77, 106))
        c.set_pixel(rx+3, ry+4, (63, 77, 106))
        # Helmet, visor, blue overalls and walking red boots.
        c.fill_rect(px-2, py-2, 5, 2, (246, 239, 215))
        c.fill_rect(px-1, py, 3, 2, (72, 171, 230))
        c.set_pixel(px+1, py-1, (29, 37, 61))
        c.set_pixel(px+2, py-2, (255, 205, 79))
        c.set_pixel(px-1, py+2, (241, 91, 68))
        c.set_pixel(px+1, py+2-(s.frame//3%2 if s.cooldown else 0), (241, 91, 68))
        if s.dust:
            c.set_pixel(px-3, py+2, (234, 155, 76))
            c.set_pixel(px+3, py+3, (245, 190, 100))
        if s.celebration:
            for i in range(12):
                x = (s.trap*6+i*11+s.frame*2)%60+2
                y = 20+(i*7+s.frame)%41
                c.set_pixel(x, y, (255, 207, 82))
            c.fill_rect(16, 33, 32, 9, (20, 17, 29))
            c.draw_text(self.font, 18, 35, (255, 209, 102), 'BONUS!')
        # Last draw keeps the civil register readable throughout every effect.
        c.fill_rect(0, 0, 64, 9, (10, 14, 29))
        hour = getattr(c, 'clock_hour', lambda h: h)(s.hour)
        c.draw_text(self.font, 22, 1, (255, 240, 199), f'{hour:02}:{s.minute:02}')
        c.fill_rect(2, 2, 5, 2, (57, 191, 225))
        c.fill_rect(3, 4, 3, 1, (91, 218, 245))
        c.set_pixel(4, 5, (91, 218, 245))
        bonus_colour = (232, 255, 250) if s.bonus_flash else (74, 151, 173)
        c.draw_text(self.font, 8, 1, bonus_colour, f'{s.bonus:03}')
        c.draw_text(self.font, 50, 1, (113, 140, 133), f'L{s.level_id+1}')
        self.draw_fuse(s, c)

    def draw_fuse(self, state: DigState, canvas: Canvas) -> None:
        # Sixty pixels burn in sixty seconds. The two-pixel safety tail makes
        # the last-moment escape visible before the successful crush snuffs it.
        canvas.fill_rect(0, 61, 64, 3, (10, 14, 29))
        burned = 60 if state.celebration else min(60, int(state.fuse_seconds))
        for x in range(1, 63):
            colour = (48, 37, 32) if x <= burned else (
                (199, 151, 77) if x % 2 else (240, 196, 108))
            canvas.set_pixel(x, 62, colour)
        if state.celebration:
            canvas.set_pixel(61, 61, (102, 108, 110))
            return
        tip = 1 + burned
        canvas.set_pixel(tip, 62, (255, 248, 187))
        canvas.set_pixel(tip, 61, (255, 132, 42))
        canvas.set_pixel(tip, 63, (238, 76, 28))
        flicker = -1 if state.frame % 6 < 3 else 1
        canvas.set_pixel(tip+flicker, 61, (255, 192, 65))

    def draw_jewel(self, canvas: Canvas, kind: JewelKind, x: int, y: int,
                   sparkle: bool = False) -> None:
        body, light, shade = GEM_COLOURS[kind]
        canvas.draw_mask(self.gems[kind], x-2, y-2, body)
        canvas.set_pixel(x, y+1, shade)
        canvas.set_pixel(x-1, y-1, light)
        canvas.set_pixel(x, y-2, light)
        if kind == 'emerald':
            canvas.fill_rect(x-1, y-1, 1, 3, light)
        elif kind == 'diamond':
            canvas.fill_rect(x-1, y-2, 3, 1, light)
        if sparkle:
            canvas.set_pixel(x+2, y-2, (244, 255, 255))
