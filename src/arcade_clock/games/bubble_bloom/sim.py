"""Platform and bubble physics. Only legal player input can clear a garden."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math

DT = 1/30
COMPLETE = 'bubble_clear'
BUBBLE_RIPE = 76


@dataclass(frozen=True)
class Platform:
    left: int
    right: int
    y: int


PLATFORMS = tuple(Platform(4 if i%2==0 else 12, 84 if i%2==0 else 92, 104-i*16)
                  for i in range(6))


@dataclass(frozen=True)
class BubbleInput:
    dx: int = 0
    jump: bool = False
    blow: bool = False
    pop: bool = False
    hold_clear: bool = False


@dataclass(frozen=True)
class Enemy:
    x: float
    y: float
    tier: int
    kind: int
    captured: int = 0
    alive: bool = True
    pop_in: int = 0


@dataclass(frozen=True)
class Shot:
    x: float
    y: float
    vx: float
    age: int = 0


def chain_schedule(enemies: Sequence[Enemy], origin: int) -> dict[int, int]:
    """Shortest wave arrival through ripe bubbles, travelling six pixels/tick."""
    arrivals={origin: 0}
    pending={origin}
    while pending:
        i=min(pending,key=lambda j: arrivals[j])
        pending.remove(i)
        e=enemies[i]
        for j,n in enumerate(enemies):
            gap=abs(n.x-e.x)
            if j==i or not n.alive or n.captured<BUBBLE_RIPE or n.tier!=e.tier or gap>32:
                continue
            delay=arrivals[i]+max(2,math.ceil((gap-1e-9)/6))
            if delay<arrivals.get(j,10000):
                arrivals[j]=delay
                pending.add(j)
    return arrivals


@dataclass(frozen=True)
class Fruit:
    x: float
    y: float
    tier: int
    kind: int
    collected: bool = False


@dataclass(frozen=True)
class Burst:
    x: float
    y: float
    age: int = 0


@dataclass(frozen=True)
class World:
    hour: int
    minute: int
    seed: int
    frame: int
    x: float
    y: float
    facing: int
    vy: float
    camera_x: float
    camera_y: float
    enemies: tuple[Enemy, ...]
    shots: tuple[Shot, ...] = ()
    fruits: tuple[Fruit, ...] = ()
    bursts: tuple[Burst, ...] = ()
    level: int = 0
    score: int = 0
    celebration: int = 0
    cooldown: int = 0
    invulnerable: int = 0
    deaths: int = 0
    minute_ticks: int = 0
    pending_clear: bool = False


@dataclass(frozen=True)
class BubbleState:
    _read: Callable[[], World]

    @property
    def world(self) -> World:
        return self._read()

    @property
    def hour(self) -> int:
        return self.world.hour

    @property
    def minute(self) -> int:
        return self.world.minute


@dataclass(frozen=True)
class BubbleEvent:
    kind: str


def layout(hour: int, minute: int, seed: int, elapsed: float = 0, frame: int = 0) -> World:
    level = (hour*60+minute) % 5
    # Civil time seeds a plausible in-progress cold start, never a live tick.
    cleared = min(15, math.ceil(elapsed/3.1))
    enemies = tuple(Enemy(float((24,48,72)[j]), float(p.y), tier,
                          (tier+j+seed+level)%3, alive=tier*3+j>=cleared)
                    for tier,p in enumerate(PLATFORMS) for j in range(3))
    tier = cleared//3
    x = 14.0 if tier%2==0 else 82.0
    if elapsed > 0:
        x = enemies[cleared].x-12
    if elapsed >= 52:
        enemies = tuple(replace(e, captured=BUBBLE_RIPE, y=e.y-6) if e.alive else e for e in enemies)
        x = 48.0
    if elapsed >= 59.8:
        # Join the tail of an already unfolding finale: only its last bubble
        # remains. A fresh full chain cannot fit in the final fraction second.
        enemies=tuple(replace(e,alive=e.alive and i==16) for i,e in enumerate(enemies))
    y = float(PLATFORMS[tier].y)
    fruits = tuple(Fruit(float(40 if i%2==0 else 58),float(p.y-3),i,(i+seed)%4)
                   for i,p in enumerate(PLATFORMS))
    fruits += tuple(Fruit(float(x),float(p.y-3),i,(i+seed+1)%4)
                    for i,p in enumerate(PLATFORMS) for x in (p.left+5,p.right-5))
    return World(hour,minute,seed,frame,x,y,1,0,max(0,min(32,x-32)),
                 max(0,min(61,y-43)),enemies,fruits=fruits,level=level,
                 minute_ticks=int(elapsed*30))


def camera_axis(current: float, subject: float, lower: float, upper: float, limit: float) -> float:
    """A dead zone filters little hops; eased movement never exceeds 1px/tick."""
    target = current
    if subject-current < lower:
        target = subject-lower
    elif subject-current > upper:
        target = subject-upper
    target = max(0.0,min(limit,target))
    delta = target-current
    return current + max(-1.0,min(1.0,delta*.16))


class BubbleSim:
    def __init__(self, hour: int, minute: int, seed: int, elapsed_s: float = 0) -> None:
        self._world = layout(hour,minute,seed,elapsed_s)
        self._state = BubbleState(lambda: self._world)

    @property
    def state(self) -> BubbleState:
        return self._state

    def tick(self, inputs: Sequence[BubbleInput], dt: float) -> tuple[BubbleEvent, ...]:
        if len(inputs)!=1 or not math.isclose(dt,DT,abs_tol=1e-12):
            raise ValueError('Bubble Bloom requires one input at 30 FPS')
        action=inputs[0]
        if (not isinstance(action,BubbleInput) or type(action.dx) is not int
                or action.dx not in (-1,0,1)
                or any(type(b) is not bool for b in (action.jump,action.blow,action.pop,action.hold_clear))):
            raise ValueError('Expected a horizontal direction and boolean buttons')
        w=self._world
        if w.celebration:
            # A held results screen can only follow a real garden clear.
            # The controller releases it at the boundary; physics has no clock.
            events=[]
            if w.pending_clear and not action.hold_clear:
                total=(w.hour*60+w.minute+1)%1440
                w=replace(w,hour=total//60,minute=total%60,pending_clear=False,minute_ticks=-1)
                events.append(BubbleEvent(COMPLETE))
            # Tour back down the cleared garden beneath the celebration.
            # Carry the easing tail into the next round instead of snapping.
            cx=camera_axis(w.camera_x,0,0,0,32)
            cy=camera_axis(w.camera_y,61,0,0,61)
            self._world = (replace(layout(w.hour,w.minute,w.seed,frame=w.frame+1),
                                   camera_x=cx,camera_y=cy,minute_ticks=w.minute_ticks+1)
                           if w.celebration==1 and not w.pending_clear else replace(w,celebration=max(1,w.celebration-1),
                                                           frame=w.frame+1,camera_x=cx,camera_y=cy,
                                                           minute_ticks=w.minute_ticks+1,
                                                           bursts=tuple(replace(b,age=b.age+1) for b in w.bursts if b.age<23)))
            return tuple(events)
        events=[]
        x=max(5.0,min(91.0,w.x+action.dx*.7))
        facing=action.dx or w.facing
        grounded=any(abs(w.y-p.y)<.001 and p.left<=w.x<=p.right for p in PLATFORMS)
        vy=-2.7 if action.jump and grounded else w.vy
        vy+=.18
        y=w.y+vy
        if vy>=0:
            for p in reversed(PLATFORMS):
                if p.left<=x<=p.right and w.y<=p.y<=y:
                    y,vy=float(p.y),0.0
                    break
        if y>108:
            x,y,vy=14.0,104.0,0.0
        cooldown=max(0,w.cooldown-1)
        shots=[replace(b,x=b.x+b.vx,y=b.y-(.12 if b.age>18 else 0),age=b.age+1)
               for b in w.shots if b.age<65 and 0<b.x<96]
        if action.blow and cooldown==0:
            shots.append(Shot(x+facing*4,y-4,facing*1.25))
            cooldown=18
            events.append(BubbleEvent('blow'))
        enemies=list(w.enemies)
        crown=all(not e.alive or (e.tier==5 and e.captured) for e in enemies)
        drift=(math.sin((w.frame+1)/24)-math.sin(w.frame/24))*7 if crown else 0.0
        for i,e in enumerate(enemies):
            if not e.alive:
                continue
            if e.captured:
                enemies[i]=replace(e,x=e.x+drift,captured=e.captured+1,
                                   y=max(PLATFORMS[e.tier].y-6.0,e.y-.15))
            else:
                # Tiny local patrols make catching a moving target readable.
                home=(24,48,72)[i%3]
                nx=home+math.sin((w.frame+i*19)/28)*3
                enemies[i]=replace(e,x=nx)
        remaining_shots=[]
        for b in shots:
            victim=next((i for i,e in enumerate(enemies) if e.alive and not e.captured
                         and abs(e.x-b.x)<4 and abs(e.y-3-b.y)<5),None)
            if victim is None:
                remaining_shots.append(b)
            else:
                enemies[victim]=replace(enemies[victim],captured=1)
                events.append(BubbleEvent('capture'))
        bursts=[replace(b,age=b.age+1) for b in w.bursts if b.age<23]
        fruits=list(w.fruits)
        due=[i for i,e in enumerate(enemies) if e.alive and e.pop_in==1]
        chain_active=any(e.alive and e.pop_in for e in enemies)
        enemies=[replace(e,pop_in=max(0,e.pop_in-1)) for e in enemies]
        if action.pop and not chain_active:
            hit=next((i for i,e in enumerate(enemies) if e.alive and e.captured>=BUBBLE_RIPE
                      and abs(e.x-x)<=10 and abs(e.y-3-(y-4))<=12),None)
            if hit is not None:
                for i,delay in chain_schedule(enemies,hit).items():
                    if delay==0:
                        due.append(i)
                    else:
                        enemies[i]=replace(enemies[i],pop_in=delay)
        for i in due:
            e=enemies[i]
            enemies[i]=replace(e,alive=False,pop_in=0)
            bursts.append(Burst(e.x,e.y-3))
            fruits.append(Fruit(e.x,float(PLATFORMS[e.tier].y-3),e.tier,(i+w.level)%4))
            events.append(BubbleEvent('pop'))
        score=w.score
        for i,f in enumerate(fruits):
            if not f.collected and abs(f.x-x)<=4 and abs(f.y-(y-3))<=5:
                fruits[i]=replace(f,collected=True)
                score+=100
                events.append(BubbleEvent('fruit'))
        invulnerable=max(0,w.invulnerable-1)
        deaths=w.deaths
        if not invulnerable and any(e.alive and not e.captured and abs(e.x-x)<4
                                    and abs(e.y-y)<5 for e in enemies):
            invulnerable=60
            deaths+=1
            events.append(BubbleEvent('bump'))
            # A soft knockback rather than an off-screen respawn.
            x=max(5.0,min(91.0,x-facing*5))
        hour,minute,celebration=w.hour,w.minute,0
        if not any(e.alive for e in enemies):
            celebration=75
            if not action.hold_clear:
                total=(hour*60+minute+1)%1440
                hour,minute=total//60,total%60
                events.append(BubbleEvent(COMPLETE))
        final_cluster=all(not e.alive or (e.tier==5 and e.captured) for e in enemies)
        cluster_x=(min(e.x for e in enemies[-3:])+max(e.x for e in enemies[-3:]))/2
        cluster_x=max(x-22,min(x+22,cluster_x))
        camera_x=(camera_axis(w.camera_x,cluster_x,32,32,32) if final_cluster
                  else camera_axis(w.camera_x,x,23,41,32))
        self._world=World(hour,minute,w.seed,w.frame+1,x,y,facing,vy,
                          camera_x,
                          camera_axis(w.camera_y,y,24,40,61),tuple(enemies),
                          tuple(remaining_shots),tuple(fruits),tuple(bursts),w.level,
                          score,celebration,cooldown,invulnerable,deaths,
                          0 if celebration and not action.hold_clear else w.minute_ticks+1,
                          bool(celebration and action.hold_clear))
        return tuple(events)
