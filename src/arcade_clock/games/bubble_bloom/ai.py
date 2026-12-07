"""Autonomous joystick player; only this layer knows the minute deadline."""
from arcade_clock.games.contract import Directive
from arcade_clock.games.bubble_bloom.sim import BubbleInput, BubbleState, PLATFORMS, COMPLETE, BUBBLE_RIPE, chain_schedule


def direction(delta: float, tolerance: float = 1.0) -> int:
    return 1 if delta>tolerance else -1 if delta < -tolerance else 0


class BubbleController:
    def decide(self, state: BubbleState, directive: Directive | None,
               now: float, dt: float) -> BubbleInput:
        w=state.world
        hold=bool(directive and now<directive.deadline)
        if w.celebration or (directive and directive.outcome!=COMPLETE):
            return BubbleInput(hold_clear=hold)
        alive=[e for e in w.enemies if e.alive]
        if not alive:
            return BubbleInput()
        tier=min(e.tier for e in alive)
        remaining=directive.deadline-now if directive else 60.0
        ground=PLATFORMS[tier].y
        standing=next((i for i,p in enumerate(PLATFORMS) if abs(w.y-p.y)<.5),tier)
        if standing<tier and remaining>(6-tier)*7+2:
            treats=[f for f in w.fruits if not f.collected and f.tier==standing]
            if treats:
                f=min(treats,key=lambda f: abs(f.x-w.x))
                return BubbleInput(dx=direction(f.x-w.x))
        if w.y>ground+.5:
            # Platforms overlap in the middle, so ascent uses a real jump
            # through their one-way tops and a safe shared landing area.
            dx=direction(48-w.x,3)
            return BubbleInput(dx=dx,jump=dx==0)
        current=[e for e in alive if e.tier==tier]
        free=[e for e in current if not e.captured]
        captive=[e for e in current if e.captured]
        final=tier==5
        # Fruit is an intentional destination between encounters.
        if not captive:
            nearby=[f for f in w.fruits if not f.collected and f.tier==tier
                    and abs(f.x-w.x)<12]
            if nearby:
                f=min(nearby,key=lambda f: abs(f.x-w.x))
                return BubbleInput(dx=direction(f.x-w.x))
        if captive and not free:
            if not all(e.captured>=BUBBLE_RIPE for e in captive):
                treats=[f for f in w.fruits if not f.collected and f.tier==tier]
                if treats:
                    f=min(treats,key=lambda f: abs(f.x-w.x))
                    return BubbleInput(dx=direction(f.x-w.x))
            if final and directive and directive.deadline-now > 5:
                fruit=[f for f in w.fruits if not f.collected and f.tier==tier
                       and abs(f.x-w.x)/21+1.5 < directive.deadline-now]
                if fruit:
                    target_fruit=min(fruit,key=lambda f: abs(f.x-w.x))
                    return BubbleInput(dx=direction(target_fruit.x-w.x))
            ripe=[e for e in captive if e.captured>=BUBBLE_RIPE]
            targets=captive if final else ripe or captive
            target=(sorted(targets,key=lambda e: e.x)[len(targets)//2] if final
                    else min(targets,key=lambda e: abs(e.x-w.x)))
            dx=direction(target.x-w.x,.3 if final else 7)
            duration=max(chain_schedule(w.enemies,w.enemies.index(target)).values())*dt
            ready=not directive or now>=directive.deadline-max(4.0,duration)
            return BubbleInput(dx=dx,pop=abs(target.x-w.x)<=10 and (not final or ready),
                               hold_clear=hold)
        if free:
            target=min(free,key=lambda e: abs(e.x-w.x))
            delta=target.x-w.x
            face=direction(delta,0)
            move=direction(delta,16)
            # Face the target before a stationary shot.
            if w.facing!=face:
                move=face
            return BubbleInput(dx=move,blow=abs(delta)<27)
        return BubbleInput()
