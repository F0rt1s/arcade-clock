"""Clock adapter and session construction for Bubble Bloom."""
from datetime import datetime
from typing import TYPE_CHECKING
from arcade_clock.display.fonts import Font
from arcade_clock.games.contract import Reachability, LANDING_WINDOW_S
from arcade_clock.games.scene import GameScene
from arcade_clock.games.bubble_bloom.sim import BubbleSim, BubbleState, BubbleInput, BubbleEvent, COMPLETE
from arcade_clock.games.bubble_bloom.ai import BubbleController
from arcade_clock.games.bubble_bloom.render import BubbleRenderer


class BubbleChoreographer:
    def new_session(self, civil: datetime, seed: int) -> GameScene[BubbleState,BubbleInput,BubbleEvent]:
        sim=BubbleSim(civil.hour,civil.minute,seed,civil.second+civil.microsecond/1e6)
        return GameScene(sim,[BubbleController()],BubbleRenderer(Font.builtin('4x6')))

    def outcome_for(self, boundary_civil: datetime) -> str:
        return COMPLETE

    def outcome_of(self, event: BubbleEvent) -> str | None:
        return COMPLETE if event.kind==COMPLETE else None

    def decode(self, state: BubbleState) -> tuple[int,int]:
        return state.hour,state.minute

    def assess(self, state: BubbleState, outcome: str, deadline: float, now: float) -> Reachability:
        if outcome!=COMPLETE or now>deadline+LANDING_WINDOW_S:
            return 'unreachable'
        return 'unknown'


if TYPE_CHECKING:
    from arcade_clock.games.contract import Choreographer
    _conforms: Choreographer[BubbleState,BubbleInput,BubbleEvent]=BubbleChoreographer()
