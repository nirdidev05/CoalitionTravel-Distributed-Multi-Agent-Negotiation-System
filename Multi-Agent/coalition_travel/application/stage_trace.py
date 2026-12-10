"""Stage observer: how long each stage of a computation took and what it produced (final mission, P4).

The planning code accepts an optional ``observer``. It is called once per finished stage with the stage
name, its duration and a small dictionary of facts (counts, statuses). Nothing here changes a result:
durations never enter a digest, an observer that is ``None`` costs one comparison, and an observer must
not raise (the planning does not guard against it).

The interface shows these events as the real timeline of a simulation: no stage is animated, each one
is something that ran.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter


@dataclass(frozen=True)
class StageEvent:
    name: str
    seconds: float
    detail: Mapping[str, object] = field(default_factory=dict)


StageObserver = Callable[[StageEvent], None]


@contextmanager
def stage(observer: StageObserver | None, name: str) -> Iterator[dict]:
    """Time a block; the block fills the yielded dictionary with the facts of the stage.

    The event is emitted only when the block ends normally: a stage that failed has no event, the
    exception goes to the caller.
    """
    detail: dict = {}
    started = perf_counter()
    yield detail
    if observer is not None:
        observer(StageEvent(name, perf_counter() - started, detail))
