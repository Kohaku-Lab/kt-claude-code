"""Tell KohakuTerrarium what is known of a request before its answer begins.

It says so in the chat when nothing has come for a while. KohakuTerrarium 2.x does not
ask; there these do nothing. Call them in the task that runs the step or the turn.
"""

try:
    from kohakuterrarium.llm.stream.signs import Sign, tell_sign
except ImportError:
    tell_sign = None
try:
    from kohakuterrarium.llm.stream.signs import tell_again
except ImportError:
    tell_again = None


def works() -> None:
    """The service gave a sign of life."""
    if tell_sign is not None:
        tell_sign(Sign.WORKS)


def thinks() -> None:
    """The model thinks."""
    if tell_sign is not None:
        tell_sign(Sign.THINKS)


class Tries:
    """Counts how often one step asks a service again that did not answer.

    The CLI asks again by itself; when it gave up, the step goes to a new CLI up to
    ``steps`` times, which does the same. KohakuTerrarium is told one number for both.
    """

    def __init__(self, steps: int = 0) -> None:
        self._steps = steps
        self._gone = 0
        # Requests of one CLI, known once it asks again.
        self._each = 1

    def cli(self, attempt: int, of: int) -> None:
        """The CLI asks again, for the ``attempt``-th time of ``of``."""
        self._each = of + 1
        self._tell(attempt)

    def step(self) -> None:
        """The step goes to a new CLI."""
        self._gone += 1
        self._tell(0)

    def _tell(self, attempt: int) -> None:
        if tell_again is not None:
            most = (self._steps + 1) * self._each - 1
            tell_again(self._gone * self._each + attempt, most)
