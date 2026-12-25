"""Tell KohakuTerrarium what is known of a request before its answer begins.

It says so in the chat when nothing has come for a while. KohakuTerrarium 2.x does not
ask; there these do nothing. Call them in the task that runs the step or the turn.
"""

try:
    from kohakuterrarium.llm.stream.signs import Sign, tell_sign
except ImportError:
    tell_sign = None


def works() -> None:
    """The service gave a sign of life."""
    if tell_sign is not None:
        tell_sign(Sign.WORKS)


def thinks() -> None:
    """The model thinks."""
    if tell_sign is not None:
        tell_sign(Sign.THINKS)
