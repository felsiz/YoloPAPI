"""Glide-slope logic: number of white lights -> PAPI state, angle band and pilot advice.
Every frame is read on its own (no smoothing over frames)."""
from . import config


def glide_state(white):
    """State dict for 0..4 white lights (see config.GLIDE_STATES), or None if unreadable."""
    return None if white is None else config.GLIDE_STATES.get(int(white))
