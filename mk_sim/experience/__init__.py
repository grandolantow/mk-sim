"""Read-only advisory tools. No simulator or device imports at startup."""
from .cards import load_cards, match_cards
from .feedback import record_silicon_observation

__all__ = ["SimAdvisor", "load_cards", "match_cards", "record_silicon_observation"]


def __getattr__(name):
    if name == "SimAdvisor":
        from .sim_advisor import SimAdvisor
        return SimAdvisor
    raise AttributeError(name)
