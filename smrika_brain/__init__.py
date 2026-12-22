"""Smrika Brain OpenAI-compatible local bridge for Hermes Agent.

Imports are lazy so `python -m smrika_brain.server` does not import the server
module twice (which triggers a runpy RuntimeWarning).
"""

__all__ = ["BridgeConfig", "SmrikaBrainBridge", "create_server"]


def __getattr__(name):
    if name in __all__:
        from smrika_brain import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
