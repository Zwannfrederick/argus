"""Legacy compatibility shim for ``argus_cache`` -> ``zwaan`` (Zwaan Inference).

New code should ``import zwaan`` and use ``zwaan.ZwaanClient`` / ``zwaan.ZwaanClientError``.
This shim delegates directly to :mod:`zwaan` with zero code duplication.
"""

import warnings

from zwaan import SseEvent, ZwaanClient, ZwaanClientError, __version__

warnings.warn(
    "The 'argus_cache' Python module is deprecated; migrate to 'zwaan' (ZwaanClient).",
    DeprecationWarning,
    stacklevel=2,
)

ArgusClient = ZwaanClient
ArgusClientError = ZwaanClientError

__all__ = [
    "ArgusClient",
    "ArgusClientError",
    "SseEvent",
    "ZwaanClient",
    "ZwaanClientError",
    "__version__",
]
