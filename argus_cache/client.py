"""Legacy compatibility re-export shim for :mod:`zwaan.client`."""

from zwaan.client import SseEvent, ZwaanClient, ZwaanClientError

ArgusClient = ZwaanClient
ArgusClientError = ZwaanClientError

__all__ = ["ArgusClient", "ArgusClientError", "SseEvent", "ZwaanClient", "ZwaanClientError"]
