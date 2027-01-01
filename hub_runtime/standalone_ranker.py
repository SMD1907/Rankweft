"""Lazy standalone reranker, serialized across concurrent first requests."""

import os
import threading
from contextlib import contextmanager
from pathlib import Path

from .bulk import ROOT
from .reranking import Reranker, start_session


def build(root):
    return Reranker(*start_session(root))


class LazyReranker:
    def __init__(self, root=None, *, preparer=None, factory=build):
        self.root = Path(root or os.getenv('NPU_MODEL_DIR', ROOT / 'model')).expanduser().resolve()
        self.preparer = preparer
        self.factory = factory
        self.lock = threading.Condition(threading.RLock())
        self.cancelled = threading.Event()
        self.instance = None
        self.active = 0

    def get(self):
        return self.instance

    def load(self):
        with self.lock:
            if self.cancelled.is_set():
                raise RuntimeError('Standalone server is shutting down')
            if self.instance is None:
                if self.preparer:
                    self.preparer(self.root, self.cancelled)
                if self.cancelled.is_set():
                    raise RuntimeError('Standalone server is shutting down')
                self.instance = self.factory(self.root)
            return self.instance

    @contextmanager
    def use(self):
        with self.lock:
            instance = self.load()
            self.active += 1
        try:
            yield instance
        finally:
            with self.lock:
                self.active -= 1
                self.lock.notify_all()

    def close(self):
        self.cancelled.set()
        with self.lock:
            self.lock.wait_for(lambda: not self.active)
            instance, self.instance = self.instance, None
            if instance is not None:
                instance.close(wait=True)
