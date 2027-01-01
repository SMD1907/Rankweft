"""One-at-a-time model lifetime manager, responsive during native NPU compilation."""

from __future__ import annotations

import gc
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4


@dataclass(frozen=True)
class ModelSpec:
    name: str
    backend: str
    engine: str
    graph: str
    seq: int | None
    batch: int | None
    available: bool
    external: bool = False
    kind: str = 'embedding'
    startup_timeout: float | None = None


class HubBusy(RuntimeError):
    pass


class ModelManager:
    def __init__(self, root=None, factory=None, *, idle_seconds=None, idle_overrides=None, preparer=None):
        self.root = Path(root).expanduser().resolve() if root is not None else None
        self._factory = factory or self._build
        self._preparer = preparer
        self._cancel_prepare = threading.Event()
        self._cond = threading.Condition()
        self._loaded_name = None
        self._engine = None
        self._active = 0
        self._busy = False
        self._jobs = {}
        self._error = None
        self._error_model = None
        self._started = None
        self._startup_seconds = None
        self._idle_seconds = idle_seconds
        self._idle_overrides = idle_overrides or {}
        self._idle_timer = None
        self._expires = None
        self._closing = False

    def catalog(self):
        raise NotImplementedError

    def _build(self, spec):
        raise NotImplementedError

    def _can_prepare(self, spec):
        return self._preparer is not None and not spec.external and spec.engine in ('onnx', 'optimized')

    def _needs_prepare(self, spec):
        return not spec.available

    def idle_seconds(self, name):
        return self._idle_overrides.get(name, self._idle_seconds)

    def idle(self):
        with self._cond:
            return not self._busy and self._engine is None and not self._closing

    def status(self):
        with self._cond:
            ready = self._is_ready()
            name = self._loaded_name if ready else None
            instance = self._engine if ready else None
            result = {
                'loaded': name,
                'state': 'loading' if self._busy else ('ready' if instance else 'idle'),
                'active_requests': self._active,
                'last_error': self._error,
                'error_model': self._error_model,
                'startup_seconds': self._startup_seconds,
                'jobs': [dict(job) for job in list(self._jobs.values())[-15:]],
            }
            if instance is not None:
                result['model_status'] = instance.status()
            if self.idle_seconds(name) is not None or self._idle_overrides:
                result['idle_seconds_remaining'] = (
                    max(0, round(self._expires - time.monotonic(), 1)) if self._expires is not None else None
                )
            return result

    def listed(self):
        loaded = self.status()['loaded']
        return [{**asdict(spec), 'loaded': spec.name == loaded} for spec in self.catalog().values()]

    def job(self, id):
        with self._cond:
            return dict(self._jobs[id]) if id in self._jobs else None

    def wait_job(self, job_id, timeout):
        """Return a terminal snapshot, or None without cancelling a running switch."""
        with self._cond:
            job = self._jobs[job_id]
            if self._cond.wait_for(lambda: job['state'] in ('ready', 'failed', 'unloaded'), timeout):
                return dict(job)
            return None

    def job_elapsed(self, job):
        return (
            round(time.monotonic() - self._started, 1)
            if job['state'] in ('queued', 'downloading', 'draining', 'compiling_or_loading')
            else job['elapsed_seconds']
        )

    def schedule(self, name=None, *, unload=False):
        specs = self.catalog()
        if not unload:
            if name not in specs:
                raise KeyError(f'Unknown model {name}. GET /api/tags to list models')
            if not specs[name].available and not self._can_prepare(specs[name]):
                raise FileNotFoundError(f'{name}: runtime or model files unavailable: {specs[name].graph}')
        with self._cond:
            if self._busy or self._closing:
                raise HubBusy('Another model load/unload is in progress')
            if unload and name and name != self._loaded_name:
                raise KeyError('Requested model is not loaded')
            if not unload and self._loaded_name == name and self._is_ready():
                self._arm_idle()
                return {'job_id': None, 'state': 'ready', 'model': name}
            self._cancel_idle()
            id = uuid4().hex[:12]
            job = {
                'id': id,
                'operation': 'unload' if unload else 'load',
                'model': name,
                'state': 'queued',
                'elapsed_seconds': 0,
                'error': None,
            }
            self._jobs[id] = job
            self._busy = True
            self._started = time.monotonic()
            self._error = self._error_model = None
        threading.Thread(
            target=self._switch,
            args=(id, None if unload else specs[name]),
            daemon=True,
            name=f'hub-model-{id}',
        ).start()
        return {'job_id': id, 'state': 'queued', 'model': name}

    def _switch(self, id, spec):
        with self._cond:
            job = self._jobs[id]
        error = None
        try:
            if spec is not None and self._needs_prepare(spec):
                with self._cond:
                    job['state'] = 'downloading'
                self._preparer(spec, self._cancel_prepare)
                if self._cancel_prepare.is_set():
                    raise RuntimeError('Model download cancelled during shutdown')
                spec = self.catalog()[spec.name]
                if not spec.available:
                    raise FileNotFoundError(f'{spec.name}: prepared model is unavailable: {spec.graph}')
            with self._cond:
                job['state'] = 'draining'
                self._cond.wait_for(lambda: not self._active or self._closing)
                if self._closing:
                    raise RuntimeError('Model server is shutting down')
                old, self._engine = self._engine, None
                self._loaded_name = None
            if old is not None:
                old.close(wait=True)
                del old
                gc.collect()
            if spec is not None:
                with self._cond:
                    job['state'] = 'compiling_or_loading'
                fresh = self._factory(spec)
                with self._cond:
                    self._engine = fresh
                    self._loaded_name = spec.name
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            logging.getLogger(__name__).exception('Model %s %s failed', job['model'], job['operation'])
        finally:
            with self._cond:
                elapsed = round(time.monotonic() - self._started, 2)
                if error:
                    self._error, self._error_model = error, job['model']
                    job['error'], job['state'] = error, 'failed'
                else:
                    job['state'] = 'ready' if spec else 'unloaded'
                    self._startup_seconds = elapsed
                job['elapsed_seconds'] = elapsed
                self._busy = False
                self._arm_idle()
                self._cond.notify_all()

    def _is_ready(self):
        return self._engine is not None

    def _cancel_idle(self):
        if self._idle_timer is not None:
            self._idle_timer.cancel()
        self._idle_timer = self._expires = None

    def _arm_idle(self):
        seconds = self.idle_seconds(self._loaded_name)
        if seconds is None or self._closing or self._busy or self._active or not self._engine:
            return
        self._cancel_idle()
        deadline = time.monotonic() + seconds
        self._expires = deadline
        self._idle_timer = threading.Timer(seconds, self._expire, args=(deadline,))
        self._idle_timer.daemon = True
        self._idle_timer.start()

    def _expire(self, deadline):
        with self._cond:
            if self._expires == deadline and not self._closing:
                self.schedule(unload=True)

    def close(self):
        with self._cond:
            self._closing = True
            self._cancel_prepare.set()
            self._cancel_idle()
            self._cond.notify_all()
            self._cond.wait_for(lambda: not self._busy and not self._active)
            engine, self._engine = self._engine, None
            self._loaded_name = None
        if engine is not None:
            engine.close(wait=True)

    @contextmanager
    def use(self, requested=None, *, autoload=False):
        with self._cond:
            if self._closing:
                raise HubBusy('Model server is shutting down')
            if autoload:
                if self._busy and next(reversed(self._jobs.values()))['operation'] == 'unload':
                    self._cond.wait_for(
                        lambda: not self._busy or next(reversed(self._jobs.values()))['operation'] == 'load'
                    )
                if self._busy:
                    pending = next(reversed(self._jobs.values()))
                    if pending['model'] != requested:
                        raise HubBusy('Another model load/unload is in progress')
                elif self._loaded_name == requested and self._is_ready():
                    pending = None
                else:
                    scheduled = self.schedule(requested)
                    pending = self._jobs.get(scheduled['job_id'])
                if pending is not None:
                    self._cond.wait_for(lambda: pending['state'] in ('ready', 'failed'))
                    if pending['state'] == 'failed':
                        raise HubBusy(pending['error'])
            if self._closing or self._busy or not self._is_ready():
                raise HubBusy('Model is not ready. GET /api/status or /api/ps')
            if requested not in (None, self._loaded_name):
                raise ValueError(f'Loaded {self._loaded_name}; requested {requested}. POST /api/load first')
            self._cancel_idle()
            self._active += 1
            engine = self._engine
        try:
            yield engine
        finally:
            with self._cond:
                self._active -= 1
                self._arm_idle()
                self._cond.notify_all()
