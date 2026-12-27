"""CUDA-graph replay of a scheme's right-hand-side evaluation.

For a small problem the weakly-compressible step is CPU-bound: each RHS
evaluation issues ~400 small torch ops and ~40 warp operator launches whose
Python-side cost (argument marshalling, overload resolution, torch dispatch)
dwarfs the GPU work -- measured on Marrone 3.1 at nx=70 (10.9k particles):
~13 ms of CPU for ~2 ms of GPU per step after the multi-lane kernels
(warpSPHCore ``autograd/lanes.py``). Capturing the RHS once and replaying it
removes all of that per-call CPU work.

:class:`GraphedStateFunction` wraps ``fn(system, *args, **kwargs) ->
(update, adjacency, state)`` (a scheme step function *after* its eager
adjacency update):

* **capture** -- the first call for a given key runs ``fn`` once eagerly (warm
  up: module loads, caches), then captures it into a ``torch.cuda.CUDAGraph``
  on a side stream shared with warp (``wp.stream_from_torch``) against private
  copies of the state's tensors (the *static inputs*). Every tensor attribute
  of ``system.state`` that ``fn`` reassigns, and every tensor field of the
  returned update, becomes a *static output*.
* **replay** -- copy the caller's state tensors into the static inputs (one
  ``torch._foreach_copy_``), replay, then hand back *clones* of the static
  outputs (the next replay overwrites them, and the integrator keeps earlier
  stages' updates alive), assigned onto the caller's state exactly as the eager
  ``fn`` would have assigned them.
* **key** -- adjacency object identity (the Verlet list is only rebuilt every
  so often; a rebuilt list is a new object with new buffers, which evicts all
  graphs of the old one) + the name/shape/dtype of every state tensor + any
  caller-supplied extra key.
* **validation** -- right after the first capture of each state signature
  (every capture with ``WARPSPH_CUDAGRAPH_VALIDATE=always``) the graph is
  replayed on the capture inputs and compared **bitwise** against a fresh
  eager evaluation of ``fn``, including every state tensor (so an in-place
  mutation of an input that ``fn`` does not reassign is caught too). Any mismatch, or any error
  during capture (e.g. a host sync inside ``fn``), disables graphs for this
  wrapper with a one-time warning and falls back to eager ``fn`` -- graph mode
  can only ever be exactly the eager result or eager itself.

What ``fn`` must satisfy to be capturable (the eager fallback covers the rest):
no host syncs (``.item()``, ``bool(tensor)``, boolean-mask indexing -- see
``utils/syncFree.py``), no data-dependent Python control flow, and no
dependence on Python scalars that change between calls (``t``, ``dt``), since
those are baked into the graph at capture time. Callers are responsible for
only routing such a configuration here (``schemes/weaklyCompressible/deltaSPH.py``).
"""

from __future__ import annotations

import os
import contextlib
import copy
import dataclasses
import gc
import threading
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from warpSPHCore.profiling import record_function

__all__ = ['GraphedStateFunction', 'GraphedTensorFunction', 'GraphedIntegratorStep']

#: True while a whole integrator step is being captured: the nested per-RHS
#: graphs then run their function eagerly, so it is recorded into the outer graph.
_OUTER_CAPTURE = [False]


#: Capture mode for every graph here: 'thread_local', not torch's default
#: 'global', which forbids unsafe CUDA calls from *every* thread during a
#: capture -- the runner's render thread (`runner.py:_RenderThread`) copies
#: its frame data on a stream of its own and must be able to keep doing so
#: while the loop thread captures (under 'global' its copy failed and
#: invalidated the capture). Work on the capturing stream is unaffected.
_CAPTURE_MODE = 'thread_local'


#: Held for every capture here and by the runner's render thread for each
#: frame (`runner.py:_RenderThread._job`): plot code syncs (boolean-mask
#: indexing, host copies), which the capture forbids while it is open --
#: Marrone 3.1 crashed with "operation not permitted when stream is capturing"
#: in warpSPHPlotting's `filterState` (2026-09-28). Captures are rare (~1 per
#: Verlet rebuild) and a frame is ~20-30 ms, so serialising them costs little.
CAPTURE_LOCK = threading.RLock()


@contextlib.contextmanager
def _captureGuard():
    """`CAPTURE_LOCK`, and no garbage collection while a graph is captured.

    A collection mid-capture finalises whatever dead objects earlier work
    left behind -- among them warp `Stream`s from `wp.stream_from_torch`,
    whose finaliser unregisters the stream: a CUDA call the capturing thread
    may not make, so the capture fails (warp error 710/901 in
    `wp_cuda_stream_unregister` / `wp_cuda_launch_kernel`). Whether that
    happens depended on how much garbage the process had accumulated --
    `test_renderThreadFramesMatchMainThread` failed in most runs once the
    test session ran a few more cases before it, and in none of 10 with this
    guard (2026-09-28). `torch.cuda.graph`
    collects on entry; this keeps the collector off until the capture ends.

    Also puts torch back on the stream it was on. A capture that CUDA invalidates (an op that is not
    allowed while recording, e.g. a host-sized boolean-mask index) makes `torch.cuda.graph.__exit__` raise
    in `capture_end()` BEFORE it restores the stream, so torch stayed on the capture's side stream while
    warp (whose own `ScopedStream` did exit) was back on its stream: every later eager step mixed two
    streams with no ordering between them and went non-finite (README docs/compsph_step 5, item 10)."""
    with CAPTURE_LOCK:
        enabled = gc.isenabled()
        gc.disable()
        previous = torch.cuda.current_stream() if torch.cuda.is_available() else None
        try:
            yield
        finally:
            if previous is not None and torch.cuda.current_stream() != previous:
                torch.cuda.set_stream(previous)
            if enabled:
                gc.enable()


def _tensorAttrs(obj) -> Dict[str, torch.Tensor]:
    if dataclasses.is_dataclass(obj):
        names = [f.name for f in dataclasses.fields(obj)]
    else:
        names = list(vars(obj))
    out = {}
    for n in names:
        v = getattr(obj, n, None)
        if isinstance(v, torch.Tensor):
            out[n] = v
    return out


_INT_VIEW = {torch.float16: torch.int16, torch.bfloat16: torch.int16,
             torch.float32: torch.int32, torch.float64: torch.int64}


def _outputTensors(value, state) -> Dict[str, Any]:
    """The tensors whose replay parity can be checked bitwise.

    Atomic element loads are read-only diagnostics. Their magnitudes are
    qualified against summation error bounds on registered cases. Check
    their coverage, finiteness pattern and the deterministic load rows
    here, along with the exact state and updates checked by the caller.
    """
    from ..rigidBody.loads import StageLoads
    out = {}
    names = [f.name for f in dataclasses.fields(value)] if dataclasses.is_dataclass(value) else list(vars(value))
    for name in names:
        field = getattr(value, name, None)
        if isinstance(field, torch.Tensor):
            out[name] = field
        elif isinstance(field, dict):
            out.update({f'{name}[{key}]': item for key, item in field.items() if isinstance(item, torch.Tensor)})
    if isinstance(value, StageLoads) and value.elements:
        bodies = value.bodies.clone()
        for channel, sections in value.elements.items():
            atomicRows = value.measured[:, channel].clone()
            atomicRows.index_fill_(0, state.sampledWallRows.bodies, False)
            bodies[:, channel].masked_fill_(atomicRows[:, None], 0)
            for kind, loads in sections.items():
                out[f'elements[{channel}][{kind}]'] = torch.isfinite(loads)
        out['bodies'] = bodies
        out['finiteBodies'] = torch.isfinite(value.bodies)
    return out


def _isOutput(value) -> bool:
    """A returned tensor, or a returned value whose `clone()` copies its tensors."""
    return isinstance(value, torch.Tensor) or callable(getattr(value, 'clone', None))


def _bitwiseView(value):
    iv = _INT_VIEW.get(value.dtype)
    return value if iv is None else value.contiguous().view(iv)


def _bitwiseEqual(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-for-bit equality (NaN payloads included, unlike ``torch.equal``)."""
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bitwiseView(a), _bitwiseView(b))


def _validateAlways() -> bool:
    import os
    return os.environ.get('WARPSPH_CUDAGRAPH_VALIDATE', '') == 'always'


def _cloneState(system):
    """Shallow system copy whose ``state`` tensors are fresh clones."""
    sysc = copy.copy(system)
    sysc.state = copy.copy(system.state)
    for n, t in _tensorAttrs(system.state).items():
        setattr(sysc.state, n, t.clone())
    return sysc


class _Entry:
    __slots__ = ('adjacency', 'graph', 'names', 'staticIn', 'outState', 'outUpdate',
                 'updateType', 'updateNonTensor', 'external', 'extras')


class GraphedStateFunction:
    def __init__(self, fn: Callable, name: str, verbose: bool = False, externalOutputs=None):
        self.fn = fn
        self.name = name
        self.verbose = verbose
        # Optional fn(system,*args,**kwargs) -> [(owner,attribute,tensor)].
        # A captured write to an object outside state/update is still an
        # output: retain its storage and restore the owner's binding on replay.
        self.externalOutputs = externalOutputs
        self.disabled: Optional[str] = None
        self._entries: Dict[Tuple, _Entry] = {}
        self._adjacency = None
        self._stream: Optional[torch.cuda.Stream] = None
        self.captures = 0
        self.replays = 0
        self.validations = 0
        self.captureSeconds = 0.0
        #: state signatures whose capture has already been validated (see _capture)
        self._validated = set()
        self._warm = False

    def __deepcopy__(self, memo):
        # graphs and their memory pools are not copyable; a copy re-captures
        return GraphedStateFunction(self.fn, self.name, self.verbose, self.externalOutputs)

    def __reduce__(self):
        return (GraphedStateFunction, (self.fn, self.name, self.verbose, self.externalOutputs))

    # ------------------------------------------------------------------ utils
    def _key(self, system, extraKey) -> Tuple:
        sig = tuple((n, tuple(t.shape), t.dtype) for n, t in _tensorAttrs(system.state).items())
        return (sig, extraKey)

    def _disable(self, reason: str) -> None:
        self.disabled = reason
        self._entries.clear()
        warnings.warn(f'[warpSPH] CUDA graph for {self.name} disabled, running eagerly: {reason}',
                      stacklevel=3)

    def _sideStream(self):
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        return self._stream

    # ------------------------------------------------------------------- call
    def __call__(self, system, *args, extraKey=None, **kwargs):
        if self.disabled is not None or not system.state.positions.is_cuda or _OUTER_CAPTURE[0]:
            return self.fn(system, *args, **kwargs)
        adjacency = getattr(system, 'adjacency', None)
        if adjacency is not self._adjacency:
            # rebuilt Verlet list: new buffers, old graphs would read freed memory
            self._entries.clear()
            self._adjacency = adjacency
        key = self._key(system, extraKey)
        entry = self._entries.get(key)
        if entry is None:
            entry = self._capture(system, args, kwargs)
            if entry is None:
                return self.fn(system, *args, **kwargs)
            self._entries[key] = entry
        return self._replay(entry, system)

    def _replay(self, entry: _Entry, system):
        for owner, name, tensor in entry.external:
            setattr(owner, name, tensor)
            # Warm-up can allocate this output on our capture stream. Its
            # owner may later be rebound and the entry retired on another
            # stream; keep storage live through this queued replay as well.
            tensor.record_stream(torch.cuda.current_stream(tensor.device))
        src = [getattr(system.state, n) for n in entry.names]
        torch._foreach_copy_(entry.staticIn, src)
        entry.graph.replay()
        self.replays += 1
        for n, t in entry.outState.items():
            setattr(system.state, n, t.clone())
        fields = {n: t.clone() for n, t in entry.outUpdate.items()}
        fields.update(entry.updateNonTensor)
        update = entry.updateType(**fields)
        # Returns after (update, adjacency, state): captured tensors are
        # outputs, and so are the tensors of a returned value that clones them.
        extras = tuple(value.clone() if _isOutput(value) else value for value in entry.extras)
        return update, system.adjacency, system.state, *extras

    # ---------------------------------------------------------------- capture
    def _capture(self, system, args, kwargs) -> Optional[_Entry]:
        import time
        t0 = time.perf_counter()
        try:
            stream = self._sideStream()
            torch.cuda.synchronize()

            # warm-up (eager, on the capture stream) before the FIRST capture
            # only: loads warp modules, fills per-run host caches
            # (`config._hasBoundaryParticles`, device constants). Later captures
            # (a rebuilt Verlet list -- every ~17 steps once a dam break is
            # violent) find all of that already in place.
            if not self._warm:
                with torch.cuda.stream(stream), _runtimeStream(stream):
                    self.fn(_cloneState(system), *args, **kwargs)
                torch.cuda.synchronize()
                self._warm = True

            staticSys = _cloneState(system)
            staticIn = _tensorAttrs(staticSys.state)
            graph = torch.cuda.CUDAGraph()
            with _captureGuard(), \
                    _runtimeStream(stream), \
                    torch.cuda.graph(graph, stream=stream, capture_error_mode=_CAPTURE_MODE):
                update, _, _, *extras = self.fn(staticSys, *args, **kwargs)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001 -- any capture failure -> eager
            if os.environ.get('WARPSPH_CUDAGRAPH_TRACE'):                                      # the first failing call of a capture (the reason string keeps only the last line)
                import traceback
                traceback.print_exc()
            torch.cuda.synchronize()
            aborted = getattr(system, 'captureAborted', None)
            if aborted is not None:
                aborted()                   # drop what the recorded step left on shared objects (its tensors are gone now)
            self._disable(f'capture failed ({type(e).__name__}: {str(e).splitlines()[0][:200]})')
            return None

        after = _tensorAttrs(staticSys.state)
        entry = _Entry()
        entry.external = list(self.externalOutputs(staticSys, *args, **kwargs)) if self.externalOutputs else []
        entry.adjacency = system.adjacency
        entry.graph = graph
        entry.names = list(staticIn)
        entry.staticIn = [staticIn[n] for n in entry.names]
        entry.outState = {n: t for n, t in after.items() if staticIn.get(n) is not t}
        if not dataclasses.is_dataclass(update):
            self._disable(f'update type {type(update).__name__} is not a dataclass')
            return None
        entry.updateType = type(update)
        entry.extras = tuple(extras)
        entry.outUpdate, entry.updateNonTensor = {}, {}
        for f in dataclasses.fields(update):
            v = getattr(update, f.name)
            (entry.outUpdate if isinstance(v, torch.Tensor) else entry.updateNonTensor)[f.name] = v
        self.captures += 1

        # Validate the first capture of each state signature (and every one
        # with WARPSPH_CUDAGRAPH_VALIDATE=always). A re-capture after a Verlet
        # rebuild traces the same sync-free code path over new buffers of the
        # same shapes, so re-proving it bitwise every time only multiplied the
        # capture cost (measured ~80 ms per capture, ~1 capture / 17 steps).
        sig = self._key(system, None)
        if sig not in self._validated or _validateAlways():
            self.validations += 1
            if not self._validate(entry, system, args, kwargs):
                return None
            self._validated.add(sig)
        self.captureSeconds += time.perf_counter() - t0
        if self.verbose:
            print(f'[warpSPH] captured CUDA graph for {self.name} '
                  f'({len(entry.names)} inputs, {len(entry.outState)} state outputs)', flush=True)
        return entry

    def _validate(self, entry: _Entry, system, args, kwargs) -> bool:
        """Replay on the capture inputs vs a fresh eager evaluation, bitwise."""
        eagerSys = _cloneState(system)
        eagerIn = _tensorAttrs(eagerSys.state)
        eUpdate, _, _, *eExtras = self.fn(eagerSys, *args, **kwargs)
        graphSys = _cloneState(system)
        gUpdate, _, _, *gExtras = self._replay(entry, graphSys)
        torch.cuda.synchronize()
        bad: List[str] = []
        eState, gState = _tensorAttrs(eagerSys.state), _tensorAttrs(graphSys.state)
        for n in set(eState) | set(gState):
            a, b = eState.get(n), gState.get(n)
            if a is None or b is None or not _bitwiseEqual(a, b):
                bad.append(f'state.{n}' + (' (mutated in place)' if n in eagerIn and eagerIn[n] is eState.get(n)
                                            and n not in entry.outState else ''))
        for n, b in _tensorAttrs(gUpdate).items():
            a = getattr(eUpdate, n, None)
            if not isinstance(a, torch.Tensor) or not _bitwiseEqual(a, b):
                bad.append(f'update.{n}')
        for i, (a, b) in enumerate(zip(eExtras, gExtras, strict=True)):
            if isinstance(b, torch.Tensor) and (not isinstance(a, torch.Tensor) or not _bitwiseEqual(a, b)):
                bad.append(f'return[{3 + i}]')
            elif _isOutput(b) and not isinstance(b, torch.Tensor):
                ta, tb = _outputTensors(a, eagerSys.state), _outputTensors(b, graphSys.state)
                if set(ta) != set(tb) or any(
                        (ta[n].shape, ta[n].dtype, ta[n].device) != (v.shape, v.dtype, v.device)
                        for n, v in tb.items()):
                    bad.append(f'return[{3 + i}]')
                    continue
                checks = {}
                for n, v in tb.items():
                    checks.setdefault(v.device, []).append((_bitwiseView(ta[n]) == _bitwiseView(v)).all())
                if any(not torch.stack(flags).all().item() for flags in checks.values()):
                    bad.append(f'return[{3 + i}]')
        if bad:
            self._disable('graph replay differs from eager evaluation in ' + ', '.join(sorted(bad)[:8]))
            return False
        return True


class GraphedTensorFunction:
    """Capture ``fn(*tensors) -> tuple of tensors`` once, then replay it on new
    inputs of the same shapes -- the shape of a fixed-point iteration body
    (e.g. one ACSPH dual-time pseudo-iteration, whose scalars are constant
    within a real step). Everything ``fn`` closes over is baked in at capture,
    so build one per region in which those stay fixed.

    The first replay is validated **bitwise** against an eager call on the same
    inputs (``validate=True``); any mismatch or capture error disables the
    wrapper (warning) and it runs ``fn`` eagerly from then on. Outputs are
    returned as clones, so callers may keep them across later replays.
    """

    def __init__(self, fn: Callable, name: str, validate: bool = True):
        self.fn, self.name = fn, name
        self.validate = validate
        self.disabled: Optional[str] = None
        self.graph = None
        self.staticIn: List[torch.Tensor] = []
        self.staticOut: Tuple[torch.Tensor, ...] = ()
        self.replays = 0

    def _disable(self, reason: str) -> None:
        self.disabled = reason
        self.graph = None
        warnings.warn(f'[warpSPH] CUDA graph for {self.name} disabled, running eagerly: {reason}',
                      stacklevel=3)

    def _capture(self, inputs) -> bool:
        # Establish optional Warp CUDA context/stream interop before capture.
        # A native-only tensor map may never have launched a Warp kernel; its
        # first get_context_info call is forbidden inside an active capture.
        try:
            stream = torch.cuda.Stream()
            torch.cuda.synchronize()
            self.staticIn = [t.clone() for t in inputs]
            graph = torch.cuda.CUDAGraph()
            with _captureGuard(), \
                    _runtimeStream(stream), \
                    torch.cuda.graph(graph, stream=stream, capture_error_mode=_CAPTURE_MODE):
                out = self.fn(*self.staticIn)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001 -- any capture failure -> eager
            if os.environ.get('WARPSPH_CUDAGRAPH_TRACE'):                                      # the first failing call of a capture (the reason string keeps only the last line)
                import traceback
                traceback.print_exc()
            torch.cuda.synchronize()
            self._disable(f'capture failed ({type(e).__name__}: {str(e).splitlines()[0][:200]})')
            return False
        self.graph = graph
        self.staticOut = tuple(out)
        return True

    def __call__(self, *inputs):
        if self.disabled is not None:
            return self.fn(*inputs)
        if self.graph is None and not self._capture(inputs):
            return self.fn(*inputs)
        torch._foreach_copy_(self.staticIn, list(inputs))
        self.graph.replay()
        self.replays += 1
        out = tuple(t.clone() for t in self.staticOut)
        if self.validate:
            self.validate = False
            eager = self.fn(*[t.clone() for t in inputs])
            if not all(_bitwiseEqual(a, b) for a, b in zip(eager, out)):
                self._disable('graph replay differs from eager evaluation')
                return tuple(eager)
        return out



@contextlib.contextmanager
def _runtimeStream(stream):
    """Enter optional Warp interop only for the selected Warp host runtime."""
    from warpSPHCore._backend import BACKEND
    if BACKEND == 'native':
        yield
        return
    import warp as wp
    with wp.ScopedStream(wp.stream_from_torch(stream), sync_enter=False, sync_exit=False):
        yield


@contextlib.contextmanager
def forkedStream(scratch: Dict[str, Any], key: str, device=None):
    """Run the body on a stream of its own (created once, kept in `scratch`
    under `key`), ordered after everything already queued on the current
    stream and joined back into it on exit -- so work queued before the body
    (e.g. a graph replay) does not delay the body's own host reads. Torch and
    warp both use the forked stream. A no-op off CUDA."""
    if device is not None and torch.device(device).type != 'cuda' or not torch.cuda.is_available():
        yield
        return
    current = torch.cuda.current_stream(device)
    stream = scratch.get(key)
    if stream is None:
        stream = scratch[key] = torch.cuda.Stream(device=current.device, priority=current.priority)
    stream.wait_stream(current)
    with torch.cuda.stream(stream), \
            _runtimeStream(stream):
        yield
    current.wait_stream(stream)


def captureResidentStep(step, running: torch.Tensor):
    """Capture a fixed-buffer step gated by one device-owned int32 flag.

    Resident solvers rebuild in place and publish their own device status.
    Unlike a speculative Verlet replay there is no host accept/retry step.
    Torch must own the pool for all temporary tensors used by the integrator.
    Register the same capture with Warp for nested graph conditionals.
    The caller retains the system and all persistent buffers until last replay.
    """
    import warp as wp

    if not running.is_cuda or running.shape != (1,) or running.dtype != torch.int32:
        raise ValueError('A resident step requires a single CUDA int32 running flag')
    graph = torch.cuda.CUDAGraph()
    condition = wp.from_torch(running)
    with _captureGuard(), forkedStream({}, 'resident step', device=running.device):
        stream = torch.cuda.current_stream(running.device)
        warpStream = wp.get_stream(str(running.device))
        with torch.cuda.graph(graph, stream=stream, capture_error_mode=_CAPTURE_MODE):
            with wp.ScopedCapture(stream=warpStream, external=True, force_module_load=False):
                wp.capture_if(condition, step, stream=warpStream)
    return graph


class GraphedResidentStep:
    """Replay a step that updates one fixed set of buffers in place."""

    def __init__(self, step, system):
        from warpSPHIntegrators.state.specs import IntegrationResult

        self.replays = 0
        self.acceptedReplays = 0
        self.captures = 1
        self.result = IntegrationResult(state=system)
        started = time.perf_counter()
        self.graph = captureResidentStep(lambda: step(system), system.running)
        self.captureSeconds = time.perf_counter() - started

    def __call__(self):
        with record_function('[warpSPH] - Resident CUDA replay'):
            self.graph.replay()
        self.replays += 1
        return self.result

    def markAccepted(self):
        self.acceptedReplays += 1


def _packDevice(dev) -> Tuple[List[str], List[Tuple[int, ...]], torch.Tensor]:
    """{name: tensor} -> (keys, shapes, one flat float64 tensor). float64
    holds every float32 value and every count exactly. Entries are grouped
    by dtype (one concatenation and one cast per dtype, not a cast per
    entry), so `keys` comes back in that grouped order."""
    groups: Dict[torch.dtype, List[str]] = {}
    for k, v in dev.items():
        groups.setdefault(v.dtype, []).append(k)
    keys = [k for ks in groups.values() for k in ks]
    shapes = [tuple(dev[k].shape) for k in keys]
    flat = torch.cat([torch.cat([dev[k].detach().reshape(-1) for k in ks]).to(torch.float64)
                      for ks in groups.values()])
    return keys, shapes, flat


def _unpackHost(keys, shapes, values: List[float]) -> Dict[str, Any]:
    """Inverse of `_packDevice` on the host: floats for 0-d entries, CPU
    float64 tensors of the original shape otherwise."""
    out, k = {}, 0
    for key, shape in zip(keys, shapes):
        n = 1
        for d in shape:
            n *= d
        out[key] = values[k] if shape == () else torch.tensor(values[k:k + n], dtype=torch.float64).view(shape)
        k += n
    return out


def _readHost(dev) -> Dict[str, Any]:
    """{name: tensor} -> host values (floats for 0-d tensors), one transfer."""
    if not dev:
        return {}
    keys, shapes, flat = _packDevice(dev)
    return _unpackHost(keys, shapes, flat.cpu().tolist())


class GraphedDiagnostics:
    """Replay a case's per-step diagnostics from a CUDA graph.

    ``deviceFn(ctx, state) -> {name: device tensor}`` must be sync-free
    once its caches are warm (e.g. `cases/freeSurface/dambreak.py:_diagnosticsDevice`);
    `__call__` returns the values on the host, in one transfer. The inputs
    are the tensors of the particle state and of the step statistics
    (`stepDiagnostics.raw`); the neighbour list is baked in, so there is one
    capture per Verlet generation. The first call on a new neighbour list
    runs eagerly (it warms the per-adjacency caches a capture must not
    build) and returns those values; the capture follows on the next call.
    The first replay of a run is compared bitwise with an eager evaluation;
    any capture failure or mismatch runs the diagnostics eagerly for the rest
    of the run (with a warning).
    """

    def __init__(self):
        self.adjacency = None
        self.fn: Optional[GraphedTensorFunction] = None
        self.names: List[str] = []
        self.keys: List[str] = []
        self.shapes: List[Tuple[int, ...]] = []
        self.signature = None
        self.validated = False
        self.disabled: Optional[str] = None
        self.captures = 0

    def __call__(self, ctx, state, deviceFn) -> Dict[str, float]:
        return self.launch(ctx, state, deviceFn)()

    def launch(self, ctx, state, deviceFn) -> Callable[[], Dict[str, float]]:
        """Enqueue the diagnostics; the returned thunk reads them back. Work
        the caller does in between overlaps their GPU execution."""
        particles = state.state
        adjacency = getattr(state, 'adjacency', None)
        stepDiag = getattr(state, 'stepDiagnostics', None)
        raw = getattr(stepDiag, 'raw', None)
        signature = (deviceFn, type(stepDiag) if raw is not None else None,
                     raw is not None and raw[2] is not None)
        if self.disabled is not None or adjacency is None or not particles.positions.is_cuda:
            dev = deviceFn(ctx, state)
            return lambda: _readHost(dev)
        if self.adjacency is not adjacency or self.signature != signature:
            # new Verlet generation: eager now (warms the caches), capture next
            self.adjacency, self.signature, self.fn = adjacency, signature, None
            dev = deviceFn(ctx, state)
            return lambda: _readHost(dev)
        if self.fn is None:
            self._build(ctx, state, deviceFn, stepDiag, raw)
        inputs = [getattr(particles, n) for n in self.names] + self._rawTensors(raw)
        out = self.fn(*inputs)
        if self.fn.disabled is not None:
            self.disabled = self.fn.disabled
        elif not self.validated:
            self.validated = True
        keys, shapes = list(self.keys), list(self.shapes)
        return lambda: _unpackHost(keys, shapes, out[0].cpu().tolist()) if keys else {}

    @staticmethod
    def _rawTensors(raw):
        if raw is None:
            return []
        accelAll, fluidMask, nopenshiftDiag = raw
        return [accelAll, fluidMask] + (list(nopenshiftDiag) if nopenshiftDiag is not None else [])

    def _build(self, ctx, state, deviceFn, stepDiag, raw):
        self.names = [n for n in _tensorAttrs(state.state)]
        nNames = len(self.names)
        base, lazyType = state, type(stepDiag)
        hasRaw, hasNopen = raw is not None, raw is not None and raw[2] is not None

        def fn(*tensors):
            view = copy.copy(base)
            view.state = copy.copy(base.state)
            for n, t in zip(self.names, tensors[:nNames]):
                setattr(view.state, n, t)
            if hasRaw:
                r = tensors[nNames:]
                view.stepDiagnostics = lazyType(r[0], r[1], (r[2], r[3]) if hasNopen else None)
            dev = deviceFn(ctx, view)
            if not dev:
                self.keys, self.shapes = [], []
                return (torch.zeros(0, dtype=torch.float64, device=view.state.positions.device),)
            self.keys, self.shapes, flat = _packDevice(dev)
            return (flat,)

        self.fn = GraphedTensorFunction(fn, 'per-step diagnostics', validate=not self.validated)
        self.captures += 1


def _adjacencyKey(adjacency):
    """What a captured step is bound to in a pair list: the ADDRESSES and shapes of the arrays its kernels read (a rebuild that
    keeps the capacity in place (`CapacityPolicy.inPlace`) is the same key; a new allocation is a recapture)."""
    if adjacency is None:
        return None
    names = ('paddedI', 'paddedJ', 'numNeighbors', 'edgeOffsets', 'queryPositions', 'referencePositions', 'querySupports',
             'referenceSupports')
    return tuple((getattr(adjacency, n).data_ptr(), tuple(getattr(adjacency, n).shape)) if getattr(adjacency, n, None) is not None
                 else None for n in names)


def _cloneAdjacency(adjacency):
    """A list with its own copies of every array (the eager validation step must not rebuild the buffers a graph reads)."""
    if adjacency is None:
        return None
    clone = copy.copy(adjacency)
    for n in ('paddedI', 'paddedJ', 'numNeighbors', 'edgeOffsets', 'queryPositions', 'referencePositions', 'querySupports',
              'referenceSupports'):
        v = getattr(adjacency, n, None)
        if v is not None:
            setattr(clone, n, v.clone())
    clone.hashMap = None
    return clone


class GraphedIntegratorStep:
    """Replay a whole integrator step (every RHS evaluation, the state updates
    and `finalize`) from one CUDA graph -- the runner-level extension of
    `GraphedStateFunction`, for steps whose only host decisions are Verlet-list
    validity checks.

    Capture runs ``integrator(state=..., f=..., dt=..., ...)`` on static copies
    of the running state and of the (0-d device) ``dt`` with

    * the running time ``t`` is a 0-d device tensor like ``dt``; both are
      static inputs, so every stage time is ``t + c dt`` of the replayed step,
      and the accepted state keeps the graph's own ``t + dt``;
    * ``warpSPHCore.deferVerletChecks()`` -- each Verlet check records its
      device "rebuild?" flag and keeps the prior list;
    * ``config.dt`` pointed at the static ``dt`` (so captured reads of it follow
      later values), and the nested RHS graphs switched off.

    Replay copies the state, ``t`` and ``dt`` in, replays, and reads the
    Verlet and step decision flags together. A set flag means
    an eager step would have rebuilt the list somewhere in this step: the
    replay is discarded and the step runs eagerly (the caller's state was not
    touched). A clear flag means every eager check would have kept the prior
    list, so the replay IS the eager step. Captures are keyed on the adjacency
    object (a rebuild -> recapture on the next step) and the state's tensor
    signature; the first capture of a run is compared bitwise against an eager
    step (state, all stage updates, step statistics, time), and any mismatch or
    capture error turns this off for the run (warning).
    """

    def __init__(self, integratorFn, stepFunction, name='integrator step', *, afterStep=None):
        self.integratorFn, self.stepFunction, self.name = integratorFn, stepFunction, name
        self.afterStep=afterStep
        self.disabled: Optional[str] = None
        self._entry = None
        self._validated = False
        self.captures = self.replays = self.fallbacks = 0
        self.warmupSteps = self.acceptedReplays = 0
        self.fallbackReasons = {}
        self._returnedReplay = False
        self.captureSeconds = 0.0
        #: one eager step first: fills the per-run host caches
        #: (`_hasBoundaryParticles`, `_hostDxValue`, device constants, ...)
        #: whose one-time reads would otherwise break the capture
        self._warm = False
        # Warp-owned material arrays must live as long as their captured
        # launches. A changed table also requires a new capture.
        self._materialOwner = None
        self._crkDensityPolicy = None

    def _disable(self, reason):
        self.disabled = reason
        self._entry = None
        warnings.warn(f'[warpSPH] CUDA graph for {self.name} disabled, running eagerly: {reason}', stacklevel=3)

    def invalidateLayout(self):
        """Drop captured row addresses before adopting an application layout."""
        self._entry = None
        self._validated = False
        self._warm = False

    def _eager(self, state, dt, config, schemeConfig, verbose):
        res = self.integratorFn(state=state, f=self.stepFunction, dt=dt, config=config,
                                verbose=verbose, schemeConfig=schemeConfig)
        return res

    @staticmethod
    def _key(state):
        extra = getattr(state, 'graphKey', None)
        return (_adjacencyKey(state.adjacency), extra() if extra is not None else None) + tuple(
            (n, tuple(t.shape), t.dtype) for n, t in _tensorAttrs(state.state).items())

    def __call__(self, state, dt, config, schemeConfig, verbose=False):
        return self.finish(self.launch(state, dt, config, schemeConfig, verbose))

    def launch(self, state, dt, config, schemeConfig, verbose=False):
        """Start the step. A replayed step is only *enqueued* here (the GPU
        runs it while the caller does other work, e.g. the previous step's
        diagnostics on another stream); an eager step runs to completion.
        Pass the handle to `finish`."""
        if getattr(schemeConfig, 'crkEvolution', 'summation') in ('spheral', 'paper'):
            self._entry = None
            self._validated = False
            return {'result': self._eager(state, dt, config, schemeConfig, verbose)}
        if (self.disabled is not None or verbose or not isinstance(dt, torch.Tensor)
                or not state.state.positions.is_cuda or not self._warm):
            if not self._warm and self.disabled is None and not verbose and state.state.positions.is_cuda:
                self.warmupSteps += 1
            self._warm = True
            return {'result': self._eager(state, dt, config, schemeConfig, verbose)}
        owner = None
        if getattr(schemeConfig, 'materials', None) is not None:
            from ..modules.eos.materials import materialRuntime
            owner = materialRuntime(schemeConfig, state.state.densities)
        densityPolicy = getattr(schemeConfig, 'crkDensityPolicy', 'legacy')
        if self._materialOwner is not owner or self._crkDensityPolicy != densityPolicy:
            self._entry = None
            self._validated = False
            self._materialOwner = owner
            self._crkDensityPolicy = densityPolicy
        e = self._entry
        if e is None or e['key'] != self._key(state):
            # new Verlet generation (or first step): capture now
            self._entry = None
            prepare = getattr(state, 'prepareCapture', None)
            if prepare is not None:
                prepare(config)             # host work a capture cannot do (sizing a grid from a device value)
            if not self._capture(state, dt, config, schemeConfig):
                return {'result': self._eager(state, dt, config, schemeConfig, verbose)}
            e = self._entry
        src = [getattr(state.state, n) for n in e['names']]
        torch._foreach_copy_(e['staticIn'] + [e['staticDt'], e['staticT']], src + [dt, state.t])
        e['graph'].replay()
        self.replays += 1
        pending = torch.cat([e['flag'].to(dt.dtype).reshape(1)]
                            + [d.values.to(dt.dtype).reshape(-1) for d in e['decisions']
                               if d.values is not None])
        return {'entry': e, 'state': state, 'dt': dt, 'config': config,
                'schemeConfig': schemeConfig, 'pending': pending}

    def finish(self, handle):
        """Complete a step started by `launch` and return its IntegrationResult."""
        self._returnedReplay = False
        if 'result' in handle:
            return handle['result']
        fallbacks = self.fallbacks
        result = self._finishReplay(handle['entry'], handle['state'], handle['dt'], handle['config'],
                                    handle['schemeConfig'], handle['pending'])
        self._returnedReplay = self.fallbacks == fallbacks
        return result

    def markAccepted(self):
        """Count only replay results that passed the runner's acceptance gates."""
        self.acceptedReplays += int(self._returnedReplay)

    def _recordFallback(self, reason):
        self.fallbacks += 1
        self.fallbackReasons[reason] = self.fallbackReasons.get(reason, 0) + 1

    def _capture(self, state, dt, config, schemeConfig) -> bool:
        import time
        from warpSPHCore import deferVerletChecks
        from .stepDecisions import collectStepDecisions
        t0 = time.perf_counter()
        staticSys = _cloneState(state)
        staticIn = _tensorAttrs(staticSys.state)
        staticDt = dt.detach().clone()
        staticT = staticSys.t = state.t.detach().clone()
        prevDt = config.dt
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        try:
            torch.cuda.synchronize()
            config.dt = staticDt
            _OUTER_CAPTURE[0] = True
            with _captureGuard(), deferVerletChecks() as flags, collectStepDecisions() as decisions, \
                    _runtimeStream(stream), \
                    torch.cuda.graph(graph, stream=stream, capture_error_mode=_CAPTURE_MODE):
                result = self._eager(staticSys, staticDt, config, schemeConfig, False)
                if self.afterStep is not None:self.afterStep(result.state,config)
                flag = (torch.stack([f.reshape(()) for f in flags]).any() if flags
                        else torch.zeros((), dtype=torch.bool, device=staticDt.device))
                nChecks = len(flags)
            torch.cuda.synchronize()
        except Exception as ex:  # noqa: BLE001 -- any capture failure -> eager
            if os.environ.get('WARPSPH_CUDAGRAPH_TRACE'):                                      # the first failing call of a capture (the reason string keeps only the last line)
                import traceback
                traceback.print_exc()
            torch.cuda.synchronize()
            aborted = getattr(state, 'captureAborted', None)
            if aborted is not None:
                aborted()                   # drop what the recorded step left on shared objects (its tensors are gone now)
            self._disable(f'capture failed ({type(ex).__name__}: {str(ex).splitlines()[0][:200]})')
            return False
        finally:
            _OUTER_CAPTURE[0] = False
            config.dt = prevDt
        final = result.state
        if _adjacencyKey(final.adjacency) != _adjacencyKey(state.adjacency):
            self._disable('the captured step replaced the adjacency object')
            return False
        from ..rigidBody.loads import StageLoads
        hasLoads = any(isinstance(value, StageLoads)
                       for stage in result.stages for value in (stage.aux if isinstance(stage.aux, (tuple, list)) else ()))
        stages = result.stages if hasLoads else [stage._replace(aux=None) for stage in result.stages]
        self._entry = dict(adjacency=state.adjacency, key=self._key(state), graph=graph, decisions=list(decisions),
                           names=list(staticIn), staticIn=[staticIn[n] for n in staticIn],
                           staticDt=staticDt, staticT=staticT, final=final, stages=stages, flag=flag,
                           nChecks=nChecks)
        self.lastCaptureChecks = nChecks
        self.captures += 1
        self.captureSeconds += time.perf_counter() - t0
        return True

    @staticmethod
    def _cloneTree(x):
        if isinstance(x, torch.Tensor):
            return x.clone()
        if isinstance(x, (tuple, list)):
            return type(x)(GraphedIntegratorStep._cloneTree(v) for v in x)
        return x

    @classmethod
    def _cloneUpdate(cls, update):
        if update is None or not dataclasses.is_dataclass(update):
            return update
        return type(update)(**{f.name: cls._cloneTree(getattr(update, f.name))
                               for f in dataclasses.fields(update)})

    @staticmethod
    def _cloneStageAux(aux, stageState):
        if aux is None:
            return None
        return tuple(
            dataclasses.replace(value, **{n: t.clone() for n, t in _tensorAttrs(value).items()})
            if type(value) is type(stageState) else value.clone() if _isOutput(value) else value
            for value in aux
        )

    def _materialize(self, e, state):
        """Fresh Python objects around clones of the replayed static outputs."""
        from warpSPHIntegrators.state import IntegrationResult, StageResult
        final = e['final']
        out = copy.copy(final)
        out.state = copy.copy(final.state)
        for n, t in _tensorAttrs(final.state).items():
            setattr(out.state, n, t.clone())
        out.t = final.t.clone()
        out.adjacency = state.adjacency
        if getattr(final, 'boundaryAdjacency', None) is not None:
            # Captured per-stage status buffers are overwritten by the next attempt.
            out.boundaryAdjacency = state.boundaryAdjacency
        for name in ('elementWallShift', 'elementWallImpulse'):
            value = getattr(final, name, None)
            if value is not None:
                setattr(out, name, value.clone())
        diag = getattr(final, 'stepDiagnostics', None)
        if diag is not None and hasattr(diag, 'raw'):
            out.stepDiagnostics = type(diag)(*self._cloneTree(diag.raw))
        stages = [StageResult(aux=self._cloneStageAux(stage.aux, final.state),
                              update=self._cloneUpdate(stage.update))
                  for stage in e['stages']]
        if getattr(final, 'stageLoads', None) is not None:
            # The final stage already owns a fresh clone, validated by _compare.
            out.stageLoads = stages[-1].aux[-1]
        res = IntegrationResult(state=out, stages=stages)
        return res

    def _finishReplay(self, e, state, dt, config, schemeConfig, pending):
        from .stepDecisions import collectStepDecisions, pendingStepDecisions, stepDecisionReadings

        host = pending.cpu().tolist()
        readings = list(stepDecisionReadings(e['decisions'], host[1:]))
        rebuild = host[0] != 0.0
        redo = rebuild
        # Check every stage for fatal input, even when one list is stale.
        for decision, values in readings:
            if decision.redo is not None and decision.redo(values):
                redo = True
        if redo:
            self._recordFallback('Verlet rebuild' if rebuild else 'deferred step decision')
            return self._eager(state, dt, config, schemeConfig, False)
        result = self._materialize(e, state)
        if not self._validated:
            self._validated = True
            # the eager step starts from copies of the state AND of the list (it may rebuild it in place), and must not
            # teach the host-side state (usage estimates, grid sizes) a second time
            restores = [d.hostState() for d in e['decisions'] if d.hostState is not None]
            probe = _cloneState(state)
            if e['decisions']:
                probe.adjacency = _cloneAdjacency(state.adjacency)      # (only where a decision can rebuild it in place)
            try:
                with collectStepDecisions(capturing=False) as probeDecisions:
                    eager = self._eager(probe, dt, config, schemeConfig, False)
            finally:
                for restore in restores:
                    restore()
            bad = self._compare(eager, result)
            if bad:
                self._recordFallback('eager parity mismatch')
                self._disable('graph replay differs from the eager step in ' + ', '.join(bad[:8]))
                if probeDecisions:
                    return self._eager(state, dt, config, schemeConfig, False)
                return eager
        runnerDecisions = pendingStepDecisions()
        for decision, values in readings:
            if decision.apply is None:
                continue
            if decision.values is None and runnerDecisions is not None:
                runnerDecisions.append(decision)
            else:
                decision.apply(values, result.state)
        return result

    @staticmethod
    def _compare(a, b):
        from ..rigidBody.loads import StageLoads

        bad, flags = [], {}

        def compare(a, b, name):
            if type(a) is not type(b):
                bad.append(name)
            elif isinstance(a, torch.Tensor):
                if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                    bad.append(name)
                else:
                    flag = (_bitwiseView(a) == _bitwiseView(b)).all()
                    flags.setdefault(a.device, []).append((name, flag))
            elif isinstance(a, (tuple, list)):
                if len(a) != len(b):
                    bad.append(name)
                else:
                    for i, (x, y) in enumerate(zip(a, b)):
                        compare(x, y, f'{name}[{i}]')
            elif a != b:
                bad.append(name)

        ta, tb = _tensorAttrs(a.state.state), _tensorAttrs(b.state.state)
        for n in ta.keys() | tb.keys():
            compare(ta.get(n), tb.get(n), f'state.{n}')
        compare(a.state.t, b.state.t, 't')
        for name in ('elementWallShift', 'elementWallImpulse'):
            compare(getattr(a.state, name, None), getattr(b.state, name, None), name)
        if len(a.stages) != len(b.stages):
            bad.append('stages')

        def loads(stage, state):
            aux = stage.aux if isinstance(stage.aux, (tuple, list)) else ()
            return [_outputTensors(value, state) for value in aux if isinstance(value, StageLoads)]

        for i, (stageA, stageB) in enumerate(zip(a.stages, b.stages)):
            left, right = loads(stageA, a.state.state), loads(stageB, b.state.state)
            if len(left) != len(right):
                bad.append(f'stages[{i}].loads')
            for j, (x, y) in enumerate(zip(left, right)):
                for key in x.keys() | y.keys():
                    compare(x.get(key), y.get(key), f'stages[{i}].loads[{j}].{key}')

            ua, ub = stageA.update, stageB.update
            if type(ua) is type(ub) and dataclasses.is_dataclass(ua):
                for f in dataclasses.fields(ua):
                    compare(getattr(ua, f.name), getattr(ub, f.name), f'stages[{i}].update.{f.name}')
            else:
                compare(ua, ub, f'stages[{i}].update')

        # Read the parity flags together, even for graphs with many stages.
        for checks in flags.values():
            names, values = zip(*checks)
            bad.extend(name for name, matches in zip(names, torch.stack(values).tolist()) if not matches)
        da, db = getattr(a.state, 'stepDiagnostics', None), getattr(b.state, 'stepDiagnostics', None)
        if da is not None and db is not None:
            A, B = dict(da), dict(db)
            if A.keys() != B.keys() or any(not (A[k] == B[k] or (A[k] != A[k] and B[k] != B[k])) for k in A):
                bad.append('stepDiagnostics')
        return bad
