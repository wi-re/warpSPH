"""SPMHD observation preserves the geometry and physical field components."""

from dataclasses import replace
import json
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from warpSPHCore import DomainDescription
from warpSPH.cases.common import magnetic, plotting
from warpSPH.configurations.simulationConfig import SimulationConfig
from warpSPH.runner import Case, CaseSpec, RunContext
from warpSPH.systems.spmhd import SPMHDState


def _frame(dim, nativeRatio=True):
    one = torch.ones(2)
    kinds = torch.zeros(2, dtype=torch.int32)
    xyz = torch.tensor([[.1, .2, .3], [.6, .4, .5]])
    physical = torch.tensor([[1., -2., 3.], [-4., 5., -6.]])
    density = torch.tensor([2., 4.])
    s = SPMHDState(positions=xyz[:, :dim].contiguous(), velocities=xyz, densities=density,
                   supports=one, masses=one, kinds=kinds, materials=kinds, UIDs=torch.arange(2),
                   UIDcounter=2, internalEnergies=one, field=physical / density[:, None] if nativeRatio else physical,
                   cleaning=-density, viscosity=one, resistivity=one, smoothingLengths=one, omega=one)
    system = SimpleNamespace(state=s, rates=SimpleNamespace(divergence=density + .5), t=torch.tensor(.125))
    domain = DomainDescription(torch.zeros(dim), torch.ones(dim), torch.zeros(dim, dtype=torch.bool), dim)
    case = Case('magnetic fixture', 'spmhd', lambda ctx: system, viewerFields=magnetic.viewerFields)
    ctx = RunContext(CaseSpec(dim=dim, plotBackend='vispy', show=False), case,
                     SimulationConfig(dim=dim, domain=domain, dt=.125), None,
                     SimpleNamespace(imhd=1 if nativeRatio else 0, gamma=2.), 'spmhd', 'cpu', torch.float32)
    ctx.recordTime(system, .125)
    return ctx, system, physical


@pytest.mark.parametrize(('dim', 'nativeRatio'), [(2, False), (3, True)])
def test_shared_plot_reads_physical_field(monkeypatch, dim, nativeRatio):
    ctx, system, physical = _frame(dim, nativeRatio)

    def check(quantities, positions):
        assert positions.shape == (2, dim)
        torch.testing.assert_close(positions, system.state.positions)
        for key in 'BCD':
            torch.testing.assert_close(quantities[key], physical)
        torch.testing.assert_close(quantities['E'], system.rates.divergence)
        torch.testing.assert_close(quantities['F'], system.state.cleaning)

    def update(quantities, *, newParticleState, redraw):
        assert not redraw
        check(quantities, newParticleState.positions)

    def visualize(ctx, backend, **options):
        assert backend == 'vispy'
        assert options['domain'].dim == dim
        for key, axis in zip('BCD', 'xyz', strict=True):
            assert options['plotOptions'][key].mapping.value == axis
        check(options['quantities'], options['particleState'].positions)
        return SimpleNamespace(updateQuantities=update, updateTitle=lambda title: None)

    monkeypatch.setattr(plotting, 'visualizeWithFallback', visualize)
    plotter = magnetic.setupPlot(ctx, system)
    system.state.field = system.state.field * 2
    physical = physical * 2
    magnetic.updatePlot(ctx, system, plotter, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires a CUDA device')
@pytest.mark.parametrize('dim', [2, 3])
def test_plot_transfer_preserves_values_and_leaves_solver_on_cuda(dim):
    ctx, system, physical = _frame(dim)
    s = system.state
    s.kinds[1] = 1
    names = ('positions', 'supports', 'masses', 'densities', 'kinds', 'field', 'cleaning')
    for key in names:
        setattr(s, key, getattr(s, key).cuda())
    system.rates.divergence = system.rates.divergence.cuda()
    frame = magnetic._plotState(ctx, system).state
    torch.testing.assert_close(frame.magneticField, physical)
    torch.testing.assert_close(frame.divB, system.rates.divergence.cpu())
    for key in ('positions', 'supports', 'masses', 'densities', 'kinds', 'cleaning'):
        assert getattr(s, key).is_cuda
        torch.testing.assert_close(getattr(frame, key), getattr(s, key).cpu())


def test_shared_vispy_profile_reads_full_1d_field(monkeypatch):
    from warpSPH.cases.common import profileVispy

    ctx, system, physical = _frame(1)
    calls = []

    class Profiles:
        def __init__(self, panels, limits, *, columns, appBackend):
            assert columns == 3 and limits == (0., 1.)
            assert [title for _, title, _ in panels] == [
                'Density', 'Bx', 'By', 'Bz', 'div B', 'Cleaning scalar',
            ]

        def update(self, values, title):
            calls.append(title)
            torch.testing.assert_close(torch.from_numpy(values['x']), system.state.positions[:, 0])
            for index in range(3):
                torch.testing.assert_close(torch.from_numpy(values[index + 1]), physical[:, index])
            torch.testing.assert_close(torch.from_numpy(values[4]), system.rates.divergence)
            torch.testing.assert_close(torch.from_numpy(values[5]), system.state.cleaning)

    monkeypatch.setattr(profileVispy, 'VispyProfiles', Profiles)
    plotter = magnetic.setupPlot(ctx, system)
    system.state.field *= 2
    physical *= 2
    magnetic.updatePlot(ctx, system, plotter, 1)
    assert len(calls) == 2 and ctx.scratch['plotBackend'] == 'vispy'


def test_profile_ticks_keep_panel_order_across_frames(monkeypatch):
    from warpSPH.cases.common.profileVispy import VispyProfiles

    scene = pytest.importorskip('vispy.scene')
    # Exercise real VisPy visuals without requiring an EGL context on the test host.
    monkeypatch.setattr('vispy.app.use_app', lambda *args: None)
    monkeypatch.setattr(scene, 'SceneCanvas', lambda **kwargs: SimpleNamespace(scene=scene.Node()))
    panels = [('xv', 'Velocity', None), ('by', 'By', (-1., 1.)), ('rho', 'Density', None)]
    handle = VispyProfiles(panels, (0., 1.), columns=2)
    frame = dict(x=np.array([0., 1., 2.]), xv=np.array([1., 3., 7.]),
                 by=np.array([0., 0., 0.]), rho=np.array([5., 7., 9.]))
    handle.update(frame, 'First')
    assert handle.ticks.text == ['1', '2', '3', '-1', '0', '1', '5', '6', '7']
    np.testing.assert_array_equal(handle.ticks.pos[:, :2],
                                  [[x, y + dy] for x, y in [(93, 88), (553, 88), (93, 279)]
                                   for dy in (128, 64, 0)])
    frame['by'] = np.array([-4., 2., 0.])
    handle.update(frame, 'Second', reference=frame)
    assert handle.ticks.text == ['1', '4', '7', '-4', '-1', '2', '5', '7', '9']


def test_native_viewer_captures_completed_magnetic_fields(tmp_path, monkeypatch):
    from scripts._runWatch import runWithViewer
    remote = pytest.importorskip('warpsph_remote.publisher')
    captures = pytest.importorskip('warpsph_remote.captures')
    ctx, system, physical = _frame(1)
    events = []

    class Publisher:
        id = 'test'
        info = {'endpoint': 'test'}
        meta = {'status': 'running'}
        lock = Lock()
        _last_published = None
        static_revision = None
        video = None
        wants_snapshot = False
        _physical_geometry = remote.SimulationPublisher._physical_geometry
        _capture = remote.SimulationPublisher._capture

        def __init__(self, name):
            pass

        def initial_state(self, ctx, frame):
            events.append(('initial', frame.t))

        def post_step(self, ctx, frame, step):
            events.append(('step', step, frame.t))
            self.wants_snapshot = step == 2
            self._capture(ctx, frame, step)

        def snapshot(self, arrays, *, step, time_value, domain, details):
            cpu = captures.owned_arrays(arrays, 4096)
            capture = captures.Capture(cpu, step, time_value, domain, 1, 0, None, 0., 0, details)
            _, headers, _ = captures.encode_capture(capture, 'test', 4096)
            metadata = json.loads(headers['X-Snapshot-Metadata'])
            fields = {field['name']: field['components'] for field in metadata['fields']}
            assert metadata['dimension'] == fields['positions'] == 1
            assert fields['magneticField'] == fields['velocities'] == 3
            assert fields['divB'] == fields['cleaning'] == 1
            torch.testing.assert_close(torch.as_tensor(cpu['magneticField'].copy()), physical)
            torch.testing.assert_close(torch.as_tensor(cpu['divB'].copy()), system.rates.divergence)
            torch.testing.assert_close(torch.as_tensor(cpu['cleaning'].copy()), system.state.cleaning)
            events.append(('snapshot', step))

        def recording(self, ctx):
            pass

        def finish(self, ctx, frame, step):
            events.append(('finish', step))

        def update(self, **values):
            pass

        def close(self, status, message):
            pass

    monkeypatch.setattr(remote, 'SimulationPublisher', Publisher)
    case = replace(
        ctx.case,
        viewerFields=lambda ctx, state: (events.append('fields') or magnetic.viewerFields(ctx, state)),
        postStep=lambda ctx, state, index: events.append(('case post', index)),
        acceptedStep=lambda ctx, state, step: events.append(('case accepted', step)),
    )

    def launch(watched):
        assert watched.postStep is case.postStep
        watched.extraData(ctx, system)
        watched.postStep(ctx, system, 0)
        watched.acceptedStep(ctx, system, 1)
        watched.postStep(ctx, system, 1)
        watched.acceptedStep(ctx, system, 2)
        return SimpleNamespace(ctx=ctx, state=system, nSteps=2, diverged=False, stopReason=None)

    runWithViewer(case, launch, tmp_path, name=case.name)
    assert events == [
        ('initial', .125), ('case post', 0), ('case accepted', 1), ('step', 1, .125),
        ('case post', 1), ('case accepted', 2), ('step', 2, .125), 'fields', ('snapshot', 2),
        ('finish', 2),
    ]
    assert (tmp_path / 'daemon-run.json').exists()
