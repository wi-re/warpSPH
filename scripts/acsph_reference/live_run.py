"""Native companion publication around an already-selected runner callable.

Do not call run_live here: that imports runner.run, which the fixture replaces.
Publication wraps completed-step hooks, without changing the numerical map.
"""
import json
from pathlib import Path
import threading

if __package__ == 'scripts.acsph_reference':
    from .._runBudget import publisher_receipt
else:
    from _runBudget import publisher_receipt


def daemon_enabled(steps, requested=None):
    return steps >= 100 if requested is None else requested


def run_published(run, case, *, name, out, publisher_factory=None, video_settings=None, **kwargs):
    if publisher_factory is None:
        from warpsph_remote.publisher import SimulationPublisher
        publisher_factory=SimulationPublisher
    publisher=publisher_factory(name,measurements=False)
    out=Path(out)
    with publisher_receipt(publisher, out, name=name) as final:
        video = None
        video_thread = None
        done = threading.Event()

        def watch_video():
            while not done.is_set() and not video.done.is_set():
                try:
                    video.tick()
                except (OSError, ValueError, KeyError) as error:
                    video.error = str(error)
                    video.done.set()
                    publisher.stopping.set()
                    (out / 'pressure-video-error.json').write_text(
                        json.dumps(dict(error=str(error))) + '\n')
                done.wait(.5)

        try:
            if video_settings is not None:
                from .pressure_video import PressureVideo
                video = PressureVideo(publisher, out, video_settings)
                video_thread = threading.Thread(target=watch_video, name='pressure-video', daemon=True)
                video_thread.start()
            result = run(publisher.bind_case(case), **kwargs)
            publisher.recording(result.ctx)
            publisher.finish(result.ctx, result.state, result.nSteps)
            publisher.update(step=result.nSteps, time=float(result.state.t),
                dt=float(result.ctx.config.dt), particles=int(result.state.state.positions.shape[0]))
            if video is not None:
                if not video.done.wait(120):
                    raise RuntimeError('Pressure video did not finish saving within 120 s.')
                if video.error:
                    raise RuntimeError('Pressure video failed: ' + video.error)
            final['status'] = 'failed' if result.diverged or result.stopReason else 'completed'
            publisher.close(final['status'], result.stopReason or '')
            return result
        except BaseException as error:
            final['status'] = 'stopped' if type(error).__name__ == 'SimulationStopped' else 'failed'
            publisher.close(final['status'], str(error))
            raise
        finally:
            done.set()
            if video_thread is not None:
                video_thread.join(timeout=2)
