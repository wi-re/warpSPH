"""Capture the complete in-place SPMHD step, including the adaptive density solve."""
import torch
import warp as wp
from warpSPHCore.profiling import record_function

from ...utils.cudaGraph import _captureGuard, forkedStream
from .spmhd import spmhdStep


class SPMHDGraph:
    """A trajectory owns its state, workspace and CUDA graph on one stream.

    The device guard stops queued work exactly at the final accepted step.
    The launch path never polls a device value and never falls back to eager.
    """

    def __init__(self, system, config):
        if config != system.workspace.clock.config:
            raise ValueError("SPMHD graph configuration differs from the initialized workspace")
        self.system = system
        self.config = config
        self.launches = 0
        device = system.state.positions.device
        if device.type != 'cuda':
            raise ValueError('SPMHD graph requires CUDA storage')
        self.stream = wp.stream_from_torch(torch.cuda.current_stream(device))
        self._condition = wp.from_torch(system.running)
        with _captureGuard(), forkedStream({}, "SPMHD capture", device=device):
            captureStream = wp.get_stream(str(device))
            with wp.ScopedCapture(stream=captureStream, force_module_load=False) as capture:
                wp.capture_if(self._condition, lambda: spmhdStep(system, config), stream=captureStream)
        self.graph = capture.graph

    def step(self):
        with record_function('[warpSPH] - [SPMHD] CUDA replay'):
            wp.capture_launch(self.graph, stream=self.stream)
        self.launches += 1
