"""Validate saved CPU or CUDA graph execution records for periodic SPMHD."""
import re


def validateExecution(path, row):
    device = row['device']
    graph = row.get('cudaGraph')
    if device == 'cpu' and graph is None:
        return
    if not isinstance(device, str) or not re.fullmatch(r'cuda(?::[0-9]+)?', device):
        raise ValueError(f'{path} has inconsistent CPU/CUDA metadata')
    if not isinstance(graph, dict) or graph.get('disabled') is not None or graph.get('bitwiseEagerParity') is not True:
        raise ValueError(f'{path} requires enabled CUDA replay with bitwise eager parity')
    counts = ('captures', 'warmupSteps', 'replays', 'acceptedReplays', 'fallbackSteps')
    if any(type(graph.get(key)) is not int or graph[key] < 0 for key in counts):
        raise ValueError(f'{path} has invalid CUDA step counts')
    captures, warmup, replays, accepted, fallback = (graph[key] for key in counts)
    if not captures or not warmup or not accepted:
        raise ValueError(f'{path} requires a warmup, a capture, and accepted CUDA replays')
    if warmup + accepted + fallback != row['steps'] or replays != accepted + fallback:
        raise ValueError(f'{path} has inconsistent CUDA step counts')
