"""Experimental Eq59 interpretation: carry BDF positions in one mesh frame.

A source incremental-shift BDF derivative is not equivalent to relabeling all
position-history entries into the latest accepted mesh frame. This option uses
the actual applied displacement (including wall-only collision shifts) and
leaves the displacement generator and field remapping unchanged. It is an
explicit consistency candidate, not a uniquely specified author algorithm.
"""


def validate_history_restart(selection, saved_selection, step):
    if selection not in ("source", "relabel"):
        raise ValueError("Unknown shift-history selection")
    if step > 0 and selection != saved_selection:
        raise ValueError("Changing shift-history frames requires original IC; missing history cannot be reconstructed from a late checkpoint")


def relabel_position_history(system, applied_shift):
    # rollHistory stores this as the older BDF sample immediately afterward.
    # Its physical time stays the same; only its sampling frame is relabeled.
    if system.positionsPrev is not None:
        system.positionsPrev = system.positionsPrev + applied_shift


def source_shift_bdf(recorded, previous, cached, alpha, active, kinds, policy='source'):
    """Keep source arithmetic; optionally decay the cache on inactive fluid rows.

    The source early return stores zero current shift but leaves its previous
    derivative cached. Recomputing on every fluid row lets a zero-shift history
    decay normally, without adopting the separate relabeled-history method.
    """
    import torch
    if policy not in ('source','decay'):
        raise ValueError('Unknown shift-cache policy')
    mask=active>0 if policy=='source' else kinds==0
    return torch.where(mask[:,None],alpha*(recorded-previous),cached)
