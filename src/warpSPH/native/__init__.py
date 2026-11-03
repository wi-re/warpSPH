"""Incremental module-owned frontend native operators; Warp remains the default."""
import os


def backend(value=None):
    """Resolve frontend dispatch independently of the selected core operators.

    This selects converted frontend families only. See the coverage ledger for
    remaining Warp stages; it does not claim a fully native simulation.
    """
    result = os.environ.get('WARPSPH_FRONTEND_OPERATORS', 'warp') if value is None else value
    if result not in ('warp', 'native'):
        raise ValueError("frontend backend must be 'warp' or 'native'")
    return result
