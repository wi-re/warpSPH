"""Force one replay per RK2 step in both compatible-work storage routes."""


def forcePairWorkReplay(monkeypatch):
    from warpSPH.modules.compSPH import pairWork, work as compWork
    from warpSPH.modules.crk import work as crkWork
    import warpSPH.schemes.compressible.compSPH as comp
    import warpSPH.schemes.compressible.crkSPH as crk

    count = 0

    def invalidate(pair, index):
        nonlocal count
        if index == 1 and pair.halfVelocity is None:
            # Model a change of pair list between stages on the first pass.
            pair.consistent, pair.work = False, None
            count += 1

    def expanded(pair, index, *args, **kwargs):
        pairWork.accumulateStage(pair, index, *args, **kwargs)
        invalidate(pair, index)

    def shared(module, name):
        accumulate = getattr(module, name)

        def wrapped(system, state, update, config, scheme, adjacency, correction, index, dt, **kwargs):
            accumulate(system, state, update, config, scheme, adjacency, correction, index, dt, **kwargs)
            invalidate(system.pairWork, index)

        monkeypatch.setattr(module, name, wrapped)

    for scheme in (crk, comp):
        monkeypatch.setattr(scheme, 'accumulateStage', expanded)
    shared(crkWork, 'accumulateCRKWork')
    shared(compWork, 'accumulateCompWork')
    return lambda: count
