"""Load native API owners on demand without importing optional reference kernels."""
from importlib import import_module
from warpSPHCore._backend import BACKEND


def install(namespace, package):
    if BACKEND != 'native':
        return False
    from ._native_exports import PACKAGES
    entry = PACKAGES[package]
    names, exports = entry['names'], entry['exports']
    def resolve(name):
        if name not in exports:
            raise AttributeError(f'module {package!r} has no attribute {name!r}')
        owner, attribute = exports[name]
        value = getattr(import_module(owner), attribute)
        namespace[name] = value
        return value
    namespace.update(__all__=names, __getattr__=resolve,
                     __dir__=lambda: sorted(set(namespace) | set(names)))
    return True
