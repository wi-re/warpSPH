"""Run selected maintained owner contracts with every Warp import rejected."""
import importlib.abc
import sys


class NoWarp(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] == 'warp':
            raise AssertionError('Native runtime attempted Warp import: ' + name)


if __name__ == '__main__':
    sys.meta_path.insert(0, NoWarp())
    import pytest
    result = pytest.main(sys.argv[1:])
    assert not any(name.split('.')[0] == 'warp' for name in sys.modules)
    raise SystemExit(result)
