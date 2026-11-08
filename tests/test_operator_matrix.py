"""Documentation qualification must not silently invent operator coverage.

Run without importing either numerical package:
    python -m unittest discover -s tests -p test_operator_matrix.py
"""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

_SPEC = importlib.util.spec_from_file_location(
    'operator_matrix', Path(__file__).resolve().parents[1] / 'scripts/build_operator_matrix.py')
matrix = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(matrix)


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.claim = dict(tests=['frontend:tests/check.py::test_grad'], tier='gradcheck')
        self.run = dict(id='cpu', repository='frontend', backends=['cpp'], precision='float64',
                        tests=[dict(id='frontend:tests/check.py::test_grad', passed=2)])

    def qualified(self, backend='cpp', **claim):
        return matrix.qualify(dict(self.claim, **claim), backend, dict(runs=[self.run]))

    def test_backend_precision_and_exact_test_identity_are_required(self):
        self.assertTrue(self.qualified(require_precision='float64'))
        self.assertFalse(self.qualified('cuda'))
        self.assertFalse(self.qualified(require_precision='float32'))
        self.run['tests'][0]['id'] += '_unrelated'
        self.assertFalse(self.qualified())
        self.run['tests'][0]['id'] = 'frontend:tests/check.py::test_grad[1d]'
        self.assertTrue(self.qualified())
        self.run['repository'] = 'core'
        self.assertFalse(self.qualified())

    def test_combined_reverse_requires_both_validation_views(self):
        support=dict(backward=dict(state='native',checks=[dict(tier='gradcheck')]),
                     vjp=dict(state='native',checks=[]))
        merged=matrix.combine_reverse(support)
        self.assertEqual(merged['checks'], [])
        self.assertEqual(merged['components']['backward']['checks'][0]['tier'], 'gradcheck')
        support['vjp']['checks']=[dict(tier='gradcheck')]
        self.assertEqual(matrix.combine_reverse(support)['checks'], [dict(tier='gradcheck')])
        self.assertEqual(set(matrix.combine_reverse(support)['components']), {'backward','vjp'})
        support['vjp']['state']='missing'
        self.assertEqual(matrix.combine_reverse(support)['state'], 'partial')
        self.assertEqual(matrix.combine_reverse(support)['checks'], [])

    def test_skips_errors_and_mixed_failures_do_not_qualify(self):
        for outcome in (dict(passed=0, skipped=3), dict(passed=2, failed=1),
                        dict(passed=2, errors=1)):
            self.run['tests'] = [dict(id='frontend:tests/check.py::test_grad', **outcome)]
            self.assertFalse(self.qualified())


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.frontend, self.core = root/'frontend', root/'core'
        self.package = self.frontend/'src/warpSPH'
        self.package.mkdir(parents=True)
        (self.core/'src/warpSPHCore').mkdir(parents=True)
        self.source = self.package/'op.py'
        self.source.write_text('''import warp as wp
@wp.func
def helper(x): return x

def factory():
    @wp.kernel(enable_backward=False)
    def launch(): pass
    return launch
''')
        (self.frontend/'tests').mkdir()
        (self.frontend/'tests/check.py').write_text('def test_simulation(): pass\n')
        self.rule = dict(id='sample', repository='frontend', name='Sample', category='Core',
                         patterns=['op.py'], native_sources=['op.py'], notes='Scope', higher='First order',
                         support={b:{m:'native' for m in matrix.MODES} for b in matrix.BACKENDS},
                         evidence=[dict(tier='simulation', backends=['cpp'], modes=['primal'],
                                        tests=['frontend:tests/check.py::test_simulation'])])
        self.evidence = dict(runs=[dict(id='sim', repository='frontend', backends=['cpp'],
                                      precision='float32', tests=[dict(
                                          id='frontend:tests/check.py::test_simulation', passed=1)])])

    def build(self):
        with patch.object(matrix, 'revision', return_value='source-pin'):
            return matrix.build(self.frontend, self.core, dict(rules=[self.rule]), self.evidence)

    def test_nested_definitions_and_disabled_reverse_are_inventoried(self):
        result = self.build()
        definitions = {d['name']:d for d in result['definitions']}
        self.assertEqual(set(definitions), {'helper', 'factory.launch'})
        self.assertTrue(definitions['factory.launch']['backward_disabled'])
        self.assertEqual(result['counts']['frontend']['wp.kernel'], 1)
        self.assertEqual(definitions['helper']['owners'], ['sample'])

    def test_new_kernel_requires_review(self):
        (self.package/'new.py').write_text('@wp.kernel\ndef unreviewed(): pass\n')
        with self.assertRaisesRegex(ValueError, 'Unreviewed Warp kernel source'):
            self.build()

    def test_simulation_never_colors_derivatives_or_other_backend(self):
        support = self.build()['records'][0]['support']
        self.assertEqual(support['cpp']['primal']['checks'][0]['tier'], 'simulation')
        for backend in matrix.BACKENDS:
            for mode in matrix.DISPLAY_MODES:
                if (backend, mode) != ('cpp', 'primal'):
                    self.assertEqual(support[backend][mode]['checks'], [])

    def test_missing_path_never_qualified_by_passing_test(self):
        self.rule['support']['cpp']['primal'] = 'missing'
        self.assertEqual(self.build()['records'][0]['support']['cpp']['primal']['checks'], [])

    def test_deferred_gaps_remain_missing_and_separate_from_required_work(self):
        self.rule['support']['cpp']['backward']='missing'
        self.rule['support']['cpp']['vjp']='missing'
        result=self.build()
        self.assertEqual(result['native_ad_gaps'],dict(required=['sample'],deferred=[]))
        self.rule['port_scope']='deferred'
        result=self.build()
        self.assertEqual(result['native_ad_gaps'],dict(required=[],deferred=['sample']))
        self.assertEqual(result['records'][0]['support']['cpp']['backward_vjp']['state'],'missing')
        self.assertEqual(result['records'][0]['support']['cpp']['backward_vjp']['checks'],[])
        self.assertIn('Sample (deferred)',matrix.render_markdown(result))

    def test_unknown_port_scope_is_rejected(self):
        self.rule['port_scope']='complete'
        with self.assertRaisesRegex(ValueError,'Invalid port scope'):
            self.build()

    def test_bad_source_or_test_reference_is_rejected(self):
        original = copy.deepcopy(self.rule)
        self.rule['native_sources'] = ['missing.cpp']
        with self.assertRaisesRegex(ValueError, 'Native source missing'):
            self.build()
        self.rule = original
        self.rule['evidence'][0]['tests'] = ['frontend:tests/check.py::test_missing']
        with self.assertRaisesRegex(ValueError, 'Evidence test missing'):
            self.build()

    def test_implementation_digest_detects_body_and_native_changes(self):
        before = matrix.implementation_digest(self.package)
        self.source.write_text(self.source.read_text().replace('return x', 'return x*x'))
        self.assertNotEqual(before, matrix.implementation_digest(self.package))
        before = matrix.implementation_digest(self.package)
        (self.package/'op.cpp').write_text('void compiled_product() {}\n')
        self.assertNotEqual(before, matrix.implementation_digest(self.package))


if __name__ == '__main__':
    unittest.main()
