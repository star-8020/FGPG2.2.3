"""Options that would have no effect are refused, and default file names never collide."""

import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from io import StringIO
from unittest import mock

from fine_gear_profile_generator import main
from fine_gear_profile_generator.utils import output_naming

BEVEL = ('--bevel', '--z1', '12', '--z2', '20', '--module', '2', '--face-width', '6')


def run(tmp, *args):
    """Exit code, standard error and the files written by ``fgpg --headless <args>``."""

    out, err = StringIO(), StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            main.main(['--headless', '--output-dir', tmp, *args])
    except SystemExit as stop:
        return stop.code, err.getvalue(), sorted(os.listdir(tmp))
    raise AssertionError("main() did not exit")


class BevelOptionTests(unittest.TestCase):

    def refused(self, args, *texts):
        with self.subTest(args=args), tempfile.TemporaryDirectory() as tmp:
            code, err, files = run(tmp, *args)
            self.assertNotEqual(code, 0)
            self.assertEqual(files, [])
            for text in texts:
                self.assertIn(text, err)

    def test_spiral_options_need_the_spiral_angle(self):
        for args in (('--spiral-hand', 'left'), ('--spiral-hand', 'right'), ('--cutter-radius', '22'),
                     ('--spiral-hand', 'left', '--cutter-radius', '22'), ('--bevel-depth', 'tapered'),
                     ('--bevel-cutting', 'face-hobbing'), ('--blade-groups', '3'),
                     ('--lengthwise-crowning', '0.01'), ('--bevel-profile-crowning-2', '0.01'),
                     ('--bevel-bias', '0.01'), ('--blade-angle-relief', '0.01')):
            self.refused(BEVEL + args, args[0], '--spiral-angle')
        # The reported case (evaluation of version 2.3.0).
        self.refused(('--bevel', '--z1', '20', '--z2', '40', '--module', '2', '--face-width', '8',
                      '--spiral-hand', 'left', '--cutter-radius', '90'), '--spiral-hand, --cutter-radius')

    def test_tip_cone_needs_tapered_depth(self):
        self.refused(BEVEL + ('--spiral-angle', '35', '--bevel-tip-cone', 'parallel'), 'tapered depth')

    def test_blade_groups_need_face_hobbing(self):
        self.refused(BEVEL + ('--spiral-angle', '35', '--blade-groups', '3'), '--bevel-cutting face-hobbing')

    def test_cylindrical_options(self):
        for args in (('--helix-angle', '20'), ('--params', 'missing.json'),
                     ('--fillet-method', 'shaper_trochoid'), ('--tip-relief', '0.02'), ('--addendum-2', '0.8'),
                     ('--shape-tolerance', '0.001'), ('--no-tip-shortening',), ('--dxf-sections',)):
            self.refused(BEVEL + args, 'not used by a bevel gear pair')

    def test_bevel_options_need_bevel(self):
        for args in (('--spiral-hand', 'left'), ('--cutter-radius', '90'), ('--spiral-angle', '35'),
                     ('--bevel-tip-cone', 'parallel'),
                     ('--shaft-angle', '80'), ('--blade-groups', '3')):
            self.refused(args, f'only for bevel gears: {args[0]}', '--headless --bevel')

    def test_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, files = run(tmp, *BEVEL)
            self.assertEqual((code, len(files)), (0, 3))
        with tempfile.TemporaryDirectory() as tmp:
            code, _, files = run(tmp, *BEVEL, '--spiral-angle', '35', '--spiral-hand', 'left',
                                 '--cutter-radius', '22', '--name', 'pair')
            self.assertEqual((code, files), (0, ['pair.dxf', 'pair.png', 'pair.txt']))
            with open(os.path.join(tmp, 'pair.txt'), encoding='utf-8') as handle:
                self.assertIn('beta_m = 35 deg, gear 1 left hand, cutter radius r_c = 22.0000 mm', handle.read())


class CylindricalOptionTests(unittest.TestCase):

    def test_options_without_the_one_they_need(self):
        for args, needs in (
                (('--helix-hand', 'left'), '--helix-angle'),
                (('--herringbone-gap', '3'), '--herringbone'),
                (('--cutter-teeth', '20'), 'shaper_trochoid'),
                (('--cutter-tip-radius', '0.2'), 'shaper_trochoid'),
                (('--mating-allowance', '0.1'), 'mating_optimized'),
                (('--tool-radius', '0.3'), 'mating_optimized'),
                (('--fillet-method', 'mating_optimized', '--tool-scallop', '0.01'), '--tool-radius'),
                (('--tip-chamfer-angle', '40'), '--tip-chamfer'),
                (('--protuberance-angle', '12'), '--protuberance'),
                (('--tip-relief-diameter', '19'), '--tip-relief'),
                (('--root-relief-diameter-2', '35'), '--root-relief-2'),
                (('--profile-crowning-diameter', '18'), '--profile-crowning'),
                (('--rim-diameter', '50'), '--z2 below 0')):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as tmp:
                code, err, files = run(tmp, *args)
                self.assertEqual((code, files), (1, []))
                self.assertIn(f'{args[-2]} (needs ', err)
                self.assertIn(needs, err)

    def test_accepted(self):
        # With what they need, for gear 2 alone too, and 0 for "none".
        for args in (('--helix-hand', 'left', '--helix-angle', '15'),
                     ('--fillet-method-2', 'shaper_trochoid', '--cutter-teeth', '40'),
                     ('--tip-chamfer', '0.05', '--tip-chamfer-angle-2', '40'),
                     ('--herringbone-gap', '0', '--tool-radius', '0')):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as tmp:
                code, err, files = run(tmp, *args)
                self.assertEqual((code, len(files)), (0, 3), err)


class ParserErrorTests(unittest.TestCase):
    """A wrong option gives its reason in a few lines, not the usage of all options (issue #122)."""

    def error(self, *args):
        with tempfile.TemporaryDirectory() as tmp:
            code, err, files = run(tmp, *args)
        self.assertEqual((code, files), (2, []))
        self.assertLessEqual(len(err.splitlines()), 3)
        self.assertNotIn('usage', err)
        self.assertIn('--help', err.splitlines()[-1])
        return err.splitlines()

    def test_unknown_option(self):
        lines = self.error('--wrong', '3')
        self.assertTrue(lines[0].endswith('error: unrecognized arguments: --wrong 3'))
        self.assertEqual(len(lines), 2)

    def test_nearest_option(self):
        self.assertIn('Did you mean --backlash', self.error('--baklash', '0.05')[1])
        self.assertIn('Did you mean --modul', self.error('--modle=2')[1])

    def test_wrong_value(self):
        self.assertIn("argument --z1: invalid int value: 'many'", self.error('--z1', 'many')[0])
        self.assertIn('argument --spiral-hand: invalid choice', self.error(*BEVEL, '--spiral-hand', 'up')[0])

    def test_step_tolerance_needs_step(self):
        self.assertIn('give --step too', self.error('--step-tolerance', '0.001')[0])
        self.assertIn('give --step too', self.error(*BEVEL, '--step-tolerance', '0.001')[0])

    def test_help_still_lists_the_options(self):
        out = StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            main.main(['--help'])
        self.assertEqual(stop.exception.code, 0)
        self.assertIn('--step-tolerance MM', out.getvalue())


class BevelNameTests(unittest.TestCase):

    def test_runs_in_the_same_second(self):
        now = mock.Mock(wraps=datetime)
        now.now.return_value = datetime(2026, 12, 23, 12, 0, 0)
        stem = 'FGPG_bevel_m2_z12_z20_20261223-120000'
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(output_naming, 'datetime', now):
            # A file left over from an earlier run with solids: that name is not used again.
            with open(os.path.join(tmp, stem + '_gear2.step'), 'w', encoding='utf-8') as handle:
                handle.write('earlier solid')
            contents = {}
            for shift in ('0', '0.1', '0.2'):
                code, err, files = run(tmp, *BEVEL, '--x1', shift)
                self.assertEqual(code, 0, err)
                for name, data in contents.items():
                    with open(os.path.join(tmp, name), 'rb') as handle:
                        self.assertEqual(handle.read(), data, name)
                for name in files:
                    with open(os.path.join(tmp, name), 'rb') as handle:
                        contents[name] = handle.read()
            self.assertEqual(sorted(contents), sorted(
                [stem + '_gear2.step'] + [f'{stem}_{i}{ext}' for i in (2, 3, 4) for ext in ('.txt', '.dxf', '.png')]))

    def test_failed_run_leaves_no_file(self):
        from fine_gear_profile_generator.io import bevel_exporter
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(bevel_exporter.bevel_drawing, 'views', side_effect=ValueError("boom")):
            code, err, files = run(tmp, *BEVEL)
        self.assertEqual((code, files), (1, []))
        self.assertIn('boom', err)


if __name__ == '__main__':
    unittest.main()
