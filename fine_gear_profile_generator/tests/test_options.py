"""Every input is defined once and reaches every place that handles inputs (core/options.py)."""

import dataclasses
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

from fine_gear_profile_generator import main
from fine_gear_profile_generator.core.bevel_blank import BEVEL_OPTIONS
from fine_gear_profile_generator.core.models import (PAIR_OPTIONS, PARTS, FlankLineModification, GearPairParameters,
                                                     SkivingCutterParameters, parse_flank_lines,
                                                     unchecked_parameters)
from fine_gear_profile_generator.core.options import Option, item, nested, option, options_of
from fine_gear_profile_generator.core.cycloidal import CycloidalParameters
from fine_gear_profile_generator.core.planetary import PlanetaryParameters
from fine_gear_profile_generator.core.rack import RackParameters
from fine_gear_profile_generator.utils import config_manager, option_checks, output_naming

ROOT = Path(__file__).resolve().parents[2]
EVERY_INPUT = (*PAIR_OPTIONS, *options_of(RackParameters), *options_of(PlanetaryParameters),
               *options_of(CycloidalParameters), *options_of(SkivingCutterParameters), *BEVEL_OPTIONS)
# Inputs of a pair that are not in the window or not on the command line, on purpose.
NO_FLAG = {'flank_line_modifications', 'x_0', 'y_0', 'seg_involute', 'seg_edge_r', 'seg_root_r'}
NO_FIELD = {'seg_edge_r'}  # tip rounds are exact arcs


def other_value(one: Option, index: int) -> object:
    """A value that is not the default, and not that of another input."""

    if one.key == 'flank_line_modifications':
        return parse_flank_lines({'gear1': {'both': {'C_beta': 0.004}}})
    if one.is_flag:
        return not one.default
    if one.choices:
        return next(word for word in one.choices if word != one.default)
    return 100 + index if one.whole else 40 + index / 1000


# The shaper cutter is an input only for a shaper-cut root, so the methods come out as this one.
WANTED = {one: 'shaper_trochoid' if one.choices and 'shaper_trochoid' in one.choices else other_value(one, k)
          for k, one in enumerate(PAIR_OPTIONS)}


def parameters_with(wanted) -> GearPairParameters:
    """Parameters with these values, unchecked (they need not fit together)."""

    parts, values = {}, {}
    for one, value in wanted.items():
        (parts.setdefault(one.owner, {}) if one.owner else values)[one.name_of_field] = value
    with unchecked_parameters():
        return GearPairParameters(**values, **{name: PARTS[name](**own) for name, own in parts.items()})


class DefinitionTests(unittest.TestCase):

    def test_every_field_is_an_input(self):
        """A field without a definition would be known to the calculation only."""

        defined = {one.owner or one.name_of_field for one in PAIR_OPTIONS}
        fields = {f.name for f in dataclasses.fields(GearPairParameters)}
        self.assertEqual(fields - defined, {'transverse', 'mate_rack'})
        for name, cls in PARTS.items():
            self.assertEqual({one.name_of_field for one in PAIR_OPTIONS if one.owner == name},
                             {f.name for f in dataclasses.fields(cls)}, name)
        for cls, rest in ((RackParameters, set()), (SkivingCutterParameters, set()), (PlanetaryParameters, set()),
                          (CycloidalParameters, set()),
                          (FlankLineModification, {'topography'})):
            self.assertEqual({f.name for f in dataclasses.fields(cls)}
                             - {one.name_of_field for one in options_of(cls)}, rest, cls.__name__)

    def test_names_are_used_once(self):
        for what in ('key', 'flag', 'dest'):
            names = [getattr(one, what) for one in EVERY_INPUT if getattr(one, what)]
            self.assertEqual(sorted(names), sorted(set(names)), what)
        symbols = [one.symbol for one in PAIR_OPTIONS]
        self.assertEqual(len(symbols), len(set(symbols)))

    def test_what_has_no_option_or_field_is_known(self):
        self.assertEqual({one.key for one in PAIR_OPTIONS if not one.flag}, NO_FLAG)
        self.assertEqual({one.key for one in PAIR_OPTIONS if not one.section} - {'flank_line_modifications'}, NO_FIELD)
        for one in EVERY_INPUT:
            self.assertTrue(one.label or one.key in NO_FIELD | {'flank_line_modifications'}, one.key)

    def test_groups_and_conditions_exist(self):
        groups = {key for key, _, _ in main.OPTION_GROUPS}
        params = config_manager.get_default_gear_pair_parameters({})
        known = option_checks.conditions(params)
        for one in EVERY_INPUT:
            if one.flag:
                self.assertIn(one.group, groups, one.key)
        for one in PAIR_OPTIONS:
            self.assertIn(one.needs or 'module', known, one.key)

    def test_a_wrong_limit_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "unknown limit"):
            Option(key='a', limit='>0')

    @unittest.skipUnless((ROOT / 'docs').is_dir(), "the documents are in the repository, not in the installed package")
    def test_every_input_is_documented(self):
        """Its option or key is in the documents; of a gear 2 input that of gear 1 will do."""

        text = (ROOT / 'README.md').read_text(encoding='utf-8')
        text += ''.join(path.read_text(encoding='utf-8') for path in sorted((ROOT / 'docs').glob('*.md')))
        words = set(re.findall(r'[\w-]+', text))
        for one in EVERY_INPUT:
            names = {one.flag, one.key, one.key.removeprefix(config_manager.SHAPER_PREFIX)}
            names |= {one.flag.removesuffix('-2'), one.key.removesuffix('2')}
            if one.section != 'bevel':  # two fields of the bevel frame repeat inputs of frame 1 and 1.5
                self.assertTrue((names - {''}) & words, one.key)


class RoundTripTests(unittest.TestCase):
    """A value other than the default comes back from every place, for every input."""

    def setUp(self):
        self.params = parameters_with(WANTED)

    def check(self, params, skip=()):
        for one in PAIR_OPTIONS:
            if one.key not in skip and one.owner not in skip:
                self.assertEqual(one.value_in(params), one.value_in(self.params), one.key)

    def test_settings_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'inputs.json')
            config_manager.save_params(path, output_naming.inputs_from_parameters(self.params))
            _, loaded = config_manager.load_params(path)
        with unchecked_parameters():
            self.check(config_manager.get_default_gear_pair_parameters(config_manager.config_with_inputs({}, loaded)))

    def test_config_json(self):
        values = json.loads(json.dumps(output_naming.inputs_from_parameters(self.params)))
        cutter = {key: values.pop('shaper_' + key) for key in config_manager.SHAPER_FALLBACK_DEFAULTS}
        with unchecked_parameters():
            self.check(config_manager.get_default_gear_pair_parameters(
                {'defaults': values, 'shaper_cutter_defaults': cutter}))

    def test_legacy_dictionary(self):
        with unchecked_parameters():
            self.check(GearPairParameters.from_dict(self.params.to_calculation_dict()), skip=('shaper_cutter',))

    def test_command_line(self):
        line = ['--headless']
        for one, value in WANTED.items():
            if one.flag:
                line += [one.flag] if one.is_flag else [f'{one.flag}={value}']
        args = main.build_parser().parse_args(line)
        overrides = {one.dest: getattr(args, one.dest) for one in PAIR_OPTIONS if one.flag}
        with unchecked_parameters():
            self.check(main._given_parameters({}, overrides), skip=NO_FLAG)

    def test_blank_and_missing_values_are_the_defaults(self):
        start = config_manager.get_default_gear_pair_parameters({})
        blank = {one.key: '' for one in PAIR_OPTIONS if not one.strict and one.key != 'shape_tolerance'}
        self.assertEqual(config_manager.get_default_gear_pair_parameters(
            config_manager.config_with_inputs({}, blank)), start)

    def test_rack_and_skiving_cutter(self):
        for cls, read in ((RackParameters, config_manager.rack_parameters),
                          (SkivingCutterParameters, config_manager.skiving_parameters)):
            self.assertEqual(read({}), cls())
            for one in options_of(cls):
                value = one.choices[-1] if one.choices else 7 if one.whole else 1.5 + (one.default or 0)
                needed = {o.key: 0.01 for o in options_of(cls) if o.name_of_field == one.needs}
                start = {o.key: 1.0 for o in options_of(cls) if o.needs == one.name_of_field}
                self.assertEqual(one.value_in(read({one.key: str(value), **needed, **start})), value, one.key)


class OptionTests(unittest.TestCase):
    """What a definition says is what happens."""

    def test_reading(self):
        number = item('a', 2.0, key='a')
        self.assertEqual([number.value_from(v) for v in (None, '', ' ', '3', 0)], [2.0, 2.0, 2.0, 3.0, 0.0])
        self.assertEqual(dataclasses.replace(number, zero_is_blank=True).value_from(0), 2.0)
        self.assertIsNone(item('a', None, key='a').value_from(''))
        with self.assertRaises(ValueError):
            item('a', 2.0, key='a', strict=True).value_from('')
        whole = item('z', 20, key='z', whole=True, label="Teeth")
        self.assertEqual([whole.value_from(v) for v in ('18', '18.0', 18.0)], [18, 18, 18])
        with self.assertRaisesRegex(ValueError, "Teeth must be a whole number"):
            whole.value_from('18.5')
        with self.assertRaisesRegex(ValueError, "on or off"):
            item('f', False, key='f').value_from('maybe')
        words = item('w', None, key='w', choices=('one',), blank_words=('same as gear 1', 'same'))
        self.assertEqual([words.value_from(v) for v in ('same', 'same as gear 1', None, 'one')], [None, None, None, 'one'])
        self.assertEqual(words.value_for_file(None), 'same as gear 1')

    def test_dataclass(self):
        @dataclasses.dataclass(kw_only=True)
        class Inner:
            size: float = 1.0

        @dataclasses.dataclass(kw_only=True)
        class Outer:
            must: float = option(5.0, key='must', required=True)
            inner: Inner = nested(item('size', 3.0, key='size'))
            plain: int = 0

        self.assertEqual([(one.key, one.owner, one.name_of_field, one.default) for one in options_of(Outer)],
                         [('must', '', 'must', 5.0), ('size', 'inner', 'size', 3.0)])
        with self.assertRaises(TypeError):
            Outer(inner=Inner())
        self.assertEqual([one.value_in(Outer(must=1.0, inner=Inner(size=4.0))) for one in options_of(Outer)], [1.0, 4.0])


if __name__ == '__main__':
    unittest.main()
