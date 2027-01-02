"""One definition for every input: name, default, limits, file key, command-line flag and GUI text.

An input is declared once, as a field of the dataclass that holds its value
(:class:`.models.GearPairParameters`, :class:`.rack.RackParameters` and the others)::

    tip_relief: float = option(
        0.0, key='tip_relief_caa', section='gear1_more', label="Tip Relief, C_alpha_a", unit="[mm] (0 = none)",
        flag='--tip-relief', group='profile', limit='>= 0', help="tip relief C_alpha_a [mm] of gear 1.")

Everything else reads that definition through :func:`options_of`: the defaults, the reading and
writing of settings files and run records (``utils.config_manager``, ``utils.output_naming``), the
command line (``main.build_parser``), the checks for options without an effect
(``utils.option_checks``), the values a rack leaves out (:mod:`.rack`) and the window
(``gui.fgpg_gui``).  A new input needs its field, the calculation that uses it and a line in the
documentation; ``tests/test_options.py`` fails when one of these places does not know it.
"""

from __future__ import annotations

import dataclasses
from dataclasses import MISSING, dataclass, field
from functools import cache
from typing import Callable, Optional, Tuple, Union


def parse_flag(value: object) -> bool:
    """Read an on/off setting from config, GUI or parameter files.

    Accepts booleans and the strings ``on``/``off``, ``true``/``false``,
    ``yes``/``no`` and ``1``/``0`` (any case).  ``None`` and ``""`` are off.
    """

    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in ("on", "true", "yes", "1"):
        return True
    if text in ("off", "false", "no", "0", ""):
        return False
    raise ValueError(f"Expected on or off, got {value!r}.")


def is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def optional_float(value: object) -> Optional[float]:
    """A number from config, GUI or parameter files; ``None`` and blank give ``None``."""

    return None if is_blank(value) else float(value)


@dataclass(frozen=True)
class Option:
    """The definition of one input.

    Attributes:
        name_of_field: Field of the dataclass that holds the value (set by :func:`options_of`).
        default: Value when none is given; it also tells the type: a bool is an on/off option,
            ``None`` an optional number ("not given"), and a number a number.
        key: Name in ``config.json``, in settings files, in run records and in the GUI.
        symbol: Name in the legacy calculation dictionary (``to_calculation_dict``); for the
            inputs of a gear pair only, by default the ``key``.
        owner: Field that holds the dataclass with this value (``'driver'``), '' for none.
        section: Part of the window that shows it (see ``gui.fgpg_gui``), '' for none.
        label, unit: The text before and after its entry; of a check box ``label`` is the text.
        flag: Command-line option, '' for none.
        dest: Its name among the parsed options and in the ``overrides`` of ``main``; by default
            the flag with ``_`` for ``-``.
        group: Key of its group in ``--help`` (see ``main.OPTION_GROUPS``).
        help: Its text in ``--help``; by default label and unit.
        choices: The allowed words, for an input that is one of several.
        dashed: On the command line these words have ``-`` for ``_``.
        whole: A whole number.
        negatable: On/off option with a ``--no-...`` form, to switch off what a file switches on.
        required: There is no value without one: ``default`` is only what FGPG starts with.
        strict: A blank value is an error, not the default (so for every ``required`` one).
        zero_is_blank: A 0 in a file means the default.
        blank_words: Words that mean "not given"; the first one is shown and written for it.
        limit: ``'> 0'`` or ``'>= 0'``: checked by :func:`check_limits`, when given.
        name: What it is called in error messages (default: the label).
        hint: What to do instead, added to that message (default, for an optional number: leave it blank).
        needs: What gives it an effect, for the command line: the field of another input, which must
            not be 0 or off, or one of the conditions named in ``utils.option_checks``.
        rack: Used for a rack and its pinion.  ``False``: refused on the command line; a text:
            also left out of a settings file's values, and named so in a note.
        bevel: Used for a bevel gear pair (``--bevel``) too.
        place: Only says where or how a modification is made, so a value does not unfold the
            section of the window that holds it.
        read, write: Own conversion from, and to, the value in a file, instead of the usual one.
    """

    name_of_field: str = ''
    default: object = None
    key: str = ''
    symbol: str = ''
    owner: str = ''
    section: str = ''
    label: str = ''
    unit: str = ''
    flag: str = ''
    dest: str = ''
    group: str = ''
    help: str = ''
    choices: Tuple[str, ...] = ()
    dashed: bool = False
    whole: bool = False
    negatable: bool = False
    required: bool = False
    strict: bool = False
    zero_is_blank: bool = False
    blank_words: Tuple[str, ...] = ()
    limit: str = ''
    name: str = ''
    hint: str = ''
    needs: str = ''
    rack: Union[bool, str] = True
    bevel: bool = False
    place: bool = False
    read: Optional[Callable[[object], object]] = None
    write: Optional[Callable[[object], object]] = None

    def __post_init__(self) -> None:
        for name, value in (('dest', self.flag.lstrip('-').replace('-', '_')), ('symbol', self.key),
                            ('name', self.label), ('help', f"{self.label} {self.unit}.")):
            if not getattr(self, name):
                object.__setattr__(self, name, value)
        if self.required:
            object.__setattr__(self, 'strict', True)
        if self.limit not in ('', '> 0', '>= 0'):
            raise ValueError(f"{self.key}: unknown limit {self.limit!r}.")

    @property
    def is_flag(self) -> bool:
        return isinstance(self.default, bool)

    def value_from(self, given: object) -> object:
        """The value for what a settings file, ``config.json`` or an entry of the window holds.

        Raises:
            ValueError: For a text that is no number, no on/off word, or blank where that is an error.
        """

        if self.read is not None:
            return self.read(given)
        if self.is_flag:
            return parse_flag(given)
        if not self.strict and (is_blank(given) or given in self.blank_words or self.zero_is_blank and not given):
            return self.default
        if self.choices:
            return str(given)
        return self._whole(given) if self.whole else float(given)

    def _whole(self, given: object) -> int:
        number = float(given)
        if number != int(number):
            raise ValueError(f"{self.name} must be a whole number (got {given}).")
        return int(number)

    def value_for_file(self, value: object) -> object:
        """The inverse of :meth:`value_from`: what a run record holds ('' for "not given")."""

        if self.write is not None:
            return self.write(value)
        if self.is_flag:
            return 'on' if value else 'off'
        return self.text_for_none if value is None else value

    @property
    def text_for_none(self) -> str:
        return self.blank_words[0] if self.blank_words else ''

    def value_in(self, holder: object) -> object:
        """The value in ``holder``, an instance of the dataclass that :func:`options_of` was asked for."""

        return getattr(getattr(holder, self.owner) if self.owner else holder, self.name_of_field)

    def check_limit(self, value: object) -> None:
        """Raise ``ValueError`` for a given value outside the limit."""

        if value is None or not self.limit:
            return
        if not (value > 0 if self.limit == '> 0' else value >= 0):
            need = "must be positive" if self.limit == '> 0' else "must not be negative"
            hint = self.hint or ("leave it blank when not given" if self.default is None else "")
            raise ValueError(f"{self.name} {need} (got {value:g})" + (f"; {hint}." if hint else "."))


def item(name_of_field: str, default: object, **definition) -> Option:
    """The definition of one value inside a dataclass of its own, for :func:`nested`."""

    return Option(name_of_field, default, **definition)


def option(default: object, *, factory: Optional[Callable[[], object]] = None, **definition):
    """A dataclass field that is an input (the attributes of :class:`Option` define it).

    A ``required`` one has no default in the dataclass: who makes an instance gives it.
    ``factory`` makes the field's default when that cannot be shared.
    """

    one = Option('', default, **definition)
    if factory is not None:
        return field(default_factory=factory, metadata={'options': (one,)})
    return field(default=MISSING if one.required else default, metadata={'options': (one,)})


def nested(*items: Option, default: object = MISSING):
    """A dataclass field whose value is a dataclass of its own, with the inputs ``items`` in it."""

    return field(default=default, metadata={'options': items})


@cache
def options_of(cls: type) -> Tuple[Option, ...]:
    """The inputs that a dataclass declares with :func:`option` and :func:`nested`, in their order."""

    found = []
    for f in dataclasses.fields(cls):
        for one in f.metadata.get('options', ()):
            found.append(dataclasses.replace(one, owner=f.name) if one.name_of_field
                         else dataclasses.replace(one, name_of_field=f.name))
    return tuple(found)


def check_limits(holder: object) -> None:
    """Check the own inputs of a dataclass instance against their limits and choices.

    Raises:
        ValueError: For the first value that is outside.
    """

    for one in options_of(type(holder)):
        if one.owner or not (one.limit or one.choices):
            continue
        value = getattr(holder, one.name_of_field)
        if one.limit:
            one.check_limit(value)
        elif value is not None and value not in one.choices:
            raise ValueError(f"{one.name} must be one of {', '.join(one.choices)} (got '{value}').")
