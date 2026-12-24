"""Helpers of the solid tests: build only what a test looks at, and share the cases out."""

from dataclasses import replace

from fine_gear_profile_generator.core import gear_core


def with_counts(params):
    """``params`` drawn with the segment counts, not the default shape tolerance: for tests that
    follow the drawn points by straight chords, or compare the points one by one."""

    return replace(params, segmentation=replace(params.segmentation, tolerance=None))


class LazyResults(dict):
    """``{case: GearPairResult}``, each generated when first read."""

    def __init__(self, cases):
        super().__init__()
        self.cases = cases

    def __missing__(self, name):
        self[name] = gear_core.generate_gear_pair(self.cases[name])
        return self[name]


class LazySolids(dict):
    """``{case: {gear type: solid}}``, each solid built when first read, so that a test
    builds only the solids it looks at (pytest-xdist sets a class up once per worker)."""

    class _Pair(dict):
        def __init__(self, build):
            super().__init__()
            self.build = build

        def __missing__(self, gear_type):
            self[gear_type] = self.build(gear_type)
            return self[gear_type]

    def __init__(self, cases, results, gear_solid):
        super().__init__()
        self.cases, self.results, self.gear_solid = cases, results, gear_solid

    def __missing__(self, name):
        self[name] = self._Pair(lambda g: self.gear_solid(self.cases[name], g, self.results[name]))
        return self[name]


def for_cases(*cases):
    """Mark a test method ``test_x(self, case)`` to become one test per case; its class
    needs :func:`split_cases`."""

    def mark(function):
        function.cases = cases
        return function

    return mark


def split_cases(cls):
    """Class decorator: replace each method marked with :func:`for_cases` by one test per
    case (``test_x__case``), which pytest-xdist can share out among its workers."""

    def one(function, case):
        def test(self):
            function(self, case)
        return test

    for name, function in list(vars(cls).items()):
        cases = getattr(function, "cases", None)
        if not cases:
            continue
        delattr(cls, name)
        for case in cases:
            label = "_".join(case) if isinstance(case, tuple) else case
            test_name = f"{name}__{label.replace(' ', '_')}"
            if hasattr(cls, test_name):
                raise ValueError(f"{cls.__name__} has two tests {test_name}.")
            test = one(function, case)
            test.__name__, test.__qualname__ = test_name, f"{cls.__qualname__}.{test_name}"
            setattr(cls, test_name, test)
    return cls
