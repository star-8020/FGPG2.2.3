"""Sharing the tests out among several CI jobs.

``FGPG_TEST_SHARD=1/2`` runs the first half of the selected tests, ``2/2`` the second; without it all
of them run.  The tests are dealt out in turn, a class whose ``setUpClass`` takes long as a whole
(``one_shard = True``), so each test is in exactly one shard (``test_shards.py``).
"""

import os

import pytest


def shard(units, number, count):
    """The units of shard ``number`` (1 to ``count``)."""

    if not 1 <= number <= count:
        raise ValueError(f"FGPG_TEST_SHARD: there is no shard {number} of {count}.")
    return units[number - 1::count]


def unit_of(item):
    """What a test is dealt out with: its class if that says ``one_shard = True``, else itself."""

    together = getattr(getattr(item, "cls", None), "one_shard", False)
    return item.nodeid.rsplit("::", 1)[0] if together else item.nodeid


# trylast: after the selection by markers (-m), so that each shard gets its share of what is left.
@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    wanted = os.environ.get("FGPG_TEST_SHARD")
    if not wanted:
        return
    units = list(dict.fromkeys(unit_of(item) for item in items))
    mine = set(shard(units, *map(int, wanted.split("/"))))
    left = [item for item in items if unit_of(item) not in mine]
    items[:] = [item for item in items if unit_of(item) in mine]
    config.hook.pytest_deselected(items=left)
