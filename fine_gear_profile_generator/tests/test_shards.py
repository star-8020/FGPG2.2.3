"""The shards of CI together are the whole suite: no test is lost and none runs twice."""

import os
import subprocess
import sys
import unittest

from fine_gear_profile_generator.tests.conftest import shard
from fine_gear_profile_generator.utils import config_manager


def collected(wanted):
    env = {key: value for key, value in os.environ.items()
           if key != "FGPG_TEST_SHARD" and not key.startswith("PYTEST")}
    if wanted:
        env["FGPG_TEST_SHARD"] = wanted
    found = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                            os.path.dirname(os.path.abspath(__file__))], capture_output=True, text=True, env=env,
                           cwd=os.path.dirname(config_manager.get_config_path()))
    return [line for line in found.stdout.splitlines() if "::" in line]


class ShardTests(unittest.TestCase):

    def test_every_unit_is_in_one_shard(self):
        for count in (1, 2, 3, 5):
            dealt = [shard(list(range(11)), k, count) for k in range(1, count + 1)]
            self.assertEqual(sorted(sum(dealt, [])), list(range(11)))
        for number in (0, 3):
            with self.assertRaises(ValueError):
                shard([1, 2], number, 2)

    def test_the_shards_are_the_whole_suite(self):
        whole = collected(None)
        halves = [collected(f"{k}/2") for k in (1, 2)]
        self.assertGreater(len(whole), 500)
        self.assertEqual(sorted(halves[0] + halves[1]), sorted(whole))
        self.assertTrue(all(len(half) > 0.3 * len(whole) for half in halves))


if __name__ == "__main__":
    unittest.main()
