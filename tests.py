import doctest
import unittest

import wsds
from wsds import ws_dataset, ws_shard, ws_sink, ws_audio, audio_codec


def load_tests(loader, tests, ignore):
    tests.addTests(doctest.DocTestSuite(wsds))
    tests.addTests(doctest.DocTestSuite(ws_dataset))
    tests.addTests(doctest.DocTestSuite(ws_shard))
    tests.addTests(doctest.DocTestSuite(ws_sink))
    tests.addTests(doctest.DocTestSuite(ws_audio))
    tests.addTests(doctest.DocTestSuite(audio_codec))
    tests.addTests(doctest.DocFileSuite("README.md"))
    return tests


class _ListShard(ws_shard.WSShardInterface):
    """A shard whose batches are plain lists, to test batch location without files."""

    def __init__(self, batches, batch_size):
        self.batches, self.batch_size, self.loaded = batches, batch_size, []

    def _num_batches(self):
        return len(self.batches)

    def _get_batch(self, index):
        self.loaded.append(index)

        class Batch(list):
            num_rows = len(self.batches[index])

        return Batch(self.batches[index])

    def _shard_name(self):
        return "test-shard"


class LocateBatchTest(unittest.TestCase):
    def test_a_row_is_found_by_loading_only_its_own_batch(self):
        shard = _ListShard([[0, 1, 2], [3, 4, 5], [6]], batch_size=3)
        for offset in (6, 0, 4):
            shard.loaded.clear()
            batch = shard._locate_batch(offset)
            self.assertEqual(batch[offset - shard._start], offset)
            self.assertEqual(shard.loaded, [offset // 3])
        self.assertEqual((shard._start, shard._end), (3, 6))

    def test_an_offset_past_the_last_batch_is_out_of_range(self):
        shard = _ListShard([[0, 1, 2], [3]], batch_size=3)
        with self.assertRaises(IndexError):
            shard._locate_batch(6)
        with self.assertRaises(IndexError):
            shard._locate_batch(-1)

    def test_a_batch_larger_than_batch_size_is_rejected(self):
        shard = _ListShard([list(range(16)), list(range(16, 20))], batch_size=1)
        with self.assertRaisesRegex(ValueError, "malformed"):
            shard._locate_batch(0)

    def test_a_short_batch_that_is_not_the_last_is_rejected(self):
        shard = _ListShard([[0, 1, 2], [3, 4], [5, 6, 7]], batch_size=3)
        with self.assertRaisesRegex(ValueError, "malformed"):
            shard._locate_batch(4)


if __name__ == "__main__":
    unittest.main()
