import doctest
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

import wsds
from wsds import audio_codec, shardcache, ws_audio, ws_dataset, ws_filter, ws_shard, ws_sink
from wsds.ws_sample import WSSample  # noqa: F401


class _FakeObject:
    """An in-memory 'remote object' standing in for S3: counts range reads."""

    def __init__(self, data):
        self.data = data
        self.reads = []          # (offset, length)

    def reader(self):
        from pupyarrow.file_reader import FileReader

        obj = self

        class _R(FileReader):
            def _raw_read(self, offset, length):
                obj.reads.append((offset, length))
                return obj.data[offset : offset + length]

            def _raw_read_end(self, n):
                obj.reads.append((len(obj.data) - n, n))
                return obj.data[-n:]

        return _R()


class BlockCacheTest(unittest.TestCase):
    """The eviction scan sees the mirrors CachedFileReader writes (the reader itself is tested in pupyarrow)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        import numpy as np
        rng = np.random.default_rng(0)
        self.blob = rng.integers(0, 256, 5 * 128 * 1024 + 12345, dtype=np.uint8).tobytes()   # 5.09 blocks

    def tearDown(self):
        self._tmp.cleanup()

    def _reader(self, obj, name="p/audio/x.wsds"):
        from pupyarrow.file_reader import CachedFileReader

        return CachedFileReader(obj.reader, lambda: len(obj.data), self.root, name)

    def test_mirror_layout_and_eviction_scan(self):
        from wsds.cache_evict import scan_cache
        from pupyarrow.block_cache import EXT, SLOT, drain_writes

        obj = _FakeObject(self.blob)
        r = self._reader(obj, name="delivery/x_batch_0/source/audio/shard_1.wsds")
        r.read(2 * SLOT, 10)
        drain_writes()
        path = os.path.join(self.root, "delivery/x_batch_0/source/audio/shard_1.wsds" + EXT)
        self.assertTrue(os.path.exists(path))
        [(name, p, present)] = scan_cache(self.root)
        self.assertEqual((name, present), ("delivery/x_batch_0/source/audio/shard_1.wsds", {2}))
        r.close()


def _write_shard(path, keys, _duration=True, **columns):
    """Write one tiny .wsds shard: __key__ + load_duration (needed by the indexer; give it in ONE
    column dir only, a column present in two dirs is exposed as <dir>.<col>) + columns(key)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with ws_sink.WSSink(str(path)) as sink:
        for k in keys:
            row = {"__key__": k, **{c: f(k) for c, f in columns.items()}}
            if _duration:
                row["load_duration"] = 1.0
            sink.write(row)


def _index(index_dir, partitions=("",)):
    """Index `index_dir` like `wsds init` does, optionally over several partition folders."""
    from wsds.ws_index import WSDSIndexWriter
    from wsds.ws_tools import extract_index_for_shard

    index_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for partition in partitions:   # before the (still empty) index file exists
        root = index_dir / partition
        for shard in wsds.WSDataset(root).get_shard_list(ignore_index=True):
            records.append({**extract_index_for_shard(root, shard), "partition": partition})
    with WSDSIndexWriter(str(index_dir / "index.sqlite3")) as index:
        for r in records:
            index.append(r)
        index.append_metadata({"segmented": False})


def _link(path, dataset_dir, **extra):
    spec = {"dataset_dir": dataset_dir, "loader": ["wsds.ws_shard", "WSKeyedColumnShard"], **extra}
    path.write_text(json.dumps(spec))


class PupyarrowCompatTest(unittest.TestCase):
    """Client code still imports wsds.pupyarrow.*: those names are the pupyarrow package's modules."""

    def test_old_module_names_are_the_new_modules(self):
        import pupyarrow.block_cache
        import pupyarrow.file_reader
        import pupyarrow.reader

        import wsds.pupyarrow.block_cache as bc
        import wsds.pupyarrow.file_reader as fr
        import wsds.pupyarrow.pupyarrow as pp
        from wsds.pupyarrow.pupyarrow import FeatherFile, LazyBuffer  # noqa: F401

        self.assertIs(pp, pupyarrow.reader)
        self.assertIs(fr, pupyarrow.file_reader)
        self.assertIs(bc, pupyarrow.block_cache)


class KeyedColumnShardTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.keys = [f"k{i}" for i in range(6)]

    def tearDown(self):
        self._tmp.cleanup()

    def _catalog(self, name, tag):
        cat = self.root / name
        _write_shard(cat / "blob" / "c0.wsds", self.keys[:3], payload=lambda k: f"{tag}-{k}", kind=lambda k: "m4a")
        _write_shard(cat / "blob" / "c1.wsds", self.keys[3:], payload=lambda k: f"{tag}-{k}", kind=lambda k: "mp3")
        _index(cat)
        return cat

    def test_lookup_by_key_in_filtered_reordered_dataset(self):
        self._catalog("catalog", "A")
        derived = self.root / "derived"
        # a filtered, reordered, differently sharded view of the catalog + one unknown key
        _write_shard(derived / "meta" / "d0.wsds", ["k4", "k1", "k5", "zz"], note=lambda k: f"note-{k}")
        _link(derived / "blob.wsds-link", "../catalog", columns=["payload", "kind"])
        _index(derived)

        ds = wsds.WSDataset(derived)
        self.assertEqual([ds[i]["payload"] for i in range(3)], ["A-k4", "A-k1", "A-k5"])
        self.assertEqual([ds[i]["kind"] for i in range(3)], ["mp3", "m4a", "mp3"])
        self.assertEqual(ds["k1"]["note"], "note-k1")
        self.assertEqual(ds["k1"]["payload"], "A-k1")
        with self.assertRaises(wsds.utils.WSShardMissingError):
            ds["zz"]["payload"]

    def test_skip_links_opens_a_dataset_without_its_linked_columns(self):
        self._catalog("catalog", "A")
        derived = self.root / "derived"
        _write_shard(derived / "meta" / "d0.wsds", ["k4", "k1"], note=lambda k: f"note-{k}")
        _link(derived / "blob.wsds-link", "../catalog", columns=["payload", "kind"])
        _index(derived)
        ds = wsds.WSDataset(derived, skip_links=True)
        self.assertNotIn("payload", ds.fields)
        self.assertEqual(ds[0]["note"], "note-k4")
        self.assertNotIn("payload", ds[0])

    def test_sql_select_with_a_column_in_several_expressions(self):
        cat = self._catalog("catalog", "A")
        df = wsds.WSDataset(cat).sql_select("payload", "kind = 'mp3' AS is_mp3", "kind || payload AS both", shard_subsample=1)
        rows = {p: (m, b) for p, m, b in zip(df["payload"], df["is_mp3"], df["both"])}
        self.assertEqual(rows["A-k0"], (False, "m4aA-k0"))
        self.assertEqual(rows["A-k5"], (True, "mp3A-k5"))
        self.assertEqual(len(rows), 6)

    def test_legacy_single_column_link(self):
        self._catalog("catalog", "A")
        derived = self.root / "derived"
        _write_shard(derived / "meta" / "d0.wsds", ["k2"], note=lambda k: k)
        _link(derived / "payload.wsds-link", "../catalog", column="payload")
        _index(derived)
        self.assertEqual(wsds.WSDataset(derived)[0]["payload"], "A-k2")

    def test_partition_link_overrides_root_link(self):
        self._catalog("catalog_a", "A")
        self._catalog("catalog_b", "B")
        base = self.root / "derived"
        _write_shard(base / "p1" / "meta" / "d0.wsds", ["k0", "k3"], note=lambda k: k)
        _write_shard(base / "p2" / "meta" / "d0.wsds", ["k5", "k2"], note=lambda k: k)   # same shard name
        index_dir = base / "index"
        index_dir.mkdir(parents=True)
        _link(index_dir / "blob.wsds-link", "../../catalog_a", columns=["payload"])
        _link(base / "p2" / "blob.wsds-link", "../../catalog_b", columns=["payload"])   # relative to p2/
        _index(index_dir, partitions=("../p1", "../p2"))

        ds = wsds.WSDataset(index_dir)
        self.assertEqual({ds[k]["payload"] for k in ("k0", "k3")}, {"A-k0", "A-k3"})
        self.assertEqual({ds[k]["payload"] for k in ("k5", "k2")}, {"B-k5", "B-k2"})


class ShardCacheTest(unittest.TestCase):
    """Per-dataset open-shard cache: one handle per column dir, closed on replacement; linked
    datasets only hold handles while a proxy shard uses them; nothing shared between datasets."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _dataset(self, name="ds", n_shards=6, dirs=("meta", "more")):
        root = self.root / name
        for i in range(n_shards):
            for n, d in enumerate(dirs):
                _write_shard(root / d / f"d{i}.wsds", [f"{name}-k{i}-{j}" for j in range(3)], _duration=(n == 0),
                             **{f"{d}_v": lambda k: k})
        _index(root)
        return wsds.WSDataset(root)

    def _linked(self, n=3):
        """A derived dataset whose partition p<i> links its `payload` column to catalog cat<i>."""
        for i in range(n):
            cat = self.root / f"cat{i}"
            _write_shard(cat / "blob" / "c.wsds", [f"k{i}"], payload=lambda k, i=i: f"P{i}")
            _index(cat)
        derived = self.root / "derived"
        for i in range(n):
            _write_shard(derived / f"p{i}" / "meta" / "d.wsds", [f"k{i}"], note=lambda k: k)
            _link(derived / f"p{i}" / "blob.wsds-link", f"../../cat{i}", columns=["payload"])
        index_dir = derived / "index"
        index_dir.mkdir()
        _link(index_dir / "blob.wsds-link", "../../cat0", columns=["payload"])
        _index(index_dir, partitions=tuple(f"../p{i}" for i in range(n)))
        return index_dir

    @staticmethod
    def _at(ds, shard, field):
        """Read `field` of the first row of shard d<shard> (by shard ref, not by index order)."""
        return WSSample(ds, ("", f"d{shard}"), 0)[field]

    def test_replacement_closes_handles(self):
        ds = self._dataset(dirs=("meta",))
        first = ds.get_shard("meta", ("", "d0"))
        self.assertIsNotNone(first.reader)
        for i in range(6):
            self._at(ds, i, "meta_v")
        self.assertEqual(list(ds._open_shards), ["meta"])      # one handle per column dir
        self.assertIsNone(first.reader)                        # the replaced handle was CLOSED

    def test_shard_visit_closes_on_exit(self):
        ds = self._dataset()
        with ds.shard_visit(("", "d0")):
            self._at(ds, 0, "meta_v")
            self._at(ds, 0, "more_v")
            held = list(ds._open_shards.values())
            self.assertEqual(len(held), 2)
        self.assertEqual(ds._open_shards, {})
        self.assertTrue(all(h.reader is None for h in held))
        self.assertEqual(self._at(ds, 0, "meta_v"), "ds-k0-0")  # re-opens fine

    def test_missing_shard_is_negative_cached(self):
        root = self.root / "neg"
        _write_shard(root / "meta" / "d0.wsds", ["a", "b"], meta_v=lambda k: k)
        _write_shard(root / "meta" / "d1.wsds", ["c", "d"], meta_v=lambda k: k)
        _write_shard(root / "extra" / "d0.wsds", ["a", "b"], _duration=False, extra_v=lambda k: k)   # d1 has no `extra`
        _index(root)
        ds = wsds.WSDataset(root)
        self.assertEqual(ds["a"]["extra_v"], "a")
        with self.assertRaises(wsds.utils.WSShardMissingError):
            ds["c"]["extra_v"]
        entry = ds._open_shards["extra"]
        self.assertIsInstance(entry, ws_dataset._MissingShard)
        with self.assertRaises(wsds.utils.WSShardMissingError):
            ds["d"]["extra_v"]
        self.assertIs(ds._open_shards["extra"], entry)          # no retry/re-open

    def test_close_drops_only_own_shards(self):
        a, b = self._dataset("a", n_shards=2), self._dataset("b", n_shards=2)
        self._at(a, 0, "meta_v")
        self._at(b, 0, "meta_v")
        sb = b._open_shards["meta"]
        a.close()
        self.assertEqual(a._open_shards, {})
        self.assertIsNotNone(sb.reader)
        self.assertEqual(self._at(b, 0, "meta_v"), "b-k0-0")

    def test_linked_datasets_hold_handles_only_while_used(self):
        ds = wsds.WSDataset(self._linked())
        self.assertEqual([ds[f"k{i}"]["payload"] for i in range(3)], ["P0", "P1", "P2"])
        open_in = {p.name: len(l._open_shards) for p, l in ds._linked_datasets.items()}
        self.assertEqual(open_in, {"cat0": 0, "cat1": 0, "cat2": 1})   # only the current proxy's catalog
        self.assertEqual(ds["k0"]["payload"], "P0")                   # ...and the others re-open on demand

    def test_one_dataset_per_thread(self):
        # Each dataset owns its handles and its linked datasets' sqlite connections; a shared
        # (process-global) cache handed thread B the shard thread A opened, and sqlite refused
        # A's connection in B ("SQLite objects created in a thread can only be used in that same thread").
        root = self._linked()
        self.assertEqual(wsds.WSDataset(root)["k0"]["payload"], "P0")
        out = []
        t = threading.Thread(target=lambda: out.append([wsds.WSDataset(root)[f"k{i}"]["payload"] for i in range(3)]))
        t.start()
        t.join()
        self.assertEqual(out, [["P0", "P1", "P2"]])


def _index_struct(**fields):
    """A one-row pyarrow struct scalar in the seek-index schema (missing fields = older index)."""
    import pyarrow as pa

    types = {"audio_offset": pa.uint64(), "audio_length": pa.uint64(), "file_header": pa.binary(),
             "file_footer": pa.binary(), "moov_offset": pa.uint64(), "moov_size": pa.uint32(),
             "seek_pts": pa.list_(pa.uint32()), "seek_pos": pa.list_(pa.uint64()), "pts_offset": pa.uint32(),
             "flags": pa.uint32(), "edit_media_time": pa.uint32(), "header_bytes": pa.uint32(),
             "footer_bytes": pa.uint32()}
    t = pa.struct([(k, types[k]) for k in fields])
    return pa.array([fields], type=t)[0]


class SeekIndexTest(unittest.TestCase):
    def test_canonical_schema_and_gate(self):
        from wsds.ws_seek_index import FLAG_PROBE_DONE, FLAG_PROBE_FAILED, SeekIndex

        base = dict(audio_offset=1000, audio_length=500_000, file_header=b"", file_footer=b"", moov_offset=1032,
                    moov_size=4000, seek_pts=[0, 10_000, 20_000, 30_000], seek_pos=[1100, 101_100, 201_100, 301_100],
                    pts_offset=25, flags=FLAG_PROBE_DONE, edit_media_time=1024, header_bytes=5032, footer_bytes=0)
        idx = SeekIndex.from_struct(_index_struct(**base))
        self.assertEqual(len(idx), 4)
        self.assertEqual((idx.audio_offset, idx.audio_length, idx.moov_offset, idx.moov_size), (1000, 500_000, 1032, 4000))
        self.assertEqual((idx.header_bytes, idx.edit_media_time), (5032, 1024))
        self.assertAlmostEqual(idx.pts_offset, 0.0025)
        self.assertEqual(idx.pos_at(1), 100_100)                    # blob-relative
        self.assertEqual(idx.pts_at(2), 2.0)
        self.assertEqual(idx.search(1.5), 2)                        # first point PAST 1.5 s
        self.assertTrue(idx.probed and idx.usable)
        bad = SeekIndex.from_struct(_index_struct(**{**base, "flags": FLAG_PROBE_DONE | FLAG_PROBE_FAILED}))
        self.assertTrue(bad.probed)
        self.assertFalse(bad.usable)                                # the accuracy gate

    def test_older_schema_defaults_and_empty(self):
        from wsds.ws_seek_index import SeekIndex

        old = _index_struct(audio_offset=10, audio_length=99, file_header=b"x" * 8192, file_footer=b"",
                            moov_offset=0, moov_size=0, seek_pts=[0, 10_000], seek_pos=[10, 60])
        idx = SeekIndex.from_struct(old)
        self.assertEqual((idx.flags, idx.header_bytes, idx.footer_bytes, idx.pts_offset), (0, 0, 0, None))
        self.assertTrue(idx.usable)
        self.assertIsNone(SeekIndex.from_struct(_index_struct(audio_offset=0, audio_length=0, moov_offset=0,
                                                              moov_size=0, seek_pts=[], seek_pos=[])))
        moov_only = SeekIndex.from_struct(_index_struct(audio_offset=0, audio_length=10, moov_offset=4,
                                                        moov_size=6, seek_pts=[], seek_pos=[]))
        self.assertEqual(len(moov_only), 0)                         # mp4 row with only the moov pointer

    def test_plan_ranges(self):
        from wsds.ws_seek_index import SeekIndex

        one_s = 10_000
        idx = SeekIndex.from_struct(_index_struct(
            audio_offset=1000, audio_length=10_000_000, moov_offset=1000 + 9_000_000, moov_size=50_000,
            seek_pts=[k * one_s for k in range(100)], seek_pos=[1000 + k * 100_000 for k in range(100)],
            header_bytes=4096, footer_bytes=0, flags=0, edit_media_time=0))
        plan = idx.plan_ranges(50.0, 55.0, margin_s=2.0, probe_bytes=1 << 19, pad_bytes=3 << 17)
        self.assertEqual(plan[0], (0, 4096 + (1 << 19)))                       # header + open probe
        self.assertIn((9_000_000, 9_050_000), plan)                             # non-faststart moov
        a, b = [r for r in plan if r[0] not in (0, 9_000_000)][0]
        self.assertEqual(a, 48 * 100_000)                                       # last point at/before t0 - margin
        self.assertEqual(b, 57 * 100_000 + (3 << 17))                           # point after t1 + margin, padded
        self.assertEqual(plan, sorted(plan))


class SeekAccuracyTest(unittest.TestCase):
    """Seeking by index returns the same audio as decoding from the start (bit-identity up to the
    codec's own frame alignment), for the containers we serve; a PROBE_FAILED index is refused."""

    SR, DUR = 16000, 40.0

    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch

        from wsds.audio_codec import encode_audio

        t = np.arange(int(cls.SR * cls.DUR)) / cls.SR
        # a chirp plus a slow envelope: every window is distinct, so a misaligned seek shows up
        sig = 0.5 * np.sin(2 * np.pi * (200 + 30 * t) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.1 * t))
        x = torch.tensor(sig, dtype=torch.float32)[None]
        x.sample_rate = cls.SR
        cls.encoded = {}
        for fmt in ("mp3", "ogg", "mp4", "webm"):
            try:
                cls.encoded[fmt] = encode_audio(x, format=fmt)
            except Exception:                    # encoder not available in this build
                pass

    def _episode(self, fmt):
        import io

        from wsds.ws_audio import WSAudioEpisode

        return WSAudioEpisode(io.BytesIO(self.encoded[fmt]))

    def _index_of(self, fmt):
        """Build a SeekIndex the way an indexer does, from humecodec's packet scan."""
        import io

        import numpy as np
        from humecodec import MediaDecoder

        from wsds.ws_seek_index import PTS_UNIT, SeekIndex

        dec = MediaDecoder(io.BytesIO(self.encoded[fmt]))
        entries = dec.build_packet_index(dec.default_audio_stream, 32 * 1024)
        return SeekIndex(np.asarray([e.pos for e in entries], dtype=np.uint64),
                         np.asarray([max(0, round(e.pts_seconds / PTS_UNIT)) for e in entries], dtype=np.uint32),
                         audio_offset=0)

    @staticmethod
    def _lag(ref, test, sr):
        """Lag (samples) of `test` relative to `ref` via cross-correlation of the overlap."""
        import numpy as np

        n = min(len(ref), len(test))
        r, t = ref[:n] - ref[:n].mean(), test[:n] - test[:n].mean()
        c = np.fft.irfft(np.fft.rfft(r, 2 * n) * np.conj(np.fft.rfft(t, 2 * n)))
        k = int(np.argmax(c))
        return k if k <= n else k - 2 * n

    def _check(self, fmt, with_index, t0=21.3, t1=24.1, tol_samples=1):
        import numpy as np

        ep = self._episode(fmt)
        full = ep.read_segment(0, None)                     # ground truth: whole file from the start
        sr = int(full.sample_rate)                          # the codec's rate (opus decodes at 48 kHz)
        ref = full.numpy()[0]
        ep2 = self._episode(fmt)
        if with_index:
            ep2.set_seek_index(self._index_of(fmt))
        seg = ep2.read_segment(t0, t1).numpy()[0]           # a deep seek
        self.assertEqual(len(seg), round((t1 - t0) * sr))
        want = ref[round(t0 * sr):round(t1 * sr)]
        lag = self._lag(want, seg, sr)
        self.assertLessEqual(abs(lag), tol_samples, f"{fmt} index={with_index}: seek landed {lag} samples off")
        if tol_samples <= 1:
            self.assertLess(float(np.abs(want - seg).max()), 0.05, f"{fmt} index={with_index}: content differs")
        return lag, seg

    def test_mp3(self):
        if "mp3" not in self.encoded:
            self.skipTest("no mp3 encoder")
        self._check("mp3", with_index=False)
        self._check("mp3", with_index=True)

    def test_ogg_opus(self):
        if "ogg" not in self.encoded:
            self.skipTest("no ogg encoder")
        self._check("ogg", with_index=False)
        self._check("ogg", with_index=True)

    def test_mp4_aac(self):
        if "mp4" not in self.encoded:
            self.skipTest("no mp4 encoder")
        self._check("mp4", with_index=False)
        self._check("mp4", with_index=True)

    def test_webm_opus(self):
        """matroska carries cues: the index must NOT seed the demuxer (cross-checked on real
        webm/opus: a seeded seek landed 880 ms late), so with-index must equal without.
        (humecodec-MUXED webm/opus seeks a constant 21 ms early on `main` too -- an artefact of
        the synthetic file; real webm episodes seek to <1 ms -- hence the loose absolute bound.)"""
        if "webm" not in self.encoded:
            self.skipTest("no webm encoder")
        import numpy as np

        lag0, seg0 = self._check("webm", with_index=False, tol_samples=1200)
        lag1, seg1 = self._check("webm", with_index=True, tol_samples=1200)
        self.assertEqual(lag0, lag1)
        self.assertTrue(np.array_equal(seg0, seg1))

    def test_failed_probe_reads_from_the_start(self):
        """An index whose probe failed says seeking in this file lands in the wrong place: the
        crop must then be the same samples a full decode gives, i.e. read from the start."""
        if "mp3" not in self.encoded:
            self.skipTest("no mp3 encoder")
        from dataclasses import replace

        import numpy as np

        from wsds.ws_seek_index import FLAG_PROBE_DONE, FLAG_PROBE_FAILED

        full = self._episode("mp3").read_segment(0, None)
        sr = int(full.sample_rate)
        ep = self._episode("mp3")
        ep.set_seek_index(replace(self._index_of("mp3"), flags=FLAG_PROBE_DONE | FLAG_PROBE_FAILED))
        seg = ep.read_segment(21.3, 24.1).numpy()
        self.assertTrue(np.array_equal(seg, full.numpy()[:, round(21.3 * sr):round(24.1 * sr)]))
        dec, _ = ep.get_decoder()
        self.assertIsNone(getattr(dec, "_seed_index", None))


class RemoteCropTest(SeekAccuracyTest):
    """A crop of an episode that lives in a remote shard: read_segment plans the byte ranges from
    the seek index, fetches them in one go and returns the same samples as a local decode."""

    PREFIX = 300_000          # the episode sits somewhere inside a larger file

    def _remote_episode(self, fmt):
        from dataclasses import replace

        from pupyarrow.reader import LazyBuffer
        from wsds.ws_audio import WSAudioEpisode

        blob = self.encoded[fmt]
        obj = _FakeObject(b"\x00" * self.PREFIX + blob + b"\x00" * 1000)
        index = replace(self._index_of(fmt), audio_length=len(blob))
        src = LazyBuffer(obj.reader(), self.PREFIX, len(blob))
        src._optimal_read_size = 2 * 1024 * 1024                    # as WSS3Shard hands it out
        ep = WSAudioEpisode(src)
        ep.set_seek_index(index)
        return obj, ep, index

    def _check_remote(self, fmt, t0=21.3, t1=24.1):
        import numpy as np

        if fmt not in self.encoded:
            self.skipTest(f"no {fmt} encoder")
        obj, ep, index = self._remote_episode(fmt)
        local = self._episode(fmt)
        local.set_seek_index(index)
        want = local.read_segment(t0, t1).numpy()
        got = ep.read_segment(t0, t1).numpy()
        self.assertTrue(np.array_equal(want, got), f"{fmt}: remote crop differs from the local one")
        planned = index.plan_ranges(t0, t1)
        self.assertEqual(len(obj.reads), len(planned) + ep.src.cache_misses)   # the plan, then only misses
        self.assertLessEqual(ep.src.cache_misses, 1, f"{fmt}: the plan missed {ep.src.cache_misses} reads")
        self.assertLess(sum(n for _, n in obj.reads), len(self.encoded[fmt]) + 1)
        for off, n in obj.reads:                                               # never outside the episode
            self.assertGreaterEqual(off, self.PREFIX)
            self.assertLessEqual(off + n, self.PREFIX + len(self.encoded[fmt]))
        return obj, ep

    def test_mp3(self):
        self._check_remote("mp3")

    def test_ogg_opus(self):
        self._check_remote("ogg")

    def test_mp4_aac(self):
        self._check_remote("mp4")

    def test_webm(self):
        self._check_remote("webm")

    def test_crop_near_the_start_is_planned_from_byte_zero(self):
        obj, ep = self._check_remote("mp3", t0=1.0, t1=3.0)
        self.assertEqual(obj.reads[0][0], self.PREFIX)

    def test_several_crops_are_fetched_together(self):
        import numpy as np

        if "mp3" not in self.encoded:
            self.skipTest("no mp3 encoder")
        obj, ep, index = self._remote_episode("mp3")
        spans = [(8.0, 10.0), (21.3, 24.1), (33.0, 35.0)]
        ep.prefetch(spans)
        n = len(obj.reads)
        self.assertEqual(n, len(index.plan_spans(spans)))
        local = self._episode("mp3")
        local.set_seek_index(index)
        for t0, t1 in spans:
            self.assertTrue(np.array_equal(local.read_segment(t0, t1).numpy(), ep.read_segment(t0, t1).numpy()))
        self.assertEqual(len(obj.reads), n)                                     # nothing more was fetched

    def test_detached_episode_outlives_its_reader(self):
        import numpy as np

        from pupyarrow.file_reader import LocalFileReader
        from pupyarrow.reader import LazyBuffer
        from wsds.ws_audio import WSAudioEpisode

        if "mp3" not in self.encoded:
            self.skipTest("no mp3 encoder")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "blob")
            Path(path).write_bytes(b"\x00" * 100 + self.encoded["mp3"])
            reader = LocalFileReader(path)
            ep = WSAudioEpisode(LazyBuffer(reader, 100, len(self.encoded["mp3"])))
            want = ep.read_segment(21.3, 24.1).numpy()
            twin = ep.detach()
            reader.close()                                                      # what closing the shard does
            self.assertTrue(np.array_equal(twin.read_segment(21.3, 24.1).numpy(), want))

    test_failed_probe_reads_from_the_start = None


class SeekIndexBuildTest(SeekAccuracyTest):
    """The builder: index a real shard of the synthetic mp3/ogg/mp4 blobs, then WSDataset must
    attach the column automatically and seek correctly through it."""

    def test_build_and_use(self):
        import pyarrow.ipc as ipc

        from wsds.ws_seek_index_build import FLAG_PROBE_DONE, index_shard

        fmts = [f for f in ("mp3", "ogg", "mp4") if f in self.encoded]
        if not fmts:
            self.skipTest("no encoders")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            (root / "audio").mkdir(parents=True)
            with ws_sink.WSSink(str(root / "audio" / "s0.wsds"), compression=None) as sink:
                for f in fmts:
                    sink.write({"__key__": f"ep-{f}", "audio": self.encoded[f], "audio_type": f, "load_duration": self.DUR})
            out = root / "audio.wsds_seek_index" / "s0.wsds"
            st = index_shard(str(root / "audio" / "s0.wsds"), str(out), probe_share=1,   # probe every row
                            min_blob_bytes=0, resolution=16 * 1024)                    # 40 s clips are tiny
            self.assertEqual((st["rows"], st["indexed"], st["failed"]), (len(fmts), len(fmts), 0))
            self.assertEqual(st.get("probe_failed", 0), 0)
            t = ipc.open_file(str(out)).read_all()
            self.assertEqual(t["__key__"].to_pylist(), [f"ep-{f}" for f in fmts])
            for f, row in zip(fmts, t["audio.wsds_seek_index"].to_pylist()):
                self.assertGreater(row["audio_length"], 0)
                self.assertGreater(len(row["seek_pos"]), 1, f)
                self.assertTrue(row["flags"] & FLAG_PROBE_DONE, f)
                self.assertEqual(row["moov_size"] > 0, f == "mp4", f)
                self.assertGreater(row["header_bytes"], 0, f)
            _index(root)
            ds = wsds.WSDataset(root)
            self.assertIn("audio.wsds_seek_index", ds.fields)
            for f in fmts:
                smp = ds[f"ep-{f}"]
                ep = smp.get_audio()
                self.assertIsNotNone(ep._seek_index)                      # attached automatically
                full = self._episode(f).read_segment(0, None)
                sr = int(full.sample_rate)
                seg = ep.read_segment(21.3, 24.1).numpy()[0]
                want = full.numpy()[0][round(21.3 * sr):round(24.1 * sr)]
                self.assertLessEqual(abs(self._lag(want, seg, sr)), 1, f)

    def test_small_blob_gets_a_locator_only_row(self):
        """A blob under one cache block has nothing to seek within, but its row still names the
        byte range, so a reader can fetch it whole without the shard's Arrow metadata."""
        import pyarrow.ipc as ipc

        from wsds.ws_seek_index import SeekIndex
        from wsds.ws_seek_index_build import index_shard

        fmts = [f for f in ("mp3", "ogg", "mp4") if f in self.encoded and len(self.encoded[f]) < 128 * 1024]
        if not fmts:
            self.skipTest("no small encoded blobs")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            (root / "audio").mkdir(parents=True)
            shard = root / "audio" / "s0.wsds"
            with ws_sink.WSSink(str(shard), compression=None) as sink:
                for f in fmts:
                    sink.write({"__key__": f"ep-{f}", "audio": self.encoded[f], "audio_type": f, "load_duration": self.DUR})
            out = root / "audio.wsds_seek_index" / "s0.wsds"
            st = index_shard(str(shard), str(out))                     # default: tiny below one block
            self.assertEqual(st["tiny"], len(fmts))
            raw = shard.read_bytes()
            col = ipc.open_file(str(out)).read_all()["audio.wsds_seek_index"]
            for f, row in zip(fmts, col):
                self.assertEqual(len(row["seek_pos"].values), 0, f)
                self.assertIsNone(SeekIndex.from_struct(row), f)        # older readers: the row path
                off, n = SeekIndex.locate(row)
                self.assertEqual(raw[off:off + n], self.encoded[f], f)
            _index(root)
            ds = wsds.WSDataset(root)
            smp = ds[f"ep-{fmts[0]}"]
            self.assertEqual(smp._audio_locator(), SeekIndex.locate(col[0]))
            self.assertGreater(smp.get_audio().read_segment(0, None).numpy().shape[-1], 0)   # local shard: row path

    def test_a_wrong_audio_type_label_does_not_change_the_row(self):
        """The builder goes by the file's first bytes: an mp4 labelled mp3 (and an mp3 labelled m4a)
        gets the row its real container gets."""
        import pyarrow.ipc as ipc

        from wsds.ws_seek_index_build import index_shard

        if not {"mp3", "mp4"} <= set(self.encoded):
            self.skipTest("no encoders")
        rows, stats = {}, {}
        with tempfile.TemporaryDirectory() as tmp:
            for name, labels in (("right", {"mp4": "m4a", "mp3": "mp3"}), ("wrong", {"mp4": "mp3", "mp3": "m4a"})):
                shard = Path(tmp) / name / "audio" / "s0.wsds"
                shard.parent.mkdir(parents=True)
                with ws_sink.WSSink(str(shard), compression=None) as sink:
                    for f in ("mp4", "mp3"):
                        sink.write({"__key__": f"ep-{f}", "audio": self.encoded[f], "audio_type": labels[f], "load_duration": self.DUR})
                out = Path(tmp) / name / "idx.wsds"
                stats[name] = index_shard(str(shard), str(out), probe_share=1, min_blob_bytes=0, resolution=16 * 1024)
                rows[name] = ipc.open_file(str(out)).read_all()["audio.wsds_seek_index"].to_pylist()
        self.assertEqual((stats["wrong"].get("mp4"), stats["wrong"].get("scan")), (1, 1))
        self.assertEqual((stats["right"].get("mp4"), stats["right"].get("scan")), (1, 1))
        self.assertEqual(rows["wrong"], rows["right"])

    def test_moov_at_the_end_past_16_mb_is_still_indexed_as_mp4(self):
        """A moov far into the file is found by walking the boxes; the row points at it."""
        from wsds.ws_seek_index_build import build_index_for_mp4

        if "mp4" not in self.encoded:
            self.skipTest("no encoder")
        blob = self.encoded["mp4"]
        boxes, pos = [], 0
        while pos + 8 <= len(blob):
            size = int.from_bytes(blob[pos:pos + 4], "big")
            boxes.append((blob[pos + 4:pos + 8], pos, size))
            pos += size
        if boxes[-1][0] != b"moov":
            self.skipTest("encoder wrote the moov first")
        pad = 17 << 20                                           # a `free` box between the audio and the moov
        moov_at = boxes[-1][1]
        far = blob[:moov_at] + pad.to_bytes(4, "big") + b"free" + bytes(pad - 8) + blob[moov_at:]

        class Buf:
            offset, length = 0, len(far)

            def read_range(self, a, b):
                return far[a:b]

        row = build_index_for_mp4(Buf(), 0, len(far), 16 * 1024)
        self.assertIsNotNone(row)
        self.assertEqual((row["moov_offset"], row["moov_size"]), (moov_at + pad, boxes[-1][2]))
        self.assertGreater(len(row["seek_pos"]), 1)

    # the inherited accuracy tests are not re-run here
    test_mp3 = test_ogg_opus = test_mp4_aac = test_failed_probe_reads_from_the_start = None


class ArrColumnTest(unittest.TestCase):
    """".arr" columns: variable-length numpy arrays stored as native pyarrow lists."""

    def test_round_trip(self):
        import numpy as np
        import pyarrow as pa

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {"__key__": "a", "vad.arr": np.array([[0.0, 1.5], [2.0, 3.25]], dtype=np.float32), "ids.arr": np.array([1, 2, 3], dtype=np.int64)},
                {"__key__": "b", "vad.arr": np.zeros((0, 2), dtype=np.float32), "ids.arr": np.array([], dtype=np.int64)},
                {"__key__": "c", "vad.arr": np.array([[9.0, 9.5]], dtype=np.float32), "ids.arr": np.array([7], dtype=np.int64)},
            ]
            with ws_sink.WSSink(str(root / "seg" / "s0.wsds")) as sink:
                for r in rows:
                    sink.write(r)
            schema = pa.ipc.open_file(str(root / "seg" / "s0.wsds")).schema
            self.assertEqual(schema.field("vad.arr").type, pa.list_(pa.list_(pa.float32(), 2)))   # native, not a blob
            self.assertEqual(schema.field("ids.arr").type, pa.list_(pa.int64()))
            shard = ws_shard.WSShard(wsds.WSDataset(root, ignore_index=True), str(root / "seg" / "s0.wsds"))
            for i, r in enumerate(rows):
                for col in ("vad.arr", "ids.arr"):
                    got = shard.get_sample(col, i)
                    self.assertIsInstance(got, np.ndarray)
                    self.assertEqual(got.dtype, r[col].dtype, col)
                    self.assertEqual(got.shape, r[col].shape, col)
                    np.testing.assert_array_equal(got, r[col])


class TestSampleContains(unittest.TestCase):
    """`field in sample` / `sample.get(field)` when a column dir lacks the sample's shard."""

    def test_missing_column_shard(self):
        import os
        import tempfile

        import pyarrow as pa

        from wsds.utils import WSShardMissingError

        def write(path, cols):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            t = pa.table(cols).replace_schema_metadata({"batch_size": "2"})
            with pa.OSFile(path, "wb") as f, pa.RecordBatchFileWriter(f, t.schema) as w:
                w.write_table(t, max_chunksize=2)

        with tempfile.TemporaryDirectory() as d:
            for shard in ("a", "b"):
                write(f"{d}/meta/{shard}.wsds", {"__key__": [f"{shard}0", f"{shard}1"], "x": [1, 2]})
            write(f"{d}/extra/a.wsds", {"__key__": ["a0", "a1"], "y": ["p", "q"]})
            ds = wsds.WSDataset(d)
            a = next(iter(ds.iter_shard(("", "a"))))
            b = next(iter(ds.iter_shard(("", "b"))))
            self.assertIn("y", a)
            self.assertEqual(a.get("y"), "p")
            self.assertIn("x", b)
            self.assertNotIn("y", b)
            self.assertEqual(b.get("y", "default"), "default")
            self.assertNotIn("no_such_field", b)
            with self.assertRaises(WSShardMissingError):
                b["y"]

class _FakeCacheNode:
    """A stand-in for shardcache-server (research-infra): serves the mirrors under `root` with the
    same replies -- 206 when every block of the range is present, 409 when not, 404 without a mirror."""

    def __init__(self, root):
        import http.server
        import threading

        from wsds.shardcache import EXT, SLOT, read_layout

        node = self
        self.root, self.requests = root, []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _reply(self, status, body=b"", headers=()):
                self.send_response(status)
                for k, v in headers:
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                node.requests.append((self.path, self.headers.get("Range")))
                path = os.path.join(node.root, self.path.lstrip("/") + EXT)
                if not os.path.isfile(path):
                    return self._reply(404)
                fd = os.open(path, os.O_RDONLY)
                try:
                    size, _nblocks, bitmap = read_layout(fd)
                    first, last = self.headers["Range"][6:].split("-")
                    start, end = (max(0, size - int(last)), size - 1) if first == "" else (int(first), min(int(last), size - 1))
                    missing = [b for b in range(start // SLOT, end // SLOT + 1) if not bitmap[b]]
                    if missing:
                        return self._reply(409, headers=[("X-Shardcache-Missing", ",".join(map(str, missing)))])
                    self._reply(206, os.pread(fd, end - start + 1, start), [("Content-Range", f"bytes {start}-{end}/{size}")])
                finally:
                    os.close(fd)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class NodeShardCacheTest(unittest.TestCase):
    """Mirrors copied from the shared filesystem to a node drive and read back over HTTP."""

    NAME = "ds/part/audio/x.wsds"

    def setUp(self):
        import numpy as np

        from wsds import shardcache

        self._tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self._tmp.name, "shared")      # the shared filesystem
        self.drive = os.path.join(self._tmp.name, "node-a")     # node-a's cache drive
        os.makedirs(self.base)
        os.makedirs(self.drive)
        self.blob = np.random.default_rng(0).integers(0, 256, 5 * 128 * 1024 + 12345, dtype=np.uint8).tobytes()
        self.obj = _FakeObject(self.blob)
        self.node = _FakeCacheNode(self.drive)
        self.ring = self._ring()
        shardcache._down.clear()

    def tearDown(self):
        self.node.stop()
        self._tmp.cleanup()

    def _ring(self, **node_extra):
        from wsds.shardcache import Ring

        return Ring({"base": self.base, "port": self.node.port,
                     "nodes": [{"host": "node-a", "addr": "127.0.0.1", **node_extra}]})

    def _shared(self):
        """The reader used before the shard cache: a mirror on the shared filesystem over 'S3'."""
        from pupyarrow.file_reader import CachedFileReader

        return CachedFileReader(self.obj.reader, lambda: len(self.blob), self.base, self.NAME)

    def _warm(self, *blocks):
        """Cache some blocks in the shared mirror, as a training job would have."""
        from pupyarrow.block_cache import SLOT, drain_writes

        r = self._shared()
        for b in blocks:
            r.read(b * SLOT, 10)
        drain_writes()
        r.close()
        self.obj.reads.clear()

    def _populate(self, ring=None, **kw):
        from wsds.shardcache import populate, scan

        return populate(ring or self.ring, scan([self.base]), "node-a", self.drive, log=lambda *a: None, **kw)

    def _reader(self, built=None):
        from wsds.shardcache import ShardCacheReader

        def fallback():
            if built is not None:
                built.append(1)
            return self._shared()

        return ShardCacheReader(self.ring, self.NAME, fallback)

    def test_cached_blocks_come_from_the_node_and_the_rest_falls_back(self):
        from pupyarrow.block_cache import SLOT

        self._warm(0, 1, 5)                                   # block 5 is the short last block
        tot = self._populate()
        self.assertEqual((tot["mine"], tot["blocks"], tot["failed"]), (1, 3, 0))
        built = []
        r = self._reader(built)
        self.assertEqual(r.read(SLOT - 50, 100), self.blob[SLOT - 50 : SLOT + 50])   # spans blocks 0..1
        self.assertEqual(r.read_end(-6, 6), self.blob[-6:])
        self.assertEqual((built, self.obj.reads), ([], []))   # no fallback reader, no 'S3' read
        self.assertEqual(r.read(3 * SLOT, 10), self.blob[3 * SLOT : 3 * SLOT + 10])  # not cached anywhere
        self.assertEqual(built, [1])
        self.assertEqual(len(self.obj.reads), 1)
        self.assertEqual((r.node_reads, r.fallback_reads), (2, 1))
        r.close()

    def test_rerunning_populate_tops_the_node_copy_up(self):
        from pupyarrow.block_cache import SLOT, drain_writes

        self._warm(0)
        self._populate()
        r = self._reader()
        r.read(2 * SLOT, 10)                                  # a miss: fetched by the shared mirror, persisted there
        drain_writes()
        r.close()
        tot = self._populate()
        self.assertEqual((tot["copied"], tot["blocks"]), (1, 1))   # only the new block travels
        built = []
        r = self._reader(built)
        self.assertEqual(r.read(2 * SLOT + 5, 20), self.blob[2 * SLOT + 5 : 2 * SLOT + 25])
        self.assertEqual(built, [])
        self.assertEqual(self._populate()["blocks"], 0)       # nothing left to do
        r.close()

    def test_a_dead_node_costs_one_attempt_then_reads_fall_back(self):
        from wsds import shardcache
        from pupyarrow.block_cache import SLOT

        self._warm(0)
        self._populate()
        self.node.stop()
        r = self._reader()
        self.assertEqual(r.read(0, 10), self.blob[:10])
        self.assertIn(("127.0.0.1", self.ring.port), shardcache._down)   # left alone for DOWN_SECONDS
        errors = shardcache.STATS["errors"]
        self.assertEqual(r.read(SLOT, 10), self.blob[SLOT : SLOT + 10])
        self.assertEqual(shardcache.STATS["errors"], errors)  # the second read did not try the node
        r.close()
        self.node = _FakeCacheNode(self.drive)                # for tearDown

    def test_consume_deletes_the_source_only_where_the_ring_allows(self):
        from wsds.shardcache import EXT

        src = os.path.join(self.base, self.NAME + EXT)
        self._warm(0, 1)
        self._populate(ring=self._ring(keep_source=True), consume=True)
        self.assertTrue(os.path.exists(src))                  # an untrusted node keeps its shared copy
        self.assertEqual(self._populate(consume=True)["consumed"], 1)
        self.assertFalse(os.path.exists(src))
        r = self._reader()
        self.assertEqual(r.read(10, 10), self.blob[10:20])    # still served by the node
        self.assertEqual(self.obj.reads, [])
        r.close()

    def test_mirrors_owned_by_other_nodes_are_left_alone(self):
        from wsds.shardcache import Ring

        self._warm(0)
        ring = Ring({"base": self.base, "nodes": [{"host": "node-a"}, {"host": "node-b"}]})
        owner = ring.nodes_for(self.NAME)[0]["host"]
        other = "node-b" if owner == "node-a" else "node-a"
        from wsds.shardcache import populate, scan

        tot = populate(ring, scan([self.base]), other, self.drive, log=lambda *a: None)
        self.assertEqual((tot["seen"], tot["mine"], tot["blocks"]), (1, 0, 0))
        self.assertEqual(os.listdir(self.drive), [])

    def test_a_shard_reached_through_a_symlink_has_one_name(self):
        os.makedirs(os.path.join(self.base, "ds/part/audio"))
        os.makedirs(os.path.join(self.base, "other"))
        os.symlink(os.path.join(self.base, "ds/part"), os.path.join(self.base, "other/part"))
        self.assertEqual(self.ring.name_for(os.path.join(self.base, "other/part/audio/x.wsds.sparse")), self.NAME)
        self.assertEqual(self.ring.name_for(os.path.join(self.base, "ds/part/audio/x.wsds")), self.NAME)

    def test_async_reads_use_the_node_then_the_fallback(self):
        import asyncio

        from pupyarrow.block_cache import SLOT

        self._warm(0, 1)
        self._populate()
        built = []
        r = self._reader(built)

        async def go():
            return await asyncio.gather(r.async_read(100, 50), r.async_read(SLOT + 1, 50), r.async_read(4 * SLOT, 50))

        a, b, c = asyncio.run(go())
        self.assertEqual((a, b), (self.blob[100:150], self.blob[SLOT + 1 : SLOT + 51]))
        self.assertEqual(c, self.blob[4 * SLOT : 4 * SLOT + 50])
        self.assertEqual(built, [1])                          # built once, for the uncached block only
        r.close()

    def test_wrap_is_inert_without_a_ring(self):
        from unittest import mock

        from wsds import shardcache

        sentinel = object()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(shardcache.ENV, None)
            self.assertIs(shardcache.wrap(os.path.join(self.base, self.NAME), lambda: sentinel), sentinel)
        bad = os.path.join(self._tmp.name, "missing.json")
        with mock.patch.dict(os.environ, {shardcache.ENV: bad}):
            self.assertIs(shardcache.wrap(os.path.join(self.base, self.NAME), lambda: sentinel), sentinel)
        ring_path = os.path.join(self._tmp.name, "ring.json")
        with open(ring_path, "w") as f:
            json.dump(self.ring.cfg, f)
        with mock.patch.dict(os.environ, {shardcache.ENV: ring_path}):
            r = shardcache.wrap(os.path.join(self.base, self.NAME), lambda: sentinel)
            self.assertIsInstance(r, shardcache.ShardCacheReader)
            self.assertIs(shardcache.wrap("/somewhere/else/x.wsds", lambda: sentinel), sentinel)


def load_tests(loader, tests, ignore):
    tests.addTests(loader.loadTestsFromTestCase(TestSampleContains))
    tests.addTests(doctest.DocTestSuite(wsds))
    tests.addTests(doctest.DocTestSuite(ws_dataset))
    tests.addTests(doctest.DocTestSuite(ws_filter, optionflags=doctest.ELLIPSIS))
    tests.addTests(doctest.DocTestSuite(ws_shard))
    tests.addTests(doctest.DocTestSuite(ws_sink))
    tests.addTests(doctest.DocTestSuite(ws_audio))
    tests.addTests(doctest.DocTestSuite(audio_codec))
    tests.addTests(doctest.DocTestSuite(shardcache))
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


class SampleClockResampledReadTest(unittest.TestCase):
    """A resampled reader reports a chunk's pts on the output rate's grid: a few tens of microseconds
    short of the packet's own pts must not credit the chunk to the previous packet (which made
    sample-clock reads exactly one frame late at 16 kHz: 21-46 ms on 0.5% of m4a reads, 2026-12-22)."""

    def _read(self, short_by, out_sr):
        import types

        import torch

        from wsds.audio_codec import AudioDecoder
        from wsds.ws_seek_index import SampleClock

        sr = 44100
        clk = SampleClock(counts=[5000], deltas=[1024], timescale=sr, media_time=0, frame=1024, first=1024, p0=0)

        class Chunk:
            def __init__(self, x, pts):
                self._elem, self.pts, self.shape = x, pts, x.shape

        class Reader:
            def seek(self, t, mode):
                self.k = clk.packet_of_pts(t)
                self.sent = False

            def fill_buffer(self):
                return 1 if self.sent else 0

            def pop_chunks(self):
                if self.sent:
                    return (None,)
                self.sent = True
                start = clk.true_samples(self.k) / sr          # the chunk really starts at packet k
                n = out_sr * 3
                x = (start + torch.arange(n, dtype=torch.float64) / out_sr).reshape(n, 1)   # value = its own time
                return (Chunk(x, float(clk.pres[self.k]) - short_by),)

        dec = AudioDecoder.__new__(AudioDecoder)
        dec.reader, dec.metadata, dec.sample_rate, dec._sample_clock = Reader(), types.SimpleNamespace(sample_rate=sr, codec="aac"), out_sr, clk
        return float(dec._read_on_sample_clock(10.0, 10.5, 0.25)[0, 0])

    def test_resampled_pts_just_short_of_the_packet_lands_on_that_packet(self):
        for short_by in (0.6e-6, 27e-6):
            self.assertAlmostEqual(self._read(short_by, 16000), 10.0, delta=1e-3)
            self.assertAlmostEqual(self._read(short_by, 24000), 10.0, delta=1e-3)

    def test_native_rate_read_is_unchanged(self):
        self.assertAlmostEqual(self._read(0.0, 44100), 10.0, delta=1e-3)


class WebmOpusStartTest(unittest.TestCase):
    """Opus in webm against the signal that was encoded, not against the reader's own decode from the
    start: that decode was itself 20.5 ms early (the stream's first packet has a negative pts, so the
    rewind to 0 lands on the second one), which made every crop starting before 5 s early and hid it
    from tests that compare a seek with a read from the start (2026-12-24). After a seek the chunk is
    stamped up to 1 ms late on webm's millisecond timestamps; snapping to the Opus packet grid makes
    both kinds of read exact."""

    SR = 48000

    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch

        from wsds.audio_codec import encode_audio

        t = np.arange(int(cls.SR * 30.0)) / cls.SR
        cls.sig = 0.5 * np.sin(2 * np.pi * (200 + 30 * t) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.1 * t))
        x = torch.tensor(cls.sig, dtype=torch.float32)[None]
        x.sample_rate = cls.SR
        try:
            cls.blob = encode_audio(x, format="webm")
        except Exception:
            cls.blob = None

    def _episode(self):
        import io

        from wsds.ws_audio import WSAudioEpisode

        return WSAudioEpisode(io.BytesIO(self.blob))

    def _off_ms(self, t, episode=None):
        import numpy as np

        seg = (episode or self._episode()).read_segment(t, t + 2).numpy().astype(np.float64).mean(0)
        self.assertEqual(len(seg), 2 * self.SR)
        lead = self.SR // 10  # match on the crop past its first 100 ms: a crop at 0 may begin with silence
        a0 = max(0, int((t - 0.1) * self.SR))
        w = self.sig[a0 : a0 + len(seg) + int(0.2 * self.SR)]
        k = int(np.argmax(np.correlate(w, seg[lead:], "valid"))) - lead
        return 1000.0 * ((a0 + k) / self.SR - t)

    def test_crops_before_and_after_5_s_start_where_asked(self):
        if self.blob is None:
            self.skipTest("no webm/opus encoder in this build")
        for t in (1.0, 3.0, 4.9, 5.0, 12.34, 20.0):  # below 5 s the reader decodes from the start
            self.assertAlmostEqual(self._off_ms(t), 0.0, delta=0.1, msg=f"t={t}")

    def test_one_decoder_read_in_any_order_stays_exact(self):
        # The decoder drops the pre-skip only on its very first decode, and only a decoder that has
        # not been used can still reach the stream's first packet: the answer must not depend on it.
        if self.blob is None:
            self.skipTest("no webm/opus encoder in this build")
        for order in ((12.34, 20.0, 1.0, 5.0, 0.0, 12.34), (0.0, 12.34, 1.0, 0.0), (1.0, 0.0, 7.7), (5.0, 4.9, 0.0)):
            ep = self._episode()
            for t in order:
                self.assertAlmostEqual(self._off_ms(t, ep), 0.0, delta=0.1, msg=f"order={order} t={t}")

    def test_a_fresh_read_from_0_has_the_first_packet(self):
        import numpy as np

        if self.blob is None:
            self.skipTest("no webm/opus encoder in this build")
        seg = self._episode().read_segment(0, 0.02).numpy()
        self.assertGreater(float(np.abs(seg).max()), 0.01)  # audio, not the silence a rewound decoder has to give


class TrickyAudioRunnerTest(unittest.TestCase):
    """regression/run_tricky_audio.py reads real files on a compute node; here only its parts that need
    no data: the manifest parses into work items and `locate` reports a known shift."""

    @classmethod
    def setUpClass(cls):
        import importlib.util

        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "regression")
        spec = importlib.util.spec_from_file_location("run_tricky_audio", os.path.join(here, "run_tricky_audio.py"))
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)
        with open(os.path.join(here, "tricky_audio.json")) as f:
            cls.manifest = json.load(f)

    def test_every_manifest_entry_becomes_a_work_item(self):
        items = self.mod.items_from(self.manifest, {"cases", "unexplained", "mp4", "labels"})
        self.assertGreaterEqual(len(items), 300)
        for it in items:
            self.assertTrue(it["key"] and it["times"] and it["expect"], it)

    def test_locate_reports_a_late_read_and_an_exact_one(self):
        import numpy as np

        sr = 16000
        rng = np.random.default_rng(0)
        ref = rng.standard_normal(sr * 20) * np.linspace(0.1, 3.0, sr * 20)  # loudness rises: raw correlation would drift
        self.assertEqual(self.mod.locate(ref, ref[5 * sr : 7 * sr], 5.0, sr)["off_ms"], 0.0)
        self.assertEqual(self.mod.locate(ref, ref[5 * sr + 368 : 7 * sr + 368], 5.0, sr)["off_ms"], 23.0)

    def test_locate_calls_repeating_content_exact_and_silence_silent(self):
        import numpy as np

        sr = 16000
        tone = np.sin(np.arange(sr * 20) * 2 * np.pi * 100 / sr)
        self.assertEqual(self.mod.locate(tone, tone[5 * sr : 7 * sr], 5.0, sr)["off_ms"], 0.0)
        self.assertTrue(self.mod.locate(tone, np.zeros(2 * sr), 5.0, sr)["silent"])


if __name__ == "__main__":
    unittest.main()
