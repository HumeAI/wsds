"""End-to-end tests: what people do with wsds, on a dataset this module builds from synthetic audio.

Each class is one use case (see e2e_fixture.py for the dataset). The tests use the public API only,
so they should survive any rewrite of the internals.
"""

import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

import e2e_fixture
import wsds
from wsds import WSDataset, WSSink
from wsds.utils import WSShardMissingError

FX = None
_TMP = None
SR = e2e_fixture.SR


def setUpModule():
    global FX, _TMP
    _TMP = tempfile.TemporaryDirectory()
    FX = e2e_fixture.build(Path(_TMP.name) / "fx")
    FX["root"] = Path(_TMP.name)


def tearDownModule():
    _TMP.cleanup()


def reference(key, t0=0.0, t1=None):
    """The crop [t0, t1) of an episode as a decode of the whole file from its start gives it."""
    from wsds.ws_audio import WSAudioEpisode

    ep = FX["episodes"][key]
    if "decoded" not in ep:
        ep["decoded"] = WSAudioEpisode(io.BytesIO(ep["bytes"])).read_segment(0, None, sample_rate=SR).numpy()
    full = ep["decoded"]
    return full[:, round(t0 * SR): None if t1 is None else round(t1 * SR)]


# Opus in a webm/matroska container: a crop that seeks lands 21 ms (1008 samples at 48 kHz) away
# from where a decode from the start puts the same audio. Opus in ogg is exact. Pinned by
# CutAudio.test_webm_crop_is_sample_accurate; elsewhere webm is only checked loosely.
INEXACT_SEEK = {"webm"}


def assert_same_audio(test, want, got, what="", codec=None):
    """Same length, aligned within one sample, same content (lossy codecs: not bit-identical)."""
    test.assertEqual(want.shape, got.shape, what)
    if codec in INEXACT_SEEK:
        return
    a, b = want[0] - want[0].mean(), got[0] - got[0].mean()
    n = len(a)
    c = np.fft.irfft(np.fft.rfft(a, 2 * n) * np.conj(np.fft.rfft(b, 2 * n)))
    k = int(np.argmax(c))
    lag = k if k <= n else k - 2 * n
    test.assertLessEqual(abs(lag), 1, f"{what}: crop is {lag} samples off")
    test.assertLess(float(np.abs(want - got).max()), 0.05, f"{what}: content differs")


def copy_fixture(dst):
    shutil.copytree(FX["source"], Path(dst) / "source")
    shutil.copytree(FX["segments"], Path(dst) / "segments")
    return Path(dst) / "source", Path(dst) / "segments"


class BuildDataset(unittest.TestCase):
    """D. Build a dataset from raw audio: source shards, index, VAD column, segmented dataset."""

    def test_source_dataset_has_one_sample_per_episode(self):
        ds = WSDataset(FX["source"])
        self.assertEqual(len(ds), len(FX["episodes"]))
        self.assertEqual(sorted(s["__key__"] for sh in ds.get_shard_list() for s in ds.iter_shard(sh)), sorted(FX["episodes"]))
        self.assertLessEqual({"audio", "audio_type", "title", "load_duration", "vad.npy"}, set(ds.fields))

    def test_segmented_dataset_has_one_sample_per_vad_segment(self):
        ds = WSDataset(FX["segments"])
        self.assertEqual(len(ds), sum(len(e["vad"]) for e in FX["episodes"].values()))
        keys = [ds[i]["__key__"] for i in range(len(ds))]
        self.assertEqual(sorted(keys), sorted(f"{k}_{n:03d}" for k, e in FX["episodes"].items() for n in range(len(e["vad"]))))

    def test_an_episodes_segments_are_contiguous_and_in_time_order(self):
        ds = WSDataset(FX["segments"])
        rows = [(ds[i]["__key__"].rsplit("_", 1), ds[i]["tstart"]) for i in range(len(ds))]
        seen = []
        for (ep, n), tstart in rows:
            if not seen or seen[-1] != ep:
                self.assertNotIn(ep, seen, "an episode's segments are split up")
                seen.append(ep)
                self.assertEqual(int(n), 0)
                last = -1.0
            self.assertGreater(tstart, last)
            last = tstart

    def test_row_i_matches_across_column_dirs(self):
        import pyarrow.ipc as ipc

        for root, dirs in ((FX["source"], ("audio", "info", "vad")), (FX["segments"], ("segment_metadata", "transcription"))):
            for shard in sorted(p.name for p in (root / dirs[0]).glob("*.wsds")):
                keys = [ipc.open_file(str(root / d / shard)).read_all()["__key__"].to_pylist() for d in dirs]
                for other in keys[1:]:
                    self.assertEqual(keys[0], other, shard)


class FetchByKey(unittest.TestCase):
    """E. Fetch a known item by key."""

    def setUp(self):
        self.ds = WSDataset(FX["segments"])

    def test_key_and_integer_access_agree(self):
        for i in range(len(self.ds)):
            s = self.ds[i]
            t = self.ds[s["__key__"]]
            self.assertEqual((t["__key__"], t["text"], t["tstart"]), (s["__key__"], s["text"], s["tstart"]))

    def test_first_segment_of_an_episode(self):
        key = next(k for k, e in FX["episodes"].items() if len(e["vad"]))
        s = self.ds[key + "_000"]
        self.assertEqual(s["text"], f"episode {FX['episodes'][key]['index']} segment 0")
        self.assertAlmostEqual(s["tstart"], float(FX["episodes"][key]["vad"][0, 0]), places=5)

    def test_source_fields_of_a_segment(self):
        for key, e in FX["episodes"].items():
            if len(e["vad"]):
                s = self.ds[f"{key}_{len(e['vad']) - 1:03d}"]
                self.assertEqual(s["source.title"], f"Episode {e['index']}")
                self.assertEqual(s["source.audio_type"], e["codec"])

    def test_unknown_episode_gives_none(self):
        self.assertIsNone(self.ds["no such episode_000"])

    @unittest.expectedFailure   # today this returns the first segment of the NEXT episode
    def test_segment_past_the_end_of_an_episode_gives_none(self):
        key = next(k for k, e in FX["episodes"].items() if len(e["vad"]))
        n = len(FX["episodes"][key]["vad"])
        s = self.ds[f"{key}_{n:03d}"]
        self.assertTrue(s is None or s["__key__"] == f"{key}_{n:03d}", f"asked for {key}_{n:03d}, got {s and s['__key__']}")

    def test_dict_semantics(self):
        s = self.ds[0]
        self.assertIn("text", s)
        self.assertNotIn("no_such_field", s)
        self.assertEqual(s.get("no_such_field", 7), 7)
        self.assertLessEqual({"__key__", "text", "tstart", "tend", "speaker", "audio"}, set(s.keys()))
        with self.assertRaises(KeyError):
            s["no_such_field"]


class CutAudio(unittest.TestCase):
    """F. Cut audio out of an episode: a crop equals the same span of a full decode, per codec."""

    def test_crop_of_every_episode(self):
        ds = WSDataset(FX["source"])
        for key, e in FX["episodes"].items():
            ep = ds[key].get_audio()
            for t0, t1 in ((1.0, 3.5), (e["seconds"] / 2, e["seconds"] / 2 + 2.25), (e["seconds"] - 3.0, e["seconds"] - 0.5)):
                got = ep.read_segment(t0, t1, sample_rate=SR).numpy()
                assert_same_audio(self, reference(key, t0, t1), got, f"{e['codec']} {key} [{t0}, {t1})", e["codec"])

    def test_a_crop_does_not_depend_on_what_was_read_before(self):
        """One episode object serves all of an episode's segments, in whatever order a loader
        asks for them."""
        import itertools

        ds = WSDataset(FX["source"])
        for key, e in FX["episodes"].items():
            spans = [(float(a), float(b)) for a, b in e["vad"]][:3]
            for order in itertools.permutations(range(len(spans))):
                ep = ds[key].get_audio()
                for i in order:
                    got = ep.read_segment(*spans[i], sample_rate=SR).numpy()
                    assert_same_audio(self, reference(key, *spans[i]), got, f"{e['codec']} {key} span {i} in order {order}", e["codec"])

    @unittest.expectedFailure
    def test_webm_crop_is_sample_accurate(self):
        ds = WSDataset(FX["source"])
        key = next(k for k, e in FX["episodes"].items() if e["codec"] == "webm")
        got = ds[key].get_audio().read_segment(12.0, 14.0, sample_rate=SR).numpy()
        assert_same_audio(self, reference(key, 12.0, 14.0), got, key)

    def test_whole_episode_and_metadata(self):
        ds = WSDataset(FX["source"])
        codecs = set()
        for key, e in FX["episodes"].items():
            ep = ds[key].get_audio()
            x = ep.load(sample_rate=SR)
            self.assertEqual(x.sample_rate, SR)
            self.assertEqual(x.shape[0], 1)
            self.assertAlmostEqual(x.shape[1] / SR, e["seconds"], delta=0.2)
            codecs.add(ep.metadata.codec)
        self.assertEqual(codecs, {"mp3", "opus", "aac"})                  # ogg and webm both hold opus

    def test_raw_bytes_round_trip(self):
        ds = WSDataset(FX["source"])
        for key, e in FX["episodes"].items():
            self.assertEqual(bytes(ds[key].get_audio().unwrap()), e["bytes"])

    def test_segment_audio(self):
        ds = WSDataset(FX["segments"])
        for i in range(len(ds)):
            s = ds[i]
            seg = s["audio"]
            ep_key = s["__key__"].rsplit("_", 1)[0]
            self.assertAlmostEqual(seg.tstart, s["tstart"], places=5)
            got = seg.load(SR).numpy()
            self.assertEqual(got.shape[1], round(float(seg.tend) * SR) - round(float(seg.tstart) * SR))
            assert_same_audio(self, reference(ep_key, float(seg.tstart), float(seg.tend)), got, s["__key__"],
                              FX["episodes"][ep_key]["codec"])


class _SegmentAudio:
    """What a training Dataset looks like: opens the dataset lazily, once per worker."""

    def __init__(self, root, n):
        self.root, self.n, self.ds = str(root), n, None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.ds is None:
            self.ds = WSDataset(self.root)
        s = self.ds[i]
        return s["__key__"], s["text"], s["audio"].load(SR)[0]


class TrainOnSegments(unittest.TestCase):
    """A. Train on speech segments: DataLoader workers, random and sequential reads."""

    def test_dataloader_workers_return_the_right_audio(self):
        import torch.utils.data as tud

        n = len(WSDataset(FX["segments"]))
        seen = set()
        for key, text, audio in tud.DataLoader(_SegmentAudio(FX["segments"], n), batch_size=None, num_workers=2, shuffle=True):
            ep_key, seg = key.rsplit("_", 1)
            t0, t1 = FX["episodes"][ep_key]["vad"][int(seg)]
            self.assertEqual(text, f"episode {FX['episodes'][ep_key]['index']} segment {int(seg)}")
            assert_same_audio(self, reference(ep_key, float(t0), float(t1)), audio.numpy()[None], key,
                              FX["episodes"][ep_key]["codec"])
            seen.add(key)
        self.assertEqual(len(seen), n)

    def test_seeded_random_samples_reproduce(self):
        a = [s["__key__"] for s in WSDataset(FX["segments"], rng=42).random_samples(12)]
        b = [s["__key__"] for s in WSDataset(FX["segments"], rng=42).random_samples(12)]
        c = [s["__key__"] for s in WSDataset(FX["segments"], rng=43).random_samples(12)]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_sequential_run_stays_in_one_shard(self):
        ds = WSDataset(FX["segments"])
        first = ds[0]
        run = [s["__key__"] for s in ds.sequential_from(first)]
        in_shard = [s["__key__"] for s in ds.iter_shard(first.shard_ref)]
        self.assertEqual(run, in_shard)
        self.assertEqual(len(list(ds.sequential_from(first, 3))), 3)

    def test_iterating_all_shards_visits_every_sample_once(self):
        ds = WSDataset(FX["segments"])
        keys = [s["__key__"] for shard in ds.get_shard_list() for s in ds.iter_shard(shard)]
        self.assertEqual(len(keys), len(ds))
        self.assertEqual(len(set(keys)), len(ds))

    def test_one_dataset_per_thread(self):
        errors, out = [], {}

        def work(t):
            try:
                ds = WSDataset(FX["segments"])
                out[t] = [ds[i]["text"] for i in range(len(ds))]
            except Exception as e:   # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=work, args=(t,)) for t in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(errors, [])
        self.assertTrue(all(out[t] == out[0] for t in out))


class SelectSubset(unittest.TestCase):
    """B. Pick a subset by metadata, then fetch it."""

    def setUp(self):
        self.ds = WSDataset(FX["segments"])
        self.rows = [(self.ds[i]["__key__"], self.ds[i]["tstart"], self.ds[i]["tend"], self.ds[i]["speaker"]) for i in range(len(self.ds))]

    def test_sql_select_rows_are_in_dataset_order(self):
        df = self.ds.sql_select("__key__", "tend - tstart AS dur", "speaker", shard_subsample=1)
        self.assertEqual(df["__key__"].to_list(), [r[0] for r in self.rows])
        for (key, t0, t1, spk), dur, s in zip(self.rows, df["dur"], df["speaker"]):
            self.assertAlmostEqual(dur, t1 - t0, places=5)
            self.assertEqual(s, spk)

    def test_sql_filter_returns_the_matching_keys(self):
        keys = self.ds.sql_filter("tend - tstart > 2 AND speaker = 'spk0'", shard_subsample=1)
        self.assertEqual(sorted(keys), sorted(k for k, t0, t1, spk in self.rows if t1 - t0 > 2 and spk == "spk0"))

    def test_filtered_iteration_yields_only_matches(self):
        got = [s["__key__"] for s in self.ds.filtered("speaker = 'spk1'", shuffle=False, shard_subsample=1)]
        self.assertEqual(got, [k for k, _, _, spk in self.rows if spk == "spk1"])

    def test_a_saved_filter_comes_back_in_a_new_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, segments = copy_fixture(tmp)
            ds = WSDataset(segments)
            mask = ds.sql_select("tend - tstart > 2 AS long", shard_subsample=1)["long"].to_numpy()
            ds.save_filter("long", mask)
            ds2 = WSDataset(segments)
            self.assertIn("long", ds2.available_filters())
            loaded = ds2.load_filter("long")
            self.assertEqual(list(loaded), list(mask))
            for i in range(len(ds2)):
                self.assertEqual(bool(ds2[i]["long"]), bool(mask[i]))


class AddColumn(unittest.TestCase):
    """C. Add a column shard by shard."""

    def test_new_column_dir_is_readable_by_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, segments = copy_fixture(tmp)
            ds = WSDataset(segments)
            (segments / "stats").mkdir()
            for shard in ds.get_shard_list():
                with WSSink(str(segments / "stats" / f"{shard[1]}.wsds")) as sink:
                    for s in ds.iter_shard(shard):
                        sink.write({"__key__": s["__key__"], "n_chars": len(s["text"]), "emb.npy": np.full(4, len(s["text"]), np.float32)})
            ds2 = WSDataset(segments)
            self.assertIn("n_chars", ds2.fields)
            for i in range(len(ds2)):
                s = ds2[i]
                self.assertEqual(s["n_chars"], len(s["text"]))
                self.assertEqual(s["emb.npy"].tolist(), [float(len(s["text"]))] * 4)
            self.assertEqual(ds2[ds[3]["__key__"]]["n_chars"], len(ds[3]["text"]))

    def test_a_writer_killed_mid_shard_leaves_no_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, segments = copy_fixture(tmp)
            shard = WSDataset(segments).get_shard_list()[0]
            out = segments / "stats" / f"{shard[1]}.wsds"
            out.parent.mkdir()
            code = (
                "import os, sys, wsds\n"
                "ds = wsds.WSDataset(sys.argv[1])\n"
                "sink = wsds.WSSink(sys.argv[2]).__enter__()\n"
                "for s in ds.iter_shard(ds.get_shard_list()[0]):\n"
                "    sink.write({'__key__': s['__key__'], 'n_chars': 1})\n"
                "    os._exit(1)\n"
            )
            r = subprocess.run([sys.executable, "-c", code, str(segments), str(out)], cwd=os.path.dirname(__file__) or ".")
            self.assertEqual(r.returncode, 1)
            self.assertFalse(out.exists())
            ds = WSDataset(segments)
            s = next(iter(ds.iter_shard(shard)))
            self.assertNotIn("n_chars", s)
            self.assertEqual(s.get("n_chars", "absent"), "absent")
            with self.assertRaises((WSShardMissingError, KeyError)):
                s["n_chars"]


class _FakeS3(threading.Thread):
    """A tiny S3: GET with Range and HEAD for objects kept in memory, counting the requests."""

    def __init__(self, objects):
        import http.server

        super().__init__(daemon=True)
        fake = self
        self.objects, self.requests = objects, []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _object(self):
                return fake.objects.get(self.path.split("?")[0].lstrip("/"))

            def do_HEAD(self):
                data = self._object()
                self.send_response(200 if data is not None else 404)
                self.send_header("Content-Length", str(len(data or b"")))
                self.end_headers()

            def do_GET(self):
                data = self._object()
                rng = self.headers.get("Range")
                fake.requests.append((self.path, rng))
                if data is None:
                    body = b"<Error><Code>NoSuchKey</Code><Message>no</Message></Error>"
                    self.send_response(404)
                    self.send_header("Content-Type", "application/xml")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                a, b = rng.split("=")[1].split("-")
                if a == "":
                    start, end = max(0, len(data) - int(b)), len(data) - 1
                else:
                    start, end = int(a), min(int(b), len(data) - 1)
                body = data[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def run(self):
        self.httpd.serve_forever()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class RemoteAudio(unittest.TestCase):
    """G. Read audio that lives in object storage: same bytes as local, few requests, cached."""

    @classmethod
    def setUpClass(cls):
        from wsds.ws_seek_index_build import index_shard

        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls._tmp.name)
        objects = {}
        for shard in sorted((FX["source"] / "audio").glob("*.wsds")):
            objects[f"bucket/data/audio/{shard.name}"] = shard.read_bytes()
        cls.s3 = _FakeS3(objects)
        cls.s3.start()
        cls.index_dir = cls.base / "seek_index"
        for shard in sorted((FX["source"] / "audio").glob("*.wsds")):
            index_shard(str(shard), str(cls.index_dir / shard.name), probe_share=1, min_blob_bytes=0, resolution=16 * 1024)

    @classmethod
    def tearDownClass(cls):
        cls.s3.stop()
        cls._tmp.cleanup()

    def _dataset(self, name, cache, seek_index=True):
        """The source dataset with its audio column behind the fake S3 instead of on disk."""
        root = self.base / name
        if not root.exists():
            for d in ("info", "vad"):
                shutil.copytree(FX["source"] / d, root / d)
            if seek_index:
                shutil.copytree(self.index_dir, root / "audio.wsds_seek_index")
            shutil.copy(FX["source"] / "index.sqlite3", root / "index.sqlite3")
            (root / "audio.wsds-link").write_text(json.dumps({
                "loader": ["wsds.ws_s3_shard", "WSS3Shard"], "bucket": "bucket", "prefix": "data", "subdir": "audio",
                "columns": ["audio", "audio_type"], "endpoint_url": self.s3.url, "region_name": "us-east-1",
                "aws_access_key_id": "test", "aws_secret_access_key": "test", "cache": cache}))
        return WSDataset(root)

    def test_bytes_and_crops_equal_the_local_dataset(self):
        ds = self._dataset("plain", cache=False)
        for key, e in FX["episodes"].items():
            s = ds[key]
            self.assertEqual(s["audio_type"], e["codec"])
            ep = s.get_audio()
            t0, t1 = e["seconds"] / 2, e["seconds"] / 2 + 2.0
            assert_same_audio(self, reference(key, t0, t1), ep.read_segment(t0, t1, sample_rate=SR).numpy(), key, e["codec"])
            self.assertEqual(bytes(ds[key].get_audio().unwrap()), e["bytes"])

    def test_a_crop_with_a_seek_index_fetches_a_fraction_of_the_episode(self):
        """A twenty-minute episode: a two-second crop costs one round of requests and a small part
        of the file, and is the same audio as a local decode."""
        from wsds.audio_codec import encode_audio
        from wsds.ws_audio import WSAudioEpisode
        from wsds.ws_seek_index_build import index_shard

        root = self.base / "long"
        blob = encode_audio(e2e_fixture.episode_signal(1, 1200.0), format="mp3")
        for d in ("staging", "info", "audio.wsds_seek_index"):
            (root / d).mkdir(parents=True)
        with WSSink(str(root / "staging" / "s0.wsds"), compression=None) as sink:
            sink.write({"__key__": "long", "audio": blob, "audio_type": "mp3"})
        with WSSink(str(root / "info" / "s0.wsds")) as sink:
            sink.write({"__key__": "long", "load_duration": 1200.0})
        index_shard(str(root / "staging" / "s0.wsds"), str(root / "audio.wsds_seek_index" / "s0.wsds"), probe_share=1)
        self.s3.objects["bucket/long/audio/s0.wsds"] = (root / "staging" / "s0.wsds").read_bytes()
        shutil.rmtree(root / "staging")
        wsds.ws_tools.init(root, num_workers=1)
        (root / "audio.wsds-link").write_text(json.dumps({
            "loader": ["wsds.ws_s3_shard", "WSS3Shard"], "bucket": "bucket", "prefix": "long", "subdir": "audio",
            "columns": ["audio", "audio_type"], "endpoint_url": self.s3.url, "region_name": "us-east-1",
            "aws_access_key_id": "test", "aws_secret_access_key": "test"}))
        s = WSDataset(root)["long"]
        s["audio_type"]                                             # open the shard: footer and batch header
        ep = s.get_audio()
        before = len(self.s3.requests)
        got = ep.read_segment(800.0, 802.0, sample_rate=SR).numpy()
        after = [r for _, r in self.s3.requests[before:]]
        fetched = sum(int(r.split("=")[1].split("-")[1]) - int(r.split("=")[1].split("-")[0]) + 1 for r in after)
        self.assertLessEqual(len(after), 2, after)
        self.assertEqual(ep.src.cache_misses, 0)
        self.assertLess(fetched, len(blob) / 2)
        want = WSAudioEpisode(io.BytesIO(blob)).read_segment(0, None, sample_rate=SR).numpy()[:, 800 * SR : 802 * SR]
        assert_same_audio(self, want, got, "long mp3")

    def test_cached_reads_are_served_without_the_store(self):
        from pupyarrow.block_cache import drain_writes

        ds = self._dataset("cached", cache=True)
        want = {}
        for key, e in FX["episodes"].items():
            want[key] = ds[key].get_audio().read_segment(2.0, 4.0, sample_rate=SR).numpy()
        ds.close()
        drain_writes()
        self.assertTrue(list((self.base / "cached" / "audio").glob("*.wsds.sparse")))
        before = len(self.s3.requests)
        ds2 = self._dataset("cached", cache=True)
        for key in FX["episodes"]:
            self.assertTrue(np.array_equal(ds2[key].get_audio().read_segment(2.0, 4.0, sample_rate=SR).numpy(), want[key]))
        self.assertEqual(len(self.s3.requests), before)

    def test_a_link_that_names_cache_nodes_reads_from_them(self):
        """`"shardcache"` in the link is all a reader needs: blocks the nodes hold come from the
        nodes, with the object store and the shared mirror both out of the picture."""
        from unittest import mock

        from pupyarrow.block_cache import drain_writes
        from tests import _FakeCacheNode
        from wsds import shardcache

        ds = self._dataset("ringed", cache=True)
        want = {}
        for key in FX["episodes"]:
            want[key] = ds[key].get_audio().read_segment(2.0, 4.0, sample_rate=SR).numpy()
        ds.close()
        drain_writes()
        root, drive = self.base / "ringed", self.base / "ringed-node"
        drive.mkdir()
        node = _FakeCacheNode(str(drive))
        self.addCleanup(node.stop)
        ring = {"base": str(root), "port": node.port, "nodes": [{"host": "node-a", "addr": "127.0.0.1"}]}
        tot = shardcache.populate(shardcache.Ring(ring), shardcache.scan([str(root)]), "node-a", str(drive),
                                  consume=True, log=lambda *a: None)
        self.assertEqual(tot["failed"], 0)
        self.assertFalse(list((root / "audio").glob("*.wsds.sparse")))      # only the node has the blocks now

        link = json.loads((root / "audio.wsds-link").read_text())
        (root / "audio.wsds-link").write_text(json.dumps({**link, "shardcache": ring}))
        shardcache._down.clear()
        before, hits = len(self.s3.requests), shardcache.STATS["hits"]
        with mock.patch.dict(os.environ):
            os.environ.pop(shardcache.ENV, None)
            ds2 = WSDataset(root)
            for key in FX["episodes"]:
                self.assertTrue(np.array_equal(ds2[key].get_audio().read_segment(2.0, 4.0, sample_rate=SR).numpy(), want[key]))
            ds2.close()
            self.assertEqual(len(self.s3.requests), before)
            self.assertGreater(shardcache.STATS["hits"], hits)

            # the process-wide switch turns a declared ring off again
            os.environ[shardcache.ENV] = "off"
            asked = len(node.requests)
            ds3 = WSDataset(root)
            key = next(iter(FX["episodes"]))
            self.assertTrue(np.array_equal(ds3[key].get_audio().read_segment(2.0, 4.0, sample_rate=SR).numpy(), want[key]))
            ds3.close()
            self.assertEqual(len(node.requests), asked)
            self.assertGreater(len(self.s3.requests), before)

    def test_a_full_local_shard_wins_over_the_store(self):
        ds = self._dataset("local", cache=False)
        shutil.copytree(FX["source"] / "audio", self.base / "local" / "audio", dirs_exist_ok=True)
        before = len(self.s3.requests)
        ds = WSDataset(self.base / "local")
        for key, e in FX["episodes"].items():
            self.assertEqual(bytes(ds[key].get_audio().unwrap()), e["bytes"])
        self.assertEqual(len(self.s3.requests), before)

    def test_a_missing_object_is_a_missing_shard(self):
        ds = self._dataset("missing", cache=False)
        link = json.loads((self.base / "missing" / "audio.wsds-link").read_text())
        link["prefix"] = "nowhere"
        (self.base / "missing" / "audio.wsds-link").write_text(json.dumps(link))
        s = WSDataset(self.base / "missing")[0]
        self.assertEqual(s["title"][:7], "Episode")
        with self.assertRaises(WSShardMissingError):
            s.get_audio().load()


class OperateDataset(unittest.TestCase):
    """H. Operate a dataset from the command line."""

    def _wsds(self, *args):
        return subprocess.run([sys.executable, "-m", "wsds", *map(str, args)], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__)))

    def test_inspect_and_list(self):
        r = self._wsds("inspect", FX["source"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("audio", r.stdout)
        shard = sorted((FX["source"] / "info").glob("*.wsds"))[0]
        r = self._wsds("list", shard)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("episode [", r.stdout)

    def test_init_rebuilds_the_same_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, _ = copy_fixture(tmp)
            want = [WSDataset(source)[i]["__key__"] for i in range(len(FX["episodes"]))]
            (source / "index.sqlite3").unlink()
            r = self._wsds("init", source, "--num_workers=1")
            self.assertEqual(r.returncode, 0, r.stderr)
            ds = WSDataset(source)
            self.assertEqual(sorted(ds[i]["__key__"] for i in range(len(ds))), sorted(want))

    def test_validate_passes_on_a_good_dataset_and_fails_on_a_damaged_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, _ = copy_fixture(tmp)
            r = self._wsds("validate", "shards", source)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertNotIn("MISSING", r.stdout)
            sorted((source / "info").glob("*.wsds"))[0].unlink()
            r = self._wsds("validate", "shards", source)
            self.assertIn("MISSING", r.stdout)       # reported, though the exit status stays 0


class LookAtData(unittest.TestCase):
    """I. Look at data in a notebook."""

    def test_sample_and_dataset_reprs(self):
        ds = WSDataset(FX["segments"])
        self.assertIn("Number of samples", str(ds))
        s = ds[0]
        self.assertIn(s["__key__"], repr(s))

    def test_convplayer_writes_a_playable_directory(self):
        try:
            from wsds.convplayer import ConvPlayer
        except ImportError as e:
            self.skipTest(f"ConvPlayer needs {e.name}")
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            key = next(iter(FX["episodes"]))
            x = torch.tensor(reference(key, 0, 4.0))
            player = ConvPlayer(os.path.join(tmp, "p"), torch.cat([x, x]), SR)
            player.close()
            files = set(os.listdir(os.path.join(tmp, "p")))
            self.assertIn("index.html", files)
            self.assertTrue(any(f.startswith("snd.") for f in files))


class FormatInterop(unittest.TestCase):
    """J. Read and write the format without wsds."""

    def test_pyarrow_and_polars_read_wsds_shards(self):
        import polars as pl
        import pyarrow.ipc as ipc

        ds = WSDataset(FX["segments"])
        for shard in ds.get_shard_list():
            path = str(FX["segments"] / "transcription" / f"{shard[1]}.wsds")
            want = [(s["__key__"], s["text"]) for s in ds.iter_shard(shard)]
            t = ipc.open_file(path).read_all()
            self.assertEqual(list(zip(t["__key__"].to_pylist(), t["text"].to_pylist())), want)
            df = pl.read_ipc(path, memory_map=False)
            self.assertEqual(list(zip(df["__key__"], df["text"])), want)

    def test_every_batch_but_the_last_has_batch_size_rows(self):
        import pyarrow.ipc as ipc

        for path in list(FX["source"].glob("*/*.wsds")) + list(FX["segments"].glob("*/*.wsds")):
            f = ipc.open_file(str(path))
            size = int(f.schema.metadata[b"batch_size"])
            rows = [f.get_batch(i).num_rows for i in range(f.num_record_batches)]
            self.assertTrue(all(n == size for n in rows[:-1]) and (not rows or rows[-1] <= size), (path, size, rows))

    def test_wsds_reads_shards_written_with_pyarrow(self):
        import pyarrow as pa

        for compression in (None, "zstd"):
            with self.subTest(compression=compression), tempfile.TemporaryDirectory() as tmp:
                _, segments = copy_fixture(tmp)
                ds = WSDataset(segments)
                (segments / "ext").mkdir()
                for shard in ds.get_shard_list():
                    keys = [s["__key__"] for s in ds.iter_shard(shard)]
                    schema = pa.schema([("__key__", pa.string()), ("rank", pa.int32())], metadata={"batch_size": "4"})
                    opts = pa.ipc.IpcWriteOptions(compression=compression)
                    with pa.ipc.new_file(str(segments / "ext" / f"{shard[1]}.wsds"), schema, options=opts) as w:
                        for i in range(0, len(keys), 4):
                            w.write_batch(pa.record_batch([keys[i : i + 4], list(range(i, min(i + 4, len(keys))))], schema=schema))
                ds2 = WSDataset(segments)
                for shard in ds2.get_shard_list():
                    self.assertEqual([s["rank"] for s in ds2.iter_shard(shard)], list(range(len(list(ds2.iter_shard(shard))))))

    def test_index_is_plain_sqlite(self):
        with sqlite3.connect(f"file:{FX['segments'] / 'index.sqlite3'}?mode=ro", uri=True) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertLessEqual({"files", "shards", "metadata"}, tables)
            n = conn.execute("SELECT count(*) FROM shards").fetchone()[0]
        self.assertEqual(n, len(WSDataset(FX["segments"]).get_shard_list()))


if __name__ == "__main__":
    unittest.main()
