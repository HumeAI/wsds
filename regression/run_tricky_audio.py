"""Read the audio listed in tricky_audio.json and check that crops land where a decode from the start puts them.

    python regression/run_tricky_audio.py [--only cases,unexplained,mp4,webm,labels] [--jobs 16] [--out result.json]

Needs the datasets under the manifest's `root` (weka) and the credentials their links point at, so it is
not part of tests.py; run it on a compute node. Read-only. Exit status 1 if any read that the manifest
expects to be exact is not.

For every file: a reference decode from time 0 (no seek, no index), then 2 s crops at several positions,
at the native rate, 16 kHz and 24 kHz, through the reader as users call it (`get_audio()`, which uses the
stored seek-index row) and again with no index. `locate` says where each crop sits in the reference.

The reference is the reader's own decode from the start, so this checks seeks against it and cannot see
a fault in that decode itself (Opus in webm had one until 2026-12-24; tests.WebmOpusStartTest checks
that against the encoded signal).
"""

import argparse
import collections
import json
import multiprocessing
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

TOL_MS = 0.5  # an exact read is within this of its nominal position
_LOWPASS = np.hanning(9) / np.hanning(9).sum()
CONSUMERS = ("jazh-100k", "balanced-500k", "local20-500k", "en-100k", "en-plus100k")


def locate(ref, x, t, sr, search=1.0):
    """Where the crop `x` (nominally starting at `t` s) sits in `ref` (a decode from 0), as a dict:
    off_ms (lag of the best match, None if there is none), corr (its correlation), corr0 (correlation at
    the nominal position), ambiguous (nominal position matches as well as the best one: the content
    repeats), silent. Normalised correlation, so a louder stretch nearby does not win."""
    a0 = max(0, int(round((t - search) * sr)))
    w = ref[a0 : int(round((t + search) * sr)) + len(x)]
    m = len(x)
    if m < sr // 2 or len(w) < m + 2:
        return dict(off_ms=None, why="short")
    if x.std() < 1e-5:
        return dict(off_ms=None, why="silent", silent=True)
    # Compare below about a quarter of the rate: a read that is a fraction of a sample off (0.02 ms on
    # some mp3) decorrelates content near Nyquist once resampled, though it is in the right place.
    w, x = np.convolve(w, _LOWPASS, "same"), np.convolve(x, _LOWPASS, "same")
    scale = x.std()
    if scale < 1e-7:
        return dict(off_ms=None, why="silent", silent=True)
    w, x = w / scale, x / scale  # so the flat-window test below is relative to the crop's own level
    xz = (x - x.mean()) / x.std()
    num = np.correlate(w, xz, "valid")  # sum(w * xz); xz is zero-mean so the window mean drops out
    c1 = np.concatenate([[0.0], np.cumsum(w)])
    c2 = np.concatenate([[0.0], np.cumsum(w * w)])
    s1 = c1[m:] - c1[:-m]
    var = np.maximum((c2[m:] - c2[:-m]) / m - (s1 / m) ** 2, 0.0)
    ncc = num / (m * np.sqrt(var) + 1e-12)
    ncc[var < 1e-10] = 0.0
    k = int(np.argmax(ncc))
    k0 = int(round(t * sr)) - a0
    c0 = float(ncc[k0]) if 0 <= k0 < len(ncc) else 0.0
    best = float(ncc[k])
    if best < 0.9:
        return dict(off_ms=None, why="no match", corr=round(best, 3), corr0=round(c0, 3))
    if c0 >= best - 0.01:  # the nominal position is as good as any: exact (and possibly repeating content)
        return dict(off_ms=0.0, corr=round(c0, 4), corr0=round(c0, 4), ambiguous=k != k0 and abs(k - k0) > 1)
    return dict(off_ms=round(1000.0 * (k - k0) / sr, 2), corr=round(best, 4), corr0=round(c0, 3))


def _mono(a):
    return a.numpy().astype(np.float64).mean(0)


def _episode_key(key):
    head, _, tail = key.rpartition("_")
    return head if head and tail.isdigit() else key


def _open_episode(root, item):
    """The catalogue (or own-audio) sample that holds the item's file."""
    from wsds import WSDataset

    if item.get("source"):
        ds = WSDataset(f"{root}/{item['source']}")
        for k in (_episode_key(item["key"]), item["key"]):
            try:
                s = ds[k]
            except KeyError:
                continue
            if s is not None:
                return s
    for name in [item.get("read_through")] if item.get("read_through") else CONSUMERS:
        try:
            ds = WSDataset(f"{root}/{name}/indices/filtered_vad")
            s = ds[item["key"]]
        except (KeyError, FileNotFoundError):
            continue
        sh = ds.get_shard(ds.fields["audio"][0][0], s.shard_ref)
        fn, _ = ds.parse_key(s["__key__"])
        own = sh._source_episode(fn)
        return own._linked_audio_sample() or own
    raise KeyError(f"{item['key']} not found")


def run_item(args):
    root, item, rates, cap = args
    from wsds.ws_sample import _get_audio

    out = dict(group=item["group"], key=item["key"], source=item.get("source"), expect=item.get("expect"), reads={})
    try:
        own = _open_episode(root, item)
        field = next((f for f in own.dataset.fields if f.endswith(".wsds_seek_index")), None)
        row = own.get_raw(field).as_py() if field else None
        out["row"] = (
            None
            if row is None
            else dict(
                flags=row.get("flags"),
                moov=bool(row.get("moov_size")),
                clock=bool(row.get("media_timescale")),
                frame=row.get("frame_samples"),
                first_frame=row.get("first_frame_samples"),
                first_packet=row.get("first_packet"),
                edit=row.get("edit_media_time"),
                points=len(row.get("seek_pts") or []),
            )
        )

        def bare():  # the episode's reader with no seek index attached
            e = _get_audio(own, None)
            return getattr(e, "episode", e)

        native = int(own.get_audio().metadata.sample_rate)
        out["native"] = native
        ts_in = [float(t) for t in item["times"]]
        need = min(cap, max(ts_in) + 6.0)
        for sr in rates:
            rate = sr or native
            ref = _mono(bare().read_segment(0, need, sample_rate=sr))
            dur = len(ref) / rate
            for t in sorted({round(t, 2) for t in ts_in if 1.0 <= t < dur - 3.5}):
                for how in ("index", "none"):
                    name = f"{'native' if sr is None else sr}|{t}|{how}"
                    try:
                        a = own.get_audio() if how == "index" else bare()
                        out["reads"][name] = locate(ref, _mono(a.read_segment(t, t + 2, sample_rate=sr)), t, rate)
                    except Exception as e:  # a read that fails is a result, not a crash of the run
                        out["reads"][name] = dict(off_ms=None, why=f"{type(e).__name__}: {str(e)[:120]}")
    except Exception as e:
        out["err"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


def items_from(manifest, only):
    items = []
    if "cases" in only:
        for c in manifest["cases"]:
            t = c["t_start"]
            items.append(
                dict(
                    group="cases",
                    key=c["key"],
                    source=c["source"],
                    read_through=c.get("read_through"),
                    times=[3.0, t / 3, t],
                    expect="exact" if c.get("expect_off_ms") == 0.0 else c["category"],
                )
            )
    if "unexplained" in only:
        for u in manifest.get("unexplained", []):
            for k in u.get("candidate_keys", []):
                items.append(dict(group="unexplained", key=k, times=u.get("times", [3.0, 17.3, 61.7]), expect="open"))
    if "mp4" in only:
        for f in manifest["mp4_labelled_mp3_reread_2026_12_23"]["files"]:
            ts = {3.0, 17.3, 61.7} | {float(k.split("|")[1]) for k in f.get("not_exact", {})}
            expect = "exact" if "clock" in f.get("stored_row", "") or f.get("expect") == "exact" else "open"
            items.append(dict(group="mp4", key=f["key"], source=f["source"], times=sorted(ts), expect=expect))
    if "webm" in only:
        w = manifest.get("webm_opus_files_2026_12_24", {})
        for k in w.get("keys", []):
            items.append(dict(group="webm", key=k, source=w["source"], times=[1.0, 3.0, 4.9, 5.0, 20.0, 41.3], expect="exact"))
    if "labels" in only:
        for e in manifest["wrong_or_unusual_type_labels"]["episodes"]:
            items.append(dict(group="labels", key=e["key"], source=e["source"], times=[3.0, 61.7], expect="open"))
    return items


def summarise(results):
    """(failures, table): a failure is an index read of an expect-exact item that is not within TOL_MS."""
    fails, tab = [], collections.defaultdict(collections.Counter)
    for r in results:
        g = tab[r["group"]]
        g["files"] += 1
        if "err" in r:
            g["files not opened"] += 1
            if r["expect"] == "exact":
                fails.append((r["key"], "open", r["err"]))
            continue
        for name, v in r["reads"].items():
            how = name.rsplit("|", 1)[1]
            g[f"{how} reads"] += 1
            if v.get("silent"):
                g[f"{how} silent"] += 1
            elif v["off_ms"] is None:
                g[f"{how} unmatched"] += 1
            elif abs(v["off_ms"]) > TOL_MS:
                g[f"{how} off"] += 1
            if how == "index" and r["expect"] == "exact" and not v.get("silent"):
                if v["off_ms"] is None or abs(v["off_ms"]) > TOL_MS:
                    fails.append((r["key"], name, v))
    return fails, {k: dict(v) for k, v in tab.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=os.path.join(HERE, "tricky_audio.json"))
    ap.add_argument("--only", default="cases,unexplained,mp4,webm,labels")
    ap.add_argument("--rates", default="native,16000,24000")
    ap.add_argument("--cap", type=float, default=1500.0, help="longest reference decode, seconds")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out")
    a = ap.parse_args()
    manifest = json.load(open(a.manifest))
    rates = [None if r == "native" else int(r) for r in a.rates.split(",")]
    items = items_from(manifest, set(a.only.split(",")))
    work = [(manifest["root"], it, rates, a.cap) for it in items]
    with multiprocessing.Pool(a.jobs) as pool:
        results = list(pool.imap_unordered(run_item, work, chunksize=1))
    if a.out:
        json.dump(results, open(a.out, "w"))
    fails, tab = summarise(results)
    for g, c in tab.items():
        print(g, c)
    for r in results:
        if "err" in r:
            print("NOT OPENED", r["group"], r["key"], r["err"])
    for key, name, v in fails:
        print("FAIL", key, name, json.dumps(v) if isinstance(v, dict) else v)
    print("failures:", len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
