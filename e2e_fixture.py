"""A small wsds dataset built from synthetic audio, for end-to-end tests.

    <root>/source/                     one row per episode
        audio/<shard>.wsds             __key__, audio (encoded bytes), audio_type
        info/<shard>.wsds              __key__, title, load_duration
        vad/<shard>.wsds               __key__, vad.npy  ([n, 2] float32: tstart, tend)
        audio.wsds_seek_index/...      built by wsds.ws_seek_index_build (optional)
        index.sqlite3
    <root>/segments/                   one row per VAD segment, key "<episode>_<nnn>"
        segment_metadata/<shard>.wsds  __key__, tstart, tend, speaker
        transcription/<shard>.wsds     __key__, text
        audio.wsds-link                -> ../source (WSSourceAudioShard, vad.npy)
        source.wsds-link               -> ../source as source.<field> (WSSourceLink)
        index.sqlite3

Everything goes through the public writing and indexing API (WSSink, ws_tools.init), so building
the fixture is itself the "build a dataset from raw audio" scenario.
"""

import json
from pathlib import Path

import numpy as np

SR = 16000
CODECS = ("mp3", "ogg", "mp4", "webm")   # container formats given to encode_audio
EPISODES_PER_SHARD = 5
N_SHARDS = 2


def episode_signal(i: int, seconds: float):
    """A mono chirp unique to episode i: every window differs, so a misplaced crop is detectable."""
    import torch

    t = np.arange(int(SR * seconds)) / SR
    sig = 0.5 * np.sin(2 * np.pi * (180 + 40 * i + 25 * t) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.13 * t + i))
    x = torch.tensor(sig, dtype=torch.float32)[None]
    x.sample_rate = SR
    return x


def episode_plan():
    """[(shard, key, codec, seconds, vad[n, 2])] -- deterministic."""
    rng = np.random.default_rng(7)
    plan = []
    for s in range(N_SHARDS):
        for e in range(EPISODES_PER_SHARD):
            i = s * EPISODES_PER_SHARD + e
            seconds = 24.0 + 4 * (i % 4)
            n = 0 if i == 3 else 2 + i % 3                    # one episode without any speech
            starts = np.sort(rng.uniform(0.5, seconds - 4.0, n))
            vad = np.stack([starts, starts + rng.uniform(1.0, 3.0, n)], axis=1).astype(np.float32) if n else np.zeros((0, 2), np.float32)
            plan.append((f"shard-{s:03d}", f"show {s}/episode [{i:02d}]", CODECS[i % len(CODECS)], seconds, vad))
    return plan


def build(root, seek_index: bool = False, codecs=None) -> dict:
    """Build the fixture under `root`; returns {"source": Path, "segments": Path, "episodes": {...}}."""
    from wsds import WSSink, ws_tools
    from wsds.audio_codec import encode_audio

    root = Path(root)
    source, segments = root / "source", root / "segments"
    episodes = {}
    plan = [p for p in episode_plan() if codecs is None or p[2] in codecs]
    for shard in sorted({p[0] for p in plan}):
        rows = [p for p in plan if p[0] == shard]
        for d in ("audio", "info", "vad"):
            (source / d).mkdir(parents=True, exist_ok=True)
        with WSSink(str(source / "audio" / f"{shard}.wsds"), compression=None) as audio, \
             WSSink(str(source / "info" / f"{shard}.wsds")) as info, \
             WSSink(str(source / "vad" / f"{shard}.wsds")) as vad_sink:
            for _, key, codec, seconds, vad in rows:
                i = int(key[-3:-1])
                blob = encode_audio(episode_signal(i, seconds), format=codec)
                audio.write({"__key__": key, "audio": blob, "audio_type": codec})
                info.write({"__key__": key, "title": f"Episode {i}", "load_duration": float(seconds)})
                vad_sink.write({"__key__": key, "vad.npy": vad})
                episodes[key] = {"index": i, "codec": codec, "seconds": seconds, "vad": vad, "shard": shard, "bytes": blob}
    ws_tools.init(source, num_workers=1)

    for shard in sorted({p[0] for p in plan}):
        for d in ("segment_metadata", "transcription"):
            (segments / d).mkdir(parents=True, exist_ok=True)
        with WSSink(str(segments / "segment_metadata" / f"{shard}.wsds")) as meta, \
             WSSink(str(segments / "transcription" / f"{shard}.wsds")) as text:
            for _, key, codec, seconds, vad in [p for p in plan if p[0] == shard]:
                for n, (t0, t1) in enumerate(vad):
                    seg_key = f"{key}_{n:03d}"
                    meta.write({"__key__": seg_key, "tstart": float(t0), "tend": float(t1), "speaker": f"spk{n % 2}"})
                    text.write({"__key__": seg_key, "text": f"episode {episodes[key]['index']} segment {n}"})
    ws_tools.init(segments, source_dataset=source, vad_column="vad.npy", num_workers=1)
    (segments / "source.wsds-link").write_text(json.dumps(
        {"dataset_dir": "../source", "loader": ["wsds.ws_shard", "WSSourceLink"], "key_prefix": "source."}))
    return {"source": source, "segments": segments, "episodes": episodes}
