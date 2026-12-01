"""Sparse-mirror block cache on WEKA for S3/B2-backed .wsds shards.

Adapted from weka-locking-bench/mirrorcache.py. Each remote object is cached in one
LOCAL sparse file `<root>/<name><EXT>` (EXT=".sparse", distinct from full `.wsds`
shards) that mirrors it 1:1: block i at offset i*SLOT (128 KiB), sized to the object's
full length but only physically consuming fetched blocks (footprint = working set).

Layout (single fd, sparse tail is ~free):
    [0, nblocks*SLOT)        data blocks, block i at i*SLOT
    [nblocks*SLOT, +nblocks) bitmap: one BYTE/block (present=1)
    [.. , +FOOT_SZ)          footer: magic + object size (self-describing)

Presence-byte reads are LOCK-FREE (single byte can't tear; write-once monotonic; WEKA
preserves cross-node write ordering so bit==1 => the data before it is visible). The
only lock is an fcntl range lock in the DATA region held by the persister to make fills
exactly-once across nodes. Persister (background, group commit): fcntl LOCK_EX|NB the
block range, pwrite, fsync, then set the bitmap byte (fsync-before-byte => bit-durable
implies data-durable; a lost byte is a harmless re-fetch).

read_range() coalesces runs of MISSING blocks into one backend range fetch (so a 2 MB
read is ONE GET on cold, not 16), serves present blocks by pread, and enqueues fetched
blocks for persistence.
"""

import fcntl
import os
import struct
import sys
import threading
import time
from queue import Empty, Full, Queue

from .file_reader import FileReader

SLOT = 128 * 1024
FOOTER = struct.Struct("<8sQ")  # magic, object_size
MAGIC = b"WKSPRS1\x00"
FOOT_SZ = FOOTER.size
EXT = os.environ.get("WSDS_S3_CACHE_EXT", ".sparse")


class _Mirror:
    """A cached fd for one shard's sparse mirror. Holds NO authoritative state: the block bitmap is
    read from the file on every test (_bit -> os.pread) and locked with fcntl, so the filesystem is
    the source of truth and a mirror may be dropped and reopened freely. Closing on __del__ means an
    LRU eviction only drops a reference -- an in-flight reader keeps its own alive (2026-09-16)."""

    __slots__ = ("name", "fd", "size", "nblocks", "bm_off")

    def __init__(self, name, fd, size):
        self.name, self.fd, self.size = name, fd, size
        self.nblocks = (size + SLOT - 1) // SLOT if size > 0 else 0
        self.bm_off = self.nblocks * SLOT

    def __del__(self):
        fd = getattr(self, "fd", -1)
        if fd is not None and fd >= 0:
            try:
                os.close(fd)
            except Exception:
                pass


class BlockCache:
    def __init__(self, root, logdir=None):
        self.root = root
        os.makedirs(root, exist_ok=True)
        # No mirror table. A READER owns the fd for the shard it is reading (open_mirror ->
        # _Mirror, closed by __del__ when the reader is dropped), so the fd count tracks live
        # shards instead of every shard ever touched -- it was 20 mirrors / 68 fds after 768 crops
        # on local20 and still climbing (2026-09-16). The rare WRITER (_persist_batch, only after a
        # genuine miss) reopens by name: the bitmap lives in the FILE, read by pread on every test
        # and locked with fcntl, so nothing has to be shared between handles.
        self._reg = threading.Lock()
        self.hits = self.misses = self.persisted = self.dropped = 0
        # NO per-cache queue or thread. get_block_cache() keys caches by ROOT, and the root of a
        # linked audio column is its own catalog dataset -- so local20-500k reaches 646 caches per
        # worker, and one persister thread each meant 646 threads polling q.get(timeout=0.2) five
        # times a second forever. MEASURED 2026-09-17: 100 idle persister threads burn 8.6% of a
        # core and 658 voluntary context switches/s, so at the plateau that is ~55% of a core per
        # worker (and GIL contention inside a Python-bound loader) for threads with nothing to do.
        # Writes now go to ONE process-wide queue drained by ONE thread, started on the first
        # enqueue -- a worker whose mirrors are already populated never starts it at all.
        # Stage-3 usage logging for LRU eviction (off hot path). Enabled by passing a
        # logdir (the shard consumer passes <cache root>/.access); each block access is
        # aggregated in-memory and periodically flushed to a per-worker Feather snapshot.
        self._log = AccessLogger(logdir) if logdir else None

    # ---- per-object sparse file (create/open, size from footer or size_fn) ----
    def open_mirror(self, name, size_fn):
        """Open (creating if needed) the sparse mirror for `name`; the CALLER owns the returned
        _Mirror and its fd. `size_fn` is consulted only when the mirror does not exist yet."""
        path = os.path.join(self.root, name + EXT)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        st = os.fstat(fd)
        size = None
        if st.st_size >= FOOT_SZ:  # self-describing footer at EOF
            magic, sz = FOOTER.unpack(os.pread(fd, FOOT_SZ, st.st_size - FOOT_SZ))
            if magic == MAGIC:
                size = sz
        if size is None:  # new mirror -> need object size
            size = int(size_fn())
            nblocks = (size + SLOT - 1) // SLOT
            total = nblocks * SLOT + nblocks + FOOT_SZ
            if st.st_size < total:
                os.ftruncate(fd, total)  # sparse: only touched regions cost
            os.pwrite(fd, FOOTER.pack(MAGIC, size), nblocks * SLOT + nblocks)
        return _Mirror(name, fd, size)

    def object_size(self, m):
        return m.size

    # ---- back-compat for the staging tools that predate the 2026-09-17 refactor ----
    # research-experiments/.../octave3-analysis/prefetch.py (and prefetch2.py) call
    # `cache._mirror(name, size_fn)` and poll `cache.q.qsize()`; the refactor renamed the first
    # (the caller now OWNS the returned fd) and replaced the per-cache queue by the process-wide
    # one. Found the hard way: the en-100k prefetch failed on all 898 shards (2026-09-20).
    def _mirror(self, name, size_fn):
        return self.open_mirror(name, size_fn)

    @property
    def q(self):
        return _PERSIST_Q

    def covers(self, m, offset, length):
        """True when every block of [offset, offset+length) is present (no backend needed)."""
        if m.size <= 0 or offset >= m.size or length <= 0:
            return True
        length = min(length, m.size - offset)
        b0, b1 = offset // SLOT, (offset + length - 1) // SLOT
        return all(os.pread(m.fd, b1 - b0 + 1, m.bm_off + b0))

    def _bit(self, m, blk):
        b = os.pread(m.fd, 1, m.bm_off + blk)  # lock-free single byte
        return bool(b) and b[0] != 0

    def _blocklen(self, m, blk):
        return SLOT if blk < m.nblocks - 1 else m.size - blk * SLOT

    def _trylock(self, m, blk):
        try:
            fcntl.lockf(m.fd, fcntl.LOCK_EX | fcntl.LOCK_NB, SLOT, blk * SLOT, os.SEEK_SET)
            return True
        except OSError:
            return False

    def _unlock(self, m, blk):
        fcntl.lockf(m.fd, fcntl.LOCK_UN, SLOT, blk * SLOT, os.SEEK_SET)

    def _reopen_mirror(self, name):
        """Open an EXISTING mirror by name, size from its footer; None if absent/unreadable."""
        path = os.path.join(self.root, name + EXT)
        try:
            fd = os.open(path, os.O_RDWR)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if st.st_size >= FOOT_SZ:
                magic, sz = FOOTER.unpack(os.pread(fd, FOOT_SZ, st.st_size - FOOT_SZ))
                if magic == MAGIC:
                    return _Mirror(name, fd, sz)
        except Exception:
            pass
        try:
            os.close(fd)
        except Exception:
            pass
        return None

    # ---- hot path: read [offset, offset+length), filling misses via fetch_range ----
    def _runs(self, m, offset, length):
        """Split [offset, offset+length) into maximal runs of present / missing blocks:
        [(present, first_block, end_block)]. Presence bytes are read lock-free."""
        b0 = offset // SLOT
        b1 = (offset + length - 1) // SLOT
        if self._log is not None:                          # off-hot-path LRU tracking
            for bb in range(b0, b1 + 1):
                self._log.record(m.name, bb)
        runs = []
        blk = b0
        while blk <= b1:
            hit = self._bit(m, blk)
            run0 = blk
            while blk <= b1 and self._bit(m, blk) == hit:
                blk += 1
            runs.append((hit, run0, blk))
        return runs

    def _serve_hit(self, m, run0, run1):
        self.hits += run1 - run0
        start = run0 * SLOT
        return os.pread(m.fd, min(run1 * SLOT, m.size) - start, start)

    def _accept_miss(self, m, run0, run1, data):
        """Account a fetched run and hand its blocks to the persister."""
        self.misses += run1 - run0
        for bb in range(run0, run1):
            off = (bb - run0) * SLOT
            blen = self._blocklen(m, bb)
            if off + blen <= len(data):
                _enqueue_write(self, m.name, bb, bytes(data[off:off + blen]))
        return data

    def read_range(self, m, offset, length, fetch_range):
        """Read [offset, offset+length) from the mirror the CALLER owns.
        fetch_range(start_byte, nbytes) -> bytes (one backend ranged GET) fills misses."""
        if m.size <= 0 or offset >= m.size:
            return b""
        length = min(length, m.size - offset)
        buf = bytearray()                                  # bytes starting at b0*SLOT
        for hit, run0, run1 in self._runs(m, offset, length):
            if hit:
                buf += self._serve_hit(m, run0, run1)
            else:
                start = run0 * SLOT
                buf += self._accept_miss(m, run0, run1, fetch_range(start, min(run1 * SLOT, m.size) - start))
        s = offset - (offset // SLOT) * SLOT
        return bytes(buf[s:s + length])

    async def async_read_range(self, m, offset, length, async_fetch_range):
        """read_range for the async reader path: misses are AWAITED (`async_fetch_range(start,
        nbytes)` is a coroutine), so a concurrent batch of reads on the IO loop never parks
        a thread per miss. (Running the sync read_range in the loop's default executor
        deadlocked once a shard's batches were gathered concurrently: every executor worker
        blocked waiting on the loop, and the loop's own DNS lookups needed that executor.)"""
        if m.size <= 0 or offset >= m.size:
            return b""
        length = min(length, m.size - offset)
        buf = bytearray()
        for hit, run0, run1 in self._runs(m, offset, length):
            if hit:
                buf += self._serve_hit(m, run0, run1)
            else:
                start = run0 * SLOT
                data = await async_fetch_range(start, min(run1 * SLOT, m.size) - start)
                buf += self._accept_miss(m, run0, run1, data)
        s = offset - (offset // SLOT) * SLOT
        return bytes(buf[s:s + length])

    # ---- persistence (background, group commit) ----
    def _persist_batch(self, batch):
        written, dirty = [], set()
        reopened = {}
        for name, blk, data in sorted(batch, key=lambda x: (x[0], x[1])):
            # Writing is RARE (only after a miss) and reads never come through here, so the writer
            # simply reopens by name -- memoised per batch. Reads pay nothing for this.
            m = reopened.get(name)
            if m is None:
                m = reopened[name] = self._reopen_mirror(name)
            if m is None:
                self.dropped += 1
                _note_drop("reopen failed", name, blk)
                continue
            if self._bit(m, blk):
                continue
            if not self._trylock(m, blk):
                self.dropped += 1
                _note_drop("lock busy", name, blk)
                continue
            if self._bit(m, blk):
                self._unlock(m, blk)
                continue
            try:
                os.pwrite(m.fd, data[:SLOT], blk * SLOT)
            except OSError as e:  # one bad write must not lose the rest of the batch
                self._unlock(m, blk)
                self.dropped += 1
                _note_drop(f"pwrite {type(e).__name__}", name, blk)
                continue
            written.append((m, blk))
            dirty.add(m.fd)
        if not written:
            return
        for fd in dirty:  # barrier: data durable...
            os.fsync(fd)
        for m, blk in written:  # ...before publishing the byte
            os.pwrite(m.fd, b"\x01", m.bm_off + blk)
            self._unlock(m, blk)
            self.persisted += 1

    def close(self):
        """Stop logging for this root. Queued writes are NOT dropped: they belong to the shared
        persister (see _persist_loop) and only need this object's root, which does not change."""
        if self._log is not None:
            self._log.close()


# ------------------------------------------------------------------------------
# One write queue and one persister thread for the whole process, started lazily.
# ------------------------------------------------------------------------------
_PERSIST_Q = Queue(maxsize=int(os.environ.get("WSDS_BLOCK_PERSIST_QUEUE", "8192")))
_PERSIST_T = None
_PERSIST_LOCK = threading.Lock()
_PERSIST_STOP = threading.Event()
_BATCH_MAX = 64
_BATCH_S = 0.005
_POLL_S = 0.2


def _ensure_persister():
    global _PERSIST_T
    t = _PERSIST_T
    if t is not None and t.is_alive():
        return
    with _PERSIST_LOCK:
        if _PERSIST_T is None or not _PERSIST_T.is_alive():
            _PERSIST_STOP.clear()
            _PERSIST_T = threading.Thread(target=_persist_loop, name="wsds-block-persist", daemon=True)
            _PERSIST_T.start()


_STUCK_S = 60.0  # no finished batch for this long, with work queued, means the persister is stuck
_persist_last = 0.0  # when the persister last finished a batch (the watchdog's progress clock)
_persist_restart = 0.0
_drops = 0


def _note_drop(why, name, blk):
    """Say that a fetched block will NOT reach the mirror (the first five, then every 500th).

    Silent drops hid a real failure: a training run lost a third of its fetched blocks and,
    later, every block in most of its worker processes, because each persister thread was stuck
    in one filesystem call while the queue filled and put_nowait dropped the rest."""
    global _drops
    _drops += 1
    if _drops <= 5 or _drops % 500 == 0:
        print(f"[wsds block-cache] dropped block #{_drops}: {why} ({name} blk {blk}) qsize {_PERSIST_Q.qsize()}",
              file=sys.stderr, flush=True)


def _watchdog():
    """Start another persister thread when the current one has finished no batch for _STUCK_S
    seconds while work is queued. The stuck thread holds at most one block lock, which the new
    one skips."""
    global _persist_restart
    now = time.time()
    if _PERSIST_Q.qsize() == 0 or now - _persist_last < _STUCK_S or now - _persist_restart < _STUCK_S:
        return
    with _PERSIST_LOCK:
        if now - _persist_restart < _STUCK_S:
            return
        _persist_restart = now
        threading.Thread(target=_persist_loop, name="wsds-block-persist-2", daemon=True).start()
    print(f"[wsds block-cache] persister made no progress for {now - _persist_last:.0f}s with "
          f"{_PERSIST_Q.qsize()} blocks queued; started a second persister thread", file=sys.stderr, flush=True)


def _enqueue_write(cache, name, blk, data):
    """Hand one fetched block to the shared persister. Never raises: a full queue is a counted,
    reported drop (the read already returned the bytes)."""
    global _persist_last
    _ensure_persister()
    if _persist_last == 0.0:
        _persist_last = time.time()
    try:
        _PERSIST_Q.put_nowait((cache, name, blk, data))
    except Full:
        cache.dropped += 1
        _note_drop("queue full", name, blk)
    _watchdog()


def _drain_batch(timeout=_POLL_S):
    try:
        first = _PERSIST_Q.get(timeout=timeout)
    except Empty:
        return None
    batch = {(id(first[0]), first[1], first[2]): first}
    deadline = time.time() + _BATCH_S
    while len(batch) < _BATCH_MAX:
        rem = deadline - time.time()
        if rem <= 0:
            break
        try:
            item = _PERSIST_Q.get(timeout=rem)
        except Empty:
            break
        batch[(id(item[0]), item[1], item[2])] = item
    return list(batch.values())


def _dispatch(items):
    """Group a mixed batch by cache so each root's _persist_batch still sees one sorted group
    (its fsync barrier and bitmap publish are per mirror fd)."""
    global _persist_last
    by_cache = {}
    for cache, name, blk, data in items:
        by_cache.setdefault(id(cache), (cache, []))[1].append((name, blk, data))
    for cache, batch in by_cache.values():
        try:
            cache._persist_batch(batch)
        except Exception as e:  # fsync or reopen failure of a whole mirror group
            cache.dropped += len(batch)
            _note_drop(f"batch {type(e).__name__}: {str(e)[:60]}", batch[0][0], batch[0][1])
    _persist_last = time.time()


def _persist_loop():
    while not _PERSIST_STOP.is_set():
        b = _drain_batch()
        if b:
            _dispatch(b)
    while True:  # drain what is left, then exit
        b = _drain_batch(timeout=0.01)
        if not b:
            break
        _dispatch(b)


def drain_writes(timeout=10.0):
    """Block until the shared queue is empty and its last batch is written (tests, shutdown)."""
    t0 = time.time()
    while not _PERSIST_Q.empty() and time.time() - t0 < timeout:
        time.sleep(0.005)
    time.sleep(_BATCH_S * 2 + 0.02)  # let the in-flight batch finish its fsync


class MirrorFileReader(FileReader):
    """A read-only FileReader over a block-cache mirror WITHOUT a backend: serves the blocks
    that are present and raises OSError for any that are not. For offline tools that work on
    what the cache already holds (e.g. building a seek index from mirrored shards)."""

    def __init__(self, path):
        super().__init__()
        self.path = str(path)
        self._fd = os.open(self.path, os.O_RDONLY)
        self.size, self.nblocks, self.bm_off = read_layout(self._fd)

    def present(self, offset, n):
        if n <= 0:
            return True
        lo, hi = offset // SLOT, (offset + n - 1) // SLOT
        if hi >= self.nblocks:
            return False
        return all(os.pread(self._fd, hi - lo + 1, self.bm_off + lo))

    def _raw_read(self, offset, length):
        length = max(0, min(length, self.size - offset))
        if not self.present(offset, length):
            raise OSError(f"mirror {self.path}: bytes [{offset}, {offset + length}) are not cached")
        return os.pread(self._fd, length, offset)

    def _raw_read_end(self, n):
        return self._raw_read(max(0, self.size - n), n)

    def close(self):
        super().close()
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


# module-level singleton per cache root (counters + access log only; no thread)
_CACHES = {}
_CACHES_LOCK = threading.Lock()


def get_block_cache(root, logdir=None):
    with _CACHES_LOCK:
        c = _CACHES.get(root)
        if c is None:
            c = BlockCache(root, logdir=logdir)
            _CACHES[root] = c
        return c


# ------------------------------------------------------------------------------
# Stage-3: per-worker access logging (off hot path) + eviction/compaction helpers.
# ------------------------------------------------------------------------------
ACCESS_EXT = ".arrows"           # append-only Arrow IPC stream, one per worker per cache root
ACCESS_PREFIX = "access-"
ACCESS_MERGED = "access-merged"  # compacted snapshots (Feather), never appended to
_ACCESS_SCHEMA = None


def access_schema():
    """The access-log schema. Built on first use: pyarrow is imported lazily in this module."""
    global _ACCESS_SCHEMA
    if _ACCESS_SCHEMA is None:
        import pyarrow as pa

        _ACCESS_SCHEMA = pa.schema([("object", pa.string()), ("block", pa.int32()),
                                    ("last_ts", pa.float64()), ("count", pa.int32())])
    return _ACCESS_SCHEMA


class AccessLogger:
    """Per-worker in-memory access aggregation -> batches APPENDED to one file per worker.

    (object, block) -> [last_ts, count], flushed by count/time. Each flush appends ONE record
    batch to `<logdir>/access-<worker>.arrows`, and the file is held under an exclusive flock for
    as long as this worker lives, so a compactor can tell a live log from a finished one
    (`access_log_files`) and never merges away records still being written.

    A new file per flush is what this replaces: at the 30 s interval that is ~120 files per worker
    per hour per cache root, and the four datasets had accumulated 37.8M files / 77 GB of them by
    2026-10-01. Same data, 1/120th the inodes.
    """

    def __init__(self, logdir, worker_id=None, flush_every=50000, flush_secs=30.0):
        self.logdir = logdir
        os.makedirs(logdir, exist_ok=True)
        self.worker = worker_id or _default_worker_id()
        self.flush_every = flush_every
        self.flush_secs = flush_secs
        self._agg = {}
        self._lock = threading.Lock()
        self._seq = 0
        self._last_flush = time.time()
        self._n_since = 0
        self._fh = None                  # holds the flock for this worker's lifetime
        self._writer = None              # pa.ipc.RecordBatchStreamWriter over _fh
        self.path = os.path.join(logdir, f"{ACCESS_PREFIX}{self.worker}{ACCESS_EXT}")

    def record(self, name, blk):
        now = time.time()
        with self._lock:
            e = self._agg.get((name, blk))
            if e is None:
                self._agg[(name, blk)] = [now, 1]
            else:
                e[0] = now
                e[1] += 1
            self._n_since += 1
            due = self._n_since >= self.flush_every or now - self._last_flush >= self.flush_secs
        if due:
            self.flush()

    def _open(self):
        """Open this worker's log and take the flock. A name collision (pid reuse after a crash,
        or two processes resolving to the same worker id) is resolved by suffixing -- never by
        writing into a file another process holds."""
        import fcntl

        import pyarrow as pa

        path = self.path
        for attempt in range(8):
            fh = open(path, "ab")
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                fh.close()
                path = os.path.join(self.logdir, f"{ACCESS_PREFIX}{self.worker}.{attempt}{ACCESS_EXT}")
                continue
            self.path, self._fh = path, fh
            # A fresh IPC stream per process: a file reopened after a crash just holds two
            # concatenated streams, which read_access_file walks.
            self._writer = pa.ipc.new_stream(fh, access_schema())
            return True
        return False

    def flush(self):
        with self._lock:
            if not self._agg:
                return
            snap = self._agg
            self._agg = {}
            self._n_since = 0
            self._last_flush = time.time()
            self._seq += 1
        import pyarrow as pa

        objs, blks, ts, cnt = [], [], [], []
        for (name, blk), (last_ts, count) in snap.items():
            objs.append(name)
            blks.append(blk)
            ts.append(last_ts)
            cnt.append(count)
        tbl = pa.table({"object": objs, "block": pa.array(blks, pa.int32()),
                        "last_ts": ts, "count": pa.array(cnt, pa.int32())}, schema=access_schema())
        with self._lock:
            if self._writer is None and not self._open():
                return                       # cannot own a log file: drop it, never block a read
            try:
                self._writer.write_batch(tbl.to_batches()[0] if tbl.num_rows else None)
                self._fh.flush()             # visible to a compactor without an fsync
            except Exception:
                pass

    def close(self):
        try:
            self.flush()
        except Exception:
            pass
        with self._lock:
            w, fh = self._writer, self._fh
            self._writer = self._fh = None
        for c in (w, fh):                     # EOS marker, then release the flock
            try:
                if c is not None:
                    c.close()
            except Exception:
                pass


def read_access_file(path):
    """Tables in one access log, tolerating a truncated tail (a worker killed mid-batch) and
    several concatenated streams (a log reopened by a later process). A Feather snapshot -- the
    compactor's output, or a pre-2026-10 per-flush file -- reads as a single table."""
    import pyarrow as pa
    import pyarrow.feather as feather

    if path.endswith(".feather"):
        try:
            return [feather.read_table(path)]
        except Exception:
            return []
    out = []
    try:
        fh = open(path, "rb")
    except OSError:
        return []
    with fh:
        while True:
            pos = fh.tell()
            try:
                reader = pa.ipc.open_stream(fh)
            except Exception:
                break                                  # no further stream (or a torn header)
            batches = []
            try:
                for b in reader:
                    batches.append(b)
            except Exception:
                pass                                   # truncated tail: keep the whole batches
            if batches:
                out.append(pa.Table.from_batches(batches))
            if fh.tell() <= pos:
                break
    return out


def access_log_files(logdir, include_active=False):
    """-> (files, n_active). A log whose flock is held is being appended to RIGHT NOW: it is
    skipped unless asked for, so a caller that consumes what it merged cannot unlink records a
    worker still owns."""
    import fcntl

    try:
        names = sorted(e.name for e in os.scandir(logdir)
                       if e.is_file() and e.name.startswith(ACCESS_PREFIX)
                       and (e.name.endswith(ACCESS_EXT) or e.name.endswith(".feather")))
    except FileNotFoundError:
        return [], 0
    files, active = [], 0
    for n in names:
        p = os.path.join(logdir, n)
        if n.endswith(".feather"):
            files.append(p)                            # snapshots are never held open
            continue
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            active += 1
            if include_active:
                files.append(p)
            continue
        finally:
            os.close(fd)                               # closing releases the probe lock
        files.append(p)
    return files, active


def _default_worker_id():
    import socket

    procid = os.environ.get("SLURM_PROCID")
    tag = f"n{os.environ.get('SLURM_NODEID', '0')}.r{procid}" if procid else socket.gethostname()
    return f"{tag}.{os.getpid()}"


# ---- eviction/compaction (offline; used by wsds.cache_evict) ----
def read_layout(fd):
    sz = os.fstat(fd).st_size
    magic, objsize = FOOTER.unpack(os.pread(fd, FOOT_SZ, sz - FOOT_SZ))
    if magic != MAGIC:
        raise ValueError("not a block-cache .sparse file")
    nblocks = (objsize + SLOT - 1) // SLOT
    return objsize, nblocks, nblocks * SLOT


def present_blocks(fd, nblocks, bm_off):
    bm = os.pread(fd, nblocks, bm_off)
    return {i for i, b in enumerate(bm) if b}


def compact(path, keep_blocks):
    """Offset-preserving rewrite: keep only present blocks in keep_blocks; atomic rename
    (lock-free readers see old-all-blocks or new-evicted-gone, never a torn mix)."""
    import tempfile

    fd = os.open(path, os.O_RDONLY)
    objsize, nblocks, bm_off = read_layout(fd)
    present = present_blocks(fd, nblocks, bm_off)
    keep = present & set(keep_blocks)
    total = nblocks * SLOT + nblocks + FOOT_SZ
    tfd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".compact.")
    try:
        os.ftruncate(tfd, total)
        for blk in sorted(keep):
            n = SLOT if blk < nblocks - 1 else objsize - blk * SLOT
            os.pwrite(tfd, os.pread(fd, n, blk * SLOT), blk * SLOT)
            os.pwrite(tfd, b"\x01", bm_off + blk)
        os.pwrite(tfd, FOOTER.pack(MAGIC, objsize), bm_off + nblocks)
        os.fsync(tfd)
        os.close(tfd)
        tfd = None
        os.rename(tmp, path)
        tmp = None
    finally:
        if tfd is not None:
            os.close(tfd)
        if tmp is not None:
            os.unlink(tmp)
        os.close(fd)
    return len(keep), len(present) - len(keep)
