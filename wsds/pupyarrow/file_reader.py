from __future__ import annotations

import asyncio
import contextvars
import inspect
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

BLOCK_SIZE = 8192  # 8kB minimum sync read size
MIN_ASYNC_READ = 4096  # 4kB minimum async read size
ASYNC_CACHE_MAX_BYTES = int(os.environ.get("WSDS_ASYNC_CACHE_MAX_BYTES", 8 * 1024 * 1024))
# Additional attempts after the initial presigned range request. Set to zero
# when tail latency matters more than recovering transient S3 failures.
S3_PRESIGNED_RETRIES = max(0, int(os.environ.get("WSDS_S3_PRESIGNED_RETRIES", 3)))
# aiohttp otherwise defaults to a 300-second total request timeout, which is
# also the DataLoader timeout used by AED.  One stuck S3 range request can
# then make a healthy worker appear dead.  Keep each attempt bounded so the
# retry policy can recover within the caller's deadline.
S3_PRESIGNED_TIMEOUT_SECONDS = float(os.environ.get("WSDS_S3_PRESIGNED_TIMEOUT_SECONDS", 30))
S3_PRESIGNED_CONNECT_TIMEOUT_SECONDS = float(
    os.environ.get("WSDS_S3_PRESIGNED_CONNECT_TIMEOUT_SECONDS", 10)
)
VERBOSE = False

PRESIGN_EXPIRES = 3600  # presigned URL lifetime (seconds)
_PRESIGN_REFRESH = 0.8  # re-presign after this fraction of the lifetime


@dataclass
class _Region:
    """A coalesced read region covering one or more buffer descriptors."""

    offset: int
    length: int
    members: list[tuple[int, int, int]]  # list of (abs_offset, start_in_region, end_in_region)


def _coalesce_regions(items: list[tuple[int, int]], gap_threshold: int = 64 * 1024) -> list[_Region]:
    """Merge nearby reads into larger contiguous fetches.

    items: list of (absolute_offset, length) pairs.
    Returns _Region objects with members referencing back to the original offsets.
    """
    if not items:
        return []

    sorted_items = sorted(items, key=lambda x: x[0])

    regions: list[_Region] = []
    cur_offset = sorted_items[0][0]
    cur_end = cur_offset + sorted_items[0][1]
    cur_members: list[tuple[int, int, int]] = [(sorted_items[0][0], 0, sorted_items[0][1])]

    for abs_offset, length in sorted_items[1:]:
        item_end = abs_offset + length
        if abs_offset <= cur_end + gap_threshold:
            member_start = abs_offset - cur_offset
            cur_members.append((abs_offset, member_start, member_start + length))
            cur_end = max(cur_end, item_end)
        else:
            regions.append(_Region(offset=cur_offset, length=cur_end - cur_offset, members=cur_members))
            cur_offset = abs_offset
            cur_end = item_end
            cur_members = [(abs_offset, 0, length)]

    regions.append(_Region(offset=cur_offset, length=cur_end - cur_offset, members=cur_members))
    return regions


class FileReader:
    """Base class for reading bytes from a file.

    Sync reads use a two-slot cache (forward + tail).
    Async reads use a range cache with plan mode for coalesced IO.

    Subclasses implement _raw_read, _raw_read_end, and optionally _async_read_impl.

    IO stats (io_time, io_count, io_bytes, cache_hits) are always tracked.
    """

    def __init__(self):
        # Sync caches
        self._fwd_start: int = 0
        self._fwd_data: bytes = b""
        self._tail_data: bytes = b""
        self._verbose = VERBOSE
        self._async_first = False  # subclasses that track IO in _async_read_impl set this
        self.io_time: float = 0.0
        self.io_count: int = 0
        self.io_bytes: int = 0
        self.cache_hits: int = 0

        # Async plan mode (per-task via contextvar)
        self._planned: contextvars.ContextVar[bool] = contextvars.ContextVar("_planned", default=False)
        self._pending: list[tuple[int, int, int, asyncio.Future]] = []  # (offset, actual, length, future)
        self._cache: list[tuple[int, bytes]] = []  # (offset, data) ranges
        self._cache_bytes = 0

    def _cache_put(self, offset: int, data: bytes) -> None:
        if not data or len(data) > ASYNC_CACHE_MAX_BYTES:
            return
        self._cache.append((offset, data))
        self._cache_bytes += len(data)
        while self._cache_bytes > ASYNC_CACHE_MAX_BYTES:
            _, evicted = self._cache.pop(0)
            self._cache_bytes -= len(evicted)

    def read(self, offset: int, length: int) -> bytes:
        """Read length bytes at absolute offset, using forward cache."""
        fwd_end = self._fwd_start + len(self._fwd_data)
        if self._fwd_data and offset >= self._fwd_start and offset + length <= fwd_end:
            self.cache_hits += 1
            start = offset - self._fwd_start
            return self._fwd_data[start : start + length]
        actual_length = self._pad_length(offset, length, max(length, BLOCK_SIZE))
        t0 = time.monotonic()
        self._fwd_data = self._raw_read(offset, actual_length)
        dt = time.monotonic() - t0
        if not self._async_first:
            self.io_time += dt
            self.io_count += 1
            self.io_bytes += len(self._fwd_data)
        if self._verbose:
            print(
                f"[IO] read offset={offset} reqn={length} len={actual_length} got={len(self._fwd_data)} {dt * 1000:.1f}ms"
            )
        self._fwd_start = offset
        return self._fwd_data[:length]

    def read_end(self, offset: int, length: int) -> bytes:
        """Read length bytes relative to end of file.

        offset is negative (e.g. -6 means '6 bytes before EOF').
        """
        needed = -offset
        if self._tail_data and needed <= len(self._tail_data):
            self.cache_hits += 1
            start = len(self._tail_data) + offset
            return self._tail_data[start : start + length]
        actual_n = max(needed, BLOCK_SIZE)
        t0 = time.monotonic()
        self._tail_data = self._raw_read_end(actual_n)
        dt = time.monotonic() - t0
        if not self._async_first:
            self.io_time += dt
            self.io_count += 1
            self.io_bytes += len(self._tail_data)
        if self._verbose:
            print(f"[IO] read_end reqn={length} n={actual_n} got={len(self._tail_data)} {dt * 1000:.1f}ms")
        start = len(self._tail_data) + offset
        return self._tail_data[start : start + length]

    def _pad_length(self, offset: int, length: int, padded: int) -> int:
        """How far read() may extend a request of `length` bytes to fill its forward cache
        (`padded` = max(length, BLOCK_SIZE)). A backend where the padding could cost a network
        request overrides this (see CachedFileReader)."""
        return padded

    def _raw_read(self, offset: int, length: int) -> bytes:
        """Read length bytes at absolute offset. May return fewer near EOF."""
        raise NotImplementedError

    def _raw_read_end(self, n: int) -> bytes:
        """Read the last n bytes of the file. May return fewer if file is smaller."""
        raise NotImplementedError

    # -- Async IO with range cache and plan mode --------------------------------

    async def async_read(self, offset: int, length: int) -> bytes:
        """Async read with range cache and optional plan mode.

        Every read fetches at least MIN_ASYNC_READ bytes and caches the result.
        In plan mode, reads are deferred and coalesced on flush().
        """
        # Check range cache
        for c_off, c_data in self._cache:
            if offset >= c_off and offset + length <= c_off + len(c_data):
                self.cache_hits += 1
                s = offset - c_off
                return c_data[s : s + length]

        actual = max(length, MIN_ASYNC_READ)

        if not self._planned.get():
            # Eager mode: read directly
            data = await self._async_read_impl(offset, actual)
            self._cache_put(offset, data)
            return data[:length]

        # Plan mode: submit and await future
        fut = asyncio.get_running_loop().create_future()
        self._pending.append((offset, actual, length, fut))
        return await fut

    async def flush(self):
        """Coalesce pending reads, execute, resolve futures."""
        if not self._pending:
            return
        items = [(off, actual) for off, actual, _, _ in self._pending]
        regions = _coalesce_regions(items)
        fetched = await asyncio.gather(*[self._async_read_impl(r.offset, r.length) for r in regions])

        data_map: dict[int, bytes] = {}
        for region, data in zip(regions, fetched):
            self._cache_put(region.offset, data)
            for abs_offset, start, end in region.members:
                data_map[abs_offset] = data[start:end]

        for offset, _actual, length, fut in self._pending:
            fut.set_result(data_map[offset][:length])
        self._pending.clear()

    def clear_cache(self):
        """Clear the async range cache."""
        self._cache.clear()
        self._cache_bytes = 0

    @property
    def has_pending(self) -> bool:
        return len(self._pending) > 0

    async def _async_read_impl(self, offset: int, length: int) -> bytes:
        """Actual async IO. Default runs _raw_read in a thread executor.

        Subclasses with native async IO (S3, Modal) override this.
        """
        return await asyncio.get_event_loop().run_in_executor(None, self._raw_read, offset, length)

    def close(self):
        """Release the read caches. The forward cache holds max(request, BLOCK_SIZE) bytes and the
        tail cache the same again, so a closed reader that some caller still references must not
        keep them alive (a training loader raises BLOCK_SIZE to 512 KB: 1 MB per reader)."""
        self._fwd_data = b""
        self._tail_data = b""
        self._fwd_start = 0
        self._cache.clear()


class LocalFileReader(FileReader):
    """FileReader backed by a local file via os.pread."""

    def __init__(self, path: str | Path):
        super().__init__()
        self.path = str(path)
        self._fd = os.open(self.path, os.O_RDONLY)

    def _raw_read(self, offset: int, length: int) -> bytes:
        return os.pread(self._fd, length, offset)

    def _raw_read_end(self, n: int) -> bytes:
        size = os.fstat(self._fd).st_size
        return os.pread(self._fd, n, max(size - n, 0))

    def close(self):
        super().close()
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


# Shared aiohttp sessions for presigned reads, one per event loop (a session
# is bound to the loop it was created on). Sized for multi-shard fan-out.
_http_sessions: dict[int, tuple[asyncio.AbstractEventLoop, object]] = {}


def _close_http_sessions():
    """Close shared sessions at interpreter exit (each on its own loop)."""
    for loop, session in _http_sessions.values():
        if not session.closed and loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(session.close(), loop).result(timeout=5)
            except Exception:
                pass
    _http_sessions.clear()


async def _get_http_session():
    import atexit

    import aiohttp

    loop = asyncio.get_running_loop()
    entry = _http_sessions.get(id(loop))
    if entry is None or entry[1].closed:
        if not _http_sessions:
            atexit.register(_close_http_sessions)
        session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=512),
            timeout=aiohttp.ClientTimeout(
                total=S3_PRESIGNED_TIMEOUT_SECONDS,
                connect=S3_PRESIGNED_CONNECT_TIMEOUT_SECONDS,
            ),
        )
        _http_sessions[id(loop)] = (loop, session)
        return session
    return entry[1]


_presign_fallback_warned = False


class S3FileReader(FileReader):
    """FileReader backed by S3 range requests.

    Async-first: _async_read_impl is the canonical implementation.
    Sync _raw_read calls into _async_read_impl via the background event loop.

    Takes a pre-created aiobotocore S3 client (not a session) so that
    SSL context and connection pool setup is amortized across readers.

    Data reads default to a presigned URL + plain aiohttp range GETs, which
    bypasses botocore's per-request CPU overhead (~3-5x request throughput at
    high concurrency). The botocore client is kept for presigning and as an
    automatic fallback when presigned requests fail with auth errors.
    ``presigned=False`` or WSDS_S3_PRESIGNED=0 (global kill switch) forces
    all reads through botocore.
    """

    def __init__(self, client, bucket: str, key: str, presigned: bool | None = None):
        super().__init__()
        self._async_first = True
        self._client = client  # aiobotocore S3 client (already entered)
        self._bucket = bucket
        self._key = key
        # Burn-in switch — remove once proven in production; the 401/403
        # auto-fallback in _presigned_read stays regardless.
        if os.environ.get("WSDS_S3_PRESIGNED", "").lower() in ("0", "false", "no"):
            self._presigned = False
        else:
            self._presigned = True if presigned is None else bool(presigned)
        self._url: str | None = None
        self._url_deadline = 0.0

    async def _presign(self) -> None:
        """Sign a GET URL for the object. Range headers are not part of the
        SigV4 signature, so one URL serves reads at any offset."""
        res = self._client.generate_presigned_url(
            "get_object", Params={"Bucket": self._bucket, "Key": self._key}, ExpiresIn=PRESIGN_EXPIRES
        )
        self._url = await res if inspect.isawaitable(res) else res
        self._url_deadline = time.monotonic() + PRESIGN_EXPIRES * _PRESIGN_REFRESH

    async def _presigned_read(self, offset: int, length: int) -> bytes | None:
        """Range GET via the presigned URL, with transient-error retries.

        Returns None after a persistent auth failure, latching presigned mode
        off so the caller falls back to botocore requests."""
        import aiohttp

        session = await _get_http_session()
        headers = {"Range": f"bytes={offset}-{offset + length - 1}"}
        auth_retried = False
        for attempt in range(S3_PRESIGNED_RETRIES + 1):
            if self._url is None or time.monotonic() > self._url_deadline:
                await self._presign()
            try:
                async with session.get(self._url, headers=headers) as r:
                    if r.status in (401, 403):
                        if auth_retried:
                            break  # fresh URL also rejected — latch off below
                        auth_retried = True
                        self._url = None  # force re-presign (e.g. expired)
                        continue
                    r.raise_for_status()
                    return await r.read()
            except aiohttp.ClientResponseError as e:
                if e.status < 500 or attempt == S3_PRESIGNED_RETRIES:
                    raise
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if attempt == S3_PRESIGNED_RETRIES:
                    raise
            await asyncio.sleep(0.1 * 2**attempt)

        global _presign_fallback_warned
        if not _presign_fallback_warned:
            _presign_fallback_warned = True
            print(
                f"[wsds] presigned S3 reads rejected with auth errors (s3://{self._bucket}/{self._key}); "
                "falling back to botocore requests. Set WSDS_S3_PRESIGNED=0 to disable presigned reads.",
                file=sys.stderr,
            )
        self._presigned = False
        return None

    async def _botocore_read(self, offset: int, length: int) -> bytes:
        resp = await self._client.get_object(
            Bucket=self._bucket, Key=self._key, Range=f"bytes={offset}-{offset + length - 1}"
        )
        async with resp["Body"] as stream:
            return await stream.read()

    async def _async_read_impl(self, offset: int, length: int) -> bytes:
        t0 = time.monotonic()
        data = None
        if self._presigned:
            data = await self._presigned_read(offset, length)
        if data is None:
            data = await self._botocore_read(offset, length)
        dt = time.monotonic() - t0
        self.io_time += dt
        self.io_count += 1
        self.io_bytes += len(data)
        if self._verbose:
            print(f"[S3] async_read offset={offset} req={length} got={len(data)} {dt * 1000:.1f}ms")
        return data

    async def _async_read_end(self, n: int) -> bytes:
        t0 = time.monotonic()
        resp = await self._client.get_object(Bucket=self._bucket, Key=self._key, Range=f"bytes=-{n}")
        async with resp["Body"] as stream:
            data = await stream.read()
        dt = time.monotonic() - t0
        self.io_time += dt
        self.io_count += 1
        self.io_bytes += len(data)
        if self._verbose:
            print(f"[S3] async_read_end req={n} got={len(data)} {dt * 1000:.1f}ms")
        return data

    def _raw_read(self, offset: int, length: int) -> bytes:
        return _get_io_loop().run(self._async_read_impl(offset, length))

    def _raw_read_end(self, n: int) -> bytes:
        return _get_io_loop().run(self._async_read_end(n))


def mirror_name(bucket: str, key: str, flat: bool = True) -> str:
    """Cache-mirror name (without the .sparse extension) for an S3 object. The mirror keeps
    the object's key path, so shards that share a basename across deliveries/batches
    (common: `shard_<id>_<lang>_<n>_audio` restarts per delivery) never share a mirror, and
    the cache tree reads like the bucket: <root>/<delivery>/<lang>_batch_N/source/audio/<shard>.wsds.sparse.
    Non-flat additionally prefixes the bucket (one tree serving several buckets)."""
    key = key.lstrip("/")
    return key if flat else f"{bucket}/{key}"


class CachedFileReader(FileReader):
    """Read-through block cache in front of ANY FileReader (block_cache.BlockCache).

    Bytes are served from a local sparse mirror `<cache_root>/<name>.sparse` when present;
    a miss fetches ONE coalesced range from the inner reader (a run of missing 128 KiB
    blocks -> one ranged GET), returns it, and persists the blocks in the background so
    the next reader of the same object -- in this process, another worker, or another
    node -- finds them on disk. The inner reader is built lazily by `inner_factory`, so an
    object whose working set is already mirrored never opens a connection at all.

    `size_fn` gives the object's length (a HEAD request for S3); it is consulted only
    when the mirror does not exist yet -- afterwards the mirror's footer has it.

    Sizing/eviction is out of band: the cache root is bounded by `wsds.cache_evict`
    (LRU over the per-worker access logs written to `logdir`, if given)."""

    _RETRY_TRIES = 4
    _RETRY_BACKOFF = (0.5, 2.0, 6.0)

    def __init__(self, inner_factory, size_fn, cache_root: str, name: str, logdir: str | None = None):
        super().__init__()
        from .block_cache import get_block_cache

        self._inner_factory = inner_factory
        self._inner = None
        self._size_fn_impl = size_fn
        self._name = name
        self.block_cache = get_block_cache(cache_root, logdir=logdir)
        self._size = None
        self._mirror = None  # this reader OWNS the mirror fd; it closes when the reader is dropped
        self.fetches = 0     # backend range requests actually issued (misses after coalescing)
        self.fetch_bytes = 0

    @property
    def inner(self) -> FileReader:
        if self._inner is None:
            self._inner = self._inner_factory()
        return self._inner

    def _mirror_handle(self):
        """Open this reader's mirror once, on first use, and keep it for the reader's lifetime."""
        m = self._mirror
        if m is None:
            m = self._mirror = self.block_cache.open_mirror(self._name, self._size_fn)
        return m

    def _size_fn(self) -> int:
        return int(self._size_fn_impl())

    def _fetch_range(self, start: int, nbytes: int) -> bytes:
        """One backend range read, with retries. Object stores drop streams mid-body now and
        then (IncompleteRead, connection resets); without a retry one such drop killed a
        DataLoader worker. After the last attempt the error is re-raised as OSError so
        per-sample guards can skip the item."""
        last = None
        for i in range(self._RETRY_TRIES):
            try:
                data = self.inner._raw_read(start, nbytes)
                self.fetches += 1
                self.fetch_bytes += len(data)
                return data
            except Exception as e:  # botocore/aiohttp streaming + socket errors
                last = e
                name = type(e).__name__
                if not any(k in name for k in ("Streaming", "IncompleteRead", "Connection", "Protocol",
                                                 "Timeout", "EndpointConnection", "ReadTimeout", "SSLError",
                                                 "ServerDisconnected", "Payload")):
                    raise
                if i < self._RETRY_TRIES - 1:
                    time.sleep(self._RETRY_BACKOFF[i])
        raise OSError(f"range fetch failed after {self._RETRY_TRIES} tries ({self._name} "
                      f"[{start}, {start + nbytes})): {type(last).__name__}: {str(last)[:120]}")

    def _get_size(self) -> int:
        if self._size is None:
            self._size = self.block_cache.object_size(self._mirror_handle())
        return self._size

    def _pad_length(self, offset: int, length: int, padded: int) -> int:
        """Keep the read-ahead padding inside blocks the mirror already holds.

        A caller may raise BLOCK_SIZE (a training loader uses 512 KB for a slow filesystem). On
        a mirror warmed for exactly the byte ranges a job will read, a read ending near the end
        of a warmed run then dragged up to four uncached blocks after it from the backend: 60%
        of one run's backend requests were this padding. The requested bytes are always read in
        full; only the speculative tail stops at the first block that is not cached. A read
        that starts in a cold block keeps the full padding (it is one coalesced request)."""
        if padded <= length:
            return padded
        from .block_cache import SLOT

        m = self._mirror_handle()
        if not self.block_cache._bit(m, offset // SLOT):
            return padded
        end = offset + length
        pad_end = min(offset + padded, m.size)
        blk = end // SLOT
        while blk * SLOT < pad_end and self.block_cache._bit(m, blk):
            blk += 1
        return max(length, min(padded, max(end, blk * SLOT) - offset))

    def _raw_read(self, offset: int, length: int) -> bytes:
        return self.block_cache.read_range(self._mirror_handle(), offset, length, self._fetch_range)

    def _raw_read_end(self, n: int) -> bytes:
        size = self._get_size()
        start = max(0, size - n)
        return self.block_cache.read_range(self._mirror_handle(), start, size - start, self._fetch_range)

    # -- async path (FeatherFile.async_record_batch, LazyBuffer.async_*): misses are awaited ----
    async def _async_fetch_range(self, start: int, nbytes: int) -> bytes:
        last = None
        for i in range(self._RETRY_TRIES):
            try:
                data = await self.inner._async_read_impl(start, nbytes)
                self.fetches += 1
                self.fetch_bytes += len(data)
                return data
            except Exception as e:
                last = e
                name = type(e).__name__
                if not any(k in name for k in ("Streaming", "IncompleteRead", "Connection", "Protocol",
                                                 "Timeout", "EndpointConnection", "ReadTimeout", "SSLError",
                                                 "ServerDisconnected", "Payload")):
                    raise
                if i < self._RETRY_TRIES - 1:
                    await asyncio.sleep(self._RETRY_BACKOFF[i])
        raise OSError(f"range fetch failed after {self._RETRY_TRIES} tries ({self._name} "
                      f"[{start}, {start + nbytes})): {type(last).__name__}: {str(last)[:120]}")

    async def _async_read_impl(self, offset: int, length: int) -> bytes:
        loop = asyncio.get_running_loop()
        # One-off, blocking setup (the object-size HEAD when creating a mirror; the client build
        # when opening the inner reader) goes through _IOLoop.run and so cannot run ON the loop:
        # do it on a worker thread, once, while the loop keeps serving. The inner reader is only
        # built when this read actually misses.
        if self._mirror is None:
            await loop.run_in_executor(None, self._mirror_handle)
        if self._inner is None and not self.block_cache.covers(self._mirror, offset, length):
            await loop.run_in_executor(None, lambda: self.inner)
        return await self.block_cache.async_read_range(self._mirror, offset, length, self._async_fetch_range)

    def close(self):
        """Drop the read caches (base), this reader's mirror handle (its fd closes with it) and
        the inner reader, if one was ever opened."""
        super().close()
        self._mirror = None
        self._size = None
        inner, self._inner = self._inner, None
        if inner is not None:
            try:
                inner.close()
            except Exception:
                pass


class CachedS3FileReader(CachedFileReader):
    """S3FileReader behind the block-sparse cache: `CachedS3FileReader(client, bucket, key,
    cache_root)`. The object size comes from one HEAD request the first time a mirror is
    created; the S3 reader itself is only built on the first miss.

    `name` is the mirror path relative to `cache_root` (default `mirror_name(bucket, key, flat)`);
    WSS3Shard passes the dataset's own column layout, <partition>/<subdir>/<shard>.wsds, so the
    mirror sits next to the partition's other column shards (and next to a full local copy)."""

    def __init__(self, client, bucket: str, key: str, cache_root: str, logdir: str | None = None,
                 flat: bool = True, *, name: str | None = None, presigned: bool | None = None):
        self._client = client
        self._bucket = bucket
        self._key = key
        super().__init__(
            lambda: S3FileReader(self.client, bucket, key, presigned=presigned),
            self._head_size,
            cache_root,
            name if name is not None else mirror_name(bucket, key, flat),
            logdir=logdir,
        )

    @property
    def client(self):
        """The real S3 client. A lazy handle (ws_s3_shard._LazyS3Client) is resolved HERE, on the
        caller's thread: resolving it builds the client through the IO loop, which must not
        happen from inside a coroutine already running on that loop."""
        mat = getattr(self._client, "_materialise", None)
        if mat is not None:
            self._client = mat()
        return self._client

    def _head_size(self) -> int:
        client = self.client

        async def _head():
            res = client.head_object(Bucket=self._bucket, Key=self._key)
            res = await res if inspect.isawaitable(res) else res   # aiobotocore or boto3 client
            return int(res["ContentLength"])

        return _get_io_loop().run(_head())


class _IOLoop:
    """A persistent event loop running on a dedicated daemon thread.

    Used for async-first readers (S3, Modal). Callers on the main thread
    (or Jupyter, or another loop) are never blocked by "loop already running"
    errors."""

    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    def run(self, coro):
        """Submit *coro* to the background loop and block until it completes."""
        if threading.current_thread() is self._thread:
            # Blocking on a future that can only complete on THIS thread would hang forever
            # (e.g. building an S3 client from inside a read coroutine). Fail loudly instead.
            coro.close()
            raise RuntimeError("_IOLoop.run() called from the IO loop thread: await the coroutine instead")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def close(self):
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()


# Module-level singleton — created on first use.
_io_loop: _IOLoop | None = None
_io_loop_lock = threading.Lock()


def _get_io_loop() -> _IOLoop:
    global _io_loop
    if _io_loop is None:
        with _io_loop_lock:
            if _io_loop is None:
                _io_loop = _IOLoop()
    return _io_loop


class ModalFileReader(FileReader):
    """FileReader backed by Modal Volume range requests via gRPC + aiohttp.

    Async-first: _async_read_impl is the canonical implementation using native
    async gRPC for metadata and aiohttp for presigned URL downloads.
    Sync _raw_read calls into _async_read_impl via the background event loop.

    All async work runs on a shared daemon-thread event loop (see
    ``_IOLoop``) so it works regardless of whether the caller already
    has a running loop (Jupyter, Modal synchronizer, etc.)."""

    def __init__(self, vol, path: str):
        super().__init__()
        self._async_first = True
        self._vol = vol
        self._path = path
        self._size: int | None = None
        self._loop = _get_io_loop()
        self._aiohttp_session = None

    @classmethod
    def from_name(cls, volume_name: str, path: str) -> "ModalFileReader":
        """Create a reader for *path* inside the named Modal Volume."""
        loop = _get_io_loop()
        vol = loop.run(cls._hydrate(volume_name))
        reader = cls(vol, path)
        return reader

    @staticmethod
    async def _hydrate(volume_name: str):
        from modal.volume import _Volume

        vol = _Volume.from_name(volume_name)
        await vol.hydrate()
        return vol

    async def _get_range(self, start: int, length: int):
        from modal_proto import api_pb2

        req = api_pb2.VolumeGetFile2Request(
            volume_id=self._vol.object_id,
            path=self._path,
            start=start,
            len=length,
        )
        return await self._vol._client.stub.VolumeGetFile2(req)

    async def _get_aiohttp_session(self):
        if self._aiohttp_session is None:
            import aiohttp

            self._aiohttp_session = aiohttp.ClientSession()
        return self._aiohttp_session

    async def _async_fetch_urls(self, resp) -> bytes:
        """Download presigned block URLs concurrently via aiohttp."""
        session = await self._get_aiohttp_session()
        tasks = [self._fetch_one(session, url) for url in resp.get_urls]
        chunks = await asyncio.gather(*tasks)
        return b"".join(chunks)

    @staticmethod
    async def _fetch_one(session, url: str) -> bytes:
        async with session.get(url) as r:
            r.raise_for_status()
            return await r.read()

    def _ensure_size(self) -> int:
        """Fetch the total file size (cached after first call)."""
        if self._size is None:
            resp = self._loop.run(self._get_range(0, 1))
            self._size = resp.size
        return self._size

    async def _async_read_impl(self, offset: int, length: int) -> bytes:
        """Native async: gRPC for range metadata, aiohttp for URL downloads."""
        resp = await self._get_range(offset, length)
        if self._size is None:
            self._size = resp.size
        return await self._async_fetch_urls(resp)

    def _raw_read(self, offset: int, length: int) -> bytes:
        return self._loop.run(self._async_read_impl(offset, length))

    def _raw_read_end(self, n: int) -> bytes:
        size = self._ensure_size()
        offset = max(size - n, 0)
        return self._raw_read(offset, size - offset)

    async def _async_close(self):
        if self._aiohttp_session is not None:
            await self._aiohttp_session.close()
            self._aiohttp_session = None

    def close(self):
        if self._aiohttp_session is not None:
            self._loop.run(self._async_close())
