import atexit
import os
import re
import struct
import threading
import typing
from typing import TYPE_CHECKING, Optional, Tuple
from urllib.parse import urlparse

from . import shardcache
from pupyarrow.file_reader import CachedS3FileReader, LocalFileReader, ObjectUnavailableError, S3FileReader
from pupyarrow.reader import FeatherFile, LazyBinaryArray, LazyBuffer, LazyStringArray
from .utils import WSShardCorruptedError, WSShardMissingError
from .ws_decode import decode_sample
from .ws_shard import WSShardInterface

if TYPE_CHECKING:
    from .ws_dataset import WSDataset


_s3_clients: dict[tuple[str | None, ...], tuple[typing.Any, typing.Any]] = {}
_s3_clients_pid: int | None = None
_s3_clients_atexit_pid: int | None = None
_s3_clients_lock = threading.Lock()


def _close_s3_clients():
    """Close this process's shared aiobotocore clients at interpreter exit."""
    if _s3_clients_pid != os.getpid():
        return

    from pupyarrow.file_reader import _get_io_loop

    for _, ctx in _s3_clients.values():
        try:
            _get_io_loop().run(ctx.__aexit__(None, None, None))
        except Exception:
            pass
    _s3_clients.clear()


def create_s3_client(link=None):
    """Create a shared aiobotocore S3 client.

    Reads `endpoint_url` and AWS credentials from `link` (falling back to the
    WSDS_S3_ENDPOINT_URL env var for the endpoint). Returns the entered client
    and its context manager (for cleanup). The client should be shared across
    all S3FileReader instances.

    signature_version is pinned to SigV4, which e.g. Backblaze B2 requires.

    Each request is bounded: 15 s to connect and 30 s per read (botocore's defaults are 60 s
    each), up to 10 attempts with adaptive client-side rate limiting, which is what handles a
    store that answers "SlowDown". One stuck GET in a DataLoader worker otherwise holds a
    training rank for minutes, until the other ranks' watchdogs kill the job. Override with
    WSDS_S3_CONNECT_TIMEOUT, WSDS_S3_READ_TIMEOUT (seconds) and WSDS_S3_MAX_ATTEMPTS.
    """
    from aiobotocore.session import AioSession
    from botocore.config import Config

    from pupyarrow.file_reader import _get_io_loop

    global _s3_clients_pid, _s3_clients_atexit_pid

    link = link or {}
    endpoint_url = link.get("endpoint_url") or os.environ.get("WSDS_S3_ENDPOINT_URL")
    client_key = (
        endpoint_url,
        link.get("aws_access_key_id"),
        link.get("aws_secret_access_key"),
        link.get("aws_session_token"),
        link.get("region_name"),
    )

    with _s3_clients_lock:
        pid = os.getpid()
        if _s3_clients_pid != pid:
            # A DataLoader worker may be forked after its parent opened S3.
            # Its inherited client is tied to the parent's event loop, so do
            # not reuse or close it from the child process.
            _s3_clients.clear()
            _s3_clients_pid = pid
            _s3_clients_atexit_pid = None

        existing = _s3_clients.get(client_key)
        if existing is not None:
            return existing

        if _s3_clients_atexit_pid != pid:
            atexit.register(_close_s3_clients)
            _s3_clients_atexit_pid = pid

        kwargs = {"config": Config(
            max_pool_connections=50,
            signature_version="s3v4",
            connect_timeout=float(os.environ.get("WSDS_S3_CONNECT_TIMEOUT", "15")),
            read_timeout=float(os.environ.get("WSDS_S3_READ_TIMEOUT", "30")),
            retries={"max_attempts": int(os.environ.get("WSDS_S3_MAX_ATTEMPTS", "10")), "mode": "adaptive"},
        )}
        if endpoint_url:
            kwargs["endpoint_url"] = endpoint_url
        for k in ("aws_access_key_id", "aws_secret_access_key", "aws_session_token", "region_name"):
            if link.get(k):
                kwargs[k] = link[k]
        if "region_name" not in kwargs and endpoint_url:
            # SigV4 embeds the region in the credential scope, so it must match
            # the endpoint. Derive it from "s3.<region>.<provider>" hostnames
            # (e.g. s3.us-east-005.backblazeb2.com); real regions contain "-",
            # which also excludes bare hosts like s3.amazonaws.com.
            m = re.match(r"https?://s3\.([a-z0-9-]+)\.", endpoint_url)
            if m and "-" in m.group(1):
                kwargs["region_name"] = m.group(1)
        ctx = AioSession().create_client("s3", **kwargs)
        client = _get_io_loop().run(ctx.__aenter__())
        _s3_clients[client_key] = (client, ctx)
        return client, ctx


def build_link_key(prefix: str, partition: str, subdir: str, shard: str) -> str:
    """Construct the storage key/path for a shard as link readers resolve it:
    normpath(prefix / partition / subdir / <shard>.wsds) with leading "../"
    stripped — partitions are relative to the index, but bucket/volume paths
    are absolute from their root. Shared by WSS3Shard, WSModalShard and
    support_scripts/make_s3_link.py (which validates the exact keys reads use).
    """
    parts = [p for p in (prefix, partition, subdir, f"{shard}.wsds") if p]
    key = os.path.normpath("/" + "/".join(parts)).lstrip("/")
    return key


class _LazyS3Client:
    """Stands in for an S3 client; materialises the real one (create_s3_client, shared per
    process and endpoint/credentials) on first use.

    Attribute access is the trigger, so `client.get_object(...)`, `client.exceptions.ClientError`
    and friends all work unchanged, while a shard whose bytes are all local -- a full .wsds copy
    or a fully populated cache mirror -- never builds one. Resolve it on a normal thread: building
    the client goes through the IO loop, so touching the handle from a coroutine on that loop
    deadlocks (CachedS3FileReader.client and the tier-3 path below do this). Building a client is the dominant cost
    of opening a cached shard otherwise (SSL context + connection pool, seconds the first time in
    a process, milliseconds after) and every client retained by a reader is ~0.3 MB.
    """
    __slots__ = ("_link", "_client")

    def __init__(self, link=None):
        self._link = dict(link or {})
        self._client = None

    def _materialise(self):
        if self._client is None:
            self._client, _ = create_s3_client(self._link)
        return self._client

    def __getattr__(self, name):                  # only for names not in __slots__
        return getattr(self._materialise(), name)

    def __reduce__(self):                         # picklable: rebuild the handle, not the client
        return (_LazyS3Client, (self._link,))


CACHE_POLICY = "cache-policy.json"      # wsds.cachectl writes it; its presence enables access logs


class WSS3Shard(WSShardInterface):
    """A shard reader that loads data from S3 via aiobotocore range requests.

    Uses pupyarrow's FeatherFile with an S3FileReader so that only the
    IPC footer and the specific batch(es) needed are fetched, rather than
    downloading the entire shard file.

    Three tiers, decided per shard at open (see _resolve_cache):
      1. a FULL local .wsds at the shard's own column path under the dataset root is always
         preferred (free and always correct);
      2. with `"cache": true` in the .wsds-link, a block-sparse mirror next to it
         (<path>.sparse) serves cached blocks locally and fills misses from S3;
      3. otherwise plain S3 range requests.
    """

    def __init__(self, dataset: "WSDataset", bucket: str, key: str, shard_ref: Optional[Tuple[str, str]]=None,
                 s3_client=None, cache: Optional[dict]=None):
        self.dataset = dataset
        self.shard_ref = shard_ref
        self.bucket = bucket
        self.key = key
        # Read-through cache config (see _resolve_cache). from_link resolves it from the
        # .wsds-link `cache` field.
        self._cache = cache if cache is not None else self._resolve_cache({}, dataset)

        self._local_path = self._find_local_shard(dataset, key, self._cache.get("subdir", "audio"), shard_ref)
        if self._local_path is not None:
            self._reader = LocalFileReader(self._local_path)          # tier 1: full local shard
            self._feather = FeatherFile(self._reader)
        else:
            if s3_client is None:
                s3_client = _LazyS3Client()          # built only if a byte actually misses
            root = self._cache.get("root")
            ring = self._cache.get("ring")
            name = self._shard_relpath(key, self._cache.get("subdir", "audio"), shard_ref)

            def remote_reader():
                if root:
                    # tier 2: mirror = the shard's own column path, <partition>/<subdir>/<shard>.wsds.sparse
                    return CachedS3FileReader(s3_client, bucket, key, root, logdir=self._cache.get("logdir"), name=name)
                # tier 3: cold S3. S3FileReader uses the client inside coroutines on the IO loop,
                # where a lazy handle cannot be resolved (see _LazyS3Client): resolve it now.
                client = s3_client._materialise() if isinstance(s3_client, _LazyS3Client) else s3_client
                return S3FileReader(client, bucket, key)

            droot = root or self._dataset_root(dataset)
            if droot:
                # With a ring (declared by the link, or $WSDS_SHARDCACHE) the cluster's node-local
                # copies of the mirror are asked first, and the reader above only sees what they
                # cannot serve (wsds.shardcache). The mirror path names the shard on the nodes.
                self._reader = shardcache.wrap(os.path.join(droot, name), remote_reader, declared=ring)
            else:
                self._reader = remote_reader()
            # The footer of a remote shard is NOT read here: it is opened by the first access that needs
            # a row (see _feather). Audio with a seek index never needs one: WSSample.get_audio reads the
            # blob by the byte range the index gives (blob()). 2026-12-03: on B2 the per-shard metadata
            # requests were most of the requests that hung past an 8 s deadline in a training loader.
            self._s3_client = s3_client

        # cache
        self._batch = None

    def _open_feather(self):
        s3_client = getattr(self, "_s3_client", None)
        try:
            self._feather_obj = FeatherFile(self._reader)
        except ObjectUnavailableError as err:
            raise WSShardMissingError(str(err))
        except struct.error as err:                    # the footer is not a flatbuffer, see _get_batch
            raise WSShardCorruptedError(f"{self._s3_path()}: unreadable footer ({err})")
        except Exception as err:
            if s3_client is not None and isinstance(err, s3_client.exceptions.ClientError):
                raise WSShardMissingError.from_s3(s3_client, self.key, self.bucket, err)
            raise
        return self._feather_obj

    @property
    def _feather(self):
        """The shard's Arrow file (footer parsed). A remote shard opens it only when something asks
        for a row, not when the shard object is made."""
        f = getattr(self, "_feather_obj", None)
        if f is None and getattr(self, "_reader", None) is not None:
            f = self._open_feather()
        return f

    @_feather.setter
    def _feather(self, value):
        self._feather_obj = value

    @property
    def batch_size(self):
        b = getattr(self, "_batch_size", None)
        if b is None:
            b = self._batch_size = int(self._feather.schema.custom_metadata["batch_size"])
        return b

    def blob(self, column: str, offset: int, length: int):
        """The value of a binary column given its ABSOLUTE byte range in the shard file (what a seek
        index stores as audio_offset / audio_length), decoded like get_sample would. Reads no footer
        and no batch metadata: the range goes straight to the shard's reader."""
        lb = LazyBuffer(self._reader, int(offset), int(length))
        lb._optimal_read_size = 2 * 1024 * 1024
        # The range is trusted only if it starts like an audio file. Two cases seen 2026-12-03 where it does not, both of which
        # opened as garbage and were skipped by the loader: shards written with Arrow buffer compression (the 2026-03 zh
        # deliveries: 8-byte length + zstd frame at the offset), and an index whose offsets do not match the remote copy of
        # the shard (delivery-2025_podcasts ja). None sends the caller to the row path, which reads the shard's own metadata.
        h = bytes(lb.read_range(0, min(16, int(length))))
        known = (h[:3] == b"ID3" or (len(h) > 1 and h[0] == 0xFF and h[1] & 0xE0 == 0xE0) or h[4:8] == b"ftyp"
                 or h[:4] in (b"OggS", b"fLaC", b"RIFF", b"FORM", b"\x1a\x45\xdf\xa3")
                 or h[:5] == b"#!AMR")     # ~4% of delivery-20251120 ha_batch_0: took the row path until 2026-12-23
        if not known:
            return None
        return decode_sample(column, lb)


    @staticmethod
    def _resolve_cache(link, dataset):
        """Effective read-through cache config. Declarative and OPINIONATED:
        `"cache": true` in the .wsds-link is the only switch, everything else follows
        the dataset's normal column layout (symlink pieces elsewhere if the bytes must
        live on another volume):

          - the audio column of a shard lives where every other column of that shard
            lives: <dataset_root>/<partition>/<subdir>/<shard>.wsds (`subdir` is the
            column dir the .wsds-link names, default "audio"; partition is "" for
            unpartitioned datasets, giving the plain <dataset_root>/audio/<shard>.wsds);
          - tier 1: a FULL local shard at that path is ALWAYS preferred, cache on or off;
          - tier 2: the block-sparse mirror is that same path + ".sparse", i.e. it sits
            next to the partition's metadata shards. Extensions differ, so eviction
            (globs *.sparse) and tier-1 (looks at .wsds) never confuse the two, and
            shard names that repeat across partitions never collide;
          - access logs live at <dataset_root>/<subdir>/.access, but ONLY when the dataset
            has opted into eviction with a <dataset_root>/cache-policy.json (see
            wsds.cachectl). They exist solely to feed the LRU evictor, and logging for an
            evictor that is not registered is pure cost: unconditional logging left 37.8M
            files and 77 GB of .access snapshots across four datasets by 2026-10-01, none
            of which anything had ever read.
        """
        subdir = link.get("subdir") or "audio"
        base = {"subdir": subdir}
        if link.get("shardcache"):                       # node shard cache, see wsds.shardcache
            base["ring"] = link["shardcache"]
        if not link.get("cache") or os.environ.get("WSDS_S3_BLOCK_CACHE") == "0":
            # block cache off; tier 1 still applies. WSDS_S3_BLOCK_CACHE=0 overrides the link (2026-12-03: machines whose local
            # disk is far smaller than the data, e.g. a rented cluster: the mirrors filled a 2 TB disk in 3 h and killed the run)
            return base
        droot = WSS3Shard._dataset_root(dataset)
        if not droot:
            return base
        cfg = {**base, "root": droot}
        if os.path.exists(os.path.join(droot, CACHE_POLICY)):     # opted into eviction
            cfg["logdir"] = os.path.join(droot, subdir, ".access")
        return cfg

    @staticmethod
    def _dataset_root(dataset):
        root = getattr(dataset, "dataset_root", None)
        return str(root) if root else None

    @staticmethod
    def _shard_relpath(key, subdir="audio", shard_ref=None):
        """The shard's audio column path relative to the dataset root:
        <partition>/<subdir>/<shard>.wsds (partition may climb with `..`, as index dirs
        such as indices/source reference ../../<delivery>/<batch>/source)."""
        partition, shard = shard_ref if shard_ref else ("", os.path.basename(key)[:-5])
        return os.path.normpath(os.path.join(partition or "", subdir, f"{shard}.wsds"))

    @staticmethod
    def _find_local_shard(dataset, key, subdir="audio", shard_ref=None):
        """Resolve a full local .wsds shard for this S3 key, or None: the shard's own
        column path <dataset_root>/<partition>/<subdir>/<shard>.wsds (see _resolve_cache)."""
        root = WSS3Shard._dataset_root(dataset)
        if not root:
            return None
        cand = os.path.join(root, WSS3Shard._shard_relpath(key, subdir, shard_ref))
        return cand if os.path.exists(cand) else None

    def close(self):
        """Release this shard's reader: its read buffers, its sparse-mirror fd and the S3
        reader if one was opened. Without it, evicting a shard from the open-shard cache
        frees nothing (measured: +58 MB per 1000 crops of retained read buffers)."""
        r = getattr(self, "_reader", None)
        self._reader = None
        self._feather = None
        self._batch = None
        if r is not None:
            try:
                r.close()
            except Exception:
                pass

    @classmethod
    def from_s3_url(cls, dataset: "WSDataset", url: str, shard_ref: Optional[Tuple[str, str]]=None, s3_client=None):
        """Construct from an s3://bucket/key URL."""
        parsed = urlparse(url)
        if parsed.scheme != "s3":
            raise ValueError(f"expected s3:// URL, got: {url}")
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        return cls(dataset, bucket, key, shard_ref=shard_ref, s3_client=s3_client)

    @classmethod
    def get_columns(cls, link, dataset):
        """Return columns provided by this S3 link."""
        if "columns" in link:
            return {col: col for col in link["columns"]}
        columns = cls._discover_columns_from_s3(link)
        return {col: col for col in columns if col != "__key__"}

    @classmethod
    def from_link(cls, link, dataset, shard_ref):
        """Create an S3 shard from a link spec."""
        partition, shard = shard_ref
        key = build_link_key(link.get("prefix", ""), partition, link.get("subdir", ""), shard)
        s3_client = _LazyS3Client(link)   # a local or fully mirrored shard never builds a client
        return cls(dataset, link["bucket"], key, shard_ref=shard_ref, s3_client=s3_client,
                   cache=cls._resolve_cache(link, dataset))

    @classmethod
    def _discover_columns_from_s3(cls, link):
        """Read one shard's footer from S3 to discover column names."""
        from pupyarrow.file_reader import _get_io_loop

        bucket = link["bucket"]
        prefix = link["prefix"]
        s3_client, _ = create_s3_client(link)

        async def _discover():
            response = await s3_client.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=10)
            for obj in response.get("Contents", []):
                if obj["Key"].endswith(".wsds"):
                    reader = S3FileReader(s3_client, bucket, obj["Key"])
                    feather = FeatherFile(reader)
                    return feather.schema.names
            raise ValueError(f"No .wsds files found in s3://{bucket}/{prefix}")

        return _get_io_loop().run(_discover())

    def _s3_path(self) -> str:
        return f"s3://{self.bucket}/{self.key}"

    def _num_batches(self) -> int:
        return self._feather.num_record_batches

    def _get_batch(self, index: int):
        try:
            return self._feather.record_batch(index)
        except ObjectUnavailableError as err:  # the store keeps failing on this shard: skip it
            raise WSShardMissingError(str(err))
        except struct.error as err:
            # The batch's metadata message is not a flatbuffer: the bytes read for it are wrong (a bad
            # block in a cache mirror, or a damaged object). 2026-12-22: this reached a training loader
            # as a bare struct.error, which nothing there treats as "skip this shard", and took a rank
            # down four times in one night.
            raise WSShardCorruptedError(f"{self._s3_path()}: record batch {index} has unreadable metadata ({err})")

    def _shard_name(self) -> str:
        return self._s3_path()

    def get_sample(self, column: str, offset: int, raw: bool = False) -> typing.Any:
        if self._batch is None or offset < self._start or offset >= self._end:
            self._batch = self._locate_batch(offset)

        j = offset - self._start
        if j >= self._batch.num_rows:
            raise IndexError(f"{offset} is out of range for shard {self._s3_path()}")
        try:
            col = self._batch.column(column)
        except KeyError:
            raise KeyError(f"column {column} not found in shard {self._s3_path()}")
        data = col[j]
        if data is None or isinstance(col, LazyStringArray):
            # nulls and string columns already materialize to Python values
            return data
        if raw:
            return data
        try:
            if isinstance(col, LazyBinaryArray):
                data._optimal_read_size = 2 * 1024 * 1024
                return decode_sample(column, data)
        except Exception as e:
            raise ValueError(f"Failed to decode column {column} in shard {self._s3_path()} (offset {offset}): {e}")
        return data

    def __repr__(self):
        r = f"WSS3Shard('{self._s3_path()}')"
        if self._batch:
            r += f" # cached_region = [{self._start}, {self._end}]"
        return r
