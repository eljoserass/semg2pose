"""Stream recordings out of the full 431 GiB emg2pose tar and keep a compact 50 Hz copy.

The full dataset is one tar on S3. With an index of the tar (name, offset, size of every member,
shipped in `resources/`), any single recording can be fetched with an HTTP range request, without
downloading the rest. Each recording (~20 MB of raw 2 kHz EMG + angles) is reduced in memory to
a ~0.3 MB `.npz`:

    ang  (T, 20) float16   joint angles in degrees, 50 Hz
    emg  (T, 48) float16   log RMS envelope of the 16 channels in 3 bands (20-90, 90-200, 200-450 Hz), 50 Hz
    ok   (T,)    bool      inverse-kinematics tracking valid (eroded by 150 ms on each side)

and the raw bytes are dropped. Files already on disk (mini or partial dataset) are read locally.
On Colab, `save_shards` / `restore_shards` persist the cache to Google Drive as a few big files.
"""

import gzip
import http.client
import io
import json
import shutil
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal

from semg2pose.data import FS

HOST = "fb-ctrl-oss.s3.amazonaws.com"
TAR_PATH = "/emg2pose/emg2pose_dataset.tar"
INDEX_PATH = Path(__file__).parent / "resources" / "emg2pose_tar_index.json.gz"

STEP = 40                      # 2 kHz -> 50 Hz
FS_C = FS // STEP              # 50 Hz
BANDS = [(20, 90), (90, 200), (200, 450)]
ENV_WINDOW_S = 0.05            # RMS window
ERODE_S = 0.15                 # drop frames this close to an IK failure
N_EMG_FEATURES = 16 * len(BANDS)
_SOS = [signal.butter(4, b, btype="bandpass", fs=FS, output="sos") for b in BANDS]


def load_index(path=INDEX_PATH):
    """{recording file name without .hdf5: (byte offset of its data, size in bytes)}."""
    with gzip.open(path, "rt") as f:
        rows = json.load(f)
    return {name: (offset, size) for name, offset, size in rows}


def compact(source):
    """Reduce one recording (path or file-like .hdf5) to the 50 Hz arrays described above."""
    with h5py.File(source, "r") as f:
        ts = f["emg2pose"]["timeseries"][:]
    emg = ts["emg"].astype(np.float32)
    angles = ts["joint_angles"]
    ok = ~np.all(np.isclose(angles, 0), axis=1)
    n_erode = int(ERODE_S * FS)
    bad = np.convolve(~ok, np.ones(2 * n_erode + 1), mode="same") > 0
    centres = np.arange(0, len(emg), STEP)
    half = int(ENV_WINDOW_S * FS) // 2
    lo, hi = np.clip(centres - half, 0, len(emg)), np.clip(centres + half, 0, len(emg))
    feats = []
    for sos in _SOS:
        x = signal.sosfiltfilt(sos, emg, axis=0)
        csum = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x.astype(np.float64) ** 2, axis=0)])
        power = (csum[hi] - csum[lo]) / (hi - lo)[:, None]     # moving mean of x^2, only at the 50 Hz frames
        feats.append(np.log1p(np.sqrt(np.clip(power, 0, None))))
    return {"ang": np.degrees(angles[centres]).astype(np.float16),
            "emg": np.hstack(feats).astype(np.float16),
            "ok": ~bad[centres]}


class _Fetcher:
    """One keep-alive HTTPS connection per thread; range-GET one tar member into memory."""

    def __init__(self, index):
        self.index = index
        self.local = threading.local()

    def get(self, name):
        offset, size = self.index[name]
        for attempt in range(6):
            reused = getattr(self.local, "conn", None) is not None
            try:
                if not reused:
                    self.local.conn = http.client.HTTPSConnection(HOST, timeout=120)
                self.local.conn.request("GET", TAR_PATH, headers={"Range": f"bytes={offset}-{offset + size - 1}"})
                r = self.local.conn.getresponse()
                data = r.read()
                if r.status != 206 or len(data) != size:
                    raise IOError(f"status {r.status}, {len(data)}/{size} bytes")
                return data
            except Exception as ex:  # noqa: BLE001  (network errors of any kind: retry)
                self.local.conn = None
                if attempt == 5:
                    raise
                if reused and isinstance(ex, (ConnectionResetError, BrokenPipeError)):
                    continue        # S3 closed an idle keep-alive connection: reconnect at once, quietly
                print(f"retry {name}: {ex}", flush=True)
                time.sleep(2 + 2 * attempt)


def build_cache(filenames, cache_dir, local_dirs=(), n_threads=8, index=None, verbose=True):
    """Make sure `cache_dir/<filename>.npz` exists for every recording in `filenames`.

    Recordings found as `<local_dir>/<filename>.hdf5` are read from disk, the rest are streamed from
    S3. Returns one row per recording: filename, source ("cache", "local" or "s3"), raw MB, seconds.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_dirs = [Path(d) for d in local_dirs if Path(d).exists()]
    todo, rows = [], []
    for name in filenames:
        if (cache_dir / f"{name}.npz").exists():
            rows.append({"filename": name, "source": "cache", "raw_mb": 0.0, "seconds": 0.0})
        else:
            todo.append(name)
    fetcher = None
    if any(not any((d / f"{n}.hdf5").exists() for d in local_dirs) for n in todo):
        fetcher = _Fetcher(index if index is not None else load_index())

    def work(name):
        t = time.time()
        local = next((d / f"{name}.hdf5" for d in local_dirs if (d / f"{name}.hdf5").exists()), None)
        if local is not None:
            arrays, src, mb = compact(local), "local", local.stat().st_size / 1e6
        else:
            raw = fetcher.get(name)
            arrays, src, mb = compact(io.BytesIO(raw)), "s3", len(raw) / 1e6
        tmp = cache_dir / f"{name}.tmp.npz"
        np.savez(tmp, **arrays)
        tmp.replace(cache_dir / f"{name}.npz")
        return {"filename": name, "source": src, "raw_mb": mb, "seconds": time.time() - t}

    t0, done_mb = time.time(), 0.0
    with ThreadPoolExecutor(n_threads) as pool:
        futures = [pool.submit(work, n) for n in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            done_mb += row["raw_mb"]
            if verbose and (i % 25 == 0 or i == len(todo)):
                el = time.time() - t0
                print(f"{i}/{len(todo)} recordings, {done_mb / 1e3:.2f} GB raw in {el:.0f} s "
                      f"({done_mb / max(el, 1e-9):.0f} MB/s)", flush=True)
    return pd.DataFrame(rows)


def load_compact(cache_dir, filename):
    with np.load(Path(cache_dir) / f"{filename}.npz") as z:
        return {k: z[k] for k in z.files}


# Google Drive's FUSE mount on Colab breaks under thousands of small parallel writes ("Transport endpoint is
# not connected"), so on Colab the cache lives on the VM's disk and is persisted to Drive as a few big tar
# files ("shards"), written once each and extracted at the start of the next session.

def save_shards(cache_dir, filenames, shard_dir, per_shard=1000):
    """Pack these cached recordings into new uncompressed tars of <= `per_shard` files in `shard_dir`.

    Each tar is built on the local disk next to `cache_dir` and then copied in one go. Returns the shard paths.
    """
    cache_dir, shard_dir = Path(cache_dir), Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    filenames, paths = list(filenames), []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for i in range(0, len(filenames), per_shard):
        part = filenames[i:i + per_shard]
        path = shard_dir / f"shard-{stamp}-{i // per_shard:03d}-{len(part)}.tar"
        tmp = cache_dir.parent / f"{path.name}.tmp"
        with tarfile.open(tmp, "w") as tar:
            for name in part:
                tar.add(cache_dir / f"{name}.npz", arcname=f"{name}.npz")
        shutil.copyfile(tmp, path)
        tmp.unlink()
        paths.append(path)
    return paths


def restore_shards(shard_dir, cache_dir):
    """Extract every shard in `shard_dir` into `cache_dir`, skipping recordings already there.

    Returns the set of recording names (without .npz) that the shards hold, extracted now or not.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    held = set()
    for shard in sorted(Path(shard_dir).glob("shard-*.tar")):
        with tarfile.open(shard) as tar:
            for m in tar.getmembers():
                name = Path(m.name).name                      # flat names only, nothing outside cache_dir
                if not (m.isfile() and name.endswith(".npz")):
                    continue
                if not (cache_dir / name).exists():
                    with tar.extractfile(m) as src, open(cache_dir / f"{name}.tmp", "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    (cache_dir / f"{name}.tmp").replace(cache_dir / name)
                held.add(name[:-len(".npz")])
    return held
