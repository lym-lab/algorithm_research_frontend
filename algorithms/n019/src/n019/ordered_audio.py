from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

_batch = ContextVar("n019_loaded_audio", default=None)


@lru_cache(maxsize=1)
def _pool(threads):
    return ThreadPoolExecutor(max_workers=threads, thread_name_prefix="wav-read")


def _decode(path):
    data, rate = sf.read(BytesIO(Path(path).read_bytes()), dtype="float32", always_2d=True)
    if not data.size:
        raise ValueError(f"Empty audio: {path}")
    return torch.from_numpy(data.mean(axis=1, dtype=np.float32)), rate


def cached_read(path):
    batch = _batch.get()
    if batch is None:
        return None
    return batch.get(str(path))


class _Ahead(list):
    """标记预取队列的状态。"""


def _lookahead(batches, depth=1):
    from collections import deque

    it = iter(batches)
    queue = deque()
    while True:
        while len(queue) <= depth:
            indices = next(it, None)
            if indices is None:
                break
            batch = _Ahead(indices)
            batch.pending = {}
            queue.append(batch)
        if not queue:
            return
        batch = queue.popleft()
        batch.upcoming = tuple(queue)
        yield batch
        batch.pending.clear()
        batch.upcoming = ()


def _enable(iterator):
    if os.environ.get("N019_AUDIO_PREFETCH") == "1" and iterator._num_workers == 0:
        # 先由 SpeechBrain 跳过已训练的批次，再启动预取。
        depth = max(1, min(4, int(os.environ.get("N019_PREFETCH_DEPTH", "1"))))
        iterator._sampler_iter = _lookahead(iterator._sampler_iter, depth)
    return iterator


class OrderedLoader(torch.utils.data.DataLoader):
    def __iter__(self):
        return _enable(super().__iter__())


def ordered_batch(dataset, indices, paths):
    threads = int(os.environ.get("N019_AUDIO_THREADS", "0"))
    if threads <= 0 or torch.utils.data.get_worker_info() is not None:
        return [dataset[i] for i in indices]
    keys = list(dict.fromkeys(str(p) for p in paths))
    pool = _pool(threads)
    pending = getattr(indices, "pending", {})
    for key in keys:
        if key not in pending:
            pending[key] = pool.submit(_decode, key)
    for upcoming in getattr(indices, "upcoming", ()):
        if upcoming.pending:
            continue
        for i in upcoming:
            path = (dataset.rows[i]["audio"] if hasattr(dataset, "rows")
                    else dataset.data[dataset.data_ids[i]]["wav"])
            key = str(path)
            if key not in upcoming.pending:
                upcoming.pending[key] = pool.submit(_decode, key)
    decoded = {key: pending[key].result() for key in keys}
    token = _batch.set(decoded)
    try:
        return [dataset[i] for i in indices]
    finally:
        _batch.reset(token)


def install_speechbrain():
    from speechbrain.dataio.dataloader import SaveableDataLoader

    if os.environ.get("N019_AUDIO_PREFETCH") == "1" and not getattr(SaveableDataLoader, "_n019_prefetch", False):
        original_iter = SaveableDataLoader.__iter__

        def prefetched_iter(loader):
            iterator = original_iter(loader)
            if isinstance(loader.dataset, DynamicItemDataset) and loader.batch_sampler is not None:
                return _enable(iterator)
            return iterator

        SaveableDataLoader.__iter__ = prefetched_iter
        SaveableDataLoader._n019_prefetch = True
    from speechbrain.dataio.dataset import DynamicItemDataset

    if os.environ.get("N019_RESUME_MIN_STEP"):
        from speechbrain.core import Brain
        original = Brain.on_fit_start

        def recover(self):
            original(self)
            step = int(self.optimizer_step)
            if step < int(os.environ["N019_RESUME_MIN_STEP"]):
                raise RuntimeError("Checkpoint did not restore the expected training progress")
            scheduler = self.hparams.lr_annealing
            lr = self.optimizer.param_groups[0]["lr"]
            # 验证结束后记录的是下一批的学习率。
            expected = scheduler.clr(step + int(self.step == 0))
            if abs(expected - lr) > 1e-10:
                raise RuntimeError(f"Unexpected checkpoint lr {lr} at step {step}")
            scheduler.clr_iterations = float(step)
            scheduler.current_lr = lr
            print("ORDERED_RESUME", step, self.step, lr, flush=True)

        Brain.on_fit_start = recover

    def fetch(ds, indices):
        if not len(indices) or "wav" not in ds.data[ds.data_ids[indices[0]]]:
            return [ds[i] for i in indices]
        return ordered_batch(ds, indices, (ds.data[ds.data_ids[i]]["wav"] for i in indices))

    if not hasattr(DynamicItemDataset, "__getitems__"):
        DynamicItemDataset.__getitems__ = fetch
