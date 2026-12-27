import random

import numpy as np
import pytest
import soundfile as sf
import torch

from n019.ordered_audio import OrderedLoader, cached_read, ordered_batch
from n019.vpc_eval_compat import load_wav_compat
from n019.wnt_attack import KaldiAttackDataset


def test_threaded_batch_is_exact(tmp_path, monkeypatch):
    paths = [tmp_path / f"{i}.wav" for i in range(3)]
    for i, path in enumerate(paths):
        sf.write(path, np.random.default_rng(i).uniform(-1, 1, (6000, 1)), 16000)

    class Crops:
        def __getitem__(self, i):
            start = random.randint(0, 4800)
            return load_wav_compat(paths[i], frame_offset=start, num_frames=1200)[0]

    items = [2, 1, 2, 0]
    ds = KaldiAttackDataset(
        [dict(audio=p, speaker_index=i) for i, p in enumerate(paths)],
        samples=1200, max_samples=6000, seed=19,
    )
    ds.set_epoch(3)
    rng = random.getstate()
    try:
        expected = [Crops()[i] for i in items]
        after = random.getstate()
        ref = [ds[i] for i in items]
        random.setstate(rng)
        monkeypatch.setenv("N019_AUDIO_THREADS", "6")
        result = ordered_batch(Crops(), items, [paths[i] for i in items])
        assert random.getstate() == after
        assert all(torch.equal(x, y) for x, y in zip(expected, result, strict=True))
        for (x, a), (y, b) in zip(ref, ds.__getitems__(items), strict=True):
            assert a == b and torch.equal(x, y)
        assert cached_read(paths[0]) is None
    finally:
        random.setstate(rng)


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_prefetch_preserves_epoch_and_tail(tmp_path, monkeypatch, depth):
    monkeypatch.setenv("N019_PREFETCH_DEPTH", str(depth))
    rows = []
    for i in range(7):
        p = tmp_path / f"{i}.wav"
        sf.write(p, np.random.default_rng(i).uniform(-1, 1, 2400), 16000)
        rows.append(dict(audio=p, speaker_index=i))
    ds = KaldiAttackDataset(rows, samples=900, max_samples=2400, seed=42)
    batches = [[1, 4, 3], [2, 2, 6], [0]]
    monkeypatch.setenv("N019_AUDIO_THREADS", "8")
    for epoch in (1, 2):
        ds.set_epoch(epoch)
        monkeypatch.setenv("N019_AUDIO_PREFETCH", "0")
        expected = list(OrderedLoader(ds, batch_sampler=batches))
        monkeypatch.setenv("N019_AUDIO_PREFETCH", "1")
        actual = list(OrderedLoader(ds, batch_sampler=batches))
        for (x, a), (y, b) in zip(expected, actual, strict=True):
            assert torch.equal(a, b) and torch.equal(x, y)


def test_wnt_shared_index(tmp_path, monkeypatch):
    from n019.wnt_attack import load_kaldi_rows

    root = tmp_path / "ls360"
    root.mkdir()
    for key in ("a", "b"):
        (root / f"{key}.wav").touch()
    (tmp_path / "wav.scp").write_text(f"b {root}/b.wav\na {root}/a.wav\n", encoding="utf8")
    (tmp_path / "utt2spk").write_text("a one\nb two\n")
    monkeypatch.delenv("N019_WNT_INDEX", raising=False)
    expected = load_kaldi_rows(tmp_path)
    monkeypatch.setenv("N019_WNT_INDEX", "1")
    assert load_kaldi_rows(tmp_path) == expected
    (root / "a.wav").unlink()
    with pytest.raises(FileNotFoundError):
        load_kaldi_rows(tmp_path)
