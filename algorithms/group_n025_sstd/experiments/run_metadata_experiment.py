from pathlib import Path
import sys
import copy
import tempfile
import zipfile
from io import BytesIO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata, load_metadata
from src.transforms import reconstruct_watermark
from src.secret_sharing import recover_secret
from src.encryption import decrypt
from src.metrics import ber, nc, psnr, pixel_accuracy, snr

OUT = ROOT / 'results' / 'metadata_experiment'
OUT.mkdir(parents=True, exist_ok=True)
AUDIO = ROOT / 'data/audio/sqam_processed/10s_raw'
WM = ROOT / 'data/watermarks'
TRACKS = ['s49.wav', 's59.wav', 's64.wav']
ALPHAS = [0.25, 1.0]
records, fields, sizes = [], [], []


def pcm16(x, sr):
    b = BytesIO()
    sf.write(b, x, sr, format='WAV', subtype='PCM_16')
    b.seek(0)
    return sf.read(b, dtype='float64')[0]


def read_audio(name):
    x, sr = sf.read(AUDIO / name, dtype='float64')
    assert sr == 44100 and x.shape == (441000,), name
    return x, sr


def score(track, alpha, mode, target, recovered, invalid, reference='Cameraman'):
    exact = bool(np.array_equal(target, recovered)) and invalid == 0
    records.append(dict(Audio=track, Alpha=alpha, Mode=mode, Reference=reference,
                        BER=ber(target, recovered), NC=nc(target, recovered),
                        PSNR=psnr(target, recovered), PixelAccuracy=pixel_accuracy(target, recovered),
                        InvalidPixels=invalid, ExactRecovery=exact))
    Image.fromarray(recovered.astype(np.uint8)).save(OUT / f'{Path(track).stem}_a{alpha}_{mode}_{reference}.png')
    print(track, alpha, mode, reference, 'BER=', records[-1]['BER'], 'Exact=', exact)


def extract(x, m):
    image, details = extract_watermark(x, m, selected_indices=[1, 2], return_details=True)
    return image, details['invalid_pixel_count']


def metadata_only(m, strategy):
    # No carrier, no original watermark and no true singular values are used.
    shares = []
    for seg in m['segments'][:m['k']]:
        s = np.zeros(seg['rows'], dtype=np.float64)
        if strategy == 'MaxOnly':
            s[0] = seg['s_max']
        f = reconstruct_watermark(seg['watermark'], S=s)
        shares.append(np.clip(np.rint(f), 0, 256).astype(np.uint16))
    enc = recover_secret(shares, list(range(1, m['k'] + 1)), k=m['k'])
    return decrypt((enc % 256).astype(np.uint8), m['key1'], m['key2']), int(np.count_nonzero(enc == 256))


def save_variant(path, original_path, dtype=None, compressed=True):
    with np.load(original_path, allow_pickle=False) as z:
        arrays = {name: (z[name].astype(dtype) if dtype is not None and name != 'config' else z[name]) for name in z.files}
    (np.savez_compressed if compressed else np.savez)(path, **arrays)


def main():
    target = np.array(Image.open(WM / 'cameraman_64.png').convert('L'))
    other = np.array(Image.open(WM / 'baboon_64.png').convert('L'))
    assert target.shape == other.shape == (64, 64)
    Image.fromarray(target).save(OUT / 'original_cameraman.png')
    Image.fromarray(other).save(OUT / 'original_baboon.png')
    print('R10 metadata dependency experiment: 72 planned image evaluation records')
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for track in TRACKS:
            x, sr = read_audio(track)
            unrelated, _ = read_audio('s50.wav')
            for alpha in ALPHAS:
                y, m = embed_watermark(x, target, alpha=alpha, k=2, n=4, key1=173, key2=91, seed=42)
                marked = pcm16(y, sr)
                path = tmp / 'base.npz'
                save_metadata(path, m)
                m = load_metadata(path)
                base = extract(marked, m)
                if not np.array_equal(base[0], target) or base[1] != 0:
                    raise RuntimeError(f'Baseline failed: {track}, {alpha}')
                score(track, alpha, 'Baseline', target, *base)
                # A: actual compressed ZIP members and raw array size.
                with zipfile.ZipFile(path) as archive, np.load(path, allow_pickle=False) as z:
                    for info in archive.infolist():
                        name = info.filename.removesuffix('.npy')
                        fields.append(dict(Audio=track, Alpha=alpha, Field=name,
                                           Group=name.rsplit('_', 1)[-1] if name != 'config' else 'config',
                                           ArrayBytes=z[name].nbytes, NpyBytes=info.file_size,
                                           CompressedMemberBytes=info.compress_size))
                # B: metadata-only reconstruction assumptions.
                for strategy in ['ZeroS', 'MaxOnly']:
                    score(track, alpha, strategy, target, *metadata_only(m, strategy))
                # C: wrong keys, each changed independently.
                for key in ['key1', 'key2']:
                    bad = copy.deepcopy(m)
                    bad[key] ^= 128 if key == 'key1' else 1
                    score(track, alpha, 'Wrong_' + key, target, *extract(marked, bad))
                # D: mismatch watermark and carrier metadata, evaluate against both targets.
                _, wrong = embed_watermark(unrelated, other, alpha=alpha, k=2, n=4, key1=173, key2=91, seed=43)
                wrongpath = tmp / 'wrong.npz'
                save_metadata(wrongpath, wrong)
                result = extract(marked, load_metadata(wrongpath))
                score(track, alpha, 'WrongMetadata', target, *result)
                score(track, alpha, 'WrongMetadata', other, *result, reference='Baboon')
                # E: unmarked audio and silence (not a calibrated false-positive rate).
                score(track, alpha, 'OriginalUnmarked', target, *extract(x, m))
                score(track, alpha, 'UnrelatedUnmarked', target, *extract(unrelated, m))
                score(track, alpha, 'Silence', target, *extract(np.zeros_like(x), m))
                # F: storage precision. Do not change original production module.
                for label, dtype, compress in [('Float64Compressed', None, True), ('Float64Raw', None, False), ('Float32Compressed', np.float32, True), ('Float16Compressed', np.float16, True)]:
                    variant = tmp / (label + '.npz')
                    save_variant(variant, path, dtype, compress)
                    loaded = load_metadata(variant)
                    # Promote to float64 for reconstruction to isolate storage precision.
                    for seg in loaded['segments']:
                        for name in ['U', 'Vt', 'a1']:
                            seg['watermark'][name] = seg['watermark'][name].astype(np.float64)
                    recovered, invalid = extract(marked, loaded)
                    size = variant.stat().st_size
                    sizes.append(dict(Audio=track, Alpha=alpha, Format=label, Bytes=size,
                                      RawPayloadBytes=target.nbytes, Ratio=size/target.nbytes,
                                      RelativeSaving=1-size/path.stat().st_size,
                                      BER=ber(target,recovered), NC=nc(target,recovered),
                                      InvalidPixels=invalid, ExactRecovery=bool(np.array_equal(target,recovered)) and invalid == 0))
                    if label in ['Float32Compressed', 'Float16Compressed']:
                        score(track, alpha, label, target, recovered, invalid)
                for name, data in [('records',records),('field_sizes',fields),('precision_sizes',sizes)]:
                    pd.DataFrame(data).to_csv(OUT / (name+'.csv'), index=False, encoding='utf-8-sig')
                print('Embedding SNR:', snr(x, marked))
    df = pd.DataFrame(records)
    summary = df.groupby(['Mode','Reference'], as_index=False).agg(MeanBER=('BER','mean'), MeanNC=('NC','mean'), ExactRate=('ExactRecovery','mean'), Cases=('Audio','count'))
    summary.to_csv(OUT/'summary.csv', index=False, encoding='utf-8-sig')
    p = pd.DataFrame(sizes).groupby('Format', as_index=False).agg(MeanBytes=('Bytes','mean'), MeanBER=('BER','mean'), ExactRate=('ExactRecovery','mean'), Cases=('Audio','count'))
    p.to_csv(OUT/'precision_summary.csv', index=False, encoding='utf-8-sig')
    f = pd.DataFrame(fields).groupby(['Audio','Alpha','Group'], as_index=False)['CompressedMemberBytes'].sum().groupby('Group')['CompressedMemberBytes'].mean()
    fig, ax = plt.subplots(figsize=(8,5)); f.plot.bar(ax=ax); ax.set_ylabel('Mean compressed member bytes'); ax.set_title('Metadata field storage'); fig.tight_layout(); fig.savefig(OUT/'field_storage.png',dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,6)); summary.assign(Label=summary.Mode+' / '+summary.Reference).set_index('Label').MeanBER.plot.barh(ax=ax); ax.set_xlabel('Mean BER'); fig.tight_layout(); fig.savefig(OUT/'dependency_ber.png',dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5)); p.set_index('Format').MeanBytes.plot.bar(ax=ax); ax.set_ylabel('Mean file bytes'); fig.tight_layout(); fig.savefig(OUT/'precision_storage.png',dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5)); p.set_index('Format').ExactRate.plot.bar(ax=ax); ax.set_ylim(0,1.05); ax.set_ylabel('Exact recovery rate'); fig.tight_layout(); fig.savefig(OUT/'precision_recovery.png',dpi=200); plt.close(fig)
    print('\nDependency summary:\n',summary.to_string(index=False))
    print('\nPrecision summary:\n',p.to_string(index=False))
    print('Image evaluation records:',len(df),'/ 72')
    print('Precision records:',len(sizes),'/ 24')
    assert len(df)==72 and len(sizes)==24
    print('R10 completed:',OUT)

if __name__ == '__main__':
    main()
