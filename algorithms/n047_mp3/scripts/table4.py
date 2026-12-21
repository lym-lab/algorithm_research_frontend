"""Repeat Table 4 time windows on replacement data. Keep two algorithms separate."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from n047 import paper, paper_sync
from scripts.experiment import ffmpeg, sample_paths, snr_db
from scripts.paper_sync_experiment import edited_pcm, wav_file

ROOT = Path(__file__).resolve().parents[1]
RATE = 44100
# Published second values, ordered by the recording, Quran, blue and classic columns.
TIMES = {
    'mute': [(1.3,3.12), (1.3,3.12), (6,6.5), (3,4.004)],
    'deletion': [(.78,1.56), (.78,1.56), (6,6.5), (3,4.004)],
    'insertion': [(1.04,1.56), (1.04,1.56), (6,6.5), (4,5)],
    'substitution': [(.78,1.3), (.78,1.3), (6,6.5), (5,6)],
}


def score(truth, intervals):
    """Measure overlapping PCM blocks. Paper designates edited blocks as negatives."""
    def blocks(a, b):
        return set(range(round(a*RATE)//1152, (round(b*RATE)+1151)//1152))
    target = blocks(*truth)
    found = set()
    for span in intervals:
        found.update(blocks(span['start_s'], span['end_s']))
    tn, fp, fn = len(target & found), len(target-found), len(found-target)
    return dict(paper_tn=tn, paper_fp=fp, paper_fn=fn,
                paper_tnr=tn/(tn+fp), paper_fnr=fn/(fn+tn) if found else None,
                frame_iou=tn/len(found | target),
                onset_error_ms=round(1000*abs(intervals[0]['start_s']-truth[0]),3) if intervals else None)


def evaluate(folder, src, donor, index, profile):
    folder.mkdir(parents=True, exist_ok=True)
    prepared, marked = folder/'input.mp3', folder/'marked.mp3'
    ffmpeg('-y','-i',src,'-ar',RATE,'-ac',2,'-c:a','libmp3lame','-b:a','128k','-map_metadata',-1,prepared)
    if profile == 'paper':
        recode = folder/'calibration.mp3'
        paper.recompress(prepared, recode)
        original = prepared.read_bytes()
        data, key, _ = paper.protect(original, paper.calibrate(original, recode.read_bytes()))
        marked.write_bytes(data)
    else:
        with TemporaryDirectory(dir=folder) as temp:
            scratch = Path(temp)/'marked.mp3'
            key = paper_sync.embed(prepared, scratch, preferred_magnitude=4 if profile == 'sync4' else 2)
            scratch.replace(marked)
    (folder/'experiment.key').write_text(json.dumps(key))
    pcm = ffmpeg('-i',marked,'-f','s16le','-')
    other = ffmpeg('-i',donor,'-ar',RATE,'-ac',2,'-f','s16le','-')
    rows = []
    for name in ('unchanged','pcm16',*TIMES):
        truth = TIMES[name][index] if name in TIMES else None
        output = marked
        if name != 'unchanged':
            samples = pcm
            if truth:
                start, stop = [round(t*RATE)*4 for t in truth]
                assert stop < len(pcm) and stop-start <= len(other)
                samples = edited_pcm(pcm,start,stop,name+'_reencoded',other)
            wave = folder/'edit.wav'
            wav_file(wave, samples, RATE, 2)
            output = folder/(name+'.mp3')
            ffmpeg('-y','-i',wave,'-c:a','libmp3lame','-b:a','128k','-map_metadata',-1,output)
        ffmpeg('-i',output,'-f','null','-')
        data = output.read_bytes()
        start = perf_counter()
        if profile == 'paper':
            result = paper.detect(data,key,localize_recompressed=name != 'unchanged')
        else:
            result = paper_sync.detect(data,key,same_encoder_profile=name != 'unchanged')
        result['detection_s'] = round(perf_counter()-start,4)
        if truth and result['status'] != 'unverified':
            result.update(score(truth, result.get('localization', result).get('intervals', [])))
        rows.append(dict(scenario=name, truth_s=truth, **result))
    return dict(sample=src.stem, donor=donor.stem, table_case=index+1, profile=profile, snr_db=snr_db(prepared,marked), rows=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compare', action='store_true', help='Repeat with magnitudes 2 and 4')
    parser.add_argument('--transfer', action='store_true', help='Test two magnitudes on three additional recordings')
    args = parser.parse_args()
    cache = ROOT/'.audit/paper-sync-validation'
    cache.mkdir(parents=True, exist_ok=True)
    if args.transfer:
        sources = sample_paths(cache, None, speech_ids=('1272-128104-0003','1272-141231-0000','1272-135031-0000'))
    else:
        sources = sample_paths(cache, ROOT/'upstream/MP3tamperdetection/classic15.mp3')
        assert len(sources) == 4
    result = dict(environment=platform.platform(), python=platform.python_version(),
                  ffmpeg=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0], runs=[])
    for i, (src, _) in enumerate(sources):
        donor = sources[(i+1)%len(sources)][0]
        for profile in (('sync','sync4') if args.compare or args.transfer else ('paper','sync')):
            row = evaluate(ROOT/'.audit/table4'/profile/src.stem,src,donor,i,profile)
            result['runs'].append(row)
            print(profile,src.stem,[(r['scenario'],r['status'],r.get('frame_iou')) for r in row['rows']],flush=True)
    filename = 'table4_magnitude.json' if args.compare else 'table4.json'
    if args.transfer:
        filename = 'table4_transfer.json'
    (ROOT/'results'/filename).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
