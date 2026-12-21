"""Create a short licensed demonstration input and actual Stage2 diagnosis output."""
import argparse
import json
import os
from pathlib import Path

from experiments.backends import Lite
from experiments.run import decode_metrics, file_digest_open
from watermark.baseline import _read_wav, _write_wav, SAMPLE_RATE


SHA256 = "df42f51be7ccbcb67aa6ea80b9ae86dae6d609f399e54bf34d9adee0649e6129"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frontend', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    if file_digest_open(args.checkpoint) != SHA256:
        raise ValueError('Stage2 checkpoint SHA256 mismatch')
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
    backend = Lite(args.checkpoint, 'fixed')
    backend.checkpoint_metadata('formal')
    folder = args.frontend/'samples/group_a046_discretewm'
    method = args.frontend/'methods/group_a046_discretewm.json'
    sample = _read_wav(folder/'input.wav')[:2*SAMPLE_RATE]
    source = folder/'stage2-demo-input.wav'
    target = folder/'stage2-demo-output.wav'
    _write_wav(source, sample)
    bits = '10100101'
    backend.embed(source, target, bits, 42, len(sample))
    result = backend.extract(target, len(bits), 42)
    metrics = decode_metrics(result, bits, len(bits), False, False)
    config = json.loads(method.read_text(encoding='utf-8'))
    example = config['examples'][0]
    example['title'] = '真实语音 Stage2 研究诊断（2秒）'
    example['description'] = f"由原公开朗读样例裁剪2秒，Stage2实际提取 {result['watermark']}，BER {metrics['loss_missing_as_error']:.2%}；完整恢复={bool(metrics['complete_recovery'])}。"
    example['input']['src'] = 'samples/group_a046_discretewm/stage2-demo-input.wav'
    example['output']['src'] = 'samples/group_a046_discretewm/stage2-demo-output.wav'
    example['output']['label'] = 'Stage2 诊断实际输出'
    example['parameters'].update(backend='discretewm_lite_diagnostic', position_mode='fixed')
    method.write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(expected=bits, actual=result['watermark'], **metrics), ensure_ascii=False))


if __name__ == '__main__':
    main()