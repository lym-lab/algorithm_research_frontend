"""Exploratory A076 residual threshold 0.3; separate from the formal original method."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'algorithm_source'))
from crop_extract_tolerance import recover as _recover
from functools import partial
recover = partial(_recover, residual_tolerance=0.3)
from watermark import read_bits, read_wav, segment_length


def extract(*, reference, attacked, key):
    original, clip = read_wav(reference), read_wav(attacked)
    diagnostics = {}
    error = None
    bits = None
    try:
        recovered, _, _ = recover(original, clip, read_bits(key), diagnostics=diagnostics)
        bits = ''.join(str(int(b)) for b in recovered)
    except ValueError as exc:
        error = str(exc)
    candidates = diagnostics.get('correlation_candidates', [])
    # Estimate the clip's original start from correlation matches independently
    # of the singular-value residual filter and watermark reconstruction.
    offsets = sorted(c['segment'] * segment_length(original) - c['sample']
                     for c in candidates if c['correlation'] >= 0.98)
    located = offsets[len(offsets) // 2] if offsets else None
    return {'bits': bits, 'located_start_sample': located,
            'correlation_peak': max((c['correlation'] for c in candidates), default=None),
            'matched_segments': len(diagnostics.get('matches', [])),
            'direct_bits': diagnostics.get('direct_bits'),
            'algorithm_error': error, 'diagnostics': diagnostics,
            'location_estimator': 'median_of_correlation_candidates_ge_0.98',
            'location_candidate_count': len(offsets),
            'location_offset_min': min(offsets) if offsets else None,
            'location_offset_max': max(offsets) if offsets else None}
