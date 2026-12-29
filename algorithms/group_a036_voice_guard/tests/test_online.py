import unittest
from unittest.mock import patch

import numpy as np
from types import SimpleNamespace
from vguard import online


class OnlineProtectionTests(unittest.TestCase):
    def test_feedback_rejected_then_adaptive_uses_the_previous_waveform(self):
        pipe = SimpleNamespace(pp={}, model=None, attr=None, _ecapa=True,
                               _eval_embs=np.eye(2), eval_registry=SimpleNamespace(names=['p225', 'p226']))
        reference = np.zeros(4000, dtype=np.float32)
        fast = reference + .03125
        feedback = reference + .0625
        adaptive = reference + .125
        scores = [dict(keep=.5, probes=[.1, .1], value=.1),
                  dict(keep=.2, probes=[-.5, -.5], value=-.5),
                  dict(keep=.47, probes=[-.2, -.2], value=-.2)]
        with patch.object(online, 'staged_recover', return_value=(fast, {'trace': []})), \
             patch.object(online, 'assess', side_effect=scores), \
             patch.object(online, 'mel'), \
             patch.object(online, 'output_feedback', side_effect=[feedback, adaptive]) as opt:
            from unittest.mock import Mock
            pipe.model = Mock()
            pipe.model.content_encoder.return_value = [None]
            wave, info, _ = online.project(pipe, 'p225', None, False, reference, reference,
                (0, len(reference)), None, None, 'vg-adaptive', 300, 200, .05, lambda _: None)
        np.testing.assert_array_equal(opt.call_args.args[7], fast)
        np.testing.assert_array_equal(wave, adaptive)
        self.assertEqual(info['decisions']['vg-feedback']['status'], 'identity')
        self.assertEqual(info['snr_floor_db'], 15.)
        self.assertEqual(info['selected'], 'vg-adaptive')

    def test_insufficient_improvement_keeps_the_previous_candidate(self):
        base = {'keep': .55, 'value': .15}
        candidate = {'keep': .54, 'value': .1}
        self.assertEqual(online.decision(base, candidate), 'accepted')
        self.assertEqual(online.decision(base, candidate, adaptive=True), 'insufficient')
