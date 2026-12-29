import unittest
from copy import deepcopy

from tools.spectrum_report import report, exact_fallback


class SpectrumComparison(unittest.TestCase):
    def setUp(self):
        score = dict(asv_ge2e='p225', mos_original=4., wer_small_en=0.)
        self.pair = dict(content='p226_004', control=score, before=score,
                         after=dict(score, asv_ge2e='p236'),
                         old=dict(paper_full_screen=False), new=dict(paper_full_screen=True))
        self.row = dict(utterance='p225_051', before=score, after=score, pairs=[self.pair])

    def test_losing_transcript_is_not_an_identity_gain(self):
        self.assertTrue(report([self.row])['passed_rule'])
        self.pair['after'].update(asv_ge2e='p225', wer_small_en=.11)
        result = report([self.row])
        self.assertEqual(result['after']['success'],1)
        self.assertFalse(result['passed_rule'])

    def test_bad_control_duplicate_and_wrong_label(self):
        for invalid in ('bad_control','duplicate','wrong_label','missing_score'):
            row=deepcopy(self.row)
            if invalid=='bad_control':row['pairs'][0]['control']['mos_original']=2.9
            if invalid=='duplicate':row['pairs'].append(self.pair)
            if invalid=='wrong_label':row['pairs'][0]['new']['paper_full_screen']=False
            if invalid=='missing_score':row['pairs'][0]['after']['wer_small_en']=float('nan')
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):report([row])

    def test_no_controls(self):
        self.row['pairs']=[]
        result=report([self.row])
        self.assertFalse(result['passed_rule'])
        self.assertIsNone(result['interval_pp'])

    def test_rejected_candidate_reuses_original_pair_without_mutating_raw_record(self):
        choices={self.row['utterance']:{'selected':'original'}}
        fallback=exact_fallback([self.row],choices)
        self.assertEqual(report(fallback)['gains'],[])
        self.assertEqual(fallback[0]['pairs'][0]['after'],self.pair['before'])
        self.assertTrue(self.pair['new']['paper_full_screen'])
        choices[self.row['utterance']]['selected']='feedback'
        self.assertTrue(report(exact_fallback([self.row],choices))['passed_rule'])
