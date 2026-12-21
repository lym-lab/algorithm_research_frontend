"""Checks for the A074 course adapter; only the real inference test needs weights."""
import json
import unittest
from pathlib import Path

import torch
import course_api as api

ROOT = Path(__file__).resolve().parents[2]
METHOD = ROOT / 'public/methods/a074.json'
MODEL = api.ROOT / 'runs/night_2000/best.pt'


@unittest.skipUnless(METHOD.exists(), 'Run in the course repository')
class CourseAdapterTest(unittest.TestCase):
    def setUp(self):
        self.method = json.loads(METHOD.read_text(encoding='utf8'))
        self.example = self.method['examples'][0]
        self.params = self.example['parameters']
        self.audio = (ROOT / 'public' / self.example['input']['src']).read_bytes()

    def test_catalog_and_examples(self):
        index = json.loads((METHOD.parent / 'index.json').read_text(encoding='utf8'))
        self.assertEqual(index.count(self.method['id'] + '.json'), 1)
        self.assertEqual(self.params, {p['name']:p['default'] for p in self.method['parameters']})
        for key in ('input','output'):
            self.assertTrue((ROOT / 'public' / self.example[key]['src']).is_file())

    def test_parameter_validation(self):
        for name, value in [('bits','1'),('mode','unknown'),('lag',70001),
                            ('lag',True),('fade','other'),('order','unknown')]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                api.process(None, self.audio, {**self.params, name:value})

    @unittest.skipUnless(MODEL.exists(), 'Download the formal weights first')
    def test_sample_and_blind_read(self):
        torch.set_num_threads(4)
        model, length = api.load(MODEL, 'cpu')
        self.assertEqual(length, 500000)
        _, files = api.process(model, self.audio, self.params)
        self.assertEqual(set(files), {'base.wav','combined.wav','report.json'})
        report = json.loads(files['report.json'])
        self.assertEqual(report['parameters'], self.params)
        self.assertEqual(report['lag'], self.params['lag'])
        _, result = api.process(model, files['combined.wav'],
                                {**self.params, 'mode':'read', 'bits':'0'*100, 'lag':0, 'fade':'clean'})
        self.assertEqual(json.loads(result['report.json'])['bits'], report['combined']['bits'])
        self.assertGreaterEqual(report['correct_bits']['combined'], 99)
