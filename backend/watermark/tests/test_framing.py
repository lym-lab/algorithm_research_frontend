"""Controlled boundary mapping and mocked extraction; no attack experiments."""
from dataclasses import FrozenInstanceError
from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WatermarkConfig, InsufficientCapacityError
from framing import ReframeContext, build_reframe_plan
from payload import build_repeated_watermark
from engine import extract_watermark


class FramingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = WatermarkConfig()

    def test_identity_preserves_source_tail(self):
        plan = build_reframe_plan(563712,44100,self.cfg,ReframeContext(original_sample_count=563712))
        self.assertEqual(plan.capacity.total_frames,127)
        self.assertEqual(plan.capacity.embedded_bits,64)
        self.assertEqual(plan.capacity.unused_frames,63)
        self.assertEqual(plan.capacity.tail_samples,3642)
        self.assertEqual(plan.boundaries,tuple(i*4410 for i in range(65)))
        self.assertEqual(set(plan.frame_lengths),{4410})
        self.assertEqual(set(plan.coefficient_counts),{599})
        self.assertFalse(plan.capacity_is_estimated)
        with self.assertRaises(FrozenInstanceError):
            plan.planning_sample_count=0

    def test_noninteger_lengths_and_no_accumulated_rounding(self):
        source=563712
        received=620100
        plan=build_reframe_plan(received,44100,self.cfg,ReframeContext(original_sample_count=source))
        for i,boundary in enumerate(plan.boundaries):
            ideal=Fraction(i*4410*received,source)
            self.assertLessEqual(abs(Fraction(boundary)-ideal),Fraction(1,2))
        self.assertEqual(sum(plan.frame_lengths),plan.boundaries[-1])
        self.assertEqual(len(set(plan.frame_lengths)),2)
        self.assertNotEqual(plan.boundaries[-1],64*plan.frame_lengths[0])
        for size,count in zip(plan.frame_lengths,plan.coefficient_counts):
            self.assertEqual(count,int(np.floor(.136*size)))

    def test_half_rounding_is_up(self):
        plan=build_reframe_plan(128*2205,44100,self.cfg,ReframeContext(original_sample_count=128*4410))
        self.assertEqual(plan.boundaries[1],2205)
        plan=build_reframe_plan(128*4411,44100,self.cfg,ReframeContext(original_sample_count=128*8820))
        self.assertEqual(plan.boundaries[1],2206)
        self.assertEqual(plan.boundaries[2],4411)

    def test_ratios_and_lengths(self):
        for scale in (.9,1.,1.1):
            received=int(563712*scale)
            plan=build_reframe_plan(received,44100,self.cfg,ReframeContext(length_scale=scale))
            self.assertTrue(plan.capacity_is_estimated)
            self.assertIsNone(plan.original_sample_count)
            self.assertEqual(plan.planning_sample_count,received*Fraction(str(scale)).denominator//Fraction(str(scale)).numerator)
            self.assertLessEqual(plan.boundaries[-1],received)
        # Ratio-only capacity can lose a frame because R was rounded down.
        with self.assertRaises(InsufficientCapacityError):
            build_reframe_plan(28224-1,44100,self.cfg,ReframeContext(length_scale=.1))

    def test_capacity_boundaries(self):
        for rate in (10,20):
            cfg=WatermarkConfig(embed_rate_bps=rate)
            length=cfg.frame_length(44100)
            for frames in (63,64,65):
                source=frames*length+17
                context=ReframeContext(original_sample_count=source)
                if frames==63:
                    with self.assertRaises(InsufficientCapacityError) as error:
                        build_reframe_plan(source,44100,cfg,context)
                    self.assertEqual(error.exception.capacity.unused_frames,63)
                else:
                    plan=build_reframe_plan(source*2,44100,cfg,context)
                    self.assertEqual(plan.capacity.repeat_count,1)
                    self.assertEqual(plan.capacity.unused_frames,frames-64)
                    self.assertEqual(plan.capacity.tail_samples,17)

    def test_invalid_context(self):
        for kwargs in ({},{"original_sample_count":1,"length_scale":1.},
                       *({"original_sample_count":v} for v in (0,-1,True,1.5,"64",np.inf)),
                       *({"length_scale":v} for v in (0,-1,True,"1",np.nan,np.inf))):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ReframeContext(**kwargs)

    def test_invalid_plan(self):
        for count in (0,-1,True,10.,np.inf):
            with self.assertRaises(ValueError):
                build_reframe_plan(count,44100,self.cfg,ReframeContext(length_scale=1.))
        with self.assertRaises(ValueError):
            build_reframe_plan(300000,44100,self.cfg,None)
        with self.assertRaises(ValueError):
            build_reframe_plan(300000,48000,self.cfg,ReframeContext(length_scale=1.))
        with self.assertRaisesRegex(ValueError,"shorter"):
            build_reframe_plan(1,44100,self.cfg,ReframeContext(original_sample_count=300000))
        with self.assertRaisesRegex(ValueError,"coefficients"):
            build_reframe_plan(640,44100,self.cfg,ReframeContext(original_sample_count=64*4410))

    def test_identity_extraction_compatibility(self):
        bits=build_repeated_watermark("A1B2C3D4",1,self.cfg)
        audio=np.zeros((563712,2))
        rhos=[.99 if b==0 else .8 for b in bits]
        with patch("engine.calculate_lcbc",side_effect=rhos):
            fixed=extract_watermark(audio,44100,self.cfg)
        with patch("engine.calculate_lcbc",side_effect=rhos):
            mapped=extract_watermark(audio,44100,self.cfg,reframe=ReframeContext(original_sample_count=len(audio)))
        self.assertTrue(fixed.ok)
        self.assertTrue(mapped.ok)
        self.assertEqual(fixed.blocks,mapped.blocks)
        self.assertEqual(mapped.metadata["framing_mode"],"controlled_reframe")
        self.assertEqual(mapped.metadata["source_tail_samples"],3642)
        self.assertIsNone(mapped.metadata["frame_length"])

    def test_variable_frame_dispatch_and_strict_threshold(self):
        source=563712
        received=620100
        ctx=ReframeContext(original_sample_count=source)
        plan=build_reframe_plan(received,44100,self.cfg,ctx)
        bits=build_repeated_watermark("A1B2C3D4",1,self.cfg)
        audio=np.column_stack((np.arange(received,dtype=np.float64),np.arange(received,dtype=np.float64)))
        before=audio.copy()
        rhos=[np.nextafter(self.cfg.decision_threshold,np.inf) if b==0 else self.cfg.decision_threshold for b in bits]
        with patch("engine.calculate_lcbc",side_effect=rhos) as lcbc:
            result=extract_watermark(audio,44100,self.cfg,reframe=ctx)
        self.assertTrue(result.ok,result.message)
        self.assertEqual(result.payload_hex,"A1B2C3D4")
        for index,call in enumerate(lcbc.call_args_list):
            start,end=plan.boundaries[index:index+2]
            np.testing.assert_array_equal(call.args[0],audio[start:end,0])
            self.assertEqual(len(call.args[0]),plan.frame_lengths[index])
            self.assertEqual(call.args[2],self.cfg.gamma)
        np.testing.assert_array_equal(audio,before)
        self.assertEqual(result.metadata["coefficient_counts"],plan.coefficient_counts)

    def test_ratio_only_engine_and_failure(self):
        bits=build_repeated_watermark("A1B2C3D4",1,self.cfg)
        audio=np.zeros((563712,2))
        with patch("engine.calculate_lcbc",side_effect=[.99 if b==0 else .8 for b in bits]):
            result=extract_watermark(audio,44100,self.cfg,reframe=ReframeContext(length_scale=1.))
        self.assertTrue(result.ok)
        self.assertTrue(result.metadata["capacity_is_estimated"])
        with patch("engine.calculate_lcbc",side_effect=ValueError("zero variance")):
            result=extract_watermark(audio,44100,self.cfg,reframe=ReframeContext(length_scale=1.))
        self.assertEqual(result.error_code,"EXTRACTION_FAILED")
        self.assertEqual(result.metadata["failed_frame_index"],0)
        self.assertEqual(extract_watermark(audio,44100,self.cfg,reframe={}).error_code,"INVALID_ARGUMENT")


if __name__ == "__main__":
    unittest.main()
