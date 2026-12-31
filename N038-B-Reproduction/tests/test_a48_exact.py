from pathlib import Path
import sys
import pytest
import numpy as np
from n038b.attacks import random_crop, crop
from n038b.a48_data import intervals, SIZE, OUT, CACHE

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mos_a48 import pair

def test_delete_is_reproducible_and_distinct_from_mute():
    x=np.arange(1,101)
    y=random_crop(x,.05,123)
    np.testing.assert_array_equal(y,random_crop(x,.05,123))
    assert len(y)==len(x) and not y[-5:].any() and np.all(y[:-5]>0)
    assert not np.array_equal(y,crop(x,.05))
    with pytest.raises(ValueError):
        random_crop(x,1,3)

def test_strict_run_and_final_interval():
    assert OUT.name==CACHE.name=='a48_exact'
    assert list(intervals(2*SIZE+1))==[(0,SIZE),(SIZE,2*SIZE+1)]

def test_listener_alignment():
    order=list(reversed(range(82)))
    doc=dict(listener='L01',kit='fixture',scores=[1,5]*41)
    manifest=dict(kit='fixture',orders={'L01':order})
    assert pair(doc,manifest)==dict(listener='L01',original=5.,marked=1.)
    for invalid in ([1]*81,[1]*81+[True],[6]*82,[0]*82):
        with pytest.raises(ValueError):
            pair(dict(doc,scores=invalid),manifest)
