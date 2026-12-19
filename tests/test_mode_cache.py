"""L1 atomic single-file .npz mode cache tests (round-trip, allow_pickle=False, atomicity)."""

from __future__ import annotations

import os
import warnings

import numpy as np

from lightening_fdtd.engine import runner


def _sample_modes():
    return [
        {
            "eb": np.arange(6, dtype=np.complex128).reshape(2, 3),
            "ec": np.zeros((3, 2), np.float64),
            "neff": 3.48,
            "te": 1.0,
            "neff_im": 0.0,
            "f": 0.65,
            "kap_all": np.array([1.0, 2.0]),
            "meta": {"pol": "te", "mode": 0, "flag": True, "none": None},
        },
        {
            "eb": np.ones((2, 3), np.complex64),
            "ec": np.arange(6.0).reshape(3, 2),
            "neff": np.float64(2.1),
            "te": 0.0,
            "neff_im": 1e-9,
            "f": 0.66,
            "kap_all": np.array([0.5]),
            "meta": {"pol": "tm", "mode": 1, "flag": False, "none": None},
        },
    ]


def test_split_merge_roundtrip():
    modes = _sample_modes()
    arrays = {}
    sk = runner._split_obj(modes, arrays)
    back = runner._merge_obj(sk, arrays)
    assert np.array_equal(back[0]["eb"], modes[0]["eb"])
    assert back[0]["eb"].dtype == np.complex128
    assert back[1]["eb"].dtype == np.complex64
    assert back[0]["neff"] == 3.48 and back[0]["meta"]["flag"] is True
    assert back[1]["meta"]["none"] is None and back[1]["meta"]["mode"] == 1
    assert np.array_equal(back[0]["kap_all"], modes[0]["kap_all"])


def test_mode_save_load_bitwise(tmp_path):
    modes = _sample_modes()
    cdir = str(tmp_path / "_modes")
    runner._mode_save(cdir, "key123", modes)
    f = os.path.join(cdir, "key123.npz")
    assert os.path.isfile(f)
    # single file, no leftover temp files
    assert sorted(os.listdir(cdir)) == ["key123.npz"]
    # allow_pickle=False must succeed (no pickled objects)
    with np.load(f, allow_pickle=False) as z:
        assert "__meta__" in z.files
        assert z["__meta__"].dtype == np.uint8
    got = runner._mode_load(cdir, "key123")
    assert np.array_equal(got[0]["eb"], modes[0]["eb"])
    assert np.array_equal(got[1]["ec"], modes[1]["ec"])
    assert got[0]["neff"] == modes[0]["neff"]
    assert got[1]["meta"] == modes[1]["meta"]


def test_mode_load_missing_returns_none(tmp_path):
    assert runner._mode_load(str(tmp_path), "nope") is None


def test_mode_save_atomic_no_partial(tmp_path):
    cdir = str(tmp_path / "_modes")
    modes = _sample_modes()
    for _ in range(5):
        runner._mode_save(cdir, "k", modes)
    # only the final file remains; no .tmp leakage
    assert os.listdir(cdir) == ["k.npz"]
    got = runner._mode_load(cdir, "k")
    assert np.array_equal(got[0]["eb"], modes[0]["eb"])


def _corrupt_warns(cdir, key):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert runner._mode_load(cdir, key) is None
    assert any(issubclass(x.category, RuntimeWarning) and "corrupt" in str(x.message) for x in w), [
        str(x.message) for x in w
    ]


def test_mode_load_zero_byte_returns_none(tmp_path):
    cdir = str(tmp_path / "_modes")
    os.makedirs(cdir)
    with open(os.path.join(cdir, "k.npz"), "wb"):
        pass  # 0-byte archive
    _corrupt_warns(cdir, "k")


def test_mode_load_truncated_returns_none(tmp_path):
    cdir = str(tmp_path / "_modes")
    runner._mode_save(cdir, "k", _sample_modes())
    f = os.path.join(cdir, "k.npz")
    with open(f, "rb") as fh:
        data = fh.read()
    with open(f, "wb") as fh:
        fh.write(data[: len(data) // 2])  # truncated archive
    _corrupt_warns(cdir, "k")
