"""
Tests for mtt/selection/lepton_iso.py: the modes against the definitions of the isolation study
(``iso_study_reduced.iso_configs``, per high-pt lepton) and against the former inline block of ``ttbar_res_sel``.
"""

import awkward as ak
import numpy as np

from mtt.selection.lepton_iso import (
    FALLBACK_MODES, LEPTON_ISO_MODES, fallback_pass, is_high_pt, lepton_iso_pass, lepton_iso_pass_high, lepton_tag,
)

N, WP, MU = 40000, 0.99, 2
rng = np.random.default_rng(3)
pt_regime = rng.integers(0, 3, N)
channel_id = rng.integers(0, 3, N)
high = (pt_regime == 2) & (channel_id != 0)
# the 2D cut passes everything that is not a high-pt lepton with a defined channel
pass_2d = np.where(high, rng.random(N) < 0.5, True)
EV = ak.Array({
    "lepton_2d_pass": pass_2d, "lepton_ak8_matched": rng.random(N) < 0.7, "lepton_ak8_score": rng.random(N),
    "pt_regime": pt_regime, "channel_id": channel_id,
    "lepton_pfiso_id": np.where(channel_id == MU, rng.integers(1, 7, N), -1),
    "lepton_mvaiso_wp80": np.where(channel_id == 1, rng.integers(0, 2, N), -1),
})


def study_configs(m, p2, tag, fb):
    """iso_study_reduced.iso_configs (numpy)"""
    return {
        "2d": p2,
        "union": np.where(m, p2 | tag, p2),
        "hybrid": np.where(m, tag, p2),
        "ml_strict": np.where(m, tag, False),
        "ml_loose": np.where(m, tag, True),
        "union_fb": np.where(m, p2 | tag, fb),
        "hybrid_fb": np.where(m, tag, fb),
        "fb_only": fb,
    }


def test_modes_match_the_study_on_high_pt_leptons():
    m = np.asarray(EV.lepton_ak8_matched)
    tag = m & (np.asarray(EV.lepton_ak8_score) > WP)
    fb = np.where(channel_id == MU, np.asarray(EV.lepton_pfiso_id) >= 4, np.asarray(EV.lepton_mvaiso_wp80) == 1)
    ref = study_configs(m, pass_2d, tag, fb)
    assert set(ref) == set(LEPTON_ISO_MODES)
    for mode in LEPTON_ISO_MODES:
        got = np.asarray(lepton_iso_pass_high(EV, mode, WP, mu_channel_id=MU))
        assert (got[high] == ref[mode][high]).all(), mode


def test_selector_function_passes_everything_that_is_not_high_pt():
    for mode in LEPTON_ISO_MODES:
        got = np.asarray(lepton_iso_pass(EV, mode, WP, mu_channel_id=MU))
        assert got[~high].all(), mode


def test_first_five_modes_equal_the_former_inline_block():
    p2, matched, score = EV.lepton_2d_pass, EV.lepton_ak8_matched, EV.lepton_ak8_score
    is_high = (EV.pt_regime == 2) & (EV.channel_id != 0)
    tag = matched & (score > WP)
    old = {
        "2d": p2,
        "union": p2 | (is_high & tag),
        "hybrid": ak.where(is_high & matched, tag, p2),
        "ml_strict": ~is_high | tag,
        "ml_loose": ~is_high | tag | ~matched,
    }
    for mode, ref in old.items():
        assert ak.all(lepton_iso_pass(EV, mode, WP) == ref), mode


def test_fallback_kinds_and_tag():
    pf = np.asarray(fallback_pass(EV, {"kind": "pfiso", "pfiso_min": 6}, MU))
    assert (pf == (np.asarray(EV.lepton_pfiso_id) >= 6)).all()
    mva = np.asarray(fallback_pass(EV, {"kind": "mvaiso"}, MU))
    assert (mva == (np.asarray(EV.lepton_mvaiso_wp80) == 1)).all()
    assert not np.asarray(lepton_tag(EV, WP))[~high].any()
    assert set(FALLBACK_MODES) <= set(LEPTON_ISO_MODES)
    assert (np.asarray(is_high_pt(EV)) == high).all()
