"""
Tests for mtt/config/categories.py (run inside your columnflow sandbox, e.g. ``pytest -q test_categories.py``
or ``python test_categories.py``). They only build config objects, no data and no law task needed.
"""

import law
import numpy as np
import order as od
from columnflow.util import DotDict

from mtt.config import categories as C
from mtt.selection.lepton_iso import LEPTON_ISO_MODES

MODES = ("2d", "union")


def make_cfg(modes=MODES, **aux):
    cfg = od.Config(name="c", id=1, campaign=od.Campaign(name="cmp", id=1))
    cfg.x.categorization = DotDict({"chi2_max": 30})
    cfg.x.category_iso_modes = modes
    for key, value in aux.items():
        setattr(cfg.x, key, value)
    return cfg


def build(view="nominal", modes=MODES, ml=None, **aux):
    cfg = make_cfg(modes, **aux)
    C.add_categories_selection(cfg)
    C.add_categories_production(cfg, view)
    if ml:
        class FakeModel:
            train_nodes = {p: None for p in ml}
        C.register_ml_selectors = lambda m: None  # no real model needed here
        C.add_categories_ml(cfg, FakeModel())
    return cfg


N = 4000
rng = np.random.default_rng(1)


def synth(jets=range(2, 8)):
    """
    Random events with one atomic per group (complete partitions). Low-pt events have no lepton tag and no
    isolation decision; high-pt events have an isolation decision per mode.
    """
    masks = {"sel_incl": np.ones(N, bool)}

    def pick(names, idx=None):
        idx = rng.choice(len(names), size=N) if idx is None else idx
        for i, n in enumerate(names):
            masks[n] = idx == i
        return idx

    pick(["sel_1e", "sel_1m"])
    pt = pick(["sel_lowpt", "sel_highpt"])
    high = pt == 1
    topo = rng.integers(0, 4, N)
    topo = np.where(~high & (topo >= 2), topo - 2, topo)  # low pt: no lepton tag
    pick(["sel_fully_resolved", "sel_had_boosted", "sel_lep_boosted", "sel_fully_boosted"], topo)
    pick([f"sel_{n}" for n in ("2j", "3j", "4j", "5j", "6jp")], rng.integers(0, 5, N))
    pick(["sel_0j", "sel_1j"], rng.integers(2, 3, N))  # no events with < 2 jets
    pick(["sel_0bj", "sel_1bj", "sel_2bjp"])
    pick(["sel_chi2pass", "sel_chi2fail"])
    pick(["sel_acts_0_5", "sel_acts_5_7", "sel_acts_7_9", "sel_acts_9_1"])
    for m in LEPTON_ISO_MODES:
        ok = rng.random(N) < 0.6
        masks[f"sel_highpt_iso_{m}_pass"] = high & ok
        masks[f"sel_highpt_iso_{m}_fail"] = high & ~ok
    return masks


def cat_mask(cat, masks):
    out = np.ones(N, bool)
    for sel in law.util.flatten(cat.selection):
        out &= masks[sel]
    return out


def mode_leaves(leaves, mode):
    """leaves that decide the events of one mode: its own high-pt leaves plus the shared lowpt leaves"""
    return [c for c in leaves if f"iso_{mode}_" in c.name or c.name.split("__")[1:2] == ["lowpt"]]


def test_fields_do_not_overlap():
    C.check_fields()


def test_leaves_and_unique_ids():
    for view in C.VIEWS:
        cfg = build(view)
        leaves = cfg.get_leaf_categories()
        assert len({c.id for c in leaves}) == len(leaves)
        # leaves without an isolation decision: inclusive, the selection-stage highpt leaves and the lowpt ones
        no_iso = [c.name for c in leaves if "iso_" not in c.name and "lowpt" not in c.name]
        assert sorted(no_iso) == ["1e__highpt", "1m__highpt", "incl"], no_iso


def test_leaf_counts_nominal():
    cfg = build("nominal")
    leaves = cfg.get_leaf_categories()
    # lowpt (shared): 2 channels x 2 topologies x 5 jet bins x 3 b bins x 8 chi2 x acts = 480
    assert sum("lowpt" in c.name for c in leaves) == 480
    # per mode: highpt pass 2 x 4 x 5 x 3 x 8 = 960, highpt fail (coarse: channel x topology) = 8
    for mode in MODES:
        assert sum(f"iso_{mode}_pass" in c.name for c in leaves) == 960
        assert sum(f"iso_{mode}_fail" in c.name for c in leaves) == 8


def test_low_pt_has_no_iso_mode():
    cfg = build("nominal", modes=("2d", "union", "union_fb"))
    assert not [c for c in cfg.get_leaf_categories() if "lowpt" in c.name and "iso_" in c.name]
    assert not [c for c in cfg.get_leaf_categories() if "lowpt" in c.name and "lep_boosted" in c.name]


def test_exclusive_and_parents_consistent():
    masks = synth()
    for view in C.VIEWS:
        cfg = build(view)
        leaves = cfg.get_leaf_categories()
        for mode in MODES:
            count = sum(cat_mask(c, masks).astype(int) for c in mode_leaves(leaves, mode))
            assert (count == 1).all(), (view, mode)
        for cat, _, children in cfg.walk_categories():
            if children:
                total = sum(cat_mask(leaf, masks).astype(int) for leaf in cat.get_leaf_categories())
                assert (total == cat_mask(cat, masks).astype(int)).all(), cat.name


def test_chi2_and_acts_are_independent_groups_with_old_ids():
    cfg = build("slim")
    cat = cfg.get_category("1m__highpt__iso_2d_pass__lep_boosted__chi2fail__acts_5_7")
    assert (cat.id // 100) % 10 == 2 and (cat.id // 1000) % 10 == 2  # chi2fail, acts_5_7: old digits
    names = {c.name for c in cfg.get_leaf_categories()}
    assert sum("1m__highpt__iso_2d_pass__lep_boosted__chi2" in n for n in names) == 8  # full cross 2 x 4


def test_two_hadronic_tags_are_in_no_category():
    """the topology is exact (0 / 1 hadronic tag): an event with 2 tags (veto leak) matches no topology"""
    masks = synth()
    topo = [n for n in masks if n in ("sel_fully_resolved", "sel_had_boosted", "sel_lep_boosted", "sel_fully_boosted")]
    assert (sum(masks[n].astype(int) for n in topo) == 1).all()
    leak = np.zeros(N, bool)
    leak[:10] = True
    for n in topo:
        masks[n] = masks[n] & ~leak
    cfg = build("slim")
    count = sum(cat_mask(c, masks).astype(int) for c in mode_leaves(cfg.get_leaf_categories(), "2d"))
    assert (count[:10] == 0).all() and (count[10:] == 1).all()


def test_custom_groups():
    cfg = build(None, category_groups=("regime", "lepton", "topology", "acts"))  # order is irrelevant
    assert cfg.x.category_group_names == ("lepton", "regime", "topology", "acts")
    leaves = cfg.get_leaf_categories()
    assert any(c.name == "1e__highpt__iso_2d_pass__fully_resolved__acts_0_5" for c in leaves)
    masks = synth()
    for mode in MODES:
        count = sum(cat_mask(c, masks).astype(int) for c in mode_leaves(leaves, mode))
        assert (count == 1).all()
    for bad in (("lepton", "topology"), ("lepton", "regime", "dnn"), ("lepton", "regime", "foo")):
        try:
            build(None, category_groups=bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_one_view_per_config():
    cfg = build("nominal")
    try:
        C.add_categories_production(cfg, "slim")
    except ValueError:
        return
    raise AssertionError("adding a second view must fail")


def test_ml_ids():
    cfg = build("slim", ml=["tt", "bkg", "zp"])
    for cat in cfg.get_leaf_categories():
        if "dnn_tt" in cat.name:
            parent = cfg.get_category(cat.name.replace("__dnn_tt", ""))
            assert cat.id == parent.id + 100_000
            break


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
