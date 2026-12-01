"""
Definition of categories.

Category names follow one fixed order (left to right), each part being one group:

    lepton__regime__n_jets__n_bjets__topology__chi2__acts[__dnn]

    e.g.  1m__highpt__iso_union_pass__3j__1bj__lep_boosted__chi2pass__acts_5_7
          1e__lowpt__2j__1bj__fully_resolved__chi2fail

The ``regime`` group is the lepton pt regime AND, for high-pt leptons only, the isolation decision of one
mode: ``lowpt`` | ``highpt__iso_<mode>_pass`` | ``highpt__iso_<mode>_fail``. The isolation modes have nothing
to do with low-pt leptons (their isolation is part of the ID), so ``lowpt`` is shared by all modes.

Every category gets an integer ID that is the SUM of the IDs of its parts, with one decimal field per group
(see ``FIELDS``, the single source of truth; ``check_fields()`` fails at import if two fields could overlap):

    field       multiplier   values
    ----------  -----------  ----------------------------------------------------------------------------
    lepton      1            1: 1e, 2: 1m
    topology    10           1: fully_resolved, 2: had_boosted, 3: lep_boosted, 4: fully_boosted
    chi2        100          1: chi2pass, 2: chi2fail
    acts        1000         1-4: |cos(theta*)| bins acts_0_5 ... acts_9_1 (unchanged IDs)
    n_jets      1e4          1-7: 0j ... 5j, 6jp (default bins 2j ... 6jp, see below)
    dnn         1e5          1-9: DNN output classes (ML stage)
    n_bjets     1e6          1-3: 0bj, 1bj, 2bjp
    regime      1e7          1: lowpt, 2: highpt (selection stage); production: highpt + iso decision:
                             2e7 + (2i+1) * 1e8 (pass) / 2e7 + (2i+2) * 1e8 (fail) for mode i in
                             ``mtt.selection.lepton_iso.LEPTON_ISO_MODES`` (append only)

Stages (which step can evaluate the categorizer):

    selection:   lepton, regime (lowpt / highpt only)
    production:  everything else (needs columns of the ttbar producer or the WP-dependent lepton tag;
                 a WP change then only needs ProduceColumns again)
    ml:          dnn

Design rules
    * Exactly ONE setup per config / task. The groups are a preset (``VIEWS``, ``config.x.category_view``) or any
      list (``config.x.category_groups`` = e.g. ("lepton", "regime", "topology", "chi2"), lepton and regime
      required). Two setups in one config share parents and would double count.
    * The isolation modes overlap each other, so the production regime group is flagged ``has_overlap=True``:
      with ``parent_mode="safe"`` no parent category without a regime part exists. Every category carries a
      regime category and two modes never share a parent (the shared ``lowpt`` categories exist only once).
    * chi2 and cos(theta*) are two independent groups (full cross, as before).
    * Leaf count = cost: ``category_ids`` builds one full-length array per leaf (2000 leaves: ~4 s and
      1.7 GB per 50k-event chunk). Therefore (a) impossible combinations are skipped (low-pt lepton with a
      tagged lepton jet), (b) iso-FAIL categories only carry the groups in ``config.x.category_fail_groups``
      (default lepton, topology), (c) jets are binned 2j ... 6jp (the ``Jet`` step needs >= 2 jets; change
      with ``config.x.category_jet_bins``; a bin that is missing for existing events is a cut and shows up
      in ``check_categories.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import law
import order as od
from columnflow.config_util import CategoryGroup, create_category_combinations
from columnflow.ml import MLModel

from mtt.ml.categories import register_ml_selectors
from mtt.selection.lepton_iso import FALLBACK_MODES, LEPTON_ISO_MODES, fallback_label

logger = law.logger.get_logger(__name__)

DEFAULT_ISO_MODES = ("2d", "union")
DEFAULT_FAIL_GROUPS = ("lepton", "topology")
DEFAULT_JET_BINS = ("2j", "3j", "4j", "5j", "6jp")

REGIME_MULTIPLIER = 10_000_000
ISO_MULTIPLIER = 100_000_000


# -- registry of category groups / ID fields

@dataclass(frozen=True)
class Field:
    name: str
    multiplier: int
    max_value: int
    stage: str
    # config -> [(category name, value, categorizer name(s), label), ...]; value * multiplier = ID
    entries: Callable[[od.Config], list] = lambda config: []


def _static(*entries):
    return lambda config: list(entries)


ACTS = (
    ("acts_0_5", r"$|{cos}(\theta^*)| < 0.5$"),
    ("acts_5_7", r"$0.5 < |{cos}(\theta^*)| < 0.7$"),
    ("acts_7_9", r"$0.7 < |{cos}(\theta^*)| < 0.9$"),
    ("acts_9_1", r"$0.9 < |{cos}(\theta^*)| < 1.0$"),
)
JETS = (
    ("0j", 1, "sel_0j", "0j"),
    ("1j", 2, "sel_1j", "1j"),
    ("2j", 3, "sel_2j", "2j"),
    ("3j", 4, "sel_3j", "3j"),
    ("4j", 5, "sel_4j", "4j"),
    ("5j", 6, "sel_5j", "5j"),
    ("6jp", 7, "sel_6jp", r"$\geq$6j"),
)


def _chi2_entries(config):
    chi2_max = config.x.categorization.chi2_max
    return [
        ("chi2pass", 1, "sel_chi2pass", rf"$\chi^2 < {chi2_max}$"),
        ("chi2fail", 2, "sel_chi2fail", rf"$\chi^2 \geq {chi2_max}$"),
    ]


def _acts_entries(config):
    return [(name, k, f"sel_{name}", label) for k, (name, label) in enumerate(ACTS, 1)]


def _jet_entries(config):
    bins = tuple(config.get_aux("category_jet_bins", DEFAULT_JET_BINS))
    unknown = set(bins) - {e[0] for e in JETS}
    if unknown:
        raise ValueError(f"unknown jet bins in config.x.category_jet_bins: {sorted(unknown)}")
    return [e for e in JETS if e[0] in bins]


FIELDS: dict[str, Field] = {f.name: f for f in (
    Field("lepton", 1, 2, "selection", _static(
        ("1e", 1, "sel_1e", "1e"),
        ("1m", 2, "sel_1m", r"1$\mu$"),
    )),
    Field("topology", 10, 4, "production", _static(
        ("fully_resolved", 1, "sel_fully_resolved", "fully resolved"),
        ("had_boosted", 2, "sel_had_boosted", "had. boosted"),
        ("lep_boosted", 3, "sel_lep_boosted", "lep. boosted"),
        ("fully_boosted", 4, "sel_fully_boosted", "fully boosted"),
    )),
    Field("chi2", 100, 2, "production", _chi2_entries),
    Field("acts", 1_000, 4, "production", _acts_entries),
    Field("n_jets", 10_000, 7, "production", _jet_entries),
    Field("dnn", 100_000, 9, "ml"),  # entries come from the ML model
    Field("n_bjets", 1_000_000, 3, "production", _static(
        ("0bj", 1, "sel_0bj", "0b"),
        ("1bj", 2, "sel_1bj", "1b"),
        ("2bjp", 3, "sel_2bjp", r"$\geq 2b$"),
    )),
    # selection stage: lowpt / highpt; production: highpt + isolation decision, see regime_entries
    Field("regime", REGIME_MULTIPLIER, 2 + 10 * 2 * len(LEPTON_ISO_MODES), "selection", _static(
        ("lowpt", 1, "sel_lowpt", r"low-$p_T$ lepton"),
        ("highpt", 2, "sel_highpt", r"high-$p_T$ lepton"),
    )),
)}

# groups of a view, in the order they appear in the category name
VIEWS: dict[str, tuple[str, ...]] = {
    # nominal setup: everything
    "nominal": ("lepton", "regime", "n_jets", "n_bjets", "topology", "chi2", "acts"),
    # without jet / b-jet multiplicities (about 15 times fewer leaves; e.g. for the ML stage)
    "slim": ("lepton", "regime", "topology", "chi2", "acts"),
}
DEFAULT_VIEW = "nominal"
# canonical order of the groups in the name; ``dnn`` is added by the ML stage
GROUP_ORDER = VIEWS["nominal"]
REQUIRED_GROUPS = ("lepton", "regime")


def resolve_groups(config: od.Config, view: str | None = None, groups=None) -> tuple[tuple[str, ...], str]:
    """
    Groups of the category setup and a label of it. Priority: explicit *groups*, ``config.x.category_groups``,
    *view*, ``config.x.category_view``, ``DEFAULT_VIEW``. Any subset of ``GROUP_ORDER`` that contains lepton and
    regime is allowed; the order in the names is always the canonical one.
    """
    groups = groups or config.get_aux("category_groups", None)
    if groups:
        unknown = set(groups) - set(GROUP_ORDER)
        missing = set(REQUIRED_GROUPS) - set(groups)
        if unknown or missing:
            raise ValueError(
                f"invalid category groups {tuple(groups)}: unknown {sorted(unknown)}, missing required "
                f"{sorted(missing)}; allowed: {GROUP_ORDER}",
            )
        ordered = tuple(g for g in GROUP_ORDER if g in groups)
        return ordered, "custom:" + "+".join(ordered)
    view = view or config.get_aux("category_view", DEFAULT_VIEW)
    if view not in VIEWS:
        raise ValueError(f"unknown category view '{view}', known: {list(VIEWS)}")
    return VIEWS[view], view


def check_fields() -> None:
    """Raise if two fields can overlap in the decimal ID (called at import)."""
    ordered = sorted(FIELDS.values(), key=lambda f: f.multiplier)
    for f, nxt in zip(ordered, ordered[1:]):
        if f.max_value * f.multiplier >= nxt.multiplier:
            raise ValueError(
                f"ID fields '{f.name}' (max {f.max_value * f.multiplier}) and '{nxt.name}' "
                f"(from {nxt.multiplier}) overlap",
            )


check_fields()


def regime_entries(mode: str, config: od.Config | None = None) -> list:
    """
    Atomic high-pt categories (isolation pass, fail) of one mode. ID = 2e7 + (2i+1) * 1e8 (pass) or
    2e7 + (2i+2) * 1e8 (fail) for the mode's index i; ``lowpt`` is not part of it (shared by all modes).
    """
    i = LEPTON_ISO_MODES.index(mode)
    tag = mode
    if mode in FALLBACK_MODES and config is not None:
        tag = f"{mode}: {fallback_label(config.get_aux('lepton_iso_fallback', None))}"
    return [
        (f"highpt__iso_{mode}_pass", 2 + 10 * (2 * i + 1), f"sel_highpt_iso_{mode}_pass",
         f"high-$p_T$, iso[{tag}] pass"),
        (f"highpt__iso_{mode}_fail", 2 + 10 * (2 * i + 2), f"sel_highpt_iso_{mode}_fail",
         f"high-$p_T$, iso[{tag}] fail"),
    ]


def decode_regime(ids):
    """
    Regime digits of summed IDs (numpy int array): (pt regime: 0 none / 1 lowpt / 2 highpt,
    iso value: 0 none, else 2i+1 (pass) / 2i+2 (fail) for the isolation mode with index i).
    """
    return (ids // REGIME_MULTIPLIER) % 10, ids // ISO_MULTIPLIER


# -- helpers

def name_fn(categories: dict[str, od.Category]):
    """Naming function for automatically generated combined categories."""
    return "__".join(cat.name for cat in categories.values() if cat.name is not None)


def kwargs_fn(categories: dict[str, od.Category]):
    """Customization function for automatically generated combined categories."""
    return {
        "id": sum(cat.id for cat in categories.values()),
        "selection": [cat.selection for cat in categories.values()],
        "label": ", ".join(cat.label for cat in categories.values()),
    }


def make_skip_fn(config: od.Config):
    """
    Combinations that are not created. Every rule only skips combinations whose subsets are never skipped
    (otherwise the parent lookup of ``create_category_combinations`` would fail), and every rule leaves
    the remaining categories exclusive and complete.
    """
    fail_groups = set(config.get_aux("category_fail_groups", DEFAULT_FAIL_GROUPS))

    def skip(categories: dict[str, od.Category]) -> bool:
        regime, topo = categories.get("regime"), categories.get("topology")
        # a low-pt lepton can never have a tagged lepton jet
        if regime is not None and topo is not None and regime.name == "lowpt" \
                and topo.name in ("lep_boosted", "fully_boosted"):
            return True
        # iso-fail categories (control regions) stay coarse
        if regime is not None and regime.name.endswith("_fail") and set(categories) - {"regime"} - fail_groups:
            return True
        return False

    return skip


def _add_atomics(
    config: od.Config,
    field_name: str,
    entries: list | None = None,
    register: bool = True,
) -> list[od.Category]:
    """
    Creates the atomic categories of a field. With *register* False the objects are NOT added to the
    config: they only serve as roots of the combinations. This matters because with ``parent_mode="safe"``
    and the unsafe regime group, only the regime atomics ever become parents; every other registered atomic
    would stay a standalone leaf and be written to ``category_ids`` for nothing.
    """
    field = FIELDS[field_name]
    cats = []
    for name, value, selection, label in (entries if entries is not None else field.entries(config)):
        if not 1 <= value <= field.max_value:
            raise ValueError(f"value {value} of category '{name}' outside field '{field_name}' (max {field.max_value})")
        kwargs = dict(name=name, id=value * field.multiplier, selection=selection, label=label)
        cats.append(config.add_category(**kwargs) if register else od.Category(**kwargs))
    return cats


def _group(cats: list[od.Category], *, overlapping: bool = False) -> CategoryGroup:
    return CategoryGroup(cats, is_complete=True, has_overlap=overlapping)


def _iso_modes(config: od.Config) -> tuple[str, ...]:
    modes = tuple(config.get_aux("category_iso_modes", DEFAULT_ISO_MODES))
    unknown = set(modes) - set(LEPTON_ISO_MODES)
    if unknown:
        raise ValueError(f"unknown isolation modes in config.x.category_iso_modes: {sorted(unknown)}")
    return modes


# -- stage 1: after selection

def add_categories_selection(config: od.Config) -> None:
    """
    Adds categories to a *config* that are available after the selection step:
    inclusive, channel and lepton pt regime (lowpt / highpt, no isolation).
    """
    config.add_category(name="incl", id=0, selection="sel_incl", label="inclusive")

    groups = {
        name: _group(_add_atomics(config, name))
        for name in ("lepton", "regime")
    }
    create_category_combinations(config, groups, name_fn, kwargs_fn=kwargs_fn, parent_mode="safe")


# -- stage 2: after production

def add_categories_production(config: od.Config, view: str | None = None, groups=None) -> None:
    """
    Adds the categories of one setup for every isolation mode in ``config.x.category_iso_modes`` (default:
    ``DEFAULT_ISO_MODES``). The setup is a preset *view* (``VIEWS``) or an explicit list of *groups*
    (argument or ``config.x.category_groups``), see ``resolve_groups``.
    """
    group_names, view = resolve_groups(config, view, groups)

    if getattr(config.x, "added_categories_production", False):
        if config.get_aux("category_view") != view:
            raise ValueError(
                f"production categories of view '{config.get_aux('category_view')}' were already added; "
                f"cannot add '{view}' to the same config (setups share parents and would double count)",
            )
        logger.debug("Production categories have already been added to config, skipping...")
        return
    logger.debug(f"Adding production categories of view '{view}' to config...")

    atomics = {}
    for name in group_names:
        if name == "regime":
            continue
        # selection-stage categories exist already
        if FIELDS[name].stage == "selection":
            atomics[name] = [config.get_category(e[0]) for e in FIELDS[name].entries(config)]
        else:
            atomics[name] = _add_atomics(config, name, register=False)
    # keep the root objects for the ML stage
    config.x.category_atomics = {name: list(cats) for name, cats in atomics.items()}

    lowpt = config.get_category("lowpt")
    skip_fn = make_skip_fn(config)
    for mode in _iso_modes(config):
        regime_cats = [lowpt, *_add_atomics(config, "regime", regime_entries(mode, config))]
        groups = {
            name: (
                # the modes overlap each other -> not summable over -> no regime-free parents
                _group(regime_cats, overlapping=True) if name == "regime" else _group(atomics[name])
            )
            for name in group_names
        }
        create_category_combinations(
            config, groups, name_fn,
            kwargs_fn=kwargs_fn, skip_existing=True, skip_fn=skip_fn, parent_mode="safe",
        )

    config.x.added_categories_production = True
    config.x.category_view = view
    config.x.category_group_names = group_names


# -- stage 3: after machine learning

def add_categories_ml(config: od.Config, ml_model_inst: MLModel) -> None:
    """
    Adds the DNN categories on top of the leaves of the current view, for the isolation mode
    ``config.x.ml_iso_mode`` (default: first of the configured modes). Since the DNN group is
    combined with ALL groups of the view, the production leaves become parents and the ML leaves
    are the only leaves in ML runs (no double counting). Use ``config.x.category_view = "slim"`` to
    keep the number of ML leaves small.
    """
    if getattr(config.x, "added_categories_ml", False):
        logger.debug("ML categories have already been added to config, skipping...")
        return

    if getattr(config.x, "added_categories_production", False) is not True:
        add_categories_production(config)
    group_names = config.x.category_group_names

    if isinstance(ml_model_inst, str):
        ml_model_inst = MLModel.get_cls(ml_model_inst)(config)
    register_ml_selectors(ml_model_inst)

    modes = _iso_modes(config)
    ml_mode = config.get_aux("ml_iso_mode", modes[0])
    if ml_mode not in modes:
        raise ValueError(f"config.x.ml_iso_mode '{ml_mode}' is not in config.x.category_iso_modes {modes}")

    # -- atomic dnn categories (roots only, not registered: see _add_atomics)
    field = FIELDS["dnn"]
    procs = list(ml_model_inst.train_nodes.keys())
    if len(procs) > field.max_value:
        raise ValueError(f"{len(procs)} DNN classes do not fit into the dnn ID field (max {field.max_value})")
    dnn_categories = [
        od.Category(
            name=f"dnn_{proc}", id=(i + 1) * field.multiplier, selection=f"sel_dnn_{proc}", label=f"dnn_{proc}",
        )
        for i, proc in enumerate(procs)
    ]

    # lookup table of already known categories (deep config lookups per call scale badly)
    known_ids = {cat.name: cat.id for cat, _, _ in config.walk_categories()}

    def kwargs_fn_dnn(categories: dict[str, od.Category]):
        """ID = dnn id + id of the parent without dnn (NOTE: required by the MLEvaluation task)."""
        parent_name = name_fn({g: c for g, c in categories.items() if g != "dnn"})
        if parent_name not in known_ids:
            raise ValueError(
                f"cannot compute ID for ML category '{name_fn(categories)}': "
                f"parent category '{parent_name}' does not exist",
            )
        return {
            "id": categories["dnn"].id + known_ids[parent_name],
            "selection": [cat.selection for cat in categories.values()],
            "label": ", ".join(cat.label for cat in categories.values()),
        }

    groups = {}
    for name in group_names:
        if name == "regime":
            names = ["lowpt"] + [e[0] for e in regime_entries(ml_mode, config)]
            groups[name] = _group([config.get_category(n) for n in names], overlapping=True)
        else:
            groups[name] = _group(list(config.x.category_atomics[name]))
    groups["dnn"] = _group(dnn_categories)

    create_category_combinations(
        config, groups, name_fn,
        kwargs_fn=kwargs_fn_dnn, skip_existing=True, skip_fn=make_skip_fn(config), parent_mode="safe",
    )
    config.x.added_categories_ml = True
