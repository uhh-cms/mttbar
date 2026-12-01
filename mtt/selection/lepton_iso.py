"""
Single source of truth for the lepton isolation modes, the fallback isolation and the lepton top-tag.

Used by BOTH the selector (``ttbar_res_sel``, to build the event mask for the chosen mode) and the
categorizers (pass / fail categories per mode), so the two can never diverge. The definitions are the ones
of the isolation study (``iso_study_reduced.py``, ``iso_configs``), applied to high-pt leptons only:

    mode        matched to a lepton AK8 jet       unmatched
    ----------  --------------------------------  ----------------------------
    2d          2D cut                            2D cut
    union       2D cut or tag                     2D cut
    hybrid      tag                               2D cut
    ml_strict   tag                               never
    ml_loose    tag                               always
    union_fb    2D cut or tag                     fallback isolation
    hybrid_fb   tag                               fallback isolation (no 2D cut anywhere)
    fb_only     fallback isolation                fallback isolation (no tag)

tag = matched & GloParT score > WP. Low-pt leptons (and ``channel_id == 0``) always keep the 2D decision,
which passes them (isolation is part of their ID). The modes are only defined for high-pt leptons:
``lepton_iso_pass_high`` (categories) and ``lepton_iso_pass`` (selector: everything else passes).

Fallback isolation (``cfg.x.lepton_iso_fallback``, default ``{"kind": "auto", "pfiso_min": 4}``):
    auto    muon: pfIsoId >= pfiso_min, electron: mvaIso_WP80
    pfiso   pfIsoId >= pfiso_min (electrons never pass)
    mvaiso  mvaIso_WP80 (muons never pass)
Needs the columns ``lepton_pfiso_id`` and ``lepton_mvaiso_wp80`` of the ``lepton_iso_aux`` selector.

All functions only need columns that are stored in the reduced events.
"""

from columnflow.util import maybe_import

ak = maybe_import("awkward")

# order matters: it fixes the category IDs of the iso categories (see categories.py); append only
LEPTON_ISO_MODES = (
    "2d", "union", "hybrid", "ml_strict", "ml_loose",
    "union_fb", "hybrid_fb", "fb_only",
)
FALLBACK_MODES = ("union_fb", "hybrid_fb", "fb_only")

DEFAULT_FALLBACK = {"kind": "auto", "pfiso_min": 4}

LEPTON_ISO_COLUMNS = {
    "lepton_2d_pass",
    "lepton_ak8_matched",
    "lepton_ak8_score",
    "pt_regime",
    "channel_id",
}
FALLBACK_COLUMNS = {"lepton_pfiso_id", "lepton_mvaiso_wp80"}


def iso_columns(mode: str) -> set[str]:
    """Columns a mode needs (the fallback modes also read the two fallback isolation columns)."""
    return LEPTON_ISO_COLUMNS | (FALLBACK_COLUMNS if mode in FALLBACK_MODES else set())


def fallback_label(fallback: dict | None = None) -> str:
    fb = {**DEFAULT_FALLBACK, **(fallback or {})}
    return {
        "auto": f"pfIsoId>={fb['pfiso_min']} / mvaIso_WP80",
        "pfiso": f"pfIsoId>={fb['pfiso_min']}",
        "mvaiso": "mvaIso_WP80",
    }[fb["kind"]]


def is_high_pt(events):
    """High-pt lepton with a defined channel (the only place where tag and fallback act)."""
    return (events.pt_regime == 2) & (events.channel_id != 0)


def lepton_tag(events, wp):
    """Lepton AK8 jet is matched and its GloParT score is above the working point (high pt only)."""
    tag = is_high_pt(events) & events.lepton_ak8_matched & (events.lepton_ak8_score > wp)
    return ak.fill_none(tag, False)


def fallback_pass(events, fallback: dict | None = None, mu_channel_id: int = 2):
    """Per-event pass of the fallback isolation (muon channel id: ``config.get_channel("mu").id``)."""
    fb = {**DEFAULT_FALLBACK, **(fallback or {})}
    mu_ok = events.lepton_pfiso_id >= fb["pfiso_min"]
    e_ok = events.lepton_mvaiso_wp80 == 1
    kind = fb["kind"]
    if kind == "auto":
        res = ak.where(events.channel_id == mu_channel_id, mu_ok, e_ok)
    elif kind == "pfiso":
        res = mu_ok
    elif kind == "mvaiso":
        res = e_ok
    else:
        raise ValueError(f"unknown fallback isolation '{kind}' (known: auto, pfiso, mvaiso)")
    return ak.fill_none(res, False)


def lepton_iso_pass_high(events, mode, wp, fallback: dict | None = None, mu_channel_id: int = 2):
    """
    Decision of *mode* for HIGH-pt leptons (``is_high_pt``). The isolation modes have nothing to do with
    low-pt leptons: the value for any other event is meaningless and must not be used (the categorizers
    combine it with ``is_high_pt``, the selector uses ``lepton_iso_pass``).
    """
    if mode not in LEPTON_ISO_MODES:
        raise ValueError(f"unknown lepton isolation mode '{mode}', known: {LEPTON_ISO_MODES}")
    pass_2d = events.lepton_2d_pass
    matched = events.lepton_ak8_matched
    tag = matched & (events.lepton_ak8_score > wp)
    if mode == "2d":
        res = pass_2d
    elif mode == "union":
        res = pass_2d | tag
    elif mode == "hybrid":
        res = ak.where(matched, tag, pass_2d)
    elif mode == "ml_strict":
        res = tag
    elif mode == "ml_loose":
        res = tag | ~matched
    else:  # fallback modes
        fb = fallback_pass(events, fallback, mu_channel_id)
        if mode == "union_fb":
            res = ak.where(matched, pass_2d | tag, fb)
        elif mode == "hybrid_fb":
            res = ak.where(matched, tag, fb)
        else:  # fb_only
            res = fb
    return ak.fill_none(res, False)


def lepton_iso_pass(events, mode, wp, fallback: dict | None = None, mu_channel_id: int = 2):
    """
    Event-level isolation decision for the SELECTOR: the mode acts on high-pt leptons only, every other
    event (low-pt lepton, undefined channel) passes, as with the 2D cut (isolation is part of the ID there).
    """
    high = lepton_iso_pass_high(events, mode, wp, fallback, mu_channel_id)
    return ak.where(is_high_pt(events), high, True)
