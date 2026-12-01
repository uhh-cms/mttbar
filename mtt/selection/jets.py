
"""
Selection involving jets and MET.
"""

from columnflow.columnar_util import set_ak_column
from columnflow.production.cms.jet import fatjet_id, jet_id
from columnflow.production.util import attach_coffea_behavior
from columnflow.selection import SelectionResult, Selector, selector
from columnflow.util import maybe_import

from mtt.calibration import jets
from mtt.production.lepton import choose_lepton
from mtt.selection.general import jet_energy_shifts
from mtt.selection.util import masked_sorted_indices

np = maybe_import("numpy")
ak = maybe_import("awkward")


@selector(
    uses={
        "Jet.electronIdx1", "Jet.electronIdx2",
        "Jet.muonIdx1", "Jet.muonIdx2",
        "channel_id",
    },
    shifts={jet_energy_shifts},
    exposed=True,
)
def jet_selection(
    self: Selector,
    events: ak.Array,
    **kwargs,
) -> tuple[ak.Array, SelectionResult]:
    """Baseline jet selection for m(ttbar)."""
    events = self[jet_id](events, **kwargs)
    tight_jet_id = (events.Jet.jetId & 2 == 2)
    sel_params = self.config_inst.x.jet_selection.ak4
    jet = events[sel_params.column]

    ch_ids = events.channel_id

    ch_e = self.config_inst.get_channel("e")
    ch_mu = self.config_inst.get_channel("mu")

    el_id = (ch_ids == ch_e.id)
    mu_id = (ch_ids == ch_mu.id)

    # loose jets (pt>0.1) - to filter out cleaned jets etc.
    loose_jet_mask = (jet.pt > 0.1)
    loose_jet_indices = masked_sorted_indices(loose_jet_mask, jet.pt)

    # jets (pt>30)
    jet_mask = (
        (abs(jet.eta) < sel_params.max_abseta) &
        (jet.pt > sel_params.min_pt.baseline) &
        (tight_jet_id)
    )
    jet_indices = masked_sorted_indices(jet_mask, jet.pt)

    # at least two jets, leading jet pt > 50,
    # subleading jet pt > 40
    leading_jets = ak.pad_none(jet[jet_indices], 2)
    el_jet_sel = (
        (leading_jets[:, 0].pt > sel_params.min_pt.e[0]) &
        (leading_jets[:, 1].pt > sel_params.min_pt.e[1])
    )
    el_jet_sel = ak.fill_none(el_jet_sel, False)

    # at least two jets, leading jet pt > 50,
    # subleading jet pt > 50
    mu_jet_sel = (
        (leading_jets[:, 0].pt > sel_params.min_pt.mu[0]) &
        (leading_jets[:, 1].pt > sel_params.min_pt.mu[1])
    )
    mu_jet_sel = ak.fill_none(mu_jet_sel, False)

    el_sel_mask = el_id & el_jet_sel
    mu_sel_mask = mu_id & mu_jet_sel

    sel_jet = el_sel_mask | mu_sel_mask

    # MISSING: match AK4 PUPPI jets to AK4 CHS jets for b-tagging

    # b-tagged jets, DeepJet medium working point
    bjet_mask = (jet_mask) & (jet[sel_params.btagger.column] >= sel_params.btagger.wp)
    lightjet_mask = (jet_mask) & (jet[sel_params.btagger.column] < sel_params.btagger.wp)
    sel_bjet = ak.sum(bjet_mask, axis=-1) >= 1

    # indices of the b-tagged and non-b-tagged (light) jets
    bjet_indices = masked_sorted_indices(bjet_mask, jet.pt)
    lightjet_indices = masked_sorted_indices(lightjet_mask, jet.pt)

    # build and return selection results plus new columns
    return events, SelectionResult(
        steps={
            "Jet": sel_jet,
            "BJet": sel_bjet,
        },
        objects={
            "Jet": {
                "LooseJet": loose_jet_indices,
                "Jet": jet_indices,
                "BJet": bjet_indices,
                "LightJet": lightjet_indices,
            },
        },
        aux={
            "jet_mask": jet_mask,
            "bjet_mask": bjet_mask,
            "ht": ak.sum(events.Jet.pt[jet_mask], axis=1),
            "n_central_jets": ak.num(jet_indices),
        },
    )


@jet_selection.init
def jet_selection_init(self: Selector) -> None:
    config_inst = getattr(self, "config_inst", None)
    if not config_inst:
        return
    params = config_inst.x.jet_selection.ak4
    column = params.get("column")
    if column:
        self.uses |= {
            f"{column}.pt",
            f"{column}.eta",
            f"{column}.{params.btagger.column}",
        }
    self.uses |= {
        jet_id,
    }
    self.produces |= {
        jet_id,
    }

    # Add shift dependencies
    self.shifts |= {
        shift_inst.name
        for shift_inst in self.config_inst.shifts
        if shift_inst.has_tag(("jec", "jer"))
    }


@selector(
    uses={
        choose_lepton,
    },
    exposed=True,
)
def top_tagged_jets(
    self: Selector,
    events: ak.Array,
    **kwargs,
) -> tuple[ak.Array, SelectionResult]:
    """
    Apply top tagging criteria to AK8 jets.

    Veto events with more than one top-tagged AK8 jet with pT>400 GeV and |eta|<2.5.
    """
    sel_params = self.config_inst.x.jet_selection.ak8
    fatjet = events[sel_params.column]
    events = self[fatjet_id](events, **kwargs)
    tight_id = events.FatJet.jetId & 2 == 2

    # top-tagger working point
    wp_top_md = sel_params.toptagger.wp

    if self.config_inst.x.year in [2024, 2025, 2026]:
        # for 2024, the toptagger column is a list of columns (one per GloPar category)
        TopbWqq, TopbWq, QCD = sel_params.toptagger.column
        # score defined in https://twiki.cern.ch/twiki/bin/viewauth/CMS/GlobalParT
        top_tagging_score = (fatjet[TopbWqq] + fatjet[TopbWq]) / (fatjet[TopbWqq] + fatjet[TopbWq] + fatjet[QCD])
        toptag_mask = (top_tagging_score > wp_top_md)
    else:
        # single column for other years
        toptag_mask = (fatjet[sel_params.toptagger.column] > wp_top_md)

    # fatjets > 200 GeV and |eta|<2.5
    fatjet_mask = (
        (fatjet.pt > sel_params.min_pt.baseline) &
        (abs(fatjet.eta) < sel_params.max_abseta)
    )
    fatjet_indices = masked_sorted_indices(fatjet_mask, fatjet.pt)

    # top-tagging criteria
    fatjet_mask_toptag = (
        # kinematic cuts
        (fatjet.pt > sel_params.min_pt.toptagged) &
        (abs(fatjet.eta) < sel_params.max_abseta) &
        # 1st topjet requirement: top tagger working point
        (toptag_mask) &
        # 2nd topjet requirement: softdrop mass window
        (fatjet.msoftdrop > sel_params.msoftdrop[0]) &
        (fatjet.msoftdrop < sel_params.msoftdrop[1]) &
        # jet ID
        (tight_id)
    )
    fatjet_indices_toptag = masked_sorted_indices(
        fatjet_mask_toptag,
        fatjet.pt,
    )

    # veto events with more than one top-tagged AK8 jet
    sel_all_had_veto = (ak.sum(fatjet_mask_toptag, axis=-1) < 2)

    # get main lepton
    # events = self[choose_lepton](events, **kwargs)
    lepton = events["Lepton"]

    # separation from main lepton
    delta_r_fatjet_lepton = ak.firsts(fatjet.metric_table(lepton), axis=-1)
    fatjet_mask_toptag_delta_r_lepton = (
        fatjet_mask_toptag &
        # pass if no main lepton exists
        ak.fill_none(delta_r_fatjet_lepton > sel_params.delta_r_lep, True)
    )
    fatjet_indices_toptag_delta_r_lepton = masked_sorted_indices(
        fatjet_mask_toptag_delta_r_lepton,
        fatjet.pt,
    )

    # build and return selection results plus new columns
    return events, SelectionResult(
        steps={
            "AllHadronicVeto": sel_all_had_veto,
        },
        objects={
            "FatJet": {
                "FatJet": fatjet_indices,
                "FatJetTopTag": fatjet_indices_toptag,
                "FatJetTopTagDeltaRLepton": fatjet_indices_toptag_delta_r_lepton,
            },
        },
    )


@top_tagged_jets.init
def top_tagged_jets_init(self: Selector) -> None:
    config_inst = getattr(self, "config_inst", None)
    if not config_inst:
        return
    params = config_inst.x.jet_selection.ak8
    column = params.get("column")
    if column:
        self.uses |= {
            f"{column}.pt",
            f"{column}.eta",
            f"{column}.phi",
            f"{column}.mass",
            f"{column}.msoftdrop",
        }
        self.uses |= {f"{column}.{params.toptagger.column}"} if isinstance(params.toptagger.column, str) else {
            f"{column}.{col}" for col in params.toptagger.column
        }
    self.uses |= {
        fatjet_id,
    }
    self.produces |= {
        fatjet_id,
    }


@selector(
    uses={attach_coffea_behavior, "channel_id", "Lepton.*"},
    produces={
        "lepton_ak8_score", "lepton_ak8_dr", "lepton_ak8_pt", "lepton_ak8_matched",
    },
)
def lepton_ak8_ml_score(
    self: Selector,
    events: ak.Array,
    **kwargs,
) -> ak.Array:
    """
    Stores the GloParT leptonic-top score of the baseline AK8 jet closest to the selected
    lepton (no selection applied). Conventions for "undefined" cases: score = -1, dr = 99,
    pt = 0, matched = False.
    """
    events = self[attach_coffea_behavior](events, **kwargs)
    sel_params = self.config_inst.x.jet_selection.ak8
    fatjet = events[sel_params.column]
    leptons = events.Lepton
    col_e, col_m, col_qcd = sel_params.leptontagger.column

    # baseline AK8 jets, same cuts as in top_tagged_jets
    fatjet_mask = (
        (fatjet.pt > sel_params.min_pt.baseline) &
        (abs(fatjet.eta) < sel_params.max_abseta)
    )

    # closest baseline AK8 jet to the selected lepton
    delta_r = ak.firsts(fatjet.metric_table(leptons), axis=-1)
    delta_r = ak.where(fatjet_mask, delta_r, 99.0)
    closest = ak.argmin(delta_r, axis=-1, keepdims=True)
    best_dr = ak.firsts(delta_r[closest])
    best_jet = ak.firsts(fatjet[closest])

    # score = (e + mu) / (e + mu + qcd)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = (
            (best_jet[col_e] + best_jet[col_m]) /
            (best_jet[col_e] + best_jet[col_m] + best_jet[col_qcd])
        )

    # no defined lepton, no jet, or undefined score -> fill with the conventions
    is_defined = events.channel_id != 0
    best_dr = ak.where(is_defined, ak.fill_none(best_dr, 99.0), 99.0)
    score = ak.fill_none(score, -1.0)
    score = ak.where(is_defined & ~np.isnan(score), score, -1.0)
    pt = ak.where(is_defined, ak.fill_none(best_jet.pt, 0.0), 0.0)
    matched = best_dr < sel_params.delta_r_lep

    events = set_ak_column(events, "lepton_ak8_score", ak.values_astype(score, np.float32))
    events = set_ak_column(events, "lepton_ak8_dr", ak.values_astype(best_dr, np.float32))
    events = set_ak_column(events, "lepton_ak8_pt", ak.values_astype(pt, np.float32))
    events = set_ak_column(events, "lepton_ak8_matched", matched)
    return events


@lepton_ak8_ml_score.init
def lepton_ak8_ml_score_init(self: Selector) -> None:
    sel_params = self.config_inst.x.jet_selection.ak8
    for var in ["pt", "eta", "phi", "mass"]:
        self.uses.add(f"{sel_params.column}.{var}")
    for col in sel_params.leptontagger.column:
        self.uses.add(f"{sel_params.column}.{col}")


@selector(
    uses={
        "event",
        "PuppiMET.pt",
        "channel_id",
    },
    exposed=True,
)
def met_selection(
    self: Selector,
    events: ak.Array,
    **kwargs,
) -> tuple[ak.Array, SelectionResult]:
    """Missing transverse momentum (MET) selection."""
    sel_params = self.config_inst.x.met_selection
    met = events[sel_params.column]

    MET_pt = met["pt"]
    ch_ids = events.channel_id

    ch_e = self.config_inst.get_channel("e")
    ch_mu = self.config_inst.get_channel("mu")

    el_id = (ch_ids == ch_e.id)
    mu_id = (ch_ids == ch_mu.id)

    el_sel = MET_pt > sel_params.min_pt.e
    mu_sel = MET_pt > sel_params.min_pt.mu

    el_sel_mask = el_id & el_sel
    mu_sel_mask = mu_id & mu_sel

    sel_met = el_sel_mask | mu_sel_mask
    sel_met = ak.fill_none(sel_met, False)

    # build and return selection results plus new columns
    return events, SelectionResult(
        steps={
            "MET": sel_met,
        },
        objects={
        },
    )


@selector(
    uses={
        attach_coffea_behavior,
        "channel_id", "pt_regime", "Lepton.*",
        "Jet.pt", "Jet.eta", "Jet.phi", "Jet.mass",
    },
    produces={"lepton_jet_dr", "lepton_jet_ptrel"},
    exposed=True,
)
def lepton_jet_2d_selection(
    self: Selector,
    events: ak.Array,
    **kwargs,
) -> tuple[ak.Array, SelectionResult]:
    """
    Lepton/Jet 2D cut (replaces isolation criterion for high-pt lepton).

    The 2D requirement is defined as

      delta_r(l, jet) > 0.4  ||  pt_rel(l, jet) > 25 GeV,

    where *pt_rel* denotes the magnitude of the perpendicular component
    of the lepton three-vector with respect to the jet axis:

      pt_rel = p_l * sin(angle(p_l, p_jet))

    and can be calculated eqivalently via the cross product of the jet
    and lepton three-momenta as:

      pt_rel = |cross(p_l, p_jet)| / |p_jet|
    """
    sel_params = self.config_inst.x.lepton_jet_iso

    # select jets
    jets_mask = (events.Jet.pt > sel_params.min_pt)
    jets = events.Jet[jets_mask]

    # selected lepton: one record per event (zero-filled if there is none)
    leptons = events.Lepton

    lepton_jet_deltar = ak.firsts(jets.metric_table(leptons), axis=-1)
    # closest jet in delta R. Note: `jets` is already masked, so use the index of the
    # minimum directly instead of masking the indices a second time.
    closest_idx = ak.argmin(lepton_jet_deltar, axis=-1, keepdims=True)
    lepton_closest_jet = ak.firsts(jets[closest_idx])

    # veto events where there is a jet too close to the lepton
    sel = ak.all(lepton_jet_deltar > sel_params.min_delta_r, axis=-1)

    # but keep events where the perpendicular lepton momentum relative
    # to the jet is sufficiently large
    lepton_3d = leptons.to_Vector3D()
    jet_3d = lepton_closest_jet.to_Vector3D()
    pt_rel = lepton_3d.cross(jet_3d).p / jet_3d.p
    sel = ak.where(pt_rel > sel_params.min_pt_rel, True, sel)

    # only apply in the high-pt regime, and only where the lepton channel is defined
    is_defined = events.channel_id != 0
    sel = ak.where((events.pt_regime == 2) & is_defined, sel, True)

    # include undefined events in selection
    sel = ak.fill_none(sel, True)

    # diagnostic columns (do not affect the selection): dR to the nearest jet and pt_rel to it
    # fill values: dR = 99 and pt_rel = -1 if there is no jet, no lepton, or the value is not finite
    dr_min = ak.fill_none(ak.min(lepton_jet_deltar, axis=-1), 99.0)
    pt_rel_diag = ak.fill_none(pt_rel, -1.0)
    pt_rel_diag = ak.where(np.isfinite(pt_rel_diag), pt_rel_diag, -1.0)
    dr_min = ak.where(is_defined, dr_min, 99.0)
    pt_rel_diag = ak.where(is_defined, pt_rel_diag, -1.0)
    events = set_ak_column(events, "lepton_jet_dr", dr_min, value_type=np.float32)
    events = set_ak_column(events, "lepton_jet_ptrel", pt_rel_diag, value_type=np.float32)

    return events, SelectionResult(steps={"JetLepton2DCut": sel})
