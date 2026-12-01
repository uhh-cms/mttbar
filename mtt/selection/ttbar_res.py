
"""
Default selection for m(ttbar).
"""
from __future__ import annotations

from collections import defaultdict
from functools import reduce
from operator import and_

import law
from columnflow.columnar_util import EMPTY_FLOAT, set_ak_column
from columnflow.production.categories import category_ids
from columnflow.production.processes import process_ids
from columnflow.selection import SelectionResult, Selector, selector
from columnflow.selection.cms.btag import fill_btag_wp_count_hists
from columnflow.util import DotDict, maybe_import

from mtt.selection.cleanup import cleanup, get_weights_and_no_sel_mask
from mtt.selection.cutflow_features import cutflow_features
from mtt.selection.data_trigger_veto import data_trigger_veto
from mtt.selection.general import jet_energy_shifts
from mtt.selection.gen_truth import lepton_gen_truth
from mtt.selection.hists import mtt_selection_hists
from mtt.selection.jets import (
    jet_selection,
    lepton_ak8_ml_score,
    lepton_jet_2d_selection,
    met_selection,
    top_tagged_jets,
)
from mtt.selection.lepton import lepton_selection, lepton_iso_aux
from mtt.selection.lepton_iso import lepton_iso_pass
from mtt.selection.qcd_spikes import qcd_spikes
from mtt.selection.stats import mtt_increment_stats, mtt_selection_step_stats
from mtt.util import has_tag, record_calls

np = maybe_import("numpy")
ak = maybe_import("awkward")
hist = maybe_import("hist")

logger = law.logger.get_logger(__name__)


@selector(
    uses={
        cleanup,
        lepton_selection,
        jet_selection,
        met_selection,
        lepton_jet_2d_selection,
        top_tagged_jets,
        get_weights_and_no_sel_mask,
        process_ids,
        category_ids,
        cutflow_features,
        process_ids,
        mtt_selection_step_stats,
        mtt_increment_stats,
        mtt_selection_hists,
        lepton_iso_aux,
    },
    produces={
        "lepton_2d_pass",
        cleanup,
        lepton_selection,
        jet_selection,
        met_selection,
        lepton_jet_2d_selection,
        top_tagged_jets,
        get_weights_and_no_sel_mask,
        process_ids,
        category_ids,
        cutflow_features,
        process_ids,
        mtt_selection_step_stats,
        mtt_increment_stats,
        mtt_selection_hists,
        lepton_iso_aux,
    },
    shifts={
        jet_energy_shifts,
    },
    exposed=True,
)
def ttbar_res_sel(
    self: Selector,
    events: ak.Array,
    stats: defaultdict,
    hists: DotDict[str, hist.Hist],
    **kwargs,
) -> tuple[ak.Array, SelectionResult]:
    run_list = []
    with record_calls(self, run_list):
        # perform cleanup steps:
        # deterministic seeds, large_weights_killer, process_ids
        events, results = self[cleanup](events, stats, hists=hists, **kwargs)

        # lepton selection
        events, lepton_results = self[lepton_selection](events, **kwargs)
        results += lepton_results

        events = self[lepton_iso_aux](
            events,
            muon_indices=lepton_results.objects["Muon"]["Muon"],
            electron_indices=lepton_results.objects["Electron"]["Electron"],
            **kwargs,
        )

        # jet selection
        events, jet_results = self[jet_selection](events, **kwargs)
        results += jet_results

        # met selection
        events, met_results = self[met_selection](events, **kwargs)
        results += met_results

        # jet-lepton 2D cut
        events, lepton_jet_2d_results = self[lepton_jet_2d_selection](events, **kwargs)
        results += lepton_jet_2d_results

        # gen truth for the first selected lepton (MC only, no selection applied)
        if self.dataset_inst.is_mc and self.config_inst.x("lepton_gen_truth", False):
            events = self[lepton_gen_truth](events, lepton_results=lepton_results, **kwargs)

        # all-hadronic veto
        events, top_tagged_jets_results = self[top_tagged_jets](events, **kwargs)
        results += top_tagged_jets_results

        if self.config_inst.x.year in [2024, 2025, 2026]:
            events = self[lepton_ak8_ml_score](events, **kwargs)

        if self.dataset_inst.has_tag("is_qcd"):
            events, qcd_sel_results = self[qcd_spikes](events, **kwargs)
            results += qcd_sel_results

        if not self.dataset_inst.is_mc:
            events, trigger_veto_results = self[data_trigger_veto](events, **kwargs)
            results += trigger_veto_results

        # derive event weights and add base mask of all events that are not considered bad to "cleanup" step
        events, results = self[get_weights_and_no_sel_mask](events, results, **kwargs)
        results.steps["cleanup"] = results.steps.cleanup & results.steps["no_sel_mask"]

        # isolation steps stay available as separate steps (for cutflows and categories),
        # but are kept out of the base event mask so several approaches can be combined later
        non_gating_steps = ["JetLepton2DCut", "BJet"]

        # gating mask without the iso steps (computed before the composite steps exist)
        core_event = reduce(
            and_,
            [mask for name, mask in results.steps.items() if name not in non_gating_steps],
        )

        # steps entering the composite "all_but_*" selections
        core_names = [
            "cleanup", "Lepton", "DileptonVeto", "LeptonTrigger",
            "Jet", "BJet", "MET", "JetLepton2DCut", "AllHadronicVeto",
        ]
        if self.dataset_inst.has_tag("is_qcd"):
            core_names.append("QCDSpikes")
        if not self.dataset_inst.is_mc:
            core_names.append("TriggerVeto")

        def all_but(*skip):
            return reduce(and_, [results.steps[n] for n in core_names if n not in skip])

        results.steps["all_but_trigger_and_2d_iso"] = all_but("LeptonTrigger", "JetLepton2DCut")
        results.steps["all_but_trigger"] = all_but("LeptonTrigger")
        results.steps["all_but_2d_iso"] = all_but("JetLepton2DCut")  # definition fixed
        results.steps["all_but_trigger_and_bjet"] = all_but("LeptonTrigger", "BJet")
        results.steps["all_but_bjet"] = all_but("BJet")
        results.steps["all"] = all_but()

        # store the 2D result per event (always, whatever the iso mode)
        events = set_ak_column(events, "lepton_2d_pass", results.steps["JetLepton2DCut"])

        # combined event selection
        iso_mode = self.config_inst.x.lepton_iso_mode
        iso_mode = self.config_inst.x.lepton_iso_mode
        if iso_mode == "study":
            iso_ok = ak.ones_like(events.event, dtype=bool)
        elif iso_mode == "2d":
            iso_ok = results.steps["JetLepton2DCut"]
        else:
            iso_ok = lepton_iso_pass(
                events, iso_mode, self.config_inst.x.lepton_iso_ml_wp,
                fallback=self.config_inst.get_aux("lepton_iso_fallback", None),
                mu_channel_id=self.config_inst.get_channel("mu").id,
            )

        event_sel = core_event & iso_ok
        results.event = event_sel

        for step, sel in results.steps.items():
            n_sel = ak.sum(sel, axis=-1)
            logger.info(f"{step}: {n_sel}")

        n_sel = ak.sum(event_sel, axis=-1)
        if iso_mode == "2d" and n_sel - ak.sum(all_but("BJet")) != 0:
            logger.info(f"__all__: {n_sel}")
            logger.warning(
                "Number of events passing combined selection does not match number of events passing "
                f"all individual steps: {n_sel} vs {ak.sum(results.steps['all'])}",
            )
            raise ValueError("Inconsistent event selection results")

        # produce cutflow features
        events = self[cutflow_features](events, results=results, **kwargs)

        # build categories
        events = self[category_ids](events, results=results, **kwargs)

        # create process id.  # NOTE: needed again?
        events = self[process_ids](events, results=results, **kwargs)

        # increment stats
        events = self[mtt_selection_step_stats](events, results, stats, **kwargs)
        events = self[mtt_increment_stats](events, results, stats, **kwargs)
        events = self[mtt_selection_hists](events, results, hists, **kwargs)

        if self.dataset_inst.is_mc and has_tag("skip_btag_weights", self.config_inst, self.dataset_inst, operator=any):
            self[fill_btag_wp_count_hists](events, results.event, results.objects.Jet.Jet, hists, **kwargs)

        def log_fraction(stats_key: str, msg: str | None = None):
            if not stats.get(stats_key):
                return
            if not msg:
                msg = "Fraction of {stats_key}"
            logger.info(f"{msg}: {(100 * stats[stats_key] / stats['num_events']):.2f}%")

        log_fraction("num_negative_weights", "Fraction of negative weights")
        log_fraction("num_pu_0", "Fraction of events with pu_weight == 0")
        log_fraction("num_pu_100", "Fraction of events with pu_weight >= 100")

        # avoid none values in events
        events = ak.fill_none(events, EMPTY_FLOAT)

        logger.info(f"Selected {ak.sum(results.event)} from {len(events)} events")

    logger.info_once(
        "Finished ttbar_res_sel selector steps:\n" +
        "\n".join(run_list),
    )

    return events, results


@ttbar_res_sel.init
def ttbar_res_sel_init(self: Selector) -> None:
    if hasattr(self, "dataset_inst") and self.dataset_inst.has_tag("is_qcd"):
        self.uses |= {qcd_spikes}
        self.produces |= {qcd_spikes}
        
    if self.config_inst.x.year in [2024, 2025, 2026]:
        self.uses.add(lepton_ak8_ml_score)
        self.produces.add(lepton_ak8_ml_score)

    if hasattr(self, "dataset_inst") and not self.dataset_inst.is_mc:
        self.uses |= {data_trigger_veto}
        self.produces |= {data_trigger_veto}

    if self.dataset_inst.is_mc and has_tag("skip_btag_weights", self.config_inst, self.dataset_inst, operator=any):
        self.uses |= {fill_btag_wp_count_hists}
        self.produces |= {fill_btag_wp_count_hists}
    
    if self.dataset_inst.is_mc and self.config_inst.x("lepton_gen_truth", False):
        self.uses.add(lepton_gen_truth)
        self.produces.add(lepton_gen_truth)
