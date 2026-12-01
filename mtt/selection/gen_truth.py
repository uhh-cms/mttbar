"""
Gen-level truth of the selected leptons (MC only; study of the high-pt lepton isolation).

For the first selected electron and the first selected muon of every event (independent of the
channel, so that events with channel_id == 0 are covered as well) the selector stores

  gen_{e,mu}_class   -1: no such selected lepton
                      0: unmatched (no final-state gen lepton of that flavour within dR < 0.1)
                      1: top_lep         prompt lepton (isPrompt or isDirectPromptTauDecayProduct) with a top ancestor
                      2: prompt_other    prompt lepton without a top ancestor
                      3: nonprompt_top   non-prompt lepton (hadron decays) with a top ancestor
                      4: nonprompt_other non-prompt lepton without a top ancestor
  gen_{e,mu}_top_pt  pT of the last-copy gen top of the matched decay (-1 if none)
  gen_{e,mu}_dr_b    dR(gen lepton, gen b of the same top) (99 if none)

and the multiplicities of the lepton selection: n_sel_e, n_sel_mu (selected leptons), n_veto_e,
n_veto_mu (additional veto leptons of the dilepton veto), plus sel_e_pt, sel_mu_pt (pT of the
first selected lepton, 0 if none).

Put this file at mtt/selection/gen_truth.py. The numerical core (gen_truth_columns) is plain
numpy/awkward and does not need columnflow.
"""
from columnflow.columnar_util import set_ak_column
from columnflow.selection import SelectionResult, Selector, selector
from columnflow.util import maybe_import

np = maybe_import("numpy")
ak = maybe_import("awkward")

CLASS_NAMES = ["unmatched", "top_lep", "prompt_other", "nonprompt_top", "nonprompt_other"]
GEN_FIELDS = ["pt", "eta", "phi", "pdgId", "status", "statusFlags", "genPartIdxMother"]
MATCH_DR = 0.1


def _delta_r(eta1, phi1, eta2, phi2):
    dphi = (phi1 - phi2 + np.pi) % (2 * np.pi) - np.pi
    return np.sqrt((eta1 - eta2) ** 2 + dphi ** 2)


def _nearest(coll, eta0, phi0):
    """closest object of a jagged collection to (eta0, phi0) (one value per event): (record, dR)."""
    dr = _delta_r(coll.eta, coll.phi, eta0, phi0)
    idx = ak.argmin(dr, axis=1, keepdims=True)
    return ak.firsts(coll[idx]), ak.firsts(dr[idx])


def _has_top_ancestor(pdg, mother, counts):
    """per gen particle (flat over all events): does it have a top quark among its ancestors?"""
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    mom_g = np.where(mother >= 0, mother + np.repeat(start, counts), -1)
    valid = mom_g >= 0
    safe = np.where(valid, mom_g, 0)
    is_top = np.abs(pdg) == 6
    has_top = np.zeros(len(pdg), dtype=bool)
    for _ in range(80):
        new = valid & (is_top[safe] | has_top[safe])
        if np.array_equal(new, has_top):
            break
        has_top = new
    return has_top


def gen_truth_columns(gen, eta, phi, abs_pdg, valid):
    """
    gen:     jagged record array with the GEN_FIELDS, all events
    eta,phi: numpy arrays, one value per event (reco lepton; arbitrary where not valid)
    abs_pdg: 11 (electron) or 13 (muon)
    valid:   numpy bool, events with such a selected lepton
    returns numpy arrays (cls int8, top_pt float32, dr_b float32), one entry per event.
    """
    n = len(valid)
    cls = np.full(n, -1, dtype=np.int8)
    top_pt = np.full(n, -1.0, dtype=np.float32)
    dr_b = np.full(n, 99.0, dtype=np.float32)
    sub = np.flatnonzero(valid)
    if len(sub) == 0:
        return cls, top_pt, dr_b

    g = gen[sub]
    leta, lphi = ak.Array(np.asarray(eta)[sub]), ak.Array(np.asarray(phi)[sub])

    counts = ak.to_numpy(ak.num(g.pdgId, axis=1))
    has_top = ak.unflatten(
        _has_top_ancestor(
            ak.to_numpy(ak.flatten(g.pdgId)),
            ak.to_numpy(ak.flatten(g.genPartIdxMother)),
            counts,
        ),
        counts,
    )
    flags = g.statusFlags
    prompt = (((flags >> 0) & 1) == 1) | (((flags >> 5) & 1) == 1)
    last_copy = ((flags >> 13) & 1) == 1
    hard = ((flags >> 8) & 1) == 1

    # final-state gen lepton of the same flavour closest to the reco lepton
    cand = ak.zip({"eta": g.eta, "phi": g.phi, "pdgId": g.pdgId, "prompt": prompt, "has_top": has_top})
    cand = cand[(g.status == 1) & (abs(g.pdgId) == abs_pdg)]
    best, best_dr = _nearest(cand, leta, lphi)
    matched = ak.to_numpy(ak.fill_none(best_dr < MATCH_DR, False))
    is_prompt = ak.to_numpy(ak.fill_none(best.prompt, False)).astype(bool)
    is_top = ak.to_numpy(ak.fill_none(best.has_top, False)).astype(bool)
    c = np.where(
        ~matched, 0,
        np.where(is_prompt & is_top, 1, np.where(is_prompt, 2, np.where(is_top, 3, 4))),
    ).astype(np.int8)

    # top and b quark of the same decay: sign(top) = sign(b) = -sign(lepton pdgId)
    want = -ak.Array(np.sign(ak.to_numpy(ak.fill_none(best.pdgId, 0))).astype(float))
    gsign = np.sign(g.pdgId)
    tops = g[(abs(g.pdgId) == 6) & last_copy & (gsign == want)]
    t_pt = ak.to_numpy(ak.fill_none(ak.firsts(tops.pt), -1.0)).astype(np.float32)
    bq = ak.zip({"eta": g.eta, "phi": g.phi})[(abs(g.pdgId) == 5) & last_copy & hard & (gsign == want)]
    _, b_dr = _nearest(bq, ak.fill_none(best.eta, 0.0), ak.fill_none(best.phi, 0.0))
    b_dr = ak.to_numpy(ak.fill_none(b_dr, 99.0)).astype(np.float32)

    top_ok = matched & is_top
    cls[sub] = c
    top_pt[sub] = np.where(top_ok, t_pt, -1.0)
    dr_b[sub] = np.where(top_ok, b_dr, 99.0)
    return cls, top_pt, dr_b


@selector(
    uses={
        "Electron.pt", "Electron.eta", "Electron.phi",
        "Muon.pt", "Muon.eta", "Muon.phi",
        "GenPart.pt", "GenPart.eta", "GenPart.phi", "GenPart.pdgId", "GenPart.status",
        "GenPart.statusFlags", "GenPart.genPartIdxMother",
    },
    produces={
        "gen_e_class", "gen_e_top_pt", "gen_e_dr_b",
        "gen_mu_class", "gen_mu_top_pt", "gen_mu_dr_b",
        "n_sel_e", "n_sel_mu", "n_veto_e", "n_veto_mu", "sel_e_pt", "sel_mu_pt",
    },
)
def lepton_gen_truth(
    self: Selector,
    events: ak.Array,
    lepton_results: SelectionResult,
    **kwargs,
) -> ak.Array:
    """Gen truth of the first selected electron and muon (MC only, no selection applied)."""
    gen = ak.zip({f: events.GenPart[f] for f in GEN_FIELDS})

    for flavour, route, abs_pdg in (("e", "Electron", 11), ("mu", "Muon", 13)):
        sel_idx = lepton_results.objects[route][route]
        veto_idx = lepton_results.objects[route]["Veto" + route]
        first = ak.firsts(events[route][sel_idx])
        eta = ak.to_numpy(ak.fill_none(first.eta, 0.0)).astype(float)
        phi = ak.to_numpy(ak.fill_none(first.phi, 0.0)).astype(float)
        valid = ak.to_numpy(ak.num(sel_idx, axis=-1) > 0)
        pt = ak.fill_none(first.pt, 0.0)

        cls, top_pt, dr_b = gen_truth_columns(gen, eta, phi, abs_pdg, valid)
        events = set_ak_column(events, f"gen_{flavour}_class", cls, value_type=np.int8)
        events = set_ak_column(events, f"gen_{flavour}_top_pt", top_pt, value_type=np.float32)
        events = set_ak_column(events, f"gen_{flavour}_dr_b", dr_b, value_type=np.float32)
        events = set_ak_column(events, f"sel_{flavour}_pt", pt, value_type=np.float32)
        events = set_ak_column(
            events, f"n_sel_{flavour}", ak.num(sel_idx, axis=-1), value_type=np.int8,
        )
        events = set_ak_column(
            events, f"n_veto_{flavour}", ak.num(veto_idx, axis=-1), value_type=np.int8,
        )
    return events
