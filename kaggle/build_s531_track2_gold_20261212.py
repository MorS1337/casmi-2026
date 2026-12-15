#!/usr/bin/env python3
"""Build clean, pyflakes-verified Kaggle L1N (verified 0.531) + POST-STRAT Track-2 + 3PUnlock + VT-DreaMS forks.

Architectural lessons locked in from Dec 12 causal Public LB experiments:
  - L1N (fork_s531_nu_det_fpc): 0.531 EXACT reproduction.
  - L1S (noSTRAT):              0.529 (-0.002 -> KEEP STRAT_ON = True intact!).
  - L1-B1 (arm b1):             0.531 (0.000).
  - L1-JN8P (8P full_then_pin): 0.523 (-0.008 -> REJECTED! Root causes: V7X neg collapse 0.211,
    full_then_pin cross-formula Rank-2 slot displacement, unnormalized sum(lams)=1.40, and mutating
    V9/CP inside Cell 38 which altered Cell 42 C2_ARM='a' Rank-1 swaps).

Therefore this builder:
  1. Keeps Cells 0..42 100% BYTE-IDENTICAL to verified L1N (0.531) (or L1W if --base w05npw)!
  2. Inserts ONE self-contained Cell 42.5 (`POST-STRAT Track-2`) right AFTER Cell 40 (STRAT) and
     Cell 42 (C2_ARM='a') and BEFORE Cell 43 (proof):
     - Skips ALL library-matched molecules (`library_max >= 0.825`) -> 100% library safety & ~30% faster!
     - Runs Track-2 Suite (`4x FwdFrag + 3x CrossPhys + 2x DreaMS-Graph`) directly on the post-STRAT
       submission.csv Top-25 lists (covering BOTH notrestpos AND restpos!).
     - Uses EXACT `rest_only` (`t25[1:]`) slot-preserving `gl_fuse.rerank_multi` with normalized
       `sum(lams) = lam_scale` (ZERO cross-formula displacement! ZERO Rank-1 distortion!).
     - Optional calibrated `--unlock-3p sf|any12` (unanimous 3-paradigm Rank-1 swap: P1=FwdFrag-4,
       P2=CrossPhys-2/3, P3=ICE+GL in pos else V10+V9 in neg; strictly `library_max < 0.825`).
  3. Optional `--vt-dreams` injects zero-MAGMa `DreaMS-Graph v1+v2` reranking into Cell 35 VT OVERLAY
     (`NEURAL_K=40`), preserving existing `d['sn']` neural scores and `d['s']` merge thresholds.
"""
from __future__ import annotations

import argparse
import base64
import copy
import json
import lzma
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCKER_IMG = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
TRACK2_DATASET = "mors1337/casmi26-track2-weights"


def build_post_strat_track2_cell(
    lam_scale: float,
    include_6p: bool,
    unlock_mode: str,
) -> str:
    return f"""# ===== Cell 42.5: Self-Contained POST-STRAT Track-2 Full Ensemble (on bit-exact L1N 0.531) =====
# Runs AFTER Cell 40 (STRAT) and Cell 42 (C2_ARM='a') on verified L1N (0.531) submission.csv.
# Cells 0..42 are 100% untouched. Skips library matches (library_max >= 0.825).
# Uses exact slot-preserving rest_only (t25[1:]) gl_fuse.rerank_multi with normalized weights!
T2_POST_STRAT_ON = True
T2_LAM_SCALE = {float(lam_scale)!r}
T2_INCLUDE_6P = {bool(include_6p)!r}
T2_UNLOCK_MODE = {unlock_mode!r}   # none | sf | any12 | hybrid | g1 | g2
T2_LIB_GUARD = 0.825


def _run_t2_post_strat():
    import glob as _ps_glob
    import json as _ps_json
    import math as _ps_math
    import os as _ps_os
    import pathlib as _ps_path
    import sys as _ps_sys
    import time as _ps_time
    import numpy as _ps_np
    import pandas as _ps_pd
    import torch as _ps_torch
    from rdkit import Chem as _ps_Chem, RDLogger as _ps_RDLogger
    from rdkit.Chem import rdMolDescriptors as _ps_rdmd
    _ps_RDLogger.DisableLog('rdApp.*')

    t0 = _ps_time.time()
    is_rerun = bool(globals().get('IS_RERUN', False)) or bool(_ps_os.getenv('KAGGLE_IS_COMPETITION_RERUN'))
    nb_t0 = globals().get('NB_T0')
    if nb_t0 is not None:
        left_s = 8.75 * 3600.0 - (_ps_time.time() - float(nb_t0))
        if is_rerun and left_s < 1800.0:
            print(f'[t2_post_strat] low session budget ({{left_s:.0f}}s left); keeping L1N submission.csv', flush=True)
            return

    # 1. Locate track2_infer.py and gl_fuse.py
    t2_hits = sorted(_ps_glob.glob('/kaggle/input/**/track2_infer.py', recursive=True))
    gl_hits = sorted(_ps_glob.glob('/kaggle/input/**/gl_fuse.py', recursive=True))
    assert t2_hits, 'track2_infer.py not found under /kaggle/input'
    assert gl_hits, 'gl_fuse.py not found under /kaggle/input'
    t2_dir = _ps_path.Path(t2_hits[0]).parent
    gl_dir = _ps_os.path.dirname(gl_hits[0])
    for _p in (str(t2_dir), gl_dir):
        if _p not in _ps_sys.path:
            _ps_sys.path.insert(0, _p)
    import track2_infer as _ps_t2i
    import gl_fuse as _ps_gl_fuse

    work = '/kaggle/working'
    sub_path = _ps_os.path.join(work, 'submission.csv')
    ev_path = _ps_os.path.join(work, 'frozen_candidate_evidence.parquet')
    comp_dir = str(globals().get('COMP', ''))
    if not comp_dir or not _ps_os.path.isfile(_ps_os.path.join(comp_dir, 'test.parquet')):
        tp_hits = sorted(_ps_glob.glob('/kaggle/input/**/test.parquet', recursive=True))
        assert tp_hits, 'test.parquet not found'
        test_path = tp_hits[0]
    else:
        test_path = _ps_os.path.join(comp_dir, 'test.parquet')

    sub = _ps_pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    lm = {{}}
    if _ps_os.path.exists(ev_path):
        lm_df = _ps_pd.read_parquet(ev_path, columns=['molecule_id', 'library_max'])
        lm = {{str(k): float(v) for k, v in lm_df.groupby('molecule_id').library_max.max().to_dict().items()}}

    # Protect ExtLib experimental spectral-library Rank-1 promotions (same check as Cell 39 _weak_group!)
    extlib_r1_mids = set()
    _pre_ext = _ps_os.path.join(work, 'submission_pre_apex_extlib.csv')
    _pre_unq = _ps_os.path.join(work, 'submission_pre_uniq.csv')
    if _ps_os.path.exists(_pre_ext) and _ps_os.path.exists(_pre_unq):
        _d_pe = dict(_ps_pd.read_csv(_pre_ext, dtype=str, keep_default_na=False).iloc[:, :2].values)
        _d_pu = dict(_ps_pd.read_csv(_pre_unq, dtype=str, keep_default_na=False).iloc[:, :2].values)
        for _mk_e, _v_pe in _d_pe.items():
            _v_pu = _d_pu.get(_mk_e, _v_pe)
            if str(_v_pe).split(';')[0] != str(_v_pu).split(';')[0]:
                extlib_r1_mids.add(str(_mk_e))

    test_df = _ps_pd.read_parquet(test_path)
    qrows_all = {{}}
    for _r in test_df.itertuples(index=False):
        qrows_all.setdefault(str(_r.molecule_id), []).append(_r)

    # 2. Select molecules to score: ALL non-library molecules with >= 3 candidates (12 real smoke mols on commit)
    cand_map = {{}}
    n_lib_skip = 0
    for mid, raw_s in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
        cs = [t for t in raw_s.split(';') if t][:25]
        if len(cs) < 3 or mid not in qrows_all:
            continue
        if is_rerun and lm.get(mid, 0.0) >= T2_LIB_GUARD:
            n_lib_skip += 1
            continue
        if not is_rerun and (len(set(cs)) < 2 or cs[0] == 'C'):
            continue
        cand_map[mid] = cs

    if not is_rerun and len(cand_map) > 12:
        keep_mids = list(cand_map.keys())[:12]
        cand_map = {{m: cand_map[m] for m in keep_mids}}

    qrows_sub = {{m: qrows_all[m] for m in cand_map if m in qrows_all}}
    dev = 'cuda' if _ps_torch.cuda.is_available() else 'cpu'
    print(f'[t2_post_strat] scoring {{len(cand_map)}} mols (lib_skipped={{n_lib_skip}}, is_rerun={{is_rerun}}, dev={{dev}}) from {{t2_dir}}', flush=True)
    t2_out, t2_audit = _ps_t2i.score_all_track2(cand_map, qrows_sub, t2_dir, device=dev)
    if not is_rerun:
        assert t2_out.get('ff_rank55') and t2_out.get('ff_rank105') and t2_out.get('dreams_graph'), f'Track-2 smoke incomplete: {{t2_audit}}'

    # 3. Helper functions
    key_cache = {{}}
    def _fm_ik(smi):
        if smi in key_cache:
            return key_cache[smi]
        m = _ps_Chem.MolFromSmiles(str(smi)) if smi else None
        if m is None:
            key_cache[smi] = ('', '')
        else:
            key_cache[smi] = (_ps_rdmd.CalcMolFormula(m), _ps_Chem.MolToInchiKey(m)[:14])
        return key_cache[smi]

    def _zmap(dm, cs):
        if not isinstance(dm, dict) or not dm:
            return {{}}
        vs = [dm.get(s) for s in cs]
        fin = [float(v) for v in vs if v is not None and _ps_math.isfinite(float(v))]
        if len(fin) < 2:
            return {{}}
        mu, sd = float(_ps_np.mean(fin)), float(_ps_np.std(fin))
        if sd < 1e-12:
            return {{}}
        return {{s: (float(v) - mu) / sd for s, v in zip(cs, vs) if v is not None and _ps_math.isfinite(float(v))}}

    def _avgz(dlist, cs):
        zms = [_zmap(d, cs) for d in dlist]
        zms = [z for z in zms if z]
        if not zms:
            return {{}}
        return {{s: float(_ps_np.mean([z[s] for z in zms if s in z])) for s in cs if any(s in z for z in zms)}}

    # Pull L1N's unmodified 6P state for P3 agreement and optional T2+6P blend
    st = globals().get('_C2_E160_STATE') or {{}}
    ice_o = st.get('_ice_out') or {{}}
    gl_o = st.get('_gl_out') or {{}}
    v10_o = st.get('_v10_out') or {{}}
    v9_o = st.get('_v9_out') or {{}}
    cp_o = st.get('_cp_out') or {{}}
    v11_o = st.get('_v11_out') or {{}}

    f55_o = t2_out.get('ff_rank55') or {{}}
    f60_o = t2_out.get('ff_rank60_s2') or {{}}
    f105_o = t2_out.get('ff_rank105') or {{}}
    hr105_o = t2_out.get('ff_hardrank105') or {{}}
    cp2_o = t2_out.get('dreams_cp_v2') or {{}}
    cp3_o = t2_out.get('dreams_cp_v3') or {{}}
    cp4_o = t2_out.get('dreams_cp_v4') or {{}}
    dg1_o = t2_out.get('dreams_graph') or {{}}
    dg2_o = t2_out.get('dreams_graph_v2') or {{}}

    unlock_params = {{
        'sf': (6, 0.50, 0.10, True),
        'any12': (8, 1.20, 0.40, False),
    }}.get(T2_UNLOCK_MODE)
    allow_missing_p3 = T2_UNLOCK_MODE in ('g1', 'g2')
    is_hybrid = T2_UNLOCK_MODE == 'hybrid' or allow_missing_p3

    new_smiles = []
    n_reranked = 0
    n_list_changed = 0
    n_r1_swapped = 0
    n_extlib_protected = 0
    swap_log = []

    for mid, raw_s in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
        if mid not in cand_map:
            new_smiles.append(raw_s)
            continue
        cands = [t for t in raw_s.split(';') if t]
        t25 = cands[:25]

        # Build normalized Track-2 family weights (0.60 FwdFrag + 0.30 CrossPhys + 0.10 DreaMS-Graph -> sums to 1.00!)
        ff_list = [d.get(mid, {{}}) for d in (f55_o, f60_o, f105_o, hr105_o) if d.get(mid)]
        cp_list = [d.get(mid, {{}}) for d in (cp2_o, cp3_o, cp4_o) if d.get(mid)]
        dg_list = [d.get(mid, {{}}) for d in (dg1_o, dg2_o) if d.get(mid)]
        t2_sd, t2_w = [], []
        if ff_list:
            for dm_i in ff_list:
                t2_sd.append(dm_i); t2_w.append(0.60 / len(ff_list))
        if cp_list:
            for dm_i in cp_list:
                t2_sd.append(dm_i); t2_w.append(0.30 / len(cp_list))
        if dg_list:
            for dm_i in dg_list:
                t2_sd.append(dm_i); t2_w.append(0.10 / len(dg_list))
        if not t2_sd:
            new_smiles.append(raw_s)
            continue
        w_tot = sum(t2_w)
        t2_w = [w / w_tot for w in t2_w]

        id_, gd_ = ice_o.get(mid, {{}}), gl_o.get(mid, {{}})
        v10d, v9d, cpd, v11d = v10_o.get(mid, {{}}), v9_o.get(mid, {{}}), cp_o.get(mid, {{}}), v11_o.get(mid, {{}})
        hi = any(v is not None for v in id_.values())
        hg = any(v is not None for v in gd_.values())

        if T2_INCLUDE_6P:
            if hi and hg:
                b_sd, b_w = [id_, gd_, v10d, v9d, cpd, v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
            elif hi:
                b_sd, b_w = [id_, v10d, v9d, cpd, v11d], [0.34, 0.26, 0.14, 0.14, 0.12]
            elif hg:
                b_sd, b_w = [gd_, v10d, v9d, cpd, v11d], [0.34, 0.26, 0.14, 0.14, 0.12]
            else:
                b_sd, b_w = [v10d, v9d, cpd, v11d], [0.48, 0.22, 0.16, 0.14]
            sd = b_sd + t2_sd
            lams = [0.35 * T2_LAM_SCALE * w for w in b_w] + [0.65 * T2_LAM_SCALE * w for w in t2_w]
        else:
            sd = t2_sd
            lams = [T2_LAM_SCALE * w for w in t2_w]

        # EXACT rest_only slot-preserving fusion (Ranks 2..25; NEVER displaces cross-formula slots or touches Rank 1!)
        rest = t25[1:]
        fms_rest = [_fm_ik(s)[0] for s in rest]
        bscores_rest = [1.0 / (i + 2) for i in range(len(rest))]
        order = _ps_gl_fuse.rerank_multi(rest, None, bscores_rest, fms_rest, sd, lams, top_n=len(rest), min_covered=2)
        reord = [t25[0]] + [rest[i] for i in order]
        n_reranked += 1

        # Optional 3-Paradigm Unanimous Rank-1 Unlock (P1=FwdFrag, P2=CrossPhys, P3=ICE+GL if pos else V10+V9)
        # Strictly skips both library_max >= 0.825 (above) AND ExtLib experimental library Rank-1 hits!
        if (unlock_params is not None or is_hybrid):
            if is_rerun and mid in extlib_r1_mids:
                n_extlib_protected += 1
            else:
                leader = reord[0]
                l_fm, l_ik = _fm_ik(leader)
                p1 = _avgz(ff_list, reord)
                p2 = _avgz(cp_list, reord)
                p3 = _avgz([id_, gd_], reord) if (hi or hg) else _avgz([v10d, v9d], reord)
                if leader in p1 and leader in p2 and (leader in p3 or allow_missing_p3):
                    best_c, best_m, best_d = None, -1e9, None
                    scan_k = 8 if is_hybrid else unlock_params[0]
                    wide_sf = T2_UNLOCK_MODE == 'g2' and len(qrows_sub[mid]) >= 3
                    for rk_pos, s in enumerate(reord[1:scan_k], 2):
                        s_fm, s_ik = _fm_ik(s)
                        if not s_ik or s_ik == l_ik:
                            continue
                        if s not in p1 or s not in p2:
                            continue
                        is_sf = bool(l_fm and s_fm == l_fm)
                        if is_hybrid and is_sf and not wide_sf and rk_pos > 6:
                            continue
                        d1, d2 = p1[s] - p1[leader], p2[s] - p2[leader]
                        if leader in p3 and s in p3:
                            d3 = p3[s] - p3[leader]
                            mn, av = min(d1, d2, d3), (d1 + d2 + d3) / 3.0
                            if is_hybrid:
                                ok = (mn >= 0.10 and (wide_sf or av >= 0.50)) if is_sf else (mn >= 0.40 and av >= 1.20)
                            else:
                                max_rk, min_mean, min_each, same_fm = unlock_params
                                ok = (not same_fm or is_sf) and rk_pos <= max_rk and mn >= min_each and av >= min_mean
                        elif allow_missing_p3:
                            # Absence only: a measured dissenting third vote must never fall through.
                            d3 = None
                            av = (d1 + d2) / 2.0
                            ok = min(d1, d2) >= 3.0
                        else:
                            continue
                        if ok and av > best_m:
                            best_m = av; best_c = s
                            best_d = (rk_pos, int(is_sf), round(d1, 3), round(d2, 3), None if d3 is None else round(d3, 3))
                    if best_c is not None:
                        reord = [best_c] + [s for s in reord if s != best_c]
                        n_r1_swapped += 1
                        swap_log.append({{'mid': mid, 'from_rk': best_d[0], 'sf': best_d[1], 'd1_ff': best_d[2], 'd2_cp': best_d[3], 'd3_p3': best_d[4]}})

        final_l = reord + cands[25:]
        out_s = ';'.join(final_l[:25])
        if out_s != raw_s:
            n_list_changed += 1
        new_smiles.append(out_s)

    res = sub.assign(smiles=new_smiles)
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    assert all(1 <= len(v.split(';')) <= 25 and all(v.split(';')) for v in res.smiles)
    sub.to_csv(_ps_os.path.join(work, 'submission_pre_t2_poststrat.csv'), index=False)
    res.to_csv(sub_path + '.t2ps_tmp', index=False)
    _ps_os.replace(sub_path + '.t2ps_tmp', sub_path)
    audit = {{
        'status': 'applied',
        'is_rerun': is_rerun,
        'lam_scale': T2_LAM_SCALE,
        'include_6p': T2_INCLUDE_6P,
        'unlock_mode': T2_UNLOCK_MODE,
        'lib_guard': T2_LIB_GUARD,
        'n_total': len(sub),
        'n_lib_skip': n_lib_skip,
        'n_extlib_protected': n_extlib_protected,
        'n_reranked': n_reranked,
        'n_list_changed': n_list_changed,
        'n_r1_swapped': n_r1_swapped,
        'swaps_sample': swap_log[:20],
        'track2': t2_audit,
        'elapsed_s': round(_ps_time.time() - t0, 2),
    }}
    with open(_ps_os.path.join(work, 't2_post_strat_audit.json'), 'w') as _af:
        _ps_json.dump(audit, _af, indent=2)
    print('[t2_post_strat]', _ps_json.dumps(audit), flush=True)
    if not is_rerun:
        assert n_reranked >= 1, f't2_post_strat smoke reranked 0 molecules: {{audit}}'


if T2_POST_STRAT_ON:
    try:
        _run_t2_post_strat()
    except Exception:
        import traceback as _ps_tb
        _ps_tb.print_exc()
        if not (bool(globals().get('IS_RERUN', False)) or bool(__import__('os').getenv('KAGGLE_IS_COMPETITION_RERUN'))):
            raise
        print('[t2_post_strat] failed in scoring rerun: L1N submission.csv kept', flush=True)
"""


VT_DREAMS_HOOK = """    # ===== OURS: DreaMS-Graph v1+v2 Virtual-NP NEURAL_K=40 rerank (zero MAGMa, ~15s on T4) =====
    try:
        import glob as _vtd_glob, pathlib as _vtd_path, torch as _vtd_torch
        _vtd_hits = sorted(_vtd_glob.glob('/kaggle/input/**/track2_infer.py', recursive=True))
        if _vtd_hits:
            _vtd_dir = _vtd_path.Path(_vtd_hits[0]).parent
            if str(_vtd_dir) not in sys.path:
                sys.path.insert(0, str(_vtd_dir))
            import track2_infer as _vtd_t2
            _vtd_ckpts = [p for p in (_vtd_dir / 'dreams_graph95m.pt', _vtd_dir / 'dreams_graph_v2.pt') if p.exists()]
            if _vtd_ckpts:
                _vtd_t0 = time.time()
                _vtd_mids = [str(m) for m in sub.molecule_id if (strat is None or str(m) in strat) and str(m) in R and len(R[str(m)].get('smiles') or []) >= 2]
                if _vtd_mids:
                    _vtd_cands = {m: list(R[m]['smiles'][:40]) for m in _vtd_mids}
                    _vtd_te = pd.read_parquet(test)
                    _vtd_qrows = {}
                    for _vr in _vtd_te.itertuples(index=False):
                        _vm = str(_vr.molecule_id)
                        if _vm in _vtd_cands:
                            _vtd_qrows.setdefault(_vm, []).append(_vr)
                    _vtd_dev = 'cuda' if _vtd_torch.cuda.is_available() else 'cpu'
                    _vtd_res = _vtd_t2.score_dreams_graph_only(_vtd_ckpts, _vtd_cands, _vtd_qrows, device=_vtd_dev)
                    _vtd_moved = 0
                    for _vm in _vtd_mids:
                        _vd = R[_vm]; _vsm = _vd['smiles'][:40]
                        _v_first = _vsm[0]
                        _v_sc_list, _v_w_list = [], []
                        _v_w_each = 0.45 / float(max(len(_vtd_res), 1))
                        for _v_mp in _vtd_res.values():
                            _v_dm = _v_mp.get(_vm) or {}
                            _v_arr = [float(_v_dm[s]) if (s in _v_dm and _v_dm[s] is not None) else float('nan') for s in _vsm]
                            if sum(np.isfinite(_v_arr)) >= 2:
                                _v_sc_list.append(_v_arr); _v_w_list.append(_v_w_each)
                        if _v_sc_list:
                            _vn = len(_vsm)
                            _vbase = _vd.get('sn') if (isinstance(_vd.get('sn'), list) and len(_vd.get('sn')) >= _vn) else _vd['s'][:_vn]
                            _vcomb = np.asarray(_vbase[:_vn], dtype=np.float64).copy()
                            for _vsc, _vw in zip(_v_sc_list, _v_w_list):
                                _vcomb += float(_vw) * vt_core.zs(_vsc)
                            _vo = [int(_vi) for _vi in np.argsort(-_vcomb, kind='stable')]
                            for _vk in ('smiles', 'keys', 'fz', 'prior', 's', 'pc', 'nb', 'ps'):
                                if len(_vd.get(_vk) or []) >= _vn:
                                    _vd[_vk] = [_vd[_vk][_vi] for _vi in _vo] + list(_vd[_vk][_vn:])
                            _vd['sn'] = [float(_vcomb[_vi]) for _vi in _vo]
                            if _vd['smiles'][0] != _v_first:
                                _vtd_moved += 1
                    print(f'[vt_dreams] reranked {len(_vtd_mids)} mols with {len(_vtd_ckpts)} DreaMS-Graph ckpts, top1_changed={_vtd_moved} in {time.time()-_vtd_t0:.1f}s', flush=True)
    except Exception as _vtd_e:
        traceback.print_exc()
        if not is_rerun:
            raise
        print('[vt_dreams] failed in scoring rerun; keeping original VT order:', repr(_vtd_e), flush=True)
"""


def check_pyflakes_code(code: str, label: str, strict_undef: bool = True, forbidden_tokens: tuple[str, ...] = ()) -> None:
    compile(code, f"{label}.py", "exec")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp_p = tf.name
    pf = subprocess.run([sys.executable, "-m", "pyflakes", tmp_p], capture_output=True, text=True)
    lines = [l for l in (pf.stdout + pf.stderr).splitlines() if l.strip()]
    undef = [l for l in lines if "undefined name" in l]
    print(f"[pyflakes {label}] len={len(code)} chars, warnings={len(lines)}, undefined={len(undef)}")
    for l in undef:
        print("  UNDEF:", l)
    if strict_undef and undef:
        raise AssertionError(f"Undefined names in {label}: {undef}")
    if forbidden_tokens and any(tok in "\n".join(undef) for tok in forbidden_tokens):
        raise AssertionError(f"Forbidden undefined name in {label}: {undef}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["l1n", "w05npw"], default="l1n",
                    help="l1n = exact verified 0.531 (fork_s531_nu_det_fpc); w05npw = fork_s531_w05npw_det_fpc")
    ap.add_argument("--slug", required=True, help="Kaggle kernel slug (without mors1337/)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lam-scale", type=float, default=1.5, help="Normalized Track-2 fusion strength in rest_only gl_fuse")
    ap.add_argument("--include-6p", action="store_true", help="Blend 0.35 L1N-6P + 0.65 Track-2 instead of 100% Track-2 on top of base_ranker")
    ap.add_argument("--unlock-3p", choices=["none", "sf", "any12", "hybrid", "g1", "g2"], default="none",
                    help="Rank-1 unlock: g1 adds strong two-vote fallback only for missing P3; "
                         "g2 also relaxes same-formula rank and mean gates at >=3 spectra")
    ap.add_argument("--vt-dreams", action="store_true",
                    help="Inject zero-MAGMa DreaMS-Graph v1+v2 NEURAL_K=40 rerank into Cell 35 VT OVERLAY")
    args = ap.parse_args()

    src_dir = REPO / ("kaggle/fork_s531_nu_det_fpc" if args.base == "l1n" else "kaggle/fork_s531_w05npw_det_fpc")
    nb = copy.deepcopy(json.load(open(src_dir / "notebook.ipynb")))
    meta = copy.deepcopy(json.load(open(src_dir / "kernel-metadata.json")))
    assert len(nb["cells"]) == 44, f"Unexpected cell count in {src_dir}: {len(nb['cells'])}"

    # 0. Optional VT-DreaMS hook in Cell 35 (b85+lzma wrapped cell!)
    if args.vt_dreams:
        src35 = "".join(nb["cells"][35]["source"])
        m35 = re.search(r"b85decode\('([^']+)'\)", src35)
        assert m35, "Could not unpack Cell 35 b85 payload"
        code35 = lzma.decompress(base64.b85decode(m35.group(1))).decode("utf-8")
        anchor35 = "    _probe = VT_RULE.get('mode') in ('vonly', 'vnew') or bool(VT_RULE.get('probe'))"
        assert anchor35 in code35, "Could not find _probe anchor in Cell 35"
        code35_new = code35.replace(anchor35, VT_DREAMS_HOOK + "\n" + anchor35, 1)
        check_pyflakes_code(code35_new, "cell35_vt_dreams", strict_undef=False, forbidden_tokens=("_vtd_", "track2_infer"))
        b85_new = base64.b85encode(lzma.compress(code35_new.encode("utf-8"))).decode("ascii")
        nb["cells"][35]["source"] = [
            "# Cell 35: VT OVERLAY + DreaMS-Graph v1+v2 NEURAL_K=40 rerank\n",
            "import base64 as _v66ag_b64, lzma as _v66ag_lz\n",
            f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{b85_new}')).decode('utf-8')\n",
            "exec(compile(_v66ag_body, 'vt_overlay_dreams.py', 'exec'), globals())\n",
        ]
        print("[patch Cell 35] VT-DreaMS NEURAL_K=40 hook injected")

    # 1. Insert self-contained Cell 42.5 right before Cell 43 proof (Cells 0..42 remain 100% bit-exact L1N 0.531!)
    ps_code = build_post_strat_track2_cell(args.lam_scale, args.include_6p, args.unlock_3p)
    check_pyflakes_code(ps_code, "cell42_5_post_strat_t2", strict_undef=True)
    ps_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in ps_code.splitlines()],
    }
    nb["cells"].insert(43, ps_cell)
    print(f"[insert Cell 42.5] self-contained POST-STRAT Track-2 on exact {args.base.upper()} (lam={args.lam_scale}, inc6p={args.include_6p}, unlock={args.unlock_3p})")

    # 2. Metadata
    meta["id"] = f"mors1337/{args.slug}"
    meta["title"] = args.slug
    meta["docker_image"] = DOCKER_IMG
    ds = list(meta.get("dataset_sources", []))
    if TRACK2_DATASET not in ds:
        ds.append(TRACK2_DATASET)
    meta["dataset_sources"] = ds

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "notebook.ipynb", "w") as f:
        json.dump(nb, f, indent=1)
    with open(args.out_dir / "kernel-metadata.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[BUILT] {args.out_dir} -> id={meta['id']} base={args.base} datasets={len(ds)} lam={args.lam_scale} inc6p={args.include_6p} unlock={args.unlock_3p} vt_dreams={args.vt_dreams}")


if __name__ == "__main__":
    main()
