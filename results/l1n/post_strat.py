# ===== Cell 42.5: Self-Contained POST-STRAT Track-2 Full Ensemble (on bit-exact L1N 0.531) =====
# Runs AFTER Cell 40 (STRAT) and Cell 42 (C2_ARM='a') on verified L1N (0.531) submission.csv.
# Cells 0..42 are 100% untouched. Skips library matches (library_max >= 0.825).
# Uses exact slot-preserving rest_only (t25[1:]) gl_fuse.rerank_multi with normalized weights!
T2_POST_STRAT_ON = True
T2_LAM_SCALE = 1.5
T2_INCLUDE_6P = True
T2_UNLOCK_MODE = 'g2'   # none | sf | any12 | hybrid | g1 | g2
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
            print(f'[t2_post_strat] low session budget ({left_s:.0f}s left); keeping L1N submission.csv', flush=True)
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
    lm = {}
    if _ps_os.path.exists(ev_path):
        lm_df = _ps_pd.read_parquet(ev_path, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in lm_df.groupby('molecule_id').library_max.max().to_dict().items()}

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
    qrows_all = {}
    for _r in test_df.itertuples(index=False):
        qrows_all.setdefault(str(_r.molecule_id), []).append(_r)

    # 2. Select molecules to score: ALL non-library molecules with >= 3 candidates (12 real smoke mols on commit)
    cand_map = {}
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
        cand_map = {m: cand_map[m] for m in keep_mids}

    qrows_sub = {m: qrows_all[m] for m in cand_map if m in qrows_all}
    dev = 'cuda' if _ps_torch.cuda.is_available() else 'cpu'
    print(f'[t2_post_strat] scoring {len(cand_map)} mols (lib_skipped={n_lib_skip}, is_rerun={is_rerun}, dev={dev}) from {t2_dir}', flush=True)
    t2_out, t2_audit = _ps_t2i.score_all_track2(cand_map, qrows_sub, t2_dir, device=dev)
    if not is_rerun:
        assert t2_out.get('ff_rank55') and t2_out.get('ff_rank105') and t2_out.get('dreams_graph'), f'Track-2 smoke incomplete: {t2_audit}'

    # 3. Helper functions
    key_cache = {}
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
            return {}
        vs = [dm.get(s) for s in cs]
        fin = [float(v) for v in vs if v is not None and _ps_math.isfinite(float(v))]
        if len(fin) < 2:
            return {}
        mu, sd = float(_ps_np.mean(fin)), float(_ps_np.std(fin))
        if sd < 1e-12:
            return {}
        return {s: (float(v) - mu) / sd for s, v in zip(cs, vs) if v is not None and _ps_math.isfinite(float(v))}

    def _avgz(dlist, cs):
        zms = [_zmap(d, cs) for d in dlist]
        zms = [z for z in zms if z]
        if not zms:
            return {}
        return {s: float(_ps_np.mean([z[s] for z in zms if s in z])) for s in cs if any(s in z for z in zms)}

    # Pull L1N's unmodified 6P state for P3 agreement and optional T2+6P blend
    st = globals().get('_C2_E160_STATE') or {}
    ice_o = st.get('_ice_out') or {}
    gl_o = st.get('_gl_out') or {}
    v10_o = st.get('_v10_out') or {}
    v9_o = st.get('_v9_out') or {}
    cp_o = st.get('_cp_out') or {}
    v11_o = st.get('_v11_out') or {}

    f55_o = t2_out.get('ff_rank55') or {}
    f60_o = t2_out.get('ff_rank60_s2') or {}
    f105_o = t2_out.get('ff_rank105') or {}
    hr105_o = t2_out.get('ff_hardrank105') or {}
    cp2_o = t2_out.get('dreams_cp_v2') or {}
    cp3_o = t2_out.get('dreams_cp_v3') or {}
    cp4_o = t2_out.get('dreams_cp_v4') or {}
    dg1_o = t2_out.get('dreams_graph') or {}
    dg2_o = t2_out.get('dreams_graph_v2') or {}

    unlock_params = {
        'sf': (6, 0.50, 0.10, True),
        'any12': (8, 1.20, 0.40, False),
    }.get(T2_UNLOCK_MODE)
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
        ff_list = [d.get(mid, {}) for d in (f55_o, f60_o, f105_o, hr105_o) if d.get(mid)]
        cp_list = [d.get(mid, {}) for d in (cp2_o, cp3_o, cp4_o) if d.get(mid)]
        dg_list = [d.get(mid, {}) for d in (dg1_o, dg2_o) if d.get(mid)]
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

        id_, gd_ = ice_o.get(mid, {}), gl_o.get(mid, {})
        v10d, v9d, cpd, v11d = v10_o.get(mid, {}), v9_o.get(mid, {}), cp_o.get(mid, {}), v11_o.get(mid, {})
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
                        swap_log.append({'mid': mid, 'from_rk': best_d[0], 'sf': best_d[1], 'd1_ff': best_d[2], 'd2_cp': best_d[3], 'd3_p3': best_d[4]})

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
    audit = {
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
    }
    with open(_ps_os.path.join(work, 't2_post_strat_audit.json'), 'w') as _af:
        _ps_json.dump(audit, _af, indent=2)
    print('[t2_post_strat]', _ps_json.dumps(audit), flush=True)
    if not is_rerun:
        assert n_reranked >= 1, f't2_post_strat smoke reranked 0 molecules: {audit}'


if T2_POST_STRAT_ON:
    try:
        _run_t2_post_strat()
    except Exception:
        import traceback as _ps_tb
        _ps_tb.print_exc()
        if not (bool(globals().get('IS_RERUN', False)) or bool(__import__('os').getenv('KAGGLE_IS_COMPETITION_RERUN'))):
            raise
        print('[t2_post_strat] failed in scoring rerun: L1N submission.csv kept', flush=True)
