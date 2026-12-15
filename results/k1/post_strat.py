def _k1_fallback(_top25_by_mid, _qrows, _dev):
    import sys
    from collections import defaultdict as _ig_dd
    from pathlib import Path
    import numpy as _ig_np
    import torch as _ig_torch
    from rdkit import Chem as _ig_Chem
    def weight(name):
        path, = list(Path('/kaggle/input').rglob(name))
        if str(path.parent) not in sys.path:
            sys.path.insert(0, str(path.parent))
        return path
    _v10_ckpts = [weight('final_v10_fwdfrag.pt'), weight('best_validation_v10_fwdfrag.pt')]
    _v9_hits = [weight('final_v9_fwdfrag.pt')]
    import magma_v2_kit as _mk, v6_phys_kit as _v6k
    import v9_fwdfrag_kit as _v9k, v10_fwdfrag_kit as _v10k
    _audit = {}
    _v7_amp = (_dev == 'cuda')
    _v7_dtype = _ig_torch.bfloat16 if (_v7_amp and _ig_torch.cuda.is_bf16_supported()) else _ig_torch.float16
    _dummy_g = _v6k.smiles_to_graph('C', max_atoms=96)
    _gcache, _fcache, _fcache255, _fcache256, _elcache = {}, {}, {}, {}, {}
    for _cs in _top25_by_mid.values():
        for _s in _cs:
            if _s not in _fcache:
                _fi = _mk.enumerate_cleavage_v2(str(_s), return_masks=True)
                _fcache[_s] = _fi
                _mol = _ig_Chem.MolFromSmiles(str(_s))
                if _fi is not None and _mol is not None:
                    _elcache[_s] = _ig_np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in _mol.GetAtoms()][:int(_fi['n_atoms'])], dtype=_ig_np.uint8)
                else:
                    _elcache[_s] = _ig_np.zeros(1, dtype=_ig_np.uint8)
            if _s not in _gcache:
                _gcache[_s] = _v6k.smiles_to_graph(str(_s), max_atoms=96)

    # 3A. Score ALL Top-25 candidates with 2-Seed V10-TIMS-FwdFrag-GPS-Rearrange (FINAL + CV Ep20, 14-ch atom-gated)
    _v9_out = {}
    _v10_accum = {}
    for _v10_p in _v10_ckpts:
        _v10ck = _ig_torch.load(_v10_p, map_location=_dev, weights_only=False)
        _v10net = _v10k.V10TimsFwdFragGPS(_v10ck['cfg']).to(_dev)
        _v10net.load_state_dict(_v10ck['state_dict'], strict=True); _v10net.eval()
        with _ig_torch.inference_mode():
            for _mid, _cs in _top25_by_mid.items():
                _rows = _qrows.get(_mid, [])[:32]
                if not _rows: continue
                _gs, _vg = [], []
                for _s in _cs:
                    _g = _gcache.get(_s)
                    if _g is None: _gs.append(_dummy_g); _vg.append(False)
                    else: _gs.append(_g); _vg.append(True)
                if sum(_vg) < 2: continue
                _K = len(_cs)
                _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                    _H10, _av10, _gm10, _adj10, _ae10 = _v10net.encode_graphs(_gb, edge_drop=0.0)
                _Ag10 = _H10.shape[1]
                _mr_l, _ff_l, _fm_l, _el_l, _fn_l = [], [], [], [], []
                for _s in _cs:
                    _fi10 = _fcache.get(_s)
                    if _fi10 is not None and len(_fi10['mass']) > 255:
                        if _s not in _fcache255:
                            _fcache255[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=255, return_masks=True)
                        _fi10 = _fcache255[_s]
                    _mr, _ff, _fm, _fn = _v10k.build_frag_tensors_v10(_fi10, max_atoms=_Ag10, max_frags=256)
                    _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _el_l.append(_elcache[_s]); _fn_l.append(_fn)
                _max_k = max(max(_fn_l), 1)
                _mret_t = _ig_torch.zeros((_K, _max_k, _Ag10), dtype=_ig_torch.float32, device=_dev)
                _fft_t = _ig_torch.zeros((_K, _max_k, 11), dtype=_ig_torch.float32, device=_dev)
                _fvt_t = _ig_torch.zeros((_K, _max_k), dtype=_ig_torch.bool, device=_dev)
                for _ci in range(_K):
                    _fn = _fn_l[_ci]
                    if _fn > 0:
                        _mret_t[_ci, :_fn, :_Ag10] = _ig_torch.from_numpy(_mr_l[_ci][:, :_Ag10]).to(_dev)
                        _fft_t[_ci, :_fn] = _ig_torch.from_numpy(_ff_l[_ci]).to(_dev)
                        _fvt_t[_ci, :_fn] = True
                _cgroups = _ig_dd(list)
                for _r in _rows:
                    try:
                        _prec = float(_r.precursor_mz)
                        if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                        _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                        _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                        if len(_mz) != len(_it) or len(_mz) < 2: continue
                        _ad = str(getattr(_r, 'adduct', '') or '')
                        _aid = _v6k.adduct_to_index(_ad)
                        _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                        _pol_i = 1 if _pol_f >= 0.0 else -1
                        _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                        _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
                    except Exception:
                        continue
                if not _cgroups: continue
                _sc10_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp10 = 0
                for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                    _, _ch_act = _v10k.get_ion_channel_offsets_v10(_ad, _pol_i)
                    with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                        _c10 = _v10net.encode_condition(
                            _ig_torch.full((_K,), _aid, dtype=_ig_torch.long, device=_dev),
                            _ig_torch.full((_K,), float(_cer), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.full((_K,), float(_cki), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.full((_K,), float(_pol_i), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.ones((_K,), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.full((_K,), float(_prr), dtype=_ig_torch.float32, device=_dev),
                        )
                        _p10 = _v10net.predict_from_graph_tokens(
                            _H10, _av10, _gm10, _adj10, _ae10, _mret_t, _fft_t, _fvt_t, _c10,
                            _ig_torch.from_numpy(_ch_act).to(_dev).unsqueeze(0).expand(_K, -1))
                    _p10_np = _p10.float().cpu().numpy()
                    _fg_l = [_v10k.compute_frag_channel_gate(_mr_l[_ci], _el_l[_ci], _ch_act)[0] if _fn_l[_ci] > 0 else None for _ci in range(_K)]
                    for _mz, _it, _prec in _spl:
                        for _ci in range(_K):
                            if _fn_l[_ci] == 0: continue
                            _, _c75, _, _ = _v10k.score_forward_v10_multi_metric(
                                _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _fg_l[_ci], _p10_np[_ci, :_fn_l[_ci], :],
                                ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                            _sc10_tot[_ci] += _c75
                        _nsp10 += 1
                if _nsp10 > 0:
                    _acc = _v10_accum.setdefault(_mid, {})
                    for _i, _s in enumerate(_cs):
                        if _vg[_i]:
                            _acc[_s] = _acc.get(_s, 0.0) + float(_sc10_tot[_i] / _nsp10) / len(_v10_ckpts)
                        elif _s not in _acc:
                            _acc[_s] = None
        del _v10net, _v10ck
        if _dev == 'cuda': _ig_torch.cuda.empty_cache()
    _v10_out = _v10_accum
    _audit['n_v10_scored'] = len(_v10_out)

    # 3B. Score ALL Top-25 candidates with V9-TIMS-FwdFrag-Coalesced (+0.004 causal Public LB proof!)
    _v9ck = _ig_torch.load(_v9_hits[0], map_location=_dev, weights_only=False)
    _v9net = _v9k.V9TimsFwdFrag(_v9ck['cfg']).to(_dev)
    _v9net.load_state_dict(_v9ck['state_dict'], strict=True); _v9net.eval()
    with _ig_torch.inference_mode():
        for _mid, _cs in _top25_by_mid.items():
            _rows = _qrows.get(_mid, [])[:32]
            if not _rows: continue
            _gs, _vg = [], []
            for _s in _cs:
                _g = _gcache.get(_s)
                if _g is None: _gs.append(_dummy_g); _vg.append(False)
                else: _gs.append(_g); _vg.append(True)
            if sum(_vg) < 2: continue
            _K = len(_cs)
            _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
            with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                _H9, _av9, _gm9, _adj9 = _v9net.encode_graphs(_gb, edge_drop=0.0)
            _Ag9 = _H9.shape[1]
            _mr_l, _ff_l, _fm_l, _fn_l = [], [], [], []
            for _s in _cs:
                _fi9 = _fcache.get(_s)
                if _fi9 is not None and len(_fi9['mass']) > 256:
                    if _s not in _fcache256:
                        _fcache256[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=256, return_masks=True)
                    _fi9 = _fcache256[_s]
                _mr, _ff, _fm, _fn = _v9k.build_frag_tensors_from_finfo(_fi9, max_atoms=_Ag9, max_frags=256)
                _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _fn_l.append(_fn)
            _max_k = max(max(_fn_l), 1)
            _mret_t = _ig_torch.zeros((_K, _max_k, _Ag9), dtype=_ig_torch.float32, device=_dev)
            _fft_t = _ig_torch.zeros((_K, _max_k, 10), dtype=_ig_torch.float32, device=_dev)
            _fvt_t = _ig_torch.zeros((_K, _max_k), dtype=_ig_torch.bool, device=_dev)
            for _ci in range(_K):
                _fn = _fn_l[_ci]
                if _fn > 0:
                    _mret_t[_ci, :_fn, :_Ag9] = _ig_torch.from_numpy(_mr_l[_ci][:, :_Ag9]).to(_dev)
                    _fft_t[_ci, :_fn] = _ig_torch.from_numpy(_ff_l[_ci]).to(_dev)
                    _fvt_t[_ci, :_fn] = True
            _cgroups = _ig_dd(list)
            for _r in _rows:
                try:
                    _prec = float(_r.precursor_mz)
                    if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                    _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                    _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                    if len(_mz) != len(_it) or len(_mz) < 2: continue
                    _ad = str(getattr(_r, 'adduct', '') or '')
                    _aid = _v6k.adduct_to_index(_ad)
                    _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                    _pol_i = 1 if _pol_f >= 0.0 else -1
                    _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                    _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
                except Exception:
                    continue
            if not _cgroups: continue
            _sc9_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp9 = 0
            for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                _, _ch_act = _v9k.get_ion_channel_offsets(_ad, _pol_i)
                with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                    _c9 = _v9net.encode_condition(
                        _ig_torch.full((_K,), _aid, dtype=_ig_torch.long, device=_dev),
                        _ig_torch.full((_K,), float(_cer), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.full((_K,), float(_cki), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.full((_K,), float(_pol_i), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.ones((_K,), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.full((_K,), float(_prr), dtype=_ig_torch.float32, device=_dev),
                    )
                    _p9 = _v9net.predict_from_graph_tokens(_H9, _av9, _gm9, _adj9, _mret_t, _fft_t, _fvt_t, _c9,
                                                           _ig_torch.from_numpy(_ch_act).to(_dev).unsqueeze(0).expand(_K, -1))
                _p9_np = _p9.float().cpu().numpy()
                for _mz, _it, _prec in _spl:
                    for _ci in range(_K):
                        if _fn_l[_ci] == 0: continue
                        _c75, _, _ = _v9k.score_forward_merged_stein_scott(
                            _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _p9_np[_ci, :_fn_l[_ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
                        _sc9_tot[_ci] += _c75
                    _nsp9 += 1
            if _nsp9 > 0:
                _v9_out[_mid] = {_s: (float(_sc9_tot[_i] / _nsp9) if _vg[_i] else None) for _i, _s in enumerate(_cs)}
    del _v9net, _v9ck
    if _dev == 'cuda': _ig_torch.cuda.empty_cache()
    _audit['n_v9_scored'] = len(_v9_out)


    print('[k1_p3] V10/V9', _audit, flush=True)
    return _v10_out, _v9_out


def _k1_votes(candidates, qrows, device, rerun):
    ice, gl = globals()['_ice_out'], globals()['_gl_out']
    assert ice and gl and globals()['_FW']['status'] == 'written'
    # The HYB gate chooses the family per molecule, not per challenger. A missing
    # pair in a covered molecule must not get a third vote from a different model.
    uncovered = {m: cs for m, cs in candidates.items() if not any(
        v is not None for bank in (ice, gl) for v in bank.get(m, {}).values())}
    requested = uncovered if rerun else candidates
    v10, v9 = _k1_fallback(requested, qrows, device) if requested else ({}, {})
    assert not requested or (v10 and v9), 'K1 third-family fallback did not run'
    coverage = dict(eligible=len(candidates), ice_or_gl=len(candidates) - len(uncovered),
                    fallback=len(uncovered), v10=len(v10), v9=len(v9),
                    missing=sorted(set(uncovered) - set(v10) - set(v9)))
    print('[k1_p3] native', coverage, flush=True)
    return dict(_ice_out=ice, _gl_out=gl, _v10_out=v10, _v9_out=v9, coverage=coverage)


# K1 + W05NPW: post-conj Track-2 with native third-family votes
T2_LAM_SCALE = 1.5
T2_INCLUDE_6P = False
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
            raise RuntimeError(f'K1 Track-2 budget left {left_s:.0f}s')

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
    if not is_rerun:
        assert globals()['_IG_SMOKE']
        sub = globals()['_fused']
    lm = {}
    if _ps_os.path.exists(ev_path):
        lm_df = _ps_pd.read_parquet(ev_path, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in lm_df.groupby('molecule_id').library_max.max().to_dict().items()}

    # Protect ExtLib experimental spectral-library Rank-1 promotions (same check as Cell 39 _weak_group!)
    extlib_r1_mids = set()
    _pre_ext = _ps_os.path.join(work, 'submission_pre_both_extlib.csv')
    _pre_unq = _ps_os.path.join(work, 'submission_pre_uniq.csv')
    if _ps_os.path.exists(_pre_ext) and _ps_os.path.exists(_pre_unq):
        _d_pe = dict(_ps_pd.read_csv(_pre_ext, dtype=str, keep_default_na=False).iloc[:, :2].values)
        _d_pu = dict(_ps_pd.read_csv(_pre_unq, dtype=str, keep_default_na=False).iloc[:, :2].values)
        for _mk_e, _v_pe in _d_pe.items():
            _v_pu = _d_pu.get(_mk_e, _v_pe)
            if str(_v_pe).split(';')[0] != str(_v_pu).split(';')[0]:
                extlib_r1_mids.add(str(_mk_e))

    if is_rerun:
        mids = set(sub.molecule_id)
        assert mids and mids <= lm.keys(), 'K1 library guard incomplete'
        assert _ps_os.path.isfile(_pre_ext) and _ps_os.path.isfile(_pre_unq)
        assert mids == set(_d_pe) == set(_d_pu), 'K1 ExtLib guard incomplete'
    test_df = _ps_pd.read_parquet(test_path)
    assert set(test_df.molecule_id.astype(str)) == set(sub.molecule_id)
    assert set(globals()['_test_df'].molecule_id.astype(str)) == set(sub.molecule_id)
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

    if not is_rerun:
        keep_mids = list(globals()['_ids'])
        assert len(keep_mids) == 12 and set(keep_mids) <= cand_map.keys()
        cand_map = {m: cand_map[m] for m in keep_mids}

    qrows_sub = {m: qrows_all[m] for m in cand_map if m in qrows_all}
    dev = 'cuda' if _ps_torch.cuda.is_available() else 'cpu'
    print(f'[t2_post_strat] scoring {len(cand_map)} mols (lib_skipped={n_lib_skip}, is_rerun={is_rerun}, dev={dev}) from {t2_dir}', flush=True)
    t2_out, t2_audit = _ps_t2i.score_all_track2(cand_map, qrows_sub, t2_dir, device=dev)
    assert len(t2_out) == 7 and all(t2_out.values()) and not t2_audit['errors'], t2_audit
    st = _k1_votes(cand_map, qrows_sub, dev, is_rerun)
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
        'swaps_sample': swap_log,
        'track2': t2_audit, 'k1_p3': st['coverage'],
        'elapsed_s': round(_ps_time.time() - t0, 2),
    }
    with open(_ps_os.path.join(work, 't2_post_strat_audit.json'), 'w') as _af:
        _ps_json.dump(audit, _af, indent=2)
    print('[t2_post_strat]', _ps_json.dumps(audit), flush=True)
    if not is_rerun:
        assert n_reranked >= 1, f't2_post_strat smoke reranked 0 molecules: {audit}'

_run_t2_post_strat()
