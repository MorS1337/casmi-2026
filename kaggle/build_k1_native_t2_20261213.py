"""Private K1+W05NPW runs: rescore the native candidates, never transfer L1N votes."""

import ast
import base64
import json
import textwrap
import zlib
from pathlib import Path

from build_s531_track2_gold_20261212 import (
    DOCKER_IMG,
    TRACK2_DATASET,
    build_post_strat_track2_cell,
    check_pyflakes_code,
)

HERE = Path(__file__).resolve().parent
KITS = ['jnliang/casmi26-scorer-v10-fwdfrag', 'jnliang/casmi26-scorer-v9-fwdfrag']


def replace(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


def p3_source():
    # Copy only the two scorer implementations, not the e160 reranker, its lists or its state.
    nb = json.loads((HERE / 'fork_s531_nu_det_fpc/notebook.ipynb').read_text())
    wrapped = ast.parse(''.join(nb['cells'][38]['source']))
    assignment = wrapped.body[1]
    assert isinstance(assignment, ast.Assign)
    body = zlib.decompress(base64.b64decode(ast.literal_eval(assignment.value))).decode()
    start = body.index('        _v7_amp = ')
    code = textwrap.dedent(body[start:body.index('        # 3C.', start)])
    code = replace(code, '_elcache, _ftcache = {}, {}, {}, {}, {}, {}', '_elcache = {}, {}, {}, {}, {}')
    code = replace(code, '_v10_out, _v9_out, _cp_out = {}, {}, {}', '_v9_out = {}')
    return '''def _k1_fallback(_top25_by_mid, _qrows, _dev):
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
''' + textwrap.indent(code, '    ') + '''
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


'''


R1_RUN = '''from pathlib import Path as _RunPath
import shutil as _run_shutil
_run_root = _RunPath('/kaggle/working')
_run_sub = _run_root / 'submission.csv'
_run_base = _run_root / 'k1_base.csv'
assert globals()['IS_RERUN'] and len(globals()['SAMPLE_IDS']) == 228
_run_shutil.copyfile(_run_sub, _run_base)
for _run_arm, T2_UNLOCK_MODE in [('hyb', 'hybrid'), ('g2', 'g2')]:
    _run_t2_post_strat()
    _run_shutil.copyfile(_run_sub, _run_root / f'k1_{_run_arm}.csv')
    (_run_root / 't2_post_strat_audit.json').rename(_run_root / f'k1_{_run_arm}.json')
    _run_shutil.copyfile(_run_base, _run_sub)
print('[k1_r1] both arms complete', flush=True)
'''


def code_cell(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(True)}


def post_cell(arm, r1):
    src = build_post_strat_track2_cell(1.5, False, arm)
    src = src[src.index('T2_POST_STRAT_ON = '):src.index('\nif T2_POST_STRAT_ON:')]
    src = replace(src, 'T2_POST_STRAT_ON = True', '# K1 + W05NPW: post-conj Track-2 with native third-family votes')
    src = replace(src, "    # Pull L1N's unmodified 6P state for P3 agreement and optional T2+6P blend\n    st = globals().get('_C2_E160_STATE') or {}", '')
    src = replace(src, 'submission_pre_apex_extlib.csv', 'submission_pre_both_extlib.csv')
    src = replace(src, '    test_df = _ps_pd.read_parquet(test_path)', '''    if is_rerun:
        mids = set(sub.molecule_id)
        assert mids and mids <= lm.keys(), 'K1 library guard incomplete'
        assert _ps_os.path.isfile(_pre_ext) and _ps_os.path.isfile(_pre_unq)
        assert mids == set(_d_pe) == set(_d_pu), 'K1 ExtLib guard incomplete'
    test_df = _ps_pd.read_parquet(test_path)
    assert set(test_df.molecule_id.astype(str)) == set(sub.molecule_id)
    assert set(globals()['_test_df'].molecule_id.astype(str)) == set(sub.molecule_id)''')
    src = replace(src, "            print(f'[t2_post_strat] low session budget ({left_s:.0f}s left); keeping L1N submission.csv', flush=True)\n            return", "            raise RuntimeError(f'K1 Track-2 budget left {left_s:.0f}s')")
    src = replace(src, '    if not is_rerun and len(cand_map) > 12:\n        keep_mids = list(cand_map.keys())[:12]', "    if not is_rerun:\n        keep_mids = list(globals()['_ids'])\n        assert len(keep_mids) == 12 and set(keep_mids) <= cand_map.keys()")
    call = '    t2_out, t2_audit = _ps_t2i.score_all_track2(cand_map, qrows_sub, t2_dir, device=dev)'
    score = call + '''
    assert len(t2_out) == 7 and all(t2_out.values()) and not t2_audit['errors'], t2_audit
    st = _k1_votes(cand_map, qrows_sub, dev, is_rerun)'''
    if r1:
        score = '''    if '_K1_R1_BANK' not in globals():
''' + textwrap.indent(score, '    ') + '''
        globals()['_K1_R1_BANK'] = (cand_map, t2_out, t2_audit, st)
    else:
        _first_cands, t2_out, t2_audit, st = globals()['_K1_R1_BANK']
        assert cand_map == _first_cands'''
    src = replace(src, call, score)
    src = replace(src, "'track2': t2_audit,", "'track2': t2_audit, 'k1_p3': st['coverage'],")
    src = replace(src, "'swaps_sample': swap_log[:20]", "'swaps_sample': swap_log")
    if not r1:
        # Cell 32 verifies this real fused frame, then restores the fast commit's format-only CSV.
        src = replace(src, '    lm = {}', '''    if not is_rerun:
        assert globals()['_IG_SMOKE']
        sub = globals()['_fused']
    lm = {}''')
    src = p3_source() + src + (R1_RUN if r1 else '_run_t2_post_strat()\n')
    check_pyflakes_code(src, 'k1_native_' + ('r1' if r1 else arm))
    return code_cell(src)


def build(arm, r1=False):
    parent = HERE / ('fork_r1full_k1w05' if r1 else 'fork_a_final_k1_w05npw_det')
    name = 'r1-k1-native-t2' if r1 else 'k1-npw-t2-' + ('hyb' if arm == 'hybrid' else arm)
    out = HERE / ('fork_' + name.replace('-', '_'))
    nb = json.loads((parent / 'notebook.ipynb').read_text())
    meta = json.loads((parent / 'kernel-metadata.json').read_text())
    assert meta['is_private'] and meta['enable_gpu'] and not meta['enable_internet']
    assert len(nb['cells']) == (58 if r1 else 33)
    assert r1 == any('/r1-mass-spectra' in k for k in meta['dataset_sources'])
    assert 'dropped' in ''.join(nb['cells'][29 if r1 else 19]['source']) and 'NIST' in ''.join(nb['cells'][29 if r1 else 19]['source'])
    nb['cells'].insert(57 if r1 else 33, post_cell(arm, r1))
    pre = "from pathlib import Path as _GuardPath\n_guard = _GuardPath('/kaggle/working')\n(_guard / 'submission_pre_both_extlib.csv').write_bytes((_guard / 'submission.csv').read_bytes())\n"
    check_pyflakes_code(pre, 'k1_extlib_guard')
    pos = 27 if r1 else 18
    assert 'extlib_h72u' in ''.join(nb['cells'][pos]['source'])
    nb['cells'].insert(pos, code_cell(pre))
    slug = 'casmi26-' + name
    meta.update(id='mors1337/' + slug, title=slug, docker_image=DOCKER_IMG)
    meta['dataset_sources'].extend([TRACK2_DATASET, *KITS])
    assert len(set(meta['dataset_sources'])) == len(meta['dataset_sources'])
    out.mkdir()
    (out / 'notebook.ipynb').write_text(json.dumps(nb, ensure_ascii=False))
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(out, slug)


if __name__ == '__main__':
    build('hybrid', r1=True)
    build('hybrid')
    build('g2')
