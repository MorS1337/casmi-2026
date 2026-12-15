#!/usr/bin/env python3
"""Shared spectrum & molecule featurizer for DreaMS-CASMI-95M (train, live R1 eval, Kaggle T4 inference).

Zero train/serve skew: uses the exact same tautomer-canonical stereo-removed RDKit representation
as the official competition metric (InChIKey14), 2048-bit Morgan r=2 + 167-bit MACCS + 21 dense
stoichiometry/physicochemical features (= 2236 dims).
"""
from __future__ import annotations

import ast
import json
import math
import re

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

PROTON = 1.007276467
PREC_INTENS = 1.1

ADDUCT_LIST = [
    "[M+H]+",
    "[M-H]-",
    "[2M+Na]+",
    "[M+Na]+",
    "[2M+H]+",
    "[M+CH2O2-H]-",
    "[2M-H]-",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M-H2O+H]+",
    "[M+K]+",
    "[M]+",
    "[M+C2H4O2-H]-",
    "[M-2H2O+H]+",
    "[M+2H]2+",
    "[2M+Na-2H]-",
    "[2M+CH2O2-H]-",
    "[M-H2O]+",
    "[M-CH3]-",
    "[M-2H]-",
    "[M-2H]2-",
    "[M+Na-2H]-",
    "[M+H+Na]2+",
    "[M-H2O-H]-",
    "[M+CH3OH+H]+",
    "[M+ACN+H]+",
    "[M+ACN+Na]+",
    "[M+2Na-H]+",
    "[M+H-NH3]+",
    "[M+H-CO]+",
    "[2M+NH4]+",
    "[2M+K]+",
    "[M-H-H2O]-",
    "[M-H-CO2]-",
    "[M+Br]-",
    "[M+TFA-H]-",
    "[M-]-",
    "[M+2H]+",
    "[M+H+NH4]2+",
    "[M+2Na]2+",
    "[2M+ACN+H]+",
    "[2M+C2H4O2-H]-",
    "[M+K-2H]-",
    "[M+CH3CN+H]+",
    "[M+H2O+H]+",
    "[M-H+Na]+",
    "[M+3H]3+",
    "[M-3H]3-",
]
N_ADDUCTS = 64  # index 0 = unknown; 1..len(ADDUCT_LIST) = known

ADDUCT_ALIAS = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+H2O+H]+": "[M+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+CH3CN+H]+": "[M+ACN+H]+",
}
_ADDUCT_TO_IX = {a: i + 1 for i, a in enumerate(ADDUCT_LIST)}

ELEM_SCALES = np.array([30.0, 50.0, 5.0, 10.0, 2.0, 2.0, 3.0, 2.0, 2.0, 2.0, 15.0], dtype=np.float32)
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_FORMULA_EIDX = {"C": 0, "H": 1, "N": 2, "O": 3, "P": 4, "S": 5, "F": 6, "Cl": 7, "Br": 8, "I": 9}

MOL_FEAT_DIM = 2048 + 167 + 21  # 2236
ELEM_DIM = 11

_MORGAN_GEN = None
_TAUT_ENUM = None


def _get_rdkit_helpers():
    global _MORGAN_GEN, _TAUT_ENUM
    if _MORGAN_GEN is None:
        _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    if _TAUT_ENUM is None:
        te = rdMolStandardize.TautomerEnumerator()
        te.SetMaxTautomers(32)
        te.SetMaxTransforms(32)
        _TAUT_ENUM = te
    return _MORGAN_GEN, _TAUT_ENUM


def adduct_to_index(adduct: str) -> int:
    s = str(adduct or "").strip()
    s = ADDUCT_ALIAS.get(s, s)
    return _ADDUCT_TO_IX.get(s, 0)


def parse_pol(mode, adduct: str) -> int:
    if isinstance(mode, (int, np.integer)):
        return 1 if int(mode) >= 0 else -1
    m = str(mode or "").lower().strip()
    if m in ("positive", "pos", "1", "+", "1.0"):
        return 1
    if m in ("negative", "neg", "-1", "-", "-1.0"):
        return -1
    a = str(adduct or "").strip()
    if a.endswith("+"):
        return 1
    if a.endswith("-"):
        return -1
    return 1


def array_value(x) -> np.ndarray:
    if x is None:
        return np.zeros(0, dtype=np.float32)
    if isinstance(x, np.ndarray):
        return x.astype(np.float32, copy=False).reshape(-1)
    if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=np.float32).reshape(-1)
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except (ValueError, TypeError):
            try:
                x = ast.literal_eval(x)
            except (ValueError, SyntaxError):
                x = x.replace(",", " ").split()
    return np.asarray(x, dtype=np.float32).reshape(-1)


def parse_ce(ce) -> tuple[float, float]:
    if ce is None:
        return 0.0, 0.0
    if isinstance(ce, (int, float, np.floating, np.integer)):
        v = float(ce)
        return (float(np.clip(v, 0.0, 300.0)), 1.0) if (math.isfinite(v) and v >= 0.0) else (0.0, 0.0)
    try:
        a = array_value(ce)
        a = a[np.isfinite(a) & (a >= 0.0)]
        if len(a):
            return float(np.clip(a.mean(), 0.0, 300.0)), 1.0
    except Exception:
        pass
    return 0.0, 0.0


def formula_to_elem11(formula: str) -> np.ndarray:
    out = np.zeros(11, dtype=np.float32)
    if not formula:
        return out
    cnts = np.zeros(10, dtype=np.float32)
    ok = False
    for el, num in _FORMULA_RE.findall(formula):
        idx = _FORMULA_EIDX.get(el)
        if idx is not None:
            cnts[idx] += float(int(num) if num else 1)
            ok = True
    if ok:
        rdbe = cnts[0] - 0.5 * (cnts[1] + cnts[6] + cnts[7] + cnts[8] + cnts[9]) + 0.5 * (cnts[2] + cnts[4]) + 1.0
        out[:10] = cnts
        out[10] = max(0.0, rdbe)
        out /= ELEM_SCALES
    return out


def featurize_smiles(smiles: str, canonicalize_tautomer: bool = True):
    """Returns (fp_packed_u8[256], maccs_packed_u8[21], phys_f32[21], exact_mass, formula, ik14) or None."""
    if not isinstance(smiles, str) or not smiles:
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    try:
        Chem.RemoveStereochemistry(m)
        mgen, te = _get_rdkit_helpers()
        if canonicalize_tautomer:
            try:
                m = te.Canonicalize(m)
            except Exception:
                pass
        ik14 = Chem.MolToInchiKey(m)[:14]
        formula = rdMolDescriptors.CalcMolFormula(m)
        exact_mass = float(rdMolDescriptors.CalcExactMolWt(m))

        fp_bits = mgen.GetFingerprintAsNumPy(m).astype(np.uint8, copy=False)  # (2048,)
        fp_packed = np.packbits(fp_bits)  # (256,)

        maccs_bv = MACCSkeys.GenMACCSKeys(m)
        maccs_bits = np.zeros(168, dtype=np.uint8)
        for b in maccs_bv.GetOnBits():
            if 0 <= b < 167:
                maccs_bits[b] = 1
        maccs_packed = np.packbits(maccs_bits)  # (21,)

        elem11 = formula_to_elem11(formula)
        phys10 = np.array(
            [
                exact_mass / 500.0,
                float(Descriptors.MolLogP(m)) / 5.0,
                float(rdMolDescriptors.CalcTPSA(m)) / 150.0,
                float(rdMolDescriptors.CalcNumHBD(m)) / 5.0,
                float(rdMolDescriptors.CalcNumHBA(m)) / 10.0,
                float(rdMolDescriptors.CalcNumRotatableBonds(m)) / 10.0,
                float(rdMolDescriptors.CalcNumRings(m)) / 5.0,
                float(rdMolDescriptors.CalcNumAromaticRings(m)) / 4.0,
                float(rdMolDescriptors.CalcFractionCSP3(m)),
                float(m.GetNumHeavyAtoms()) / 40.0,
            ],
            dtype=np.float32,
        )
        phys21 = np.clip(np.concatenate([elem11, phys10]), -5.0, 10.0)
        return fp_packed, maccs_packed, phys21, exact_mass, formula, ik14
    except Exception:
        return None


def unpack_mol_features(fp_packed: np.ndarray, maccs_packed: np.ndarray, phys21: np.ndarray) -> np.ndarray:
    """Batch unpack: (N, 256) + (N, 21) + (N, 21) -> (N, 2236) float32."""
    fp = np.unpackbits(fp_packed, axis=-1).astype(np.float32)  # (N, 2048)
    maccs = np.unpackbits(maccs_packed, axis=-1)[:, :167].astype(np.float32)  # (N, 167)
    return np.concatenate([fp, maccs, phys21.astype(np.float32)], axis=-1)


def spec_to_dreams_tensor(
    mz: np.ndarray,
    it: np.ndarray,
    prec: float,
    pol: int,
    n_peaks: int = 100,
    neg_shift: bool = True,
    aug: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Convert raw peak arrays -> (n_peaks + 1, 2) float32 for DreaMSBackbone."""
    out = np.zeros((n_peaks + 1, 2), dtype=np.float32)
    shift = (2.0 * PROTON) if (neg_shift and pol < 0) else 0.0
    if aug and rng is not None:
        ppm_scale = 1.0 + float(rng.uniform(-3e-6, 3e-6))
        cal_off = float(rng.uniform(-0.0005, 0.0005)) if rng.random() < 0.5 else 0.0
    else:
        ppm_scale = 1.0
        cal_off = 0.0

    prec_use = max(1.0, float(prec) * ppm_scale + cal_off + shift)
    out[0, 0] = np.float32(prec_use)
    out[0, 1] = PREC_INTENS

    if len(mz) == 0:
        return out
    mz_f = np.asarray(mz, dtype=np.float64)
    it_f = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz_f) & np.isfinite(it_f) & (mz_f > 0.0) & (it_f > 0.0)
    mz_f, it_f = mz_f[ok], it_f[ok]
    if len(mz_f) == 0:
        return out

    if aug and rng is not None:
        # Multiplicative intensity jitter + light peak drop (keep >= 2 peaks)
        it_f = it_f * np.exp(rng.normal(0.0, 0.15, size=len(it_f)))
        if len(mz_f) > 4:
            keep = rng.random(len(mz_f)) > 0.05
            if keep.sum() >= 2:
                mz_f, it_f = mz_f[keep], it_f[keep]

    mx = float(it_f.max())
    if mx <= 0.0:
        return out
    it_f = it_f / mx

    if len(mz_f) > n_peaks:
        sel = np.argsort(-it_f, kind="stable")[:n_peaks]
        mz_f, it_f = mz_f[sel], it_f[sel]
    ord_m = np.argsort(mz_f, kind="stable")
    mz_f, it_f = mz_f[ord_m], it_f[ord_m]

    mz_adj = np.maximum(0.01, mz_f * ppm_scale + cal_off + shift)
    n = len(mz_adj)
    out[1 : 1 + n, 0] = mz_adj.astype(np.float32)
    out[1 : 1 + n, 1] = it_f.astype(np.float32)
    return out
