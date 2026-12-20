"""Cohorts, preprocessing, segmentation and band covariances.

Preprocessing of every recording: channel selection (10-20 names), common average reference, notch at the line
frequency and its harmonics, 0.5-45 Hz band-pass, resampling to 250 Hz, the first 2 s discarded, non-overlapping
4-s segments, rejection of segments whose peak-to-peak amplitude exceeds 500 uV in any channel. A subject enters the
cohort when it has at least five clean segments in every condition.

Only signals and technical header fields are read. HUSM EDF headers also hold personal fields; none of them is read.
"""
from __future__ import annotations

import glob
import os
import re
from fractions import Fraction

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, resample_poly, sosfiltfilt

from . import config as cf

W = int(cf.SEG_SEC * cf.FS)                                         # samples per segment
SOS = [butter(4, b, btype="bandpass", fs=cf.FS, output="sos") for b in cf.BANDS.values()]
N_BANDS = len(cf.BANDS)                                            # covariance index N_BANDS = broadband (TS+LR baseline)


# ---------------------------------------------------------------- covariances
def oas(S: np.ndarray, n: int) -> np.ndarray:
    """Oracle approximating shrinkage (Chen et al., 2010) of a batch of sample covariances, each from n samples."""
    p = S.shape[-1]
    mu = np.trace(S, axis1=-2, axis2=-1) / p
    alpha = (S ** 2).mean((-2, -1))
    num = alpha + mu ** 2
    den = (n + 1) * (alpha - mu ** 2 / p)
    sh = np.where(den == 0, 1.0, np.minimum(num / np.where(den == 0, 1, den), 1.0))
    return (1 - sh)[..., None, None] * S + (sh * mu)[..., None, None] * np.eye(p)


def segment_covariances(x: np.ndarray, starts: list[int]) -> np.ndarray:
    """OAS covariance of every segment, per band and broadband: (n_segments, 6, C, C) float32."""
    def cov(xf):
        seg = np.stack([xf[:, s:s + W] for s in starts])
        seg = seg - seg.mean(-1, keepdims=True)
        return oas(np.einsum("ncw,ndw->ncd", seg, seg) / W, W)
    out = [cov(sosfiltfilt(sos, x, axis=-1)) for sos in SOS] + [cov(x)]
    return np.stack(out, 1).astype(np.float32)


# ---------------------------------------------------------------- signals
def canonical_channel(name: str) -> str:
    s = re.split(r"[-\s_]", str(name).upper().replace("EEG", "").strip())[0]
    return cf.ALIASES.get(s, s)


def load_signal(path: str, channels: list[str]) -> np.ndarray:
    """Preprocessed signal (C, N) in microvolts at 250 Hz."""
    import mne
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw(path, preload=True, verbose="ERROR")
    sf = raw.info["sfreq"]
    names: dict[str, str] = {}
    for ch in raw.ch_names:
        names.setdefault(canonical_channel(ch), ch)
    missing = [c for c in channels if c not in names]
    if missing:
        raise KeyError(f"channels missing: {missing}")
    x = np.stack([raw.get_data(picks=[names[c]])[0] for c in channels]) * 1e6
    x = x - x.mean(0, keepdims=True)                                                   # common average reference
    line = cf.LINE_FREQ
    x = mne.filter.notch_filter(x, sf, np.arange(line, min(sf / 2 - 1, 3 * line + 1), line), verbose="ERROR")
    x = mne.filter.filter_data(x, sf, cf.L_FREQ, cf.H_FREQ, verbose="ERROR")
    if abs(sf - cf.FS) > 1e-6:
        fr = Fraction(cf.FS / sf).limit_denominator(1000)
        x = resample_poly(x, fr.numerator, fr.denominator, axis=1)
    return x


def clean_segment_starts(x: np.ndarray) -> tuple[list[int], int]:
    starts, total, s = [], 0, int(cf.CROP_SEC * cf.FS)
    while s + W <= x.shape[1]:
        total += 1
        if np.ptp(x[:, s:s + W], axis=1).max() <= cf.PTP_UV:
            starts.append(s)
        s += W
    return starts, total


def process_recording(sid: str, path: str, channels: list[str], keep_raw: bool):
    try:
        x = load_signal(path, channels)
        st, tot = clean_segment_starts(x)
        info = dict(total=tot, kept=len(st))
        if len(st) < cf.MIN_SEGMENTS:
            return sid, None, None, dict(info, error=f"{len(st)} clean segments")
        raw = np.stack([x[:, s:s + W] for s in st]).astype(np.float32) if keep_raw else None
        return sid, segment_covariances(x, st), raw, info
    except Exception as e:                                                             # noqa: BLE001
        return sid, None, None, dict(error=f"{type(e).__name__}: {str(e)[:160]}")


# ---------------------------------------------------------------- cohorts
def list_tdbrain(root: str, participants: str) -> tuple[dict, dict, pd.DataFrame]:
    """Session 1 of the participants whose formal diagnosis is MDD or HEALTHY (TDBRAIN participants file v3.1)."""
    pt = pd.read_excel(participants)
    pt.columns = [str(c).strip() for c in pt.columns]
    low = {c.lower(): c for c in pt.columns}
    sid_col = next(low[k] for k in ("participant_id", "participants_id", "tdbrain_id") if k in low)
    dx_col = next(low[k] for k in ("formal_status", "formal dx", "formal_dx") if k in low)
    pt = pt.rename(columns={sid_col: "subject", dx_col: "status"})
    pt["subject"] = pt.subject.astype(str).str.strip().map(lambda s: s if s.startswith("sub-") else f"sub-{s}")
    pt["status"] = pt.status.astype(str).str.strip().str.upper()
    if "sessID" in pt:
        pt = pt[pd.to_numeric(pt.sessID, errors="coerce").fillna(1) == 1]
    pt = pt.drop_duplicates("subject")
    pt = pt[pt.status.isin(["MDD", "HEALTHY"])].sort_values("subject")
    low = {c.lower(): c for c in pt.columns}
    age = pd.to_numeric(pt[low["age"]].astype(str).str.replace(",", "."), errors="coerce") if "age" in low else np.nan
    sex_col = next((low[k] for k in ("gender", "sex") if k in low), None)
    sex = pd.to_numeric(pt[sex_col], errors="coerce") if sex_col else np.nan
    demo = pd.DataFrame({"age": age, "sex": sex}).set_index(pt.subject)
    labels = dict(zip(pt.subject, (pt.status == "MDD").astype(int)))
    files = {}
    for c in cf.CONDITIONS:
        files[c] = {}
        for s in pt.subject:
            hits = [p for p in glob.glob(os.path.join(root, s, "ses-1", "eeg", f"{s}_ses-1_task-rest{c}_eeg.*"))
                    if p.endswith((".bdf", ".edf", ".set", ".vhdr"))]
            if hits:
                files[c][s] = hits[0]
    return labels, files, demo


def list_husm(root: str) -> tuple[dict, dict, pd.DataFrame]:
    """HUSM EC and EO recordings, original file names or the BIDS copy; run 1 when a condition has several runs."""
    cand = {c: {} for c in cf.CONDITIONS}
    for r, _, fs in os.walk(root):
        if "derivatives" in r:
            continue
        for f in fs:
            if not f.lower().endswith((".edf", ".bdf", ".set", ".vhdr", ".fif")):
                continue
            b = f.upper()
            mb = re.search(r"SUB-(H|MDD)S(\d+)_TASK-EYES(CLOSED|OPEN)(?:_RUN-(\d+))?_EEG\.", b)
            m = re.search(r"(?:^|[^A-Z])(H|MDD)\s*_?S\s*(\d+)\s*_?(EC|EO)", b)
            if mb:
                key, cond, run = f"{mb.group(1)}_S{int(mb.group(2))}", "EC" if mb.group(3) == "CLOSED" else "EO", int(mb.group(4) or 1)
            elif m:
                key, cond, run = f"{m.group(1)}_S{int(m.group(2))}", m.group(3), 1
            else:
                continue
            cand[cond].setdefault(key, []).append((run, os.path.join(r, f)))
    files = {c: {k: sorted(v)[0][1] for k, v in cand[c].items()} for c in cf.CONDITIONS}
    subjects = sorted(set(files["EC"]) | set(files["EO"]),
                      key=lambda s: (0 if s.startswith("H_") else 1, int(s.split("_S")[1])))   # healthy, then MDD, by number
    labels = {s: int(s.startswith("MDD")) for s in subjects}
    demo = pd.DataFrame({"age": np.nan, "sex": np.nan}, index=subjects)
    return labels, files, demo


def build_cohort(task: str, labels: dict, files: dict, demo: pd.DataFrame, n_jobs: int = -1, keep_raw: bool = False) -> dict:
    """Process every recording once; keep the subjects with enough clean segments in both conditions."""
    channels = cf.CHANNELS[task]
    got, raws, info = {}, {}, []
    for c in cf.CONDITIONS:
        res = Parallel(n_jobs=n_jobs, batch_size=1)(delayed(process_recording)(s, p, channels, keep_raw)
                                                    for s, p in sorted(files[c].items()))
        for s, cov, raw, inf in res:
            got[(c, s)] = cov
            raws[(c, s)] = raw
            info.append(dict(subject=s, condition=c, label=labels.get(s), **inf))
    order = list(labels)                                       # canonical order (sorted IDs / healthy then MDD)
    keep = [s for s in order if all(got.get((c, s)) is not None for c in cf.CONDITIONS)]
    D = dict(task=task, channels=np.array(channels), subj=np.array(keep), y=np.array([labels[s] for s in keep], np.int64),
             demo=demo.reindex(keep)[["age", "sex"]].to_numpy(float))
    for c in cf.CONDITIONS:
        n = np.array([len(got[(c, s)]) for s in keep])
        D[f"{c}_seg_sub"] = np.repeat(np.arange(len(keep)), n)
        D[f"{c}_cov"] = np.concatenate([got[(c, s)] for s in keep])
        if keep_raw:
            D[f"{c}_raw"] = np.concatenate([raws[(c, s)] for s in keep])
    return D, pd.DataFrame(info)


def load_cohort(path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def condition(D: dict, c: str) -> dict:
    """View of one condition: covariances, segment-to-subject index, labels, demographics."""
    return dict(cov=D[f"{c}_cov"], seg_sub=D[f"{c}_seg_sub"], y=D["y"], demo=D["demo"], channels=D["channels"])
