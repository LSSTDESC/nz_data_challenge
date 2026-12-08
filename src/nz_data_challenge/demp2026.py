"""DEmP2026 entry for the DESC NZ data challenge (Bau-Ching Hsieh, ASIAA).

Every wfd object gets a calibrated photo-z PDz from DEmP2026 (package ``demp``).  It is assigned to the tomographic bin of its BEST
point estimate (BEST outside the bin edges: -1, unassigned), and the n(z) of a bin is the sum of the PDz of its objects in the cells
of the challenge's evaluation grid (task set 1: 0.01, task sets 2 / 3: 0.02; up to z = 6), written as a qp interp ensemble with its
nodes at the cell centers (the evaluation grid; between them the n(z) is interpolated linearly, not stepped).  Task set 3: 100
realizations of each bin's n(z) for the sample variance of the training field: a shift and a stretch per bin and realization, with
amplitudes measured from models trained on the two halves of ddf_00, times a linear-theory fine structure; the parameters are part
of the models (ts3_<key>.npz).

Training labels: the spectroscopic redshifts of ddf_00 ... ddf_04 and redshift_manyband for the other ddf_00 objects; the remaining
ddf_01 ... ddf_04 objects are used without labels.  Task sets 2 / 3: objects with i <= 25.3 only (the limit of the test sample).

CPU by default.  The environment variable DEMP2026_GPUS="0,1,..." trains and estimates on those GPUs (CUDA or ROCm torch).  Training
one task-set-2 combination takes about 1.5 h on 10 GPUs and several days on a 16-thread CPU; estimating 1M objects takes minutes.
Training starts worker processes (spawn): call the training functions from a script with an ``if __name__ == '__main__':`` guard."""
import os
from pathlib import Path

import numpy as np

try:
    import h5py
    import qp
    import tables_io
    import torch
    import yaml
    from demp import v3
    from demp import quantiles as dq
    IMPORTS_OK = True
except ImportError:
    IMPORTS_OK = False

from .utils import TOMO_BIN_EDGES

SUBMISSION_NAME: str = "demp2026"
SUBMISSION_URL: str = "https://zenodo.org/records/24753289/files/submit_demp2026.tgz?download=1"
MODEL_URL: str = "https://zenodo.org/records/24753289/files/models_demp2026.tar?download=1"

BANDS = [('u', 'lsst'), ('g', 'lsst'), ('r', 'lsst'), ('i', 'lsst'), ('z', 'lsst'), ('y', 'lsst'), ('Y', 'roman'), ('J', 'roman'),
         ('H', 'roman')]
MISSING = -99.0
I_LIMIT = dict(taskset_1=99.0, taskset_2=25.3, taskset_3=25.3)
NZ_STEP = dict(taskset_1=0.01, taskset_2=0.02, taskset_3=0.02)
NZ_ZMAX = 6.0
BLOCK = 20000
N_REALIZATIONS = 100

# DEmP2026 settings of this entry (everything else: the package defaults)
CONFIG_YAML = """
features:
  mask_source: donors
  mask_donor_power: 0.5
  n_mag: 17
  imag_column: 3
  err_columns: [0, 1, 2, 3, 4, 5, 6, 7, 8]
  aug_mode: groups
  aug_groups:
  - - 0
    - - [0, 1]
      - [9, 1]
  - - 1
    - - [1, 1]
      - [10, 1]
      - [9, -1]
  - - 2
    - - [2, 1]
      - [11, 1]
      - [10, -1]
  - - 3
    - - [3, 1]
      - [12, 1]
      - [11, -1]
  - - 4
    - - [4, 1]
      - [13, 1]
      - [12, -1]
  - - 5
    - - [5, 1]
      - [14, 1]
      - [13, -1]
  - - 6
    - - [6, 1]
      - [15, 1]
      - [14, -1]
  - - 7
    - - [7, 1]
      - [16, 1]
      - [15, -1]
  - - 8
    - - [8, 1]
      - [16, -1]
network: {mask_bands: 0.2, n_networks: 30, nets_per_fold: 3, layers: 8, hidden: 1024, noise_dim: 100, resblock: false, lr: 0.0003, lr_schedule: cosine,
  epochs: 300, batch: 4096, loss_draws: 2, weight_decay: 0.0, dropout: 0.0, aug_errors: 1.0, bootstrap: false, val_frac: 0.05, seed: 12345}
calibration:
  mode: crossfit
  target_nets: fold
  mag_bins: 8
  frac: 0.1
  width_bins: 8
  min_cell: 200
  zslice_edges: [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.5, 3.0, 4.0, 8.0]
  zslice_min: 500
pdz: {z_min: 0.0, z_max: 8.0, dz: 0.01, n_draws: 64, kernel_bins: 1.8}
compute: {threads: 16, batch: 512, gpu_batch: 2048, seed: 12345}
star_classifier: {enabled: false}
qso_classifier: {enabled: false}
student: {enabled: true, layers: 8, hidden: 1024, per_fold: 3, epochs: 120, lr: 0.0003, batch: 4096, weight_cap: 10.0, seed: 0}
ood: {enabled: false}
data: {split_seed: 20261101}
"""


def get_tomo_bin_edges(key: str) -> np.ndarray:
    """Get the tomographic bin edges to run for a particular taskset / simulation / scenario combination"""
    return TOMO_BIN_EDGES[key[0:9]]


def _devices() -> list[str]:
    g = os.environ.get('DEMP2026_GPUS', '').strip()
    return [f'cuda:{k}' for k in g.split(',')] if g else ['cpu']


def _model_file(key: str, models_dir: str | Path) -> Path:
    """task set 3 uses the task-set-2 model of the same simulation and scenario"""
    return Path(models_dir) / f"demp2026_{key.replace('taskset_3', 'taskset_2')}.pt"


def _layout(d: dict, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DEmP inputs (17 columns): magnitudes u g r i z y (LSST) Y J H (Roman) and the 8 adjacent colors, with their errors
    (color errors in quadrature); missing values (NaN) -> -99"""
    M = np.column_stack([d[f'mag_{b}_{s}'][rows] for b, s in BANDS]).astype(np.float64)
    E = np.column_stack([d[f'mag_{b}_{s}_err'][rows] for b, s in BANDS]).astype(np.float64)
    ok = np.isfinite(M) & np.isfinite(E)
    C = np.full((len(M), 8), MISSING); CE = C.copy()
    for k in range(8):
        o = ok[:, k] & ok[:, k + 1]
        C[o, k] = M[o, k] - M[o, k + 1]; CE[o, k] = np.hypot(E[o, k], E[o, k + 1])
    M[~ok] = MISSING; E[~ok] = MISSING
    return np.hstack([M, C]), np.hstack([E, CE])


def _read(path: str | Path) -> dict:
    with h5py.File(path) as h:
        return {k: h[k][:] for k in h.keys()}


def _training_set(ddf_files: list, key: str):
    """(X, E, ids, z) of the labeled objects and (Xu, Eu) of the unlabeled ones from the five ddf files"""
    lim = I_LIMIT[key[0:9]]; TX, TE, TI, TZ, UX, UE = [], [], [], [], [], []
    for path in sorted(str(p) for p in ddf_files):
        f = int(path[path.rindex('ddf_0') + 5]); d = _read(path); n = len(d['redshift'])
        keep = d['mag_i_lsst'] <= lim; spec = np.isfinite(d['redshift']) & keep
        many = (~np.isfinite(d['redshift'])) & keep & np.isfinite(d['redshift_manyband']) if f == 0 else np.zeros(n, bool)
        rows = np.where(spec | many)[0]; X, E = _layout(d, rows)
        TX.append(X); TE.append(E); TI.append((f + 1) * 10 ** 7 + rows)
        TZ.append(np.where(spec[rows], d['redshift'][rows], d['redshift_manyband'][rows] if f == 0 else np.nan))
        rows = np.where(keep & ~(spec | many))[0]; X, E = _layout(d, rows); UX.append(X); UE.append(E)
    return (np.vstack(TX), np.vstack(TE), np.concatenate(TI).astype(np.int64), np.concatenate(TZ).astype(np.float64),
            np.vstack(UX), np.vstack(UE))


def _train(key: str, ddf_files: list, models_dir: str | Path) -> None:
    os.makedirs(models_dir, exist_ok=True)
    cfg = v3.settings(yaml.safe_load(CONFIG_YAML)); devices = _devices()
    torch.set_num_threads(int(cfg['compute']['threads']))
    X, E, ids, z, Xu, Eu = _training_set(ddf_files, key)
    work = Path(models_dir) / f'work_{key}'
    model = v3.train_model(cfg, X, E, z, devices, work_dir=str(work), Xu=Xu, Eu=Eu)
    v3.set_train_ids(model, ids)
    v3.save(model, _model_file(key, models_dir))


def _estimate(key: str, wfd_file: str | Path, models_dir: str | Path):
    """(BEST (N,), Q30 codes (N, 30), Q30 range) of the wfd objects, in file order"""
    model = v3.load(_model_file(key, models_dir)); dev = _devices()[0]
    torch.set_num_threads(int(model['cfg']['compute']['threads']))
    d = _read(wfd_file); n = len(d['mag_i_lsst']); X, E = _layout(d, np.arange(n))
    ids = 10 ** 9 + np.arange(n, dtype=np.int64)                    # never a training id (those get their out-of-fold PDz)
    nets = v3.build_nets(model, dev); best = np.empty(n); codes = np.empty((n, dq.NQ), np.uint16)
    for s in range(0, n, BLOCK):
        r = v3.estimate(model, X[s:s + BLOCK], E[s:s + BLOCK], s, dev, nets, ids[s:s + BLOCK])
        best[s:s + BLOCK] = r['point']['zbest']; codes[s:s + BLOCK] = r['q30']
    ze = v3.grid(model['cfg']['pdz'])[1]
    return best, codes, float(ze[0]), float(ze[-1])


def _stack(key: str, best: np.ndarray, codes: np.ndarray, zlo: float, zhi: float):
    """bin index per object and the summed PDz per bin on the grid 0 ... NZ_ZMAX in NZ_STEP -> (bins, nz (5, n_grid), grid edges)"""
    te = get_tomo_bin_edges(key); st = NZ_STEP[key[0:9]]
    edges = np.round(np.arange(0, NZ_ZMAX + st / 2, st), 6)
    b = np.digitize(best, te) - 1; b[(best < te[0]) | (best >= te[-1]) | ~np.isfinite(best)] = -1
    nz = np.zeros((len(te) - 1, len(edges) - 1))
    for s in range(0, len(codes), 50000):
        p, tail = dq.decode(codes[s:s + 50000], zlo, zhi, edges=edges, tail=True); p *= (1.0 - tail)[:, None]
        bb = b[s:s + 50000]
        for k in range(len(te) - 1):
            nz[k] += p[bb == k].sum(0)
    return b, nz, edges


def _write(key: str, b: np.ndarray, nz: np.ndarray, edges: np.ndarray, output_nz_estimate_file, output_bhat_file) -> None:
    offset = dict(taskset_1=0, taskset_2=4_000_000, taskset_3=4_000_000)[key[0:9]]
    offset += 1_000_000 * ['cardinal_1yr', 'cardinal_4yr', 'flagship_1yr', 'flagship_4yr'].index(key[10:])
    n = np.array([(b == k).sum() for k in range(len(nz))])
    zc = 0.5 * (edges[1:] + edges[:-1])
    ens = qp.Ensemble(qp.interp, data=dict(xvals=zc, yvals=nz / (nz.sum(1, keepdims=True) * np.diff(edges)[None, :])))
    ens.set_ancil(dict(n_objects=n)); ens.write_to(str(output_nz_estimate_file))
    tables_io.write(dict(tomo_bin_index=b.astype(np.int32), object_id=np.arange(offset, offset + len(b), dtype=np.int64)),
                    str(output_bhat_file))


def _moments(n, zc):
    p = n / n.sum(); m = np.sum(p * zc)
    return m, np.sqrt(np.sum(p * (zc - m) ** 2))


def _samples(key: str, nz: np.ndarray, edges: np.ndarray, models_dir: str | Path, output_nz_samples_file) -> None:
    """task set 3: N_REALIZATIONS n(z) per bin, n_k,r(z) = n_k(m + (z - m - dz) / s) / s * max(0, 1 + alpha_k delta_r(z)),
    dz ~ N(0, (A_m (1 + m))^2), s = 1 + N(0, A_s^2), delta_r ~ N(0, L L^T); on the 0 ... 4 grid of the parameters, written as a qp interp
    ensemble with its nodes at the cell centers"""
    t = np.load(Path(models_dir) / f"ts3_{key.replace('taskset_3', 'taskset_2')}.npz")
    ze = t['ze']; zc = 0.5 * (ze[1:] + ze[:-1]); j = np.searchsorted(np.round(edges, 6), np.round(ze, 6))
    assert np.allclose(edges[j], ze), 'task-set-3 grid must be a subset of the n(z) grid'
    P = nz[:, j[0]:j[-1]]
    rng = np.random.default_rng(int(t['seed']))
    delta = rng.standard_normal((N_REALIZATIONS, len(zc))) @ t['L'].T
    m0 = np.array([_moments(P[k], zc)[0] for k in range(len(P))])
    dz = rng.standard_normal((N_REALIZATIONS, len(P))) * float(t['Am']) * (1 + m0)
    sf = 1 + rng.standard_normal((N_REALIZATIONS, len(P))) * float(t['As'])
    pdfs = []
    for k in range(len(P)):
        nk = P[k] / P[k].sum(); m = _moments(nk, zc)[0]
        r = np.array([np.interp(m + (zc - m - dz[i, k]) / sf[i, k], zc, nk, left=0, right=0) / sf[i, k] for i in range(N_REALIZATIONS)])
        r *= np.clip(1 + t['alpha'][k] * delta, 0, None); r /= r.sum(1, keepdims=True)
        pdfs.append(r / np.diff(ze)[None, :])
    ens = qp.Ensemble(qp.interp, data=dict(xvals=zc, yvals=np.vstack(pdfs)))
    ens.set_ancil(dict(bin_idx=np.repeat(np.arange(len(P)), N_REALIZATIONS), i_realization=np.tile(np.arange(N_REALIZATIONS), len(P))))
    ens.write_to(str(output_nz_samples_file))


def _run(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, output_nz_samples_file) -> None:
    b, nz, edges = _stack(key, *_estimate(key, wfd_file, models_dir))
    _write(key, b, nz, edges, output_nz_estimate_file, output_bhat_file)
    if key.startswith('taskset_3') and output_nz_samples_file:
        _samples(key, nz, edges, models_dir, output_nz_samples_file)


def run_taskset_1_estimation_only(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path | None,
) -> None:
    _run(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, None)


def run_taskset_2_estimation_only(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path | None,
) -> None:
    _run(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, None)


def run_taskset_3_estimation_only(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path,
) -> None:
    _run(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, output_nz_samples_file)


def run_taskset_1_training_and_estimation(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    ddf_files: list[str | Path],
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path | None,
) -> None:
    _train(key, ddf_files, models_dir)
    _run(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, None)


def run_taskset_2_training_and_estimation(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    ddf_files: list[str | Path],
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path | None,
) -> None:
    _train(key, ddf_files, models_dir)
    _run(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, None)


def run_taskset_3_training_and_estimation(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    ddf_files: list[str | Path],
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path,
) -> None:
    """TODO (open, see the entry notes): the sample-variance amplitudes need models trained on the halves of ddf_00 and the
    linear-theory covariance; until then the shipped ts3_<key>.npz parameters are used"""
    _train(key, ddf_files, models_dir)
    _run(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, output_nz_samples_file)
