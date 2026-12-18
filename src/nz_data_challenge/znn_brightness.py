"""ZNN brightness submission to the Photometric Redshift Ensemble (NZ) Data Challenge.

Per configuration (task set x simulation x scenario):

- Training (as in the fzboost_naive entry): ZNN's F and G networks on the first DDF field, with the reference
  redshift ``redshift`` filled with ``redshift_manyband`` where it is missing. F and G read the i-band magnitude as
  a 4th input channel; F predicts the redshift and G each object's Student-t variance and degrees of freedom.
  F starts from the pop-cosmos pre-training with the brightness channel (``popcosmos_brightness``), whose magnitude
  scaling the fine-tuning reuses. The ZNN copula (a single rho) is then fitted on the same training set.
  (With a znn from before the brightness model, G is trained for a Student-t with ``NU`` = 5 degrees of freedom.)
- Bin assignment: the tomographic bin of F's redshift prediction, with the challenge's bin edges (a prediction beyond
  the last edge goes into the last bin).
- Copula: a single rho on the latent space of F_A, F_B, G_A and G_B (the inputs of their last layers, concatenated:
  ``znn.latent``).
- n(z): ``N_DRAWS`` joint draws of the WFD redshifts from the copula, each histogrammed per tomographic bin. The
  n(z) estimate is the mean of these histograms; the n(z) samples (task set 3) are the first ``N_SAMPLES`` of them
  (the number of realizations the challenge asks for).

Task set 3 uses the task set 2 data, so it reuses the task set 2 model. Training is skipped for a configuration
whose model is already in ``models_dir``; for a znn from before the brightness model, if that model's G was trained
for another nu than ``NU``, G is retrained around its F (the old model is kept as ``*_nu<nu>.pkl``); the copula is
refitted if it is missing, older than the model, or fitted with other settings (a single rho, no spatial term).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

try:
    import qp
    import tables_io
    import znn
    from rail.utils.path_utils import find_rail_file

    IMPORTS_OK = True
except ImportError:
    IMPORTS_OK = False


from .utils import SCENARIOS, SIMS, TOMO_BIN_EDGES

SUBMISSION_NAME: str = "znn_brightness"
SUBMISSION_URL: str = (
    "https://github.com/JaimeRZP/znn/releases/download/v26.12.2/nz_estimates_znn.tgz"
)
MODEL_URL: str = (
    "https://github.com/JaimeRZP/znn/releases/download/v26.12.2/nz_models_znn.tgz"
)

N_DRAWS = 500  # copula draws: the n(z) estimate is their mean (100 left it noisy enough to move the S8 bias by sigmas)
N_SAMPLES = 100  # the n(z) realizations per tomographic bin the challenge asks for: the first N_SAMPLES draws
NZ_EDGES = np.linspace(0.0, 3.0, 301)  # the histogram grid of the n(z)
COPULA_SEED = 0
PRETRAINING = "popcosmos"
EPOCHS = 100
NU = 5.0  # degrees of freedom of the Student-t p(z) G is trained for (ZNN's default is 5)
# The brightness model (a znn with with_brightness): F and G read the i-band magnitude as a 4th channel and G learns
# each object's variance and degrees of freedom, so NU is not used; F starts from the pop-cosmos pre-training with the
# brightness channel, whose magnitude scaling the fine-tuning reuses.
BRIGHTNESS = IMPORTS_OK and hasattr(znn, "with_brightness")
if BRIGHTNESS:
    PRETRAINING = "popcosmos_brightness"

REF_BAND = "i"
# band -> (catalogue column, RAIL filter curve), by wavelength
_BAND_FILTERS = {
    "u": ("mag_u_lsst", "DC2LSST_u.res"),
    "g": ("mag_g_lsst", "DC2LSST_g.res"),
    "r": ("mag_r_lsst", "DC2LSST_r.res"),
    "i": ("mag_i_lsst", "DC2LSST_i.res"),
    "z": ("mag_z_lsst", "DC2LSST_z.res"),
    "y": ("mag_y_lsst", "DC2LSST_y.res"),
    "Y": ("mag_Y_roman", "roman_Y106.res"),
    "J": ("mag_J_roman", "roman_J129.res"),
    "H": ("mag_H_roman", "roman_H158.res"),
}

_TASKSET_ID_OFFSET = {
    "taskset_1": 0,
    "taskset_2": 4_000_000,
    "taskset_3": 4_000_000,
}


def _bands() -> dict[str, tuple[str, str]]:
    """The bands with the full paths of their filter curves (only needed for training: saved models carry them)."""
    filter_dir = find_rail_file("examples_data/estimation_data/data/FILTER")
    return {band: (column, f"{filter_dir}/{name}") for band, (column, name) in _BAND_FILTERS.items()}


def _model_key(key: str) -> str:
    """Task set 3 reuses the data, and so the model, of task set 2."""
    return key.replace("taskset_3", "taskset_2")


def _model_file(key: str, models_dir: str | Path) -> Path:
    return Path(models_dir) / f"nz_challenge_{_model_key(key)}_znn_model.pkl"


def _copula_file(key: str, models_dir: str | Path) -> Path:
    return Path(models_dir) / f"nz_challenge_{_model_key(key)}_znn_copula.pkl"


def _validator_object_ids(key: str, n: int) -> np.ndarray:
    """IDs expected by submit_utils.check_files (not the catalog object_id column)."""
    taskset = key[0:9]
    sim, scenario = key[len(taskset) + 1 :].rsplit("_", 1)
    combo = SIMS.index(sim) * len(SCENARIOS) + SCENARIOS.index(scenario)
    start = _TASKSET_ID_OFFSET[taskset] + combo * 1_000_000
    return np.arange(start, start + n, dtype=np.int64)


def get_tomo_bin_edges(key: str) -> np.ndarray:
    """Get the tomographic bin edges to run for a particular taskset / simulation / scenario combination"""
    return TOMO_BIN_EDGES[key[0:9]]


def _training_set(ddf_file: str | Path):
    """The training catalogue and its reference redshifts: ``redshift``, filled with ``redshift_manyband``."""
    df = znn.read_catalog(str(ddf_file))
    z = df["redshift"].to_numpy(dtype=float).copy()
    if "redshift_manyband" in df:
        missing = ~np.isfinite(z)
        z[missing] = df["redshift_manyband"].to_numpy(dtype=float)[missing]
    keep = np.isfinite(z)
    return df[keep].reset_index(drop=True), z[keep]


def train(df, z: np.ndarray, model_file: str | Path, copula_file: str | Path) -> None:
    """Train F and G on a catalogue with reference redshifts z, fit the copula on the same set, and save both."""
    Path(model_file).parent.mkdir(parents=True, exist_ok=True)
    bands = _bands()
    if BRIGHTNESS:
        config = znn.with_brightness(df, bands, REF_BAND, znn.DEFAULT_FEATURE_CONFIG,
                                     scaling=znn.pretrained_brightness(PRETRAINING))
        model, _ = znn.train_model(
            znn.build_model, df, bands, REF_BAND, config, Y=z, EPOCHS=EPOCHS, pretraining=PRETRAINING
        )
    else:
        config = znn.DEFAULT_FEATURE_CONFIG
        model, _ = znn.train_model(
            znn.build_model, df, bands, REF_BAND, config, Y=z, nu=NU, EPOCHS=EPOCHS, pretraining=PRETRAINING
        )
    znn.save_model_file(str(model_file), model, bands, REF_BAND, config)
    fit_copula(df, z, model_file, copula_file)


def fit_copula(df, z: np.ndarray, model_file: str | Path, copula_file: str | Path) -> dict:
    """Fit the copula of the saved model on its training set, and save it."""
    model, features = znn.load_model_file(str(model_file))
    copula = znn.fit_copula(model, df, **features, Y=z)
    with open(copula_file, "wb") as f:
        pickle.dump(copula, f)
    return copula


def copula_matches_settings(copula: dict) -> bool:
    """
    Is the copula the submission's: a single rho, without the experimental extensions (rho(z), mean correction, the
    spatial term of earlier versions)?
    """
    return (np.ndim(copula["rho"]) == 0 and copula.get("shift_mean") is None
            and copula.get("clustering") is None)


def retrain_scale(df, z: np.ndarray, model_file: str | Path, copula_file: str | Path) -> None:
    """
    Retrain G for NU around the saved model's F (on the same training set), save the model, and refit the copula.
    The model with the other nu is kept next to it, as <model_file stem>_nu<its nu>.pkl.
    """
    import shutil

    model_file = Path(model_file)
    (F, _, nu_old), features = znn.load_model_file(str(model_file))
    backup = model_file.with_name(f"{model_file.stem}_nu{nu_old:g}{model_file.suffix}")
    if not backup.exists():
        shutil.copy2(model_file, backup)
    X, _ = znn.catalog_to_XY(df, **features)
    G, _ = znn.models.train_scale_model(znn.build_model, X, z, F, NU, EPOCHS)
    znn.save_model_file(str(model_file), (F, G, NU), features["bands"], features["ref_band"], features["config"])
    fit_copula(df, z, model_file, copula_file)


def _model_nu(model_file: str | Path) -> float:
    """The nu the saved model's G was trained for."""
    return float(znn.load_model_file(str(model_file))[0][2])


def ensure_trained(training_set, model_file: str | Path, copula_file: str | Path) -> None:
    """
    Train the model and copula if the model is missing; if the model's G was trained for another nu than NU,
    retrain G around its F (retrain_scale) and refit the copula; otherwise refit only the copula if it is missing,
    older than the model, or was fitted with other settings (see copula_matches_settings). training_set() returns (df, z), and is only called
    if needed.
    """
    if not Path(model_file).exists():
        train(*training_set(), model_file, copula_file)
        return
    if not BRIGHTNESS and _model_nu(model_file) != NU:
        retrain_scale(*training_set(), model_file, copula_file)
        return
    if Path(copula_file).exists() and Path(copula_file).stat().st_mtime >= Path(model_file).stat().st_mtime:
        with open(copula_file, "rb") as f:
            if copula_matches_settings(pickle.load(f)):
                return
    fit_copula(*training_set(), model_file, copula_file)


def load(model_file: str | Path, copula_file: str | Path):
    """(model, features, copula) saved by train."""
    model, features = znn.load_model_file(str(model_file))
    with open(copula_file, "rb") as f:
        copula = pickle.load(f)
    return model, features, copula


def run_training(key: str, ddf_files: list[str | Path], models_dir: str | Path) -> None:
    """Train on the first DDF field (redshift, filled with redshift_manyband) and save to models_dir."""
    df, z = _training_set(ddf_files[0])
    train(df, z, _model_file(key, models_dir), _copula_file(key, models_dir))


def _tomo_histograms(draws: np.ndarray, tomo: np.ndarray, n_tomo: int) -> np.ndarray:
    """Counts of every draw (rows of draws) in every tomographic bin and n(z) bin, shape (n_draws, n_tomo, n_z)."""
    n_z = len(NZ_EDGES) - 1
    out = np.empty((len(draws), n_tomo, n_z), dtype=np.int64)
    for i, row in enumerate(draws):
        zbin = np.clip(np.searchsorted(NZ_EDGES, row, side="right") - 1, 0, n_z - 1)
        out[i] = np.bincount(tomo * n_z + zbin, minlength=n_tomo * n_z).reshape(n_tomo, n_z)
    return out


def _normalise(hist: np.ndarray) -> np.ndarray:
    """Histograms (last axis) as densities on NZ_EDGES; an empty histogram stays zero."""
    hist = np.asarray(hist, dtype=np.float64)
    norm = hist.sum(axis=-1, keepdims=True) * np.diff(NZ_EDGES)
    return np.divide(hist, norm, out=np.zeros(hist.shape), where=norm > 0)


def run_estimation(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path | None,
) -> None:
    """Bin assignments from F, and the n(z) estimate and samples from the copula draws, for the WFD catalogue."""
    edges = get_tomo_bin_edges(key)
    model, features, copula = load(_model_file(key, models_dir), _copula_file(key, models_dir))
    wfd = znn.read_catalog(str(wfd_file))
    tomo, hist = estimate(model, features, copula, wfd, edges)
    for path in (output_bhat_file, output_nz_estimate_file, output_nz_samples_file):
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
    tables_io.write(
        dict(object_id=_validator_object_ids(key, len(wfd)), tomo_bin_index=tomo), str(output_bhat_file)
    )
    nz_estimate_ensemble(tomo, hist).write_to(str(output_nz_estimate_file))
    if output_nz_samples_file is not None:
        nz_samples_ensemble(hist[:N_SAMPLES]).write_to(str(output_nz_samples_file))


def estimate(model, features: dict, copula: dict, df, edges: np.ndarray, n_draws: int = N_DRAWS, seed=COPULA_SEED):
    """
    tomo: the tomographic bin of F's prediction for every object of df (beyond the last edge: the last bin);
    hist: n_draws joint copula draws of their redshifts, histogrammed per tomographic bin on NZ_EDGES,
        shape (n_draws, n_tomo, n_z).
    """
    X, _ = znn.catalog_to_XY(df, **features)
    z_f = model[0].predict(X, batch_size=4096, verbose=0).ravel()
    del X
    tomo = np.digitize(z_f, edges[1:-1]).astype(np.int32)
    draws = znn.sample_redshifts(model, copula, df, **features, n_draws=n_draws, rng=seed)
    return tomo, _tomo_histograms(draws, tomo, len(edges) - 1)


def nz_estimate_ensemble(tomo: np.ndarray, hist: np.ndarray):
    """The n(z) estimate: the mean of the copula histograms, with n_objects in the ancil."""
    n_tomo = hist.shape[1]
    return qp.Ensemble(
        qp.hist,
        data=dict(bins=NZ_EDGES, pdfs=_normalise(hist.mean(axis=0))),
        ancil=dict(n_objects=np.bincount(tomo, minlength=n_tomo)),
    )


def nz_samples_ensemble(hist: np.ndarray):
    """The n(z) samples: every copula histogram, rows ordered by tomographic bin, then realization."""
    n_draws, n_tomo, _ = hist.shape
    return qp.Ensemble(
        qp.hist,
        data=dict(bins=NZ_EDGES, pdfs=_normalise(hist.transpose(1, 0, 2).reshape(n_tomo * n_draws, -1))),
        ancil=dict(bin_idx=np.repeat(np.arange(n_tomo), n_draws), i_realization=np.tile(np.arange(n_draws), n_tomo)),
    )


def _train_if_needed(key: str, ddf_files: list[str | Path], models_dir: str | Path) -> None:
    """
    Train, unless the model is already in models_dir (task set 3 finds that of task set 2); refit the copula if it
    is missing or was fitted with other settings.
    """
    ensure_trained(lambda: _training_set(ddf_files[0]), _model_file(key, models_dir), _copula_file(key, models_dir))


def run_taskset_1_estimation_only(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path | None,
) -> None:
    run_estimation(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, output_nz_samples_file)


def run_taskset_2_estimation_only(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path | None,
) -> None:
    run_estimation(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, output_nz_samples_file)


def run_taskset_3_estimation_only(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path,
) -> None:
    run_estimation(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, output_nz_samples_file)


def run_taskset_1_training_and_estimation(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    ddf_files: list[str | Path],
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path | None,
) -> None:
    _train_if_needed(key, ddf_files, models_dir)
    run_estimation(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, output_nz_samples_file)


def run_taskset_2_training_and_estimation(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    ddf_files: list[str | Path],
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path | None,
) -> None:
    _train_if_needed(key, ddf_files, models_dir)
    run_estimation(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, output_nz_samples_file)


def run_taskset_3_training_and_estimation(
    key: str,
    wfd_file: str | Path,
    models_dir: str | Path,
    ddf_files: list[str | Path],
    output_nz_estimate_file: str | Path,
    output_bhat_file: str | Path,
    output_nz_samples_file: str | Path,
) -> None:
    _train_if_needed(key, ddf_files, models_dir)
    run_estimation(key, wfd_file, models_dir, output_nz_estimate_file, output_bhat_file, output_nz_samples_file)
