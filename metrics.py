"""Evaluation metrics: accuracy (official) and stability (ours).

Forecasts P and truths Y are numpy arrays (S, H, N): S windows from consecutive origins (stride 1),
H = 12 horizons (5..60 min), N sensors, in raw traffic units.

ACCURACY (copied unchanged from the official STAEformer code, lib/metrics.py at commit fc49d39; zeros in the
truth are masked out, as in the official evaluation)
  MAE   mean |P - Y|
  RMSE  sqrt(mean (P - Y)^2)
  MAPE  mean |P - Y| / Y, in %
  horizon_metrics: the three above at steps 3, 6, 12 (15, 30, 60 min)

STABILITY (ours; computed over all horizons)
  revision d = P[i, h] - P[i-1, h+1]: change of the forecast of the same target time when the origin advances one step
  mean_abs_revision   mean |d| per horizon
  revision_stats      reversal share: share of consecutive revision pairs (d1, d2) of the same target with opposite
                      sign (pairs with a zero revision excluded); zig-zag amount: mean (|d1| + |d2| - |d1 + d2|) / 2,
                      = min(|d1|, |d2|) on a reversal, 0 otherwise
  Flip-Flop Index     (Griffiths, Foley, Ioannou and Leeuwenburg, 2019, Meteorological Applications 26, 30-35,
                      doi:10.1002/met.1732). For one target with n successive forecasts f_1..f_n (oldest first):
                          FFI = ( sum_k |f_{k+1} - f_k|  -  (max_k f_k - min_k f_k) ) / (n - 2)
                      distance travelled minus the range: 0 for a monotone sequence. n = 3 equals the zig-zag amount;
                      n = H = 12 uses all forecasts of a target (60, 55, ..., 5 minutes ahead).

all_metrics(Y, P) returns every number reported in the paper tables.
"""
import numpy as np


# ---------------------------------------------------------------- accuracy (official STAEformer, unchanged)

def RMSE(y_true, y_pred):
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = np.not_equal(y_true, 0)
        mask = mask.astype(np.float32)
        mask /= np.mean(mask)
        rmse = np.square(np.abs(y_pred - y_true))
        rmse = np.nan_to_num(rmse * mask)
        rmse = np.sqrt(np.mean(rmse))
        return rmse


def MAE(y_true, y_pred):
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = np.not_equal(y_true, 0)
        mask = mask.astype(np.float32)
        mask /= np.mean(mask)
        mae = np.abs(y_pred - y_true)
        mae = np.nan_to_num(mae * mask)
        mae = np.mean(mae)
        return mae


def MAPE(y_true, y_pred, null_val=0):
    with np.errstate(divide="ignore", invalid="ignore"):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            mask = np.not_equal(y_true, null_val)
        mask = mask.astype("float32")
        mask /= np.mean(mask)
        mape = np.abs(np.divide((y_pred - y_true).astype("float32"), y_true))
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape) * 100


def RMSE_MAE_MAPE(y_true, y_pred):
    return (
        RMSE(y_true, y_pred),
        MAE(y_true, y_pred),
        MAPE(y_true, y_pred),
    )


def horizon_metrics(y_true, y_pred, steps=(3, 6, 12)):
    """MAE / RMSE / MAPE at single steps (step 3 = 15 min, 6 = 30 min, 12 = 60 min)."""
    m = {}
    for step in steps:
        r, e, p = RMSE_MAE_MAPE(y_true[:, step - 1], y_pred[:, step - 1])
        m.update({f"MAE@{step}": float(e), f"RMSE@{step}": float(r), f"MAPE@{step}": float(p)})
    return m


# ---------------------------------------------------------------- stability (ours)

def mean_abs_revision(pred):
    """Vertical instability: how much a target's forecast moves when the origin advances one step.

    For each horizon h = 0..H-2: mean |pred[i, h] - pred[i-1, h+1]|.
    Lower values mean more stable forecasts. Returns an array of length H-1.
    """
    H = pred.shape[1]
    return np.array([np.abs(pred[1:, h] - pred[:-1, h + 1]).mean() for h in range(H - 1)])


def revision_stats(pr):
    """pr (S,H,N) numpy forecasts from consecutive origins: reversal share and mean zigzag of successive revisions."""
    d = pr[1:, :-1] - pr[:-1, 1:]                 # d[i-1, h] = revision at origin i of target i+h
    d1, d2 = d[:-1, 1:], d[1:, :-1]               # two successive revisions of the same target
    nz = (d1 != 0) & (d2 != 0)
    zz = 0.5 * (np.abs(d1) + np.abs(d2) - np.abs(d1 + d2))
    return float(((d1 * d2) < 0)[nz].mean()), float(zz.mean())


def target_sequences(pred):
    """pred (S,H,N), windows from consecutive origins -> (S-H+1, H, N): for every target time forecast H times,
    its forecasts from the oldest origin (H steps ahead) to the newest (1 step ahead)."""
    S, H, _ = pred.shape
    return np.stack([pred[H - 1 - h:S - h, h] for h in range(H - 1, -1, -1)], axis=1)


def flip_flop_index(seq):
    """seq (..., n, N): sequences along axis -2. Returns the FFI of every sequence, shape (..., N)."""
    n = seq.shape[-2]
    travel = np.abs(np.diff(seq, axis=-2)).sum(axis=-2)
    return (travel - (seq.max(axis=-2) - seq.min(axis=-2))) / (n - 2)


def ffi_metrics(pred):
    """Mean FFI over targets and sensors: full history (n = H) and n = 3 (all runs of 3 consecutive forecasts)."""
    seq = target_sequences(pred)
    H = seq.shape[1]
    win3 = np.stack([seq[:, k:k + 3] for k in range(H - 2)], axis=1)      # (T, H-2, 3, N)
    return {f"FFI_n{H}": float(flip_flop_index(seq).mean()), "FFI_n3": float(flip_flop_index(win3).mean())}


# ---------------------------------------------------------------- everything reported

def all_metrics(y_true, y_pred):
    """Every metric of the paper tables. y_true, y_pred: (S, H, N) numpy, raw units, consecutive origins."""
    H = y_pred.shape[1]
    rmse, mae, mape = RMSE_MAE_MAPE(y_true, y_pred)
    m = {"MAE": float(mae), "RMSE": float(rmse), "MAPE": float(mape)}
    m.update(horizon_metrics(y_true, y_pred))
    rv, zz = revision_stats(y_pred)
    m.update({"revision": float(mean_abs_revision(y_pred[H - 1:]).mean()), "reversal_share": rv, "zigzag": zz})
    m[f"FFI_n{H}"] = ffi_metrics(y_pred)[f"FFI_n{H}"]      # FFI n = 3 is "zigzag" above (all windows)
    return m
