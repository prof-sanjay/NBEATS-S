"""N-BEATS-S stabiliser for STAEformer: fine-tune a trained STAEformer checkpoint with the official N-BEATS-S loss.

The loss is the official one (nbeats_s_stability.py, from official/N-BEATS-S.ipynb, MIT, (c) 2023 Jente Van Belle):

    loss = lam * stability + (1 - lam) * accuracy                   lam = 0.15 (official default, code convention;
                                                                    lambda_paper = lam / (1 - lam) = 0.176)
    accuracy  = RMSSE(forecast, truth, input window), averaged over the two origins t (shift 0) and t-1 (shift 1)
    stability = RMSSE(forecast from t-1 at h+1, forecast from t at h, input window of t), h = 0..10
                (the two forecasts of the same target time; 11 pairs for 12 horizons; the paper's RMSSC)
    RMSSE     = per series: sqrt(mean_h (a - b)^2 / msd), msd = in-sample lag-1 mean squared difference of the
                input window, clamped to [0, 5], then the mean over series.

Adaptation to STAEformer (decided 2026-12-09):
  * series        one series = one (window, sensor): forecasts (B, 12, N) -> (B*N, 12); input window = the
                  12-step raw flow input of that sensor (official: the backcast window of that series).
  * windows       ALL windows are kept (the standard STAEformer / LargeST setup); windows i-1, i are consecutive
                  origins of the official index (as for every other stabiliser).
  * masking       missing values are 0 in the data. The accuracy term leaves out targets == 0 (the masked setup of
                  STAEformer / LargeST): per series sqrt(sum_h mask (y - P)^2 / msd / sum_h mask); series with no
                  valid target are left out. With no zero target this equals the official RMSSE exactly. The
                  stability term compares two forecasts (no truth), so nothing is masked there, as in the
                  official code. The scale keeps the official rule (input values with |x| <= 1e-6 are not counted).
                  Reported metrics are the masked metrics (zero truths left out) used for every other arm.
  * zeros in the  STAEformer receives scaled inputs; scaler.inverse_transform does not return an exact 0 for a
    input window missing value (float rounding), so raw inputs with |x| < 1e-3 are set back to 0.
  * numerics      the official sqrt has no guard: a series whose window has exactly one nonzero input gives
                  msd = inf and a NaN gradient. sqrt is taken of max(x, 1e-12); values are otherwise unchanged
                  (checked against the official RMSSE in check()).
  * protocol      identical to the anti-zigzag fine-tuning (anti_zigzag/train_anti_zigzag.py): start from the
                  baseline STAEformer checkpoint of the seed, Adam lr 3e-5 with the official weight decay, up to 12
                  epochs, patience 4, the best epoch chosen by the run's own loss on validation (the official
                  N-BEATS-S early stopping also monitors the combined validation loss), then test once.
                  Official optimiser settings instead: --lr 0.001 --weight_decay 0 (official N-BEATS-S defaults).
                  --patience 0 turns early stopping off (all epochs run; the best epoch by validation is still the
                  reported model). last.pt (model, optimiser, RNG states, history) is written after every epoch and
                  a run with the same name resumes from it; --time_limit_h stops before a session limit.

Usage:
  python train_nbeats_s.py --ckpt <baseline .pt> --seed 42 --dataset PEMS08 --stae <official STAEformer clone, fc49d39>
                           [--data <folder with data.npz, index.npz>]
  python train_nbeats_s.py --check          # compare the loss with the official code, no data needed
"""
import argparse, copy, json, os, sys, time, types
import numpy as np
import torch
import torch.nn as nn
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nbeats_s_stability as NB

AZ = os.path.abspath(os.path.join(HERE, "..", "..", "AntiZigzag-STAEformer"))   # repo: STAEformer/, anti_zigzag/, gba/

# ============================== CONFIGURATION (defaults; command line overrides) ==============================
LAMBDA   = NB.DEFAULTS["lambda"]   # 0.15, official N-BEATS-S default (share of stability in the loss)
SHIFTS   = NB.DEFAULTS["shifts"]   # 1: origins t and t-1, official default
LR       = 3e-5                    # as the anti-zigzag fine-tuning
EPOCHS   = 12
PATIENCE = 4
ZERO_TOL = 1e-3                    # raw input |x| below this = missing value 0 (float rounding of the scaler)
# =============================================================================================================


# ---------------------------------------------------------------- loss
def rmsse(output, target, actuals_train, target_mask=None):
    """Official RMSSE (nbeats_s_stability.RMSSE) for (series, length) tensors, with two additions: targets where
    target_mask is False are left out (None = official, nothing masked), and sqrt of max(x, 1e-12)."""
    mask = torch.abs(actuals_train)>1e-6
    msd = torch.sum((actuals_train[:, 1:] - actuals_train[:, :-1])**2, dim = -1) / (torch.sum(mask, dim = -1) - 1)
    msd_reshaped = msd.unsqueeze(-1).repeat_interleave(target.shape[-1], dim = -1)
    sq = (target - output)**2 / (msd_reshaped + 1e-5)
    if target_mask is None:
        loss_items = torch.sqrt(torch.mean(sq, dim = -1).clamp_min(1e-12))
        loss_items_clamped = torch.clamp(loss_items, 0, 5)
        return torch.mean(loss_items_clamped)
    m = target_mask.to(sq.dtype)
    n = m.sum(dim = -1)
    keep = n > 0
    ms = torch.where(keep, (sq * m).sum(dim = -1) / n.clamp_min(1), torch.ones_like(n))
    loss_items_clamped = torch.clamp(torch.sqrt(ms.clamp_min(1e-12)), 0, 5)
    if not keep.any():
        return (output * 0).sum()                          # no valid target in the batch: zero, graph kept
    return loss_items_clamped[keep].mean()


def as_series(t):
    """(B, L, N) -> (B*N, L): one series per window and sensor."""
    return t.permute(0, 2, 1).reshape(-1, t.shape[1])


def raw_inputs(X, scaler):
    """Scaled STAEformer input (B, 12, N, C) -> raw flow (B, 12, N), missing values back to exactly 0."""
    x = scaler.inverse_transform(X[..., 0])
    return torch.where(x.abs() < ZERO_TOL, torch.zeros_like(x), x)


def nbeats_s_loss(lam, P_t, P_tm1, Y_t, Y_tm1, x_t, x_tm1):
    """N-BEATS-S loss for origins t (shift 0) and t-1 (shift 1). Raw-unit forecasts / truths (B, H, N), raw input
    windows (B, 12, N). Returns (loss, accuracy, stability)."""
    acc = (rmsse(as_series(P_t), as_series(Y_t), as_series(x_t), as_series(Y_t != 0)) +
           rmsse(as_series(P_tm1), as_series(Y_tm1), as_series(x_tm1), as_series(Y_tm1 != 0))) / (SHIFTS + 1)
    base, shifted = P_t[:, :-1], P_tm1[:, 1:]          # forecast_arr[:, 0, h] and forecast_arr[:, 1, h + 1]
    stab = rmsse(as_series(shifted), as_series(base), as_series(x_t))
    loss = NB.combined_loss({"forecast_accuracy": acc, "forecast_stability": stab}, lam, SHIFTS)
    return loss, acc, stab


def check(seed=0):
    """The loss above against the official code (nbeats_s_losses + combined_loss) on random data without zeros:
    the same series laid out the official way. Returns the largest difference."""
    g = torch.Generator().manual_seed(seed)
    B, H, N = 8, 12, 5
    P_t, P_tm1, Y_t, Y_tm1, x_t, x_tm1 = (torch.rand(B, H, N, generator=g) * 300 + 1 for _ in range(6))
    loss, acc, stab = nbeats_s_loss(LAMBDA, P_t, P_tm1, Y_t, Y_tm1, x_t, x_tm1)
    # official layout: batch x (shifts+1) x length, index 0 = origin t, 1 = origin t-1
    f = torch.stack([as_series(P_t), as_series(P_tm1)], 1)
    y = torch.stack([as_series(Y_t), as_series(Y_tm1)], 1)
    x = torch.stack([as_series(x_t), as_series(x_tm1)], 1)
    off = NB.nbeats_s_losses(f, y, x, NB.RMSSE, SHIFTS)
    off_loss = NB.combined_loss(off, LAMBDA, SHIFTS)
    d = max(abs(float(loss - off_loss)), abs(float(acc - off["forecast_accuracy"])),
            abs(float(stab - off["forecast_stability"])))
    # masking: zero targets must change only the accuracy term, and a fully masked series must drop out
    Y0 = Y_t.clone(); Y0[0] = 0
    _, acc0, stab0 = nbeats_s_loss(LAMBDA, P_t, P_tm1, Y0, Y_tm1, x_t, x_tm1)
    keep_t = rmsse(as_series(P_t[1:]), as_series(Y_t[1:]), as_series(x_t[1:]))
    exp0 = (keep_t + rmsse(as_series(P_tm1), as_series(Y_tm1), as_series(x_tm1))) / 2
    d_mask = abs(float(acc0 - exp0)) + abs(float(stab0 - stab))
    # gradient stays finite for a window with a single nonzero input (official: NaN)
    P = P_t.clone().requires_grad_(True); xs = x_t.clone(); xs[0, :, 0] = 0; xs[0, 3, 0] = 50.0
    l, _, _ = nbeats_s_loss(LAMBDA, P, P_tm1, Y_t, Y_tm1, xs, x_tm1); l.backward()
    print(f"[check] max |ours - official| = {d:.2e}; masking check {d_mask:.2e}; "
          f"finite gradient with a 1-nonzero input window: {bool(torch.isfinite(P.grad).all())}")
    return d


# ---------------------------------------------------------------- data, model, metrics
def load(dataset, data_dir, multi_gpu, act_checkpoint=False, stae=None):
    """STAEformer code and data. PEMS08 etc.: the official STAEformer folder `stae` (lib/, model/, unchanged; e.g. a
    clone of github.com/XDZhelheim/STAEformer at fc49d39) with its official loader, and metrics.py next to this file
    (an exact copy of AntiZigzag-STAEformer/anti_zigzag/metrics.py, used by every other stabiliser). GBA: through
    AntiZigzag-STAEformer/gba/gba_patch.py (on-demand windows, masked metrics). Returns cfg, model class, splits,
    scaler, metrics. act_checkpoint (GBA): recompute the attention layers in the backward pass (same maths, less GPU
    memory); one N-BEATS-S step runs 2 x batch windows, twice the baseline's."""
    ds = dataset.upper()
    if ds.startswith("GBA"):
        sys.path.insert(0, os.path.join(AZ, "gba"))
        import gba_patch as gp
        gp.setup(data_dir=data_dir, name=ds, checkpoint=act_checkpoint)
        cfg, _ = gp.get_cfg()
        d = gp.load_data()
        from model.STAEformer import STAEformer
        split = {k: (d["X_" + k], d["Y_" + k]) for k in ("train", "val", "test")}
        metrics = lambda P, Y: gp.masked_all_metrics(Y if isinstance(Y, gp._Windows) else Y.numpy(), P.numpy())
        return cfg, STAEformer, split, d["scaler"], metrics, (lambda m: gp._parallel(m, multi_gpu))
    repo = os.path.abspath(stae or os.path.join(AZ, "STAEformer"))
    try:
        import torchinfo  # noqa: F401   (imported by the official model file, not used here)
    except ImportError:
        sys.modules["torchinfo"] = types.SimpleNamespace(summary=None)
    sys.path.insert(0, repo)
    from lib.data_prepare import get_dataloaders_from_index_data
    from model.STAEformer import STAEformer
    import importlib.util                                  # metrics.py next to this file, by path (no name clash)
    spec = importlib.util.spec_from_file_location("az_metrics", os.path.join(HERE, "metrics.py"))
    az_metrics = importlib.util.module_from_spec(spec); spec.loader.exec_module(az_metrics)
    all_metrics = az_metrics.all_metrics                   # official masked MAE / RMSE / MAPE + stability
    print(f"STAEformer code: {repo}\nmodel file: {sys.modules['model.STAEformer'].__file__}\ndata: {data_dir}", flush=True)
    cfg = yaml.safe_load(open(os.path.join(repo, "model", "STAEformer.yaml")))[ds]
    tl, vl, sl, scaler = get_dataloaders_from_index_data(data_dir, tod=cfg.get("time_of_day"),
                                                         dow=cfg.get("day_of_week"), batch_size=cfg.get("batch_size", 64))
    split = {k: (l.dataset.tensors[0], l.dataset.tensors[1][..., 0]) for k, l in
             (("train", tl), ("val", vl), ("test", sl))}
    metrics = lambda P, Y: all_metrics(Y.cpu().numpy(), P.numpy())
    par = (lambda m: nn.DataParallel(m) if multi_gpu and torch.cuda.device_count() > 1 else m)
    return cfg, STAEformer, split, scaler, metrics, par


@torch.no_grad()
def forecasts(f, X, scaler, dev, bs=64):
    """Raw-unit forecasts (S, H, N) on the CPU."""
    f.eval()
    return torch.cat([scaler.inverse_transform(f(X[i:i + bs].to(dev)))[..., 0].cpu() for i in range(0, len(X), bs)])


@torch.no_grad()
def val_objective(lam, P, X, Y, scaler, dev, bs=64):
    """The training loss on validation forecasts P (picks the best epoch), over all origin pairs (i-1, i)."""
    tot, n = 0.0, 0
    for i in range(1, len(P), bs):
        j = min(i + bs, len(P))
        l, _, _ = nbeats_s_loss(lam, P[i:j].to(dev), P[i - 1:j - 1].to(dev), Y[i:j].to(dev), Y[i - 1:j - 1].to(dev),
                                raw_inputs(X[i:j].to(dev), scaler), raw_inputs(X[i - 1:j - 1].to(dev), scaler))
        tot += l.item() * (j - i); n += j - i
    return tot / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="compare the loss with the official code and exit")
    p.add_argument("--ckpt", help="baseline STAEformer checkpoint (state dict) for this seed")
    p.add_argument("--seed", type=int); p.add_argument("--dataset", default="PEMS08")
    p.add_argument("--data", help="folder with data.npz and index.npz (default: <stae>/data/<DATASET>)")
    p.add_argument("--stae", help="official STAEformer folder with lib/ and model/ (default: <AntiZigzag repo>/STAEformer)")
    p.add_argument("--out", default="runs"); p.add_argument("--lam", type=float, default=LAMBDA)
    p.add_argument("--lr", type=float, default=LR); p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--patience", type=int, default=PATIENCE, help="0 = no early stopping")
    p.add_argument("--multi_gpu", action="store_true")
    p.add_argument("--weight_decay", type=float, default=None, help="default: the STAEformer config value; official N-BEATS-S: 0")
    p.add_argument("--time_limit_h", type=float, default=None, help="stop (resumable, last.pt) before this many hours")
    p.add_argument("--tag", default="", help="suffix of the run name, e.g. official")
    p.add_argument("--act_checkpoint", action="store_true", help="GBA: activation checkpointing (less GPU memory)")
    p.add_argument("--batch_size", type=int, default=None, help="debug only: override the config batch size")
    p.add_argument("--limit", type=int, default=None, help="debug: windows per split")
    p.add_argument("--limit_batches", type=int, default=None, help="debug: batches per epoch")
    a = p.parse_args()
    if a.check:
        sys.exit(0 if check() < 1e-5 else 1)
    assert a.ckpt and a.seed is not None, "--ckpt and --seed are required"
    ds = a.dataset.upper()
    data_dir = a.data or os.path.join(a.stae or os.path.join(AZ, "STAEformer"), "data", ds)
    cfg, Model, split, scaler, metrics, par = load(ds, data_dir, a.multi_gpu, a.act_checkpoint, a.stae)
    if a.batch_size:
        cfg["batch_size"] = a.batch_size
    from lib.utils import seed_everything
    seed_everything(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.limit:
        split = {k: (X[:a.limit], Y[:a.limit]) for k, (X, Y) in split.items()}
    (Xtr, Ytr), (Xva, Yva), (Xte, Yte) = split["train"], split["val"], split["test"]

    run = f"{ds}-nbeatss-lam{a.lam:g}-seed{a.seed}" + (f"-{a.tag}" if a.tag else "")
    out_dir = os.path.join(a.out, run); os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "train.log"), "a")
    def say(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    model = Model(**cfg["model_args"]).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True))
    f = par(model)
    wd = cfg.get("weight_decay", 0) if a.weight_decay is None else a.weight_decay
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=wd)
    bs = cfg.get("batch_size", 64)
    gen = torch.Generator().manual_seed(a.seed)
    last_path = os.path.join(out_dir, "last.pt")
    T_START = time.time()

    if os.path.exists(last_path):       # resume: model, optimiser, epoch, best so far, history and RNG states
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); gen.set_state(ck["gen"])
        torch.set_rng_state(ck["torch_rng"])
        if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start_ep, best, best_ep, best_state, wait, hist = (ck["epoch"], ck["best"], ck["best_epoch"], ck["best_state"],
                                                           ck["wait"], ck["hist"])
        best_tr, best_tr_ep, best_tr_state = ck["best_trained"], ck["best_trained_epoch"], ck["best_trained_state"]
        say(f"resumed {run} after epoch {start_ep} | best val objective {best:.5f} (epoch {best_ep})")
    else:
        start_ep, best_ep, wait, hist = 0, 0, 0, []
        best_tr, best_tr_ep, best_tr_state = float("inf"), 0, None   # best epoch >= 1 (the start excluded)
        best = val_objective(a.lam, forecasts(f, Xva, scaler, dev), Xva, Yva, scaler, dev)
        best_state = copy.deepcopy(model.state_dict())
        say(f"run {run} | device {dev} x{torch.cuda.device_count() if a.multi_gpu else 1} | lam {a.lam} "
            f"(paper {a.lam / (1 - a.lam):.4f}) | lr {a.lr} | weight decay {wd} | batch {bs} | epochs {a.epochs} | "
            f"early stopping {'patience ' + str(a.patience) if a.patience > 0 else 'off'} | train windows {len(Xtr)} | "
            f"start val objective {best:.5f}")

    stopped, ep_time = False, None
    for ep in range(start_ep, a.epochs):
        if a.time_limit_h and ep_time and (time.time() - T_START + 1.2 * ep_time) / 3600 > a.time_limit_h:
            say(f"time limit: stopped after epoch {ep}; run again with last.pt to continue"); stopped = True; break
        t0 = time.time()
        f.train()
        perm = torch.randperm(len(Xtr) - 1, generator=gen) + 1             # origin i needs i-1
        nb = (len(perm) + bs - 1) // bs
        if a.limit_batches:
            nb = min(nb, a.limit_batches)
        tot = tacc = tstab = 0.0
        for b in range(nb):
            i = perm[b * bs:(b + 1) * bs]
            Xb, Xa = Xtr[i].to(dev), Xtr[i - 1].to(dev)
            out = scaler.inverse_transform(f(torch.cat([Xb, Xa])))[..., 0]  # one pass, both origins (as official)
            P_t, P_tm1 = out[:len(i)], out[len(i):]
            loss, acc, stab = nbeats_s_loss(a.lam, P_t, P_tm1, Ytr[i].to(dev), Ytr[i - 1].to(dev),
                                            raw_inputs(Xb, scaler), raw_inputs(Xa, scaler))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); tacc += acc.item(); tstab += stab.item()
        P = forecasts(f, Xva, scaler, dev)
        vobj, vm = val_objective(a.lam, P, Xva, Yva, scaler, dev), metrics(P, Yva)
        hist.append({"epoch": ep + 1, "train_loss": tot / nb, "train_accuracy": tacc / nb, "train_stability": tstab / nb,
                     "val_objective": vobj, **{f"val_{k}": v for k, v in vm.items()}, "seconds": time.time() - t0})
        if vobj < best:
            best, best_ep, wait, best_state = vobj, ep + 1, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if vobj < best_tr:
            best_tr, best_tr_ep, best_tr_state = vobj, ep + 1, copy.deepcopy(model.state_dict())
        ep_time = time.time() - t0
        say(f"epoch {ep + 1} train {tot / nb:.4f} (acc {tacc / nb:.4f} stab {tstab / nb:.4f}) val obj {vobj:.5f} "
            f"MAE {vm['MAE']:.4f} revision {vm['revision']:.4f} zigzag {vm['zigzag']:.4f} "
            f"{'*best*' if best_ep == ep + 1 else ''} ({ep_time:.0f}s)")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "epoch": ep + 1, "best": best, "best_epoch": best_ep, "best_state": best_state, "wait": wait,
                    "best_trained": best_tr, "best_trained_epoch": best_tr_ep, "best_trained_state": best_tr_state,
                    "hist": hist}, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)                         # never a half-written last.pt
        if a.patience > 0 and wait >= a.patience:
            break
    if stopped:
        return

    torch.save(best_state, os.path.join(out_dir, "best_state.pt"))
    if best_tr_state is not None and best_tr_ep != best_ep:     # only when the start checkpoint was the best
        torch.save(best_tr_state, os.path.join(out_dir, "best_trained_state.pt"))
    model.load_state_dict(best_state)
    res = {"run": run, "dataset": ds, "seed": a.seed, "method": "N-BEATS-S loss (official), fine-tuned",
           "lambda_code": a.lam, "lambda_paper": a.lam / (1 - a.lam), "shifts": SHIFTS, "lr": a.lr,
           "weight_decay": wd, "batch_windows": bs, "epochs_max": a.epochs, "patience": a.patience,
           "epochs_run": len(hist), "best_epoch": best_ep,
           "best_trained_epoch": best_tr_ep, "best_trained_val_objective": best_tr, "baseline_ckpt": os.path.basename(a.ckpt),
           "val": metrics(forecasts(f, Xva, scaler, dev), Yva), "test": metrics(forecasts(f, Xte, scaler, dev), Yte),
           "history": hist}
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    t = res["test"]
    say(f"best epoch {best_ep} of {len(hist)} (0 = the start checkpoint) | best trained epoch {best_tr_ep} "
        f"(val objective {best_tr:.5f}; state kept as best_trained_state.pt if it differs, validation only)")
    say(f"TEST  MAE {t['MAE']:.4f}  RMSE {t['RMSE']:.4f}  MAPE {t['MAPE']:.4f}  revision {t['revision']:.4f}  "
        f"zigzag {t['zigzag']:.4f}  FFI(n=12) {t['FFI_n12']:.4f}")


if __name__ == "__main__":
    main()
