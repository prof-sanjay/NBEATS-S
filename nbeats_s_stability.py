"""N-BEATS-S forecast-stability loss, taken from the official code.

Source: official/N-BEATS-S.ipynb (github.com/VerbekeLab/n-beats-s; Van Belle, Crevits & Verbeke, "Improving forecast
stability using deep learning", IJF 39(3) 2023). MIT License, Copyright (c) 2023 Jente Van Belle: see
official/LICENSE.

Only the stability part is taken; the N-BEATS network itself (GenericNBeatsBlock, StableNBeatsNet), the M4 data
handling, wandb logging and plots are left out. The code below is copied from the notebook WITHOUT changes to the
maths. Where the notebook has it inline (inside StableNBeatsLearner.evaluate / train_net), it is moved into a
function, with the original lines kept as they are:

  loss functions        cell "Scale independent loss functions"            -> SMAPE, MAPE, MASE, MASE_m, RMSSE, RMSSE_m
  LOSS_FUNCTIONS        StableNBeatsLearner.__init__ (loss_function 1..4)   -> 1 RMSSE (default), 2 RMSSE_m, 3 SMAPE, 4 MAPE
  stability_pairs       StableNBeatsLearner.evaluate, need_grad=True branch -> forecast_base_arr / forecast_shift_arr
  nbeats_s_losses       StableNBeatsLearner.evaluate, need_grad=True branch -> losses["forecast_accuracy"/"forecast_stability"]
  combined_loss         StableNBeatsLearner.train_net                       -> loss_combined

How it works (official):
  * The SAME network forecasts from shifts+1 input windows: shift 0 = the standard window (origin t), shift s = the
    window s steps further back in time (origin t-s). Shapes: x_arr batch x (shifts+1) x backcast_length,
    forecast_arr / target_arr batch x (shifts+1) x forecast_length. Official default shifts = 1.
  * accuracy  = loss(forecast, target, input window) per shift, averaged over the shifts+1 origins.
  * stability = loss(shifted forecast, base forecast, input window of shift 0) over the pairs that forecast the same
    time: base = forecast_arr[:, 0, h], shifted = forecast_arr[:, s, h + s], h = 0 .. forecast_length-s-1
    (forecast_length-1 pairs for shifts = 1). With RMSSE this is the paper's RMSSC (scaled by the in-sample
    lag-1 mean squared difference of the shift-0 window, clamped to [0, 5] per series).
  * loss = lambda * stability + (1 - lambda) * accuracy. Official default lambda = 0.15 (loss_function 1 = RMSSE,
    shifts 1). Code note: "lambda is defined in the code as the proportion of stability in total loss (relative
    terms). In the paper, lambda is defined in absolute terms. So: lambda_paper = lambda_code/(1-lambda_code)".
  * nbeats_s_losses follows the TRAINING path (need_grad=True): loss(shifted, base, ...). The notebook's
    validation path (need_grad=False) passes the two the other way round, loss(base, shifted, ...). For RMSSE
    (default), RMSSE_m and SMAPE the value is the same; for MAPE it differs (MAPE divides by its 2nd argument).
    Checked against the notebook's own code on random data: max difference 0.0 (training path, all 4 losses).
  * No warm-up / adaptive lambda, no gradient clipping. Optimiser Adam (lr 0.001, weight_decay 0.0 by default).
"""
import torch


# ---------------- cell "Scale independent loss functions" (verbatim) ----------------
# output = batch x fl
# target = batch x fl
# actuals_train = batch x bl

def SMAPE(output, target, actuals_train = None):

    abs_errors = torch.abs(target - output)
    abs_output = torch.abs(output)
    abs_target = torch.abs(target)
    loss = 200 * torch.mean(abs_errors / (abs_output.detach() + abs_target + 1e-5))
    # possibly nan values in training networks if no offset in denominator is used

    return loss


def MAPE(output, target, actuals_train = None):

    abs_errors = torch.abs(target - output)
    abs_target = torch.abs(target)
    loss = 100 * torch.mean(abs_errors / (abs_target + 1e-5))
    # possibly nan values in training networks if no offset in denominator is used

    return loss


def MASE(output, target, actuals_train):

    mask = torch.abs(actuals_train)>1e-6
    mad = torch.sum(torch.abs(actuals_train[:, 1:] - actuals_train[:, :-1]), dim = -1) / (torch.sum(mask, dim = -1) - 1)
    mad_reshaped = mad.unsqueeze(-1).repeat_interleave(target.shape[-1], dim = -1)
    loss_items = torch.mean((torch.abs(target - output)) / (mad_reshaped + 1e-5), dim = -1)
    loss_items_clamped = torch.clamp(loss_items, 0, 5)
    loss = torch.mean(loss_items_clamped)

    return loss


def MASE_m(output, target, actuals_train):

    mask = torch.abs(actuals_train)>1e-6
    mad = torch.sum(torch.abs(actuals_train[:, 12:] - actuals_train[:, :-12]), dim = -1) / (torch.sum(mask, dim = -1) - 12)
    mad_reshaped = mad.unsqueeze(-1).repeat_interleave(target.shape[-1], dim = -1)
    loss_items = torch.mean((torch.abs(target - output)) / (mad_reshaped + 1e-5), dim = -1)
    loss_items_clamped = torch.clamp(loss_items, 0, 5)
    loss = torch.mean(loss_items_clamped)

    return loss


def RMSSE(output, target, actuals_train):

    mask = torch.abs(actuals_train)>1e-6
    msd = torch.sum((actuals_train[:, 1:] - actuals_train[:, :-1])**2, dim = -1) / (torch.sum(mask, dim = -1) - 1)
    msd_reshaped = msd.unsqueeze(-1).repeat_interleave(target.shape[-1], dim = -1)
    loss_items = torch.sqrt(torch.mean((target - output)**2 / (msd_reshaped + 1e-5), dim = -1))
    loss_items_clamped = torch.clamp(loss_items, 0, 5)
    loss = torch.mean(loss_items_clamped)
    #loss = torch.sqrt(torch.mean((target - output)**2 / msd_reshaped))

    return loss


def RMSSE_m(output, target, actuals_train):

    mask = torch.abs(actuals_train)>1e-6
    msd = torch.sum((actuals_train[:, 12:] - actuals_train[:, :-12])**2, dim = -1) / (torch.sum(mask, dim = -1) - 12)
    msd_reshaped = msd.unsqueeze(-1).repeat_interleave(target.shape[-1], dim = -1)
    loss_items = torch.sqrt(torch.mean((target - output)**2 / (msd_reshaped + 1e-5), dim = -1))
    loss_items_clamped = torch.clamp(loss_items, 0, 5)
    loss = torch.mean(loss_items_clamped)

    return loss


# ---------------- StableNBeatsLearner.__init__: choice of loss function ----------------
LOSS_FUNCTIONS = {1: RMSSE, 2: RMSSE_m, 3: SMAPE, 4: MAPE}   # official default: 1 (RMSSE)

# Official defaults relevant to the stability loss (cell "Run experiments", hyperparameter_defaults)
DEFAULTS = {"loss_function": 1, "shifts": 1, "lambda": 0.15, "learning_rate": 0.001, "weight_decay": 0.00}


# ---------------- StableNBeatsLearner.evaluate (need_grad=True branch), lines unchanged ----------------
def stability_pairs(forecast_arr, shifts, forecast_length, device=None):
    """forecast_arr: batch x (shifts+1) x forecast_length -> (forecast_base_arr, forecast_shift_arr), each
    batch x n_pairs: the base (shift 0) and shifted forecasts of the same target time."""
    device = device if device is not None else forecast_arr.device
    # dimensions = batch_size x shifted forecasts for stability computations
    forecast_base_arr = torch.zeros((forecast_arr.shape[0],
                                     sum(range(forecast_length - shifts, forecast_length))),
                                    dtype = torch.float).to(device)
    forecast_shift_arr = torch.zeros((forecast_arr.shape[0],
                                      sum(range(forecast_length - shifts, forecast_length))),
                                     dtype = torch.float).to(device)
    col = 0
    for shift in range(1, shifts + 1):
        for horizon_m1 in range(forecast_length - shift):
            forecast_base_arr[:, col] = forecast_arr[:, 0, horizon_m1]
            forecast_shift_arr[:, col] = forecast_arr[:, shift, horizon_m1 + shift]
            col = col + 1
    return forecast_base_arr, forecast_shift_arr


def nbeats_s_losses(forecast_arr, target_arr, x_arr, loss=RMSSE, shifts=1):
    """The two N-BEATS-S loss terms, as in StableNBeatsLearner.evaluate (need_grad=True).
    forecast_arr / target_arr: batch x (shifts+1) x forecast_length; x_arr: batch x (shifts+1) x backcast_length
    (index 0 = standard window, higher index = further back in time)."""
    losses = dict()
    forecast_length = forecast_arr.shape[-1]

    losses_forecast_shifts = 0.0
    for shift in range(shifts + 1):
        losses_forecast_shifts += loss(forecast_arr[:, shift, :],
                                       target_arr[:, shift, :],
                                       x_arr[:, shift, :])
    losses["forecast_accuracy"] = losses_forecast_shifts / (shifts + 1)

    if shifts > 0:
        forecast_base_arr, forecast_shift_arr = stability_pairs(forecast_arr, shifts, forecast_length)
        losses["forecast_stability"] = loss(forecast_shift_arr, forecast_base_arr, x_arr[:, 0, :])
    else:
        losses["forecast_stability"] = torch.zeros(1)
    return losses


# ---------------- StableNBeatsLearner.train_net: combined loss ----------------
def combined_loss(losses, lam=DEFAULTS["lambda"], shifts=1):
    """lam = the code's lambda (share of stability in the total loss); lambda_paper = lam / (1 - lam)."""
    if shifts > 0:
        loss_combined = ((lam * losses["forecast_stability"]) +
                         ((1 - lam) * losses["forecast_accuracy"]))
    else:
        loss_combined = losses["forecast_accuracy"]
    return loss_combined
