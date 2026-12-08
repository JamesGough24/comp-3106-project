import math
import random
import time
import torch
from train import load_events, make_loader, pick_device
from dataset_prep import split_tunes
from generate import load_model
from medusa import MedusaHeads, head_stats

"""
Train the Medusa heads on top of the frozen baseline model.

Budget matched to the draft model (declared before training, for the fairness argument), so
same training tunes, same batch size, same AdamW settings, same seed, and the same stopping
rule (when validation loss has not improved for PATIENCE epochs, or after MAX_EPOCHS).
"""

DATA_PATH = "../data/final_tunes.json"
BASELINE_PATH = "baseline.pt"
OUT_PATH = "medusa.pt"
N_HEADS = 7
RES_BLOCK = True
BATCH_SIZE = 16
LR = 3e-4
WEIGHT_DECAY = 0.1
MAX_EPOCHS = 100
PATIENCE = 5
SEED = 0

@torch.no_grad()
def evaluate_heads(backbone, heads, loader, device):
    # returns per-head (mean NLL, top-1 accuracy) over a dataset
    heads.eval()
    # running totals for each head
    nll = [0.0] * heads.n_heads
    n = [0] * heads.n_heads
    correct = [0] * heads.n_heads
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        # the frozen model's final hidden states are the heads' input
        _, _, hidden = backbone(X, return_hidden=True)
        # add up each head's loss, token count and correct guesses
        for k, (s, cnt, cor) in enumerate(head_stats(heads(hidden), Y)):
            nll[k] += float(s)
            n[k] += cnt
            correct[k] += cor
    return [nll[k] / max(n[k], 1) for k in range(heads.n_heads)], [correct[k] / max(n[k], 1) for k in range(heads.n_heads)]

def main():
    # fixed seeds so training is repeatable
    torch.manual_seed(SEED)
    random.seed(SEED)
    device = pick_device()
    print("Device:", device)

    # load the baseline, frozen
    backbone, token_to_id, _ = load_model(BASELINE_PATH, device)
    all_events = load_events(DATA_PATH)
    # same tune split as the baseline and the draft
    train_t, val_t, test_t = split_tunes(all_events)
    block_size = backbone.cfg.block_size
    train_loader = make_loader(train_t, token_to_id, block_size, BATCH_SIZE, True)
    val_loader = make_loader(val_t, token_to_id, block_size, BATCH_SIZE, False)
    test_loader = make_loader(test_t, token_to_id, block_size, BATCH_SIZE, False)

    # new heads, each starting as a copy of the baseline's output layer
    heads = MedusaHeads(backbone.cfg.n_embd, backbone.cfg.vocab_size, N_HEADS, RES_BLOCK,
                        lm_head_weight=backbone.lm_head.weight).to(device)
    print(f"Backbone parameters (frozen): {backbone.num_params():,}")
    print(f"Medusa head parameters (trained): {heads.num_params():,}  ({N_HEADS} heads, res_block={RES_BLOCK})")

    # only the heads' weights are optimised, never the backbone
    opt = torch.optim.AdamW(heads.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # early-stopping state, same rule as train.py
    best_val, bad_epochs = float("inf"), 0
    start = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        heads.train()
        run_loss, steps = 0.0, 0
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            # frozen backbone so no gradients
            with torch.no_grad():
                _, _, hidden = backbone(X, return_hidden=True)
            # loss and accuracy for each head
            stats = head_stats(heads(hidden), Y)
            # training loss = average of the heads' losses
            loss = torch.stack([s / max(c, 1) for s, c, _ in stats]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # cap the size of each update
            torch.nn.utils.clip_grad_norm_(heads.parameters(), 1.0)
            opt.step()
            run_loss += loss.item()
            steps += 1

        # validation loss and top-1 accuracy per head
        val_nll, val_acc = evaluate_heads(backbone, heads, val_loader, device)
        val_mean = sum(val_nll) / len(val_nll)
        print(f"epoch {epoch:3d} | train loss {run_loss / steps:.4f} | val loss {val_mean:.4f} | "
              f"val top-1 per head: " + " ".join(f"{a:.2f}" for a in val_acc))

        # keep the checkpoint with the best validation loss
        if val_mean < best_val:
            best_val, bad_epochs = val_mean, 0
            torch.save({"heads_state": heads.state_dict(), "n_heads": N_HEADS, "res_block": RES_BLOCK,
                        "target_path": BASELINE_PATH, "best_val_loss": best_val, "epoch": epoch}, OUT_PATH)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"No improvement for {PATIENCE} epochs; stopping.")
                break

    # training time is reported as a result (training cost)
    train_seconds = time.time() - start
    # reload the best checkpoint and report held-out test numbers
    ckpt = torch.load(OUT_PATH, map_location=device)
    heads.load_state_dict(ckpt["heads_state"])
    test_nll, test_acc = evaluate_heads(backbone, heads, test_loader, device)
    print(f"\nBest epoch {ckpt['epoch']} | training time {train_seconds / 60:.1f} min")
    for k in range(N_HEADS):
        print(f"  head {k + 1} (predicts t+{k + 2}): test ppl {math.exp(test_nll[k]):.3f} | top-1 accuracy {test_acc[k]:.1%}")

if __name__ == "__main__":
    main()