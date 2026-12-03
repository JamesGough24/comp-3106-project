import argparse
import json
import math
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from abc_parser import split_abc_tune, scan_body, interpret_tokens, join_ties
from tokenizer import build_vocabulary
from dataset_prep import split_tunes, prepare_sequences, pad_sequences, create_inputs_targets
from model import MusicTransformer, ModelConfig

"""
Train the baseline target model.

Convergence criterion is to stop when validation loss has not improved for 
PATIENCE consecutive epochs, or after MAX_EPOCHS. The checkpoint with the best
validation loss is kept and then frozen as the shared backbone for speculative
decoding and Medusa.
"""

PATIENCE = 5
MAX_EPOCHS = 100


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_events(path):
    with open(path) as f:
        tunes = json.load(f)
    all_events, skipped = [], 0
    for tune in tunes:
        try:
            parts = split_abc_tune(tune["abc"])
            tokens = scan_body(parts["body"])
            events = join_ties(interpret_tokens(tokens, parts["header"]))
            all_events.append(events)
        except Exception:
            skipped += 1
    print(f"Loaded {len(all_events)} tunes ({skipped} skipped on parse errors)")
    return all_events


def make_loader(tunes, token_to_id, block_size, batch_size, shuffle):
    seqs = prepare_sequences(tunes, token_to_id, block_size=block_size)
    data, _ = pad_sequences(seqs, token_to_id, block_size=block_size)
    X, Y = create_inputs_targets(data, token_to_id["PAD"])
    print(f"  {len(tunes)} tunes -> {len(seqs)} sequences")
    return DataLoader(TensorDataset(X, Y), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def evaluate(model, loader, device):
    """Token-weighted mean negative log-likelihood over non-padding targets."""
    model.eval()
    total_nll, total_tokens = 0.0, 0
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        logits, _ = model(X)
        nll = F.cross_entropy(
            logits.view(-1, logits.size(-1)), Y.view(-1),
            ignore_index=-100, reduction="sum",
        )
        total_nll += nll.item()
        total_tokens += (Y != -100).sum().item()
    return total_nll / total_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/final_tunes.json")
    ap.add_argument("--out", default="baseline.pt")
    ap.add_argument("--block_size", type=int, default=512)
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max_epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = pick_device()
    print("Device:", device)

    all_events = load_events(args.data)
    # vocab built from all tunes so every token id exists in train/val/test
    token_to_id, id_to_token = build_vocabulary(all_events)
    print("Vocab size:", len(token_to_id))

    train_t, val_t, test_t = split_tunes(all_events)
    print("Building datasets:")
    train_loader = make_loader(train_t, token_to_id, args.block_size, args.batch_size, True)
    val_loader = make_loader(val_t, token_to_id, args.block_size, args.batch_size, False)
    test_loader = make_loader(test_t, token_to_id, args.block_size, args.batch_size, False)

    cfg = ModelConfig(
        vocab_size=len(token_to_id), block_size=args.block_size,
        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
    )
    model = MusicTransformer(cfg).to(device)
    print(f"Parameters: {model.num_params():,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    total_steps = args.max_epochs * len(train_loader)
    warmup = min(100, total_steps // 10)

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    best_val, bad_epochs, step = float("inf"), 0, 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        run_loss, n = 0.0, 0
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            _, loss = model(X, Y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_loss += loss.item()
            n += 1
            step += 1

        val_nll = evaluate(model, val_loader, device)
        print(f"epoch {epoch:3d} | train loss {run_loss / n:.4f} | "
              f"val loss {val_nll:.4f} | val ppl {math.exp(val_nll):.3f}")

        if val_nll < best_val:
            best_val, bad_epochs = val_nll, 0
            torch.save({
                "model_state": model.state_dict(),
                "config": cfg.__dict__,
                "token_to_id": token_to_id,
                "best_val_loss": best_val,
                "epoch": epoch,
            }, args.out)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"No improvement for {args.patience} epochs; stopping.")
                break

    # reload the best checkpoint and report held-out test perplexity
    ckpt = torch.load(args.out, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_nll = evaluate(model, test_loader, device)
    print(f"\nBest epoch {ckpt['epoch']} | val ppl {math.exp(ckpt['best_val_loss']):.3f} "
          f"| TEST ppl {math.exp(test_nll):.3f} (NLL {test_nll:.4f})")


if __name__ == "__main__":
    main()