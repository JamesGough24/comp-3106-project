import json
import time

from train import pick_device, load_events
from dataset_prep import split_tunes, prepare_sequences
from generate import load_model, generate
from metrics import (allowed_bar_lengths, validity_report, feature_js, perplexity_of_samples,
                     mean_bar_consistency, decode_all)

"""
Baseline evaluation: generate tunes with plain autoregressive decoding and score them.

Edit the constants below, then run:  python evaluate_baseline.py
Prints: real-data validity (reference), baseline validity, JS divergence vs the real
test set (with a real-vs-real noise floor), perplexity, and timing.
"""

DATA_PATH = "../data/final_tunes.json"
MODEL_PATH = "baseline.pt"
OUT_PATH = "baseline_samples.json"
N_SAMPLES = 100
TEMPERATURE = 0.8
TOP_K = 10
MAX_NEW_TOKENS = 511        # block_size - 1 (the BOS prompt takes one slot)
SEED_OFFSET = 1000          # sample i uses seed SEED_OFFSET + i


def fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def show_js(title, js):
    print(f"  {title}: " + "  ".join(f"{k}={v:.3f}" for k, v in js.items() if v is not None))


def main():
    device = pick_device()
    model, token_to_id, id_to_token = load_model(MODEL_PATH, device)
    block_size = model.cfg.block_size

    # --- real reference (same split as training, same chunking as the model saw) ---
    _, _, test_tunes = split_tunes(load_events(DATA_PATH))
    real = prepare_sequences(test_tunes, token_to_id, block_size=block_size)
    allowed = allowed_bar_lengths(real, id_to_token)
    print(f"\nReal test chunks: {len(real)}   bar lengths seen: {sorted(allowed)}")

    real_report, _ = validity_report(real, id_to_token, allowed)
    print(f"REAL-DATA validity (reference ceiling): {real_report['valid_rate']:.1%}")
    print(f"  reasons: {real_report['reasons']}")
    print(f"  mean bar consistency (soft score): {fmt(mean_bar_consistency(real, id_to_token))}")
    print("  (if this is low, loosen the checker thresholds before trusting any validity number)")

    # --- warm up every sequence length so timings do not include one-off GPU setup ---
    print("Warming up (one pass at every sequence length)...")
    warm_up(model)

    samples, all_stats = [], []
    t0 = time.time()
    for i in range(N_SAMPLES):
        ids, stats = generate(model, [token_to_id["BOS"]], token_to_id,
                              max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE,
                              top_k=TOP_K, seed=SEED_OFFSET + i)
        samples.append(ids)
        all_stats.append(stats)
    print(f"\nGenerated {N_SAMPLES} samples in {time.time() - t0:.0f}s")

    # --- validity ---
    report, valid = validity_report(samples, id_to_token, allowed)
    print(f"\nBASELINE validity: {report['valid_rate']:.1%}  ({report['n_valid']}/{report['n']})")
    print(f"  reasons: {report['reasons']}")
    print(f"  mean bar consistency (soft score): {fmt(mean_bar_consistency(samples, id_to_token))}")

    # --- JS divergence vs real (valid samples only) + noise floor ---
    print("\nJS divergence vs real test set (0 = identical, 1 = disjoint):")
    show_js(f"baseline (all {len(decode_all(samples, id_to_token))} decodable samples)",
            feature_js(samples, real, id_to_token))
    if len(valid) >= 5:
        show_js(f"baseline (valid only, n={len(valid)})", feature_js(valid, real, id_to_token))
    half = len(real) // 2
    show_js("noise floor (real half vs real half)", feature_js(real[:half], real[half:], id_to_token))

    # --- perplexity under the baseline ---
    print("\nPerplexity under the baseline model:")
    print(f"  real test chunks : {perplexity_of_samples(model, real):.3f}")
    print(f"  generated samples: {perplexity_of_samples(model, samples):.3f}")

    # --- timing ---
    n_tok = sum(s["n_new_tokens"] for s in all_stats)
    total = sum(s["total_time"] for s in all_stats)
    print("\nTiming (plain autoregressive, no KV cache):")
    print(f"  time to first token : {1000 * sum(s['time_to_first_token'] for s in all_stats) / N_SAMPLES:.1f} ms")
    print(f"  avg generation time : {total / N_SAMPLES:.2f} s")
    print(f"  time per token      : {1000 * total / n_tok:.2f} ms")
    print(f"  forward passes/token: {sum(s['target_forward_passes'] for s in all_stats) / n_tok:.2f}")

    with open(OUT_PATH, "w") as f:
        json.dump({"settings": {"temperature": TEMPERATURE, "top_k": TOP_K, "seed_offset": SEED_OFFSET,
                                "n_samples": N_SAMPLES, "model": MODEL_PATH, "device": device},
                   "samples": samples, "stats": all_stats}, f)
    print(f"\nSaved samples to {OUT_PATH}")


if __name__ == "__main__":
    main()