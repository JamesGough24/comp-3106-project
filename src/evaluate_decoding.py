import json
import time
from train import pick_device, load_events
from dataset_prep import split_tunes, prepare_sequences
from generate import load_model, generate, warm_up
from speculative import speculative_generate
from medusa import load_medusa, medusa_generate
from metrics import (allowed_bar_lengths, validity_report, feature_js, token_js,
                     perplexity_of_samples, mean_bar_consistency)

"""
Full comparison: baseline vs speculative vs Medusa on the SAME seeds, settings and hardware.
Edit the constants, then run:  python evaluate_decoding.py

For each method it reports (your evaluation plan):
  quality     strict validity, soft bar consistency, JS divergence vs the real test set
              (pitch class / duration / interval / repetition), perplexity under the baseline
  fidelity    JS divergence vs the BASELINE's own output (token unigram/bigram + the 4 features),
              next to a baseline-vs-baseline noise floor (a second baseline run, different seeds)
  speed       time to first token, avg generation time, time per token, speedup,
              acceptance rate, target forward passes per token, tokens per target pass
"""


DATA_PATH = "../data/final_tunes.json"
MEDUSA_PATH = "medusa.pt"        # also points at the baseline checkpoint
DRAFT_PATH = "draft.pt"
OUT_PATH = "decoding_results.json"
N_SAMPLES = 100
GAMMA = 5                        # lookahead: draft proposals per round = Medusa heads used
TEMPERATURE = 0.8
TOP_K = 10
MAX_NEW_TOKENS = 511
SEED_OFFSET = 1000               # every method uses seeds SEED_OFFSET + i
NOISE_SEED_OFFSET = 5000         # second baseline run for the noise floor


def run_method(name, fn, n, seed_offset):
    samples, stats = [], []
    start = time.time()
    for i in range(n):
        ids, st = fn(seed_offset + i)
        samples.append(ids)
        stats.append(st)
    print(f"  {name}: {n} samples in {time.time() - start:.0f}s")
    return samples, stats


def speed_summary(stats):
    n_tok = sum(s["n_new_tokens"] for s in stats)
    total = sum(s["total_time"] for s in stats)
    proposed = sum(s["proposed_tokens"] for s in stats) if "proposed_tokens" in stats[0] else 0
    return {
        "ttft_ms": 1000 * sum(s["time_to_first_token"] for s in stats) / len(stats),
        "avg_gen_time_s": total / len(stats),
        "ms_per_token": 1000 * total / n_tok,
        "passes_per_token": sum(s["target_forward_passes"] for s in stats) / n_tok,
        "tokens_per_pass": n_tok / sum(s["target_forward_passes"] for s in stats),
        "acceptance": (sum(s["accepted_tokens"] for s in stats) / proposed) if proposed else None,
    }


def fmt(x, spec=".3f"):
    return "n/a" if x is None else format(x, spec)


def main():
    device = pick_device()
    target, heads, token_to_id, id_to_token = load_medusa(MEDUSA_PATH, device)
    draft, draft_t2i, _ = load_model(DRAFT_PATH, device)
    assert draft_t2i == token_to_id, "draft and target must share a vocabulary"
    prompt = [token_to_id["BOS"]]
    print(f"device {device} | gamma {GAMMA} | temperature {TEMPERATURE} | top_k {TOP_K} | n {N_SAMPLES}")
    print(f"target {target.num_params():,} params | draft {draft.num_params():,} | medusa heads {heads.num_params():,}")

    # ---- real reference ----
    _, _, test_tunes = split_tunes(load_events(DATA_PATH))
    real = prepare_sequences(test_tunes, token_to_id, block_size=target.cfg.block_size)
    allowed = allowed_bar_lengths(real, id_to_token)
    real_valid = validity_report(real, id_to_token, allowed)[0]["valid_rate"]
    print(f"real test chunks: {len(real)} | real-data validity {real_valid:.1%}")

    print("Warming up (every sequence length)...")
    warm_up(target)
    warm_up(draft)

    # ---- generation ----
    methods = {
        "baseline": lambda s: generate(target, prompt, token_to_id, MAX_NEW_TOKENS, TEMPERATURE, TOP_K, seed=s),
        "speculative": lambda s: speculative_generate(target, draft, prompt, token_to_id, GAMMA,
                                                      MAX_NEW_TOKENS, TEMPERATURE, TOP_K, seed=s),
        "medusa": lambda s: medusa_generate(target, heads, prompt, token_to_id, GAMMA,
                                            MAX_NEW_TOKENS, TEMPERATURE, TOP_K, seed=s),
    }
    print("Generating:")
    results = {}
    for name, fn in methods.items():
        results[name] = run_method(name, fn, N_SAMPLES, SEED_OFFSET)
    noise_samples, _ = run_method("baseline (second run, noise floor)", methods["baseline"], N_SAMPLES, NOISE_SEED_OFFSET)

    base_samples = results["baseline"][0]
    base_speed = speed_summary(results["baseline"][1])

    # ---- tables ----
    print("\n=== QUALITY (vs the real test set) ===")
    print(f"{'method':<12}{'valid':>8}{'bar-cons':>10}{'pitch':>8}{'dur':>8}{'interval':>10}{'repeat':>8}{'ppl*':>8}")
    summary = {}
    for name, (samples, stats) in results.items():
        rep, _ = validity_report(samples, id_to_token, allowed)
        js = feature_js(samples, real, id_to_token)
        ppl = perplexity_of_samples(target, samples)
        summary[name] = {"validity": rep["valid_rate"], "bar_consistency": mean_bar_consistency(samples, id_to_token),
                         "js_vs_real": js, "ppl_under_baseline": ppl, "validity_reasons": rep["reasons"]}
        print(f"{name:<12}{rep['valid_rate']:>8.1%}{fmt(summary[name]['bar_consistency']):>10}"
              f"{fmt(js['pitch_class']):>8}{fmt(js['duration']):>8}{fmt(js['interval']):>10}"
              f"{fmt(js['repetition']):>8}{ppl:>8.3f}")
    print("  *perplexity of the generated samples under the baseline model")

    print("\n=== FIDELITY (vs the baseline's own output; lower = closer; floor = baseline vs baseline) ===")
    print(f"{'comparison':<22}{'unigram':>9}{'bigram':>9}{'pitch':>8}{'dur':>8}{'interval':>10}{'repeat':>8}")
    comparisons = {"noise floor": noise_samples, "speculative": results["speculative"][0], "medusa": results["medusa"][0]}
    for name, samples in comparisons.items():
        tj, fj = token_js(samples, base_samples), feature_js(samples, base_samples, id_to_token)
        summary.setdefault("fidelity", {})[name] = {"token": tj, "features": fj}
        print(f"{name:<22}{fmt(tj['unigram']):>9}{fmt(tj['bigram']):>9}{fmt(fj['pitch_class']):>8}"
              f"{fmt(fj['duration']):>8}{fmt(fj['interval']):>10}{fmt(fj['repetition']):>8}")

    print("\n=== SPEED ===")
    print(f"{'method':<12}{'TTFT ms':>9}{'gen time s':>12}{'ms/token':>10}{'speedup':>9}{'accept':>8}{'passes/tok':>12}{'tok/pass':>10}")
    for name, (samples, stats) in results.items():
        sp = speed_summary(stats)
        sp["speedup"] = base_speed["ms_per_token"] / sp["ms_per_token"]
        summary.setdefault("speed", {})[name] = sp
        print(f"{name:<12}{sp['ttft_ms']:>9.1f}{sp['avg_gen_time_s']:>12.2f}{sp['ms_per_token']:>10.2f}"
              f"{sp['speedup']:>8.2f}x{fmt(sp['acceptance'], '.1%'):>8}{sp['passes_per_token']:>12.3f}{sp['tokens_per_pass']:>10.2f}")

    with open(OUT_PATH, "w") as f:
        json.dump({"settings": {"gamma": GAMMA, "temperature": TEMPERATURE, "top_k": TOP_K, "n": N_SAMPLES,
                                "seed_offset": SEED_OFFSET, "device": device},
                   "summary": summary,
                   "samples": {k: v[0] for k, v in results.items()},
                   "stats": {k: v[1] for k, v in results.items()}}, f, default=str)
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()