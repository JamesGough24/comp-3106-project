import json
import time
from train import pick_device
from generate import load_model, generate, warm_up
from speculative import speculative_generate
from medusa import load_medusa, medusa_generate

"""
Lookahead sweep: how do speedup and acceptance change with gamma (proposals per round)?
Same seeds and settings for every run; one baseline run is the timing reference.
Run:  python evaluate_sweep.py        (final numbers: run on Colab with the same files)
"""

MEDUSA_PATH = "medusa.pt"
DRAFT_PATH = "draft.pt"
OUT_PATH = "sweep_results.json"
GAMMAS = [1, 2, 3, 4, 5, 6, 7]
N_SAMPLES = 100
TEMPERATURE = 0.8
TOP_K = 10
MAX_NEW_TOKENS = 511
SEED_OFFSET = 1000

def summarize(stats):
    # reduce the per-sample stats to the three numbers the sweep plots
    n_tok = sum(s["n_new_tokens"] for s in stats)
    passes = sum(s["target_forward_passes"] for s in stats)
    proposed = sum(s["proposed_tokens"] for s in stats) if "proposed_tokens" in stats[0] else 0
    return {"ms_per_token": 1000 * sum(s["total_time"] for s in stats) / n_tok,
            "tokens_per_pass": n_tok / passes,
            "acceptance": sum(s["accepted_tokens"] for s in stats) / proposed if proposed else None}

def run(fn):
    # generate n_samples with one decoder and return its stats and the elapsed time
    start = time.time()
    stats = [fn(SEED_OFFSET + i)[1] for i in range(N_SAMPLES)]
    return stats, time.time() - start

def main():
    # time the baseline once, then both fast methods at every lookahead
    device = pick_device()
    target, heads, t2i, _ = load_medusa(MEDUSA_PATH, device)
    draft, _, _ = load_model(DRAFT_PATH, device)
    prompt = [t2i["BOS"]]
    print("Warming up...")
    warm_up(target)
    warm_up(draft)

    # baseline timing is the reference every speedup is divided by
    stats, secs = run(lambda s: generate(target, prompt, t2i, MAX_NEW_TOKENS, TEMPERATURE, TOP_K, seed=s))
    base = summarize(stats)
    print(f"baseline: {base['ms_per_token']:.2f} ms/token ({secs:.0f}s)")
    results = {"baseline": base, "speculative": {}, "medusa": {}}

    # same gamma for both methods keeps lookahead matched
    for g in GAMMAS:
        for name, fn in [
            ("speculative", lambda s, g=g: speculative_generate(target, draft, prompt, t2i, g, MAX_NEW_TOKENS, TEMPERATURE, TOP_K, seed=s)),
            ("medusa", lambda s, g=g: medusa_generate(target, heads, prompt, t2i, g, MAX_NEW_TOKENS, TEMPERATURE, TOP_K, seed=s)),
        ]:
            stats, secs = run(fn)
            r = summarize(stats)
            # speedup over the baseline (1.0 = no gain)
            r["speedup"] = base["ms_per_token"] / r["ms_per_token"]
            results[name][g] = r
            print(f"gamma {g} {name:<12} speedup {r['speedup']:.2f}x | tokens/pass {r['tokens_per_pass']:.2f} | "
                  f"acceptance {r['acceptance']:.1%} | {r['ms_per_token']:.2f} ms/token ({secs:.0f}s)")
        # save after every gamma in case the run is interrupted
        json.dump(results, open(OUT_PATH, "w"))

    print(f"\n{'gamma':>6}{'spec speedup':>14}{'spec tok/pass':>15}{'medusa speedup':>16}{'medusa tok/pass':>17}")
    for g in GAMMAS:
        s, m = results["speculative"][g], results["medusa"][g]
        print(f"{g:>6}{s['speedup']:>13.2f}x{s['tokens_per_pass']:>15.2f}{m['speedup']:>15.2f}x{m['tokens_per_pass']:>17.2f}")
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()