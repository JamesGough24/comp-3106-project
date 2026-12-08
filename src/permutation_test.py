import json
import random
from collections import Counter
import torch
from tokenizer import decode_tune
from metrics import feature_counts, ngram_counts, js_divergence, bar_consistency

"""
Is a method's output distinguishable from the baseline's? Permutation test on decoding_results.json.

Pools the baseline samples with a method's samples, reshuffles them into two random groups
many times, and counts how often a random split differs at least as much as the real one.
A large p-value (say > 0.05) means "no detectable difference" for that statistic.
"""

RESULTS_PATH = "decoding_results.json"
BASELINE_PATH = "baseline.pt"
METHODS = ["speculative", "medusa"]
N_PERMUTATIONS = 2000
SEED = 0

FEATURES = ["pitch_class", "duration", "interval", "repetition"]

def per_sample_counts(ids, id_to_token):
    # all histograms for one sample (None if it cannot be decoded)
    try:
        events = decode_tune(ids, id_to_token)
    except Exception:
        return None
    feats = feature_counts([events])
    feats["unigram"] = ngram_counts([ids], 1)
    feats["bigram"] = ngram_counts([ids], 2)
    return feats

def pooled(group):
    # add up the histograms of a group of samples
    total = {name: Counter() for name in FEATURES + ["unigram", "bigram"]}
    for feats in group:
        for name, c in feats.items():
            total[name].update(c)
    return total

def statistics(group_a, group_b):
    # JS divergence between two groups of samples, for every statistic
    a, b = pooled(group_a), pooled(group_b)
    return {name: js_divergence(a[name], b[name]) for name in a}

def main():
    ckpt = torch.load(BASELINE_PATH, map_location="cpu")
    # invert token_to_id so token ids can be turned back into names
    id_to_token = {i: t for t, i in ckpt["token_to_id"].items()}
    data = json.load(open(RESULTS_PATH))
    rng = random.Random(SEED)

    # samples saved by evaluate_decoding.py
    base_ids = data["samples"]["baseline"]
    # keep only the samples that decode into notes
    base = [per_sample_counts(x, id_to_token) for x in base_ids]
    base = [b for b in base if b is not None]

    saved = {}
    for method in METHODS:
        method_ids = data["samples"][method]
        mine = [per_sample_counts(x, id_to_token) for x in method_ids]
        mine = [m for m in mine if m is not None]
        # the real difference between the method and the baseline
        observed = statistics(base, mine)
        # if there is no real difference, which sample came from which method is arbitrary
        pool = base + mine
        n_a = len(base)

        # how often a random split differs at least as much as the real one
        exceed = Counter()
        for _ in range(N_PERMUTATIONS):
            # reshuffle all samples into two random groups of the original sizes
            rng.shuffle(pool)
            perm = statistics(pool[:n_a], pool[n_a:])
            for name, value in perm.items():
                if value is not None and observed[name] is not None and value >= observed[name]:
                    exceed[name] += 1

        # soft bar-consistency (difference in means)
        # same test for the soft bar-consistency score (difference in means)
        sa = [s for s in (bar_consistency(x, id_to_token) for x in base_ids) if s is not None]
        sb = [s for s in (bar_consistency(x, id_to_token) for x in method_ids) if s is not None]
        obs_diff = abs(sum(sa) / len(sa) - sum(sb) / len(sb)) if sa and sb else None
        bar_exceed = 0
        if obs_diff is not None:
            both = sa + sb
            for _ in range(N_PERMUTATIONS):
                rng.shuffle(both)
                d = abs(sum(both[:len(sa)]) / len(sa) - sum(both[len(sa):]) / len(sb))
                bar_exceed += d >= obs_diff

        print(f"\n=== {method} vs baseline  ({len(mine)} vs {len(base)} decodable samples, "
              f"{N_PERMUTATIONS} permutations) ===")
        print(f"{'statistic':<16}{'observed JS':>13}{'p-value':>10}")
        for name in ["unigram", "bigram"] + FEATURES:
            if observed[name] is None:
                continue
            # p-value = share of random splits as extreme as the real one (the +1 avoids exactly zero)
            p = (1 + exceed[name]) / (1 + N_PERMUTATIONS)
            saved.setdefault(method, {})[name] = {"js": observed[name], "p": p}
            print(f"{name:<16}{observed[name]:>13.4f}{p:>10.3f}")
        if obs_diff is not None:
            p_bar = (1 + bar_exceed) / (1 + N_PERMUTATIONS)
            saved.setdefault(method, {})["bar consistency"] = {"js": obs_diff, "p": p_bar}
            print(f"{'bar consistency':<16}{obs_diff:>13.4f}{p_bar:>10.3f}   (mean difference)")
    # saved so the demo's results tab can show the p-values
    json.dump(saved, open("permutation_results.json", "w"))
    print("\np > 0.05: no detectable difference from the baseline. "
          "p-values are not corrected for the number of statistics tested.")

if __name__ == "__main__":
    main()