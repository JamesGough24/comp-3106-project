import math
from fractions import Fraction
from tokenizer import decode_tune
from metrics import (feature_counts, js_divergence, repetition_score, bar_consistency,
                     check_validity, allowed_bar_lengths, sequence_nll)

"""
Per-tune "does it look like real music?" statistics for the demo.

A single generated tune can't be judged against the real distribution with one number, so every
statistic is shown next to the same statistic for real test tunes (their typical range), and the
JS divergences are turned into "closer to the real distribution than X% of real tunes".
"""

FEATURES = ["pitch_class", "duration", "interval"]
FEATURE_TITLES = {"pitch_class": "Pitch class (which of the 12 notes)",
                  "duration": "Note lengths (rhythm)",
                  "interval": "Steps between notes (semitones)"}
PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# generation can stop mid-event (max tokens), so trim up to 3 tokens and retry
def safe_decode(ids, id_to_token):
    # decode token ids to events, and if the sequence is cut off mid-event, trim a few tokens and retry
    for trim in range(4):
        try:
            return decode_tune(ids[:len(ids) - trim] if trim else ids, id_to_token)
        except Exception:
            continue
    return None

def duration_seconds(events, seconds_per_whole_note=2.0):
    # duration to the end of the last note or rest, converted to seconds
    end = 0
    for e in events:
        if e["type"] in ("NOTE", "CHORD"):
            end = max(end, e["onset"] + max(n["duration"] for n in e["notes"]))
        elif e["type"] == "REST":
            end = max(end, e["onset"] + e["duration"])
    return float(end) * seconds_per_whole_note

def _median(values):
    # middle value of a list (none if empty)
    values = sorted(values)
    return values[len(values) // 2] if values else None

class RealReference:
    # statistics of the real test set, computed once
    def __init__(self, real_ids, id_to_token, model=None):
        self.id_to_token = id_to_token
        self.model = model
        # decode every real tune, dropping any that fail
        events_list = [ev for ev in (safe_decode(x, id_to_token) for x in real_ids) if ev]
        # bar lengths that occur in real data
        self.allowed = allowed_bar_lengths(real_ids, id_to_token)
        # histograms over all real tunes together
        self.pooled = feature_counts(events_list)

        # per-tune js divergence to the pooled histogram = how much a normal real tune deviates
        self.tune_js = {f: [] for f in FEATURES}
        self.repetition, self.bar_consistency = [], []
        for ids, ev in zip(real_ids, [safe_decode(x, id_to_token) for x in real_ids]):
            if not ev:
                continue
            counts = feature_counts([ev])
            for f in FEATURES:
                # how far this single real tune is from the overall real distribution
                js = js_divergence(counts[f], self.pooled[f])
                if js is not None:
                    self.tune_js[f].append(js)
            rep = repetition_score(ev)
            if rep is not None:
                self.repetition.append(rep)
            bc = bar_consistency(ids, id_to_token)
            if bc is not None:
                self.bar_consistency.append(bc)

        # share of real tunes that pass the strict validity check (the ceiling for generated ones)
        self.valid_rate = sum(check_validity(x, id_to_token, self.allowed)[0] for x in real_ids) / max(len(real_ids), 1)
        self.perplexity = []
        if model is not None:
            for ids in real_ids:
                if len(ids) > 2:
                    # perplexity of a real tune under the baseline = exp(average negative log-likelihood)
                    s, n = sequence_nll(model, ids)
                    self.perplexity.append(math.exp(s / n))

    # percentile: what share of real tunes is at least this far from the average
    def share_of_real_further_away(self, feature, js):
        # fraction of real tunes whose JS divergence is at least `js` (higher = this tune is closer than most)
        values = self.tune_js[feature]
        return sum(v >= js for v in values) / max(len(values), 1)

    def histogram(self, feature):
        return _normalise(self.pooled[feature])

# counts -> probabilities that sum to 1
def _normalise(counter):
    total = sum(counter.values())
    return {k: v / total for k, v in counter.items()} if total else {}

# all demo numbers for one generated tune; anything that cannot be computed stays none
def analyze(ids, prompt_len, ref):
    """Statistics for one generated sequence, next to the real reference. Missing values are None."""
    events = safe_decode(ids, ref.id_to_token)
    out = {"events": events, "valid": None, "reason": None, "bar_consistency": None, "repetition": None,
           "js": {}, "closer_than": {}, "perplexity": None, "histograms": {}}
    # strict check, plus the reason when it fails
    out["valid"], out["reason"] = check_validity(ids, ref.id_to_token, ref.allowed)
    out["bar_consistency"] = bar_consistency(ids, ref.id_to_token)
    # nothing decodable, so no note statistics
    if not events:
        return out
    out["repetition"] = repetition_score(events)
    counts = feature_counts([events])
    for f in FEATURES:
        out["histograms"][f] = _normalise(counts[f])
        js = js_divergence(counts[f], ref.pooled[f])
        out["js"][f] = js
        out["closer_than"][f] = None if js is None else ref.share_of_real_further_away(f, js)
    # perplexity only over the generated part, not the prompt
    if ref.model is not None and len(ids) - prompt_len >= 2:
        s, n = sequence_nll(ref.model, ids, skip=max(prompt_len - 1, 0))
        out["perplexity"] = math.exp(s / n)
    return out

# table for st.bar_chart: one row per bin, one column per series
def histogram_frame(feature, series):
    """pandas DataFrame (index = bin label) with one column per series; series = {name: {bin: share}}."""
    import pandas as pd
    keys = set()
    for h in series.values():
        keys |= set(h)
    if feature == "pitch_class":
        # fixed bins so real and generated line up even when a bin is empty
        keys = list(range(12))
        label = lambda k: PITCH_NAMES[k]
    elif feature == "interval":
        keys = list(range(-12, 13))
        label = lambda k: f"{k:+d}"
    else:
        keys = sorted(keys, key=lambda k: float(Fraction(k)) if not isinstance(k, float) else k)
        label = lambda k: str(k)
    return pd.DataFrame({name: [h.get(k, 0.0) for k in keys] for name, h in series.items()},
                        index=[label(k) for k in keys])