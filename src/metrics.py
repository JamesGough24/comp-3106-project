import math
from collections import Counter
import torch
import torch.nn.functional as F
from tokenizer import decode_tune

"""
Evaluation metrics for generated tunes.

Everything here works on lists of token-id sequences (what generate.py returns),
so the same code scores real tunes, baseline samples, speculative samples and
Medusa samples.

  1. Validity            check_validity / validity_report
  2. Distribution match  feature_js (pitch class, duration, interval, repetition)
  3. Token-level match   token_js (unigram / bigram), used to compare two decoders
  4. Probability         perplexity_of_samples (how likely the baseline finds a sample)
"""

NOTE_LIKE = ("NOTE", "CHORD")
MAX_DURATION = 4

def interior_bar_lengths(events):
    # lengths of the bars sitting between two bar lines (skips zero-length gaps)
    # onset time of every bar line
    onsets = [e["onset"] for e in events if e["type"] == "BARLINE"]
    # length of each gap between neighbouring bar lines, skipping empty gaps
    return [b - a for a, b in zip(onsets, onsets[1:]) if b > a]

def merge_split_bars(lengths):
    """
    A repeat sign can cut one bar in two (e.g. 3/4 + 1/4 pickup after the sign).
    If two neighbouring short bars add up exactly to the most common length, count them as one bar.
    """
    if len(lengths) < 2:
        return lengths
    # the most common bar length is taken as the real bar length
    modal = Counter(lengths).most_common(1)[0][0]
    merged, i = [], 0
    while i < len(lengths):
        # two short neighbours that add up to a full bar are one bar split by a repeat sign
        if (i + 1 < len(lengths) and lengths[i] < modal and lengths[i + 1] < modal
                and lengths[i] + lengths[i + 1] == modal):
            merged.append(modal)
            i += 2
        else:
            merged.append(lengths[i])
            i += 1
    return merged


def check_events(events, allowed_bar_lengths=None, min_bars=4, bar_tolerance=0.9):
    # structural checks on decoded events

    # notes, pitches, durations
    if not any(e["type"] in NOTE_LIKE for e in events):
        return False, "no notes"

    for e in events:
        if e["type"] in NOTE_LIKE:
            if not e["notes"]:
                return False, "empty chord"
            for n in e["notes"]:
                if not 0 <= n["pitch"] <= 127:
                    return False, "pitch out of range"
                if not 0 < n["duration"] <= MAX_DURATION:
                    return False, "impossible duration"
        elif e["type"] == "REST":
            if not 0 < e["duration"] <= MAX_DURATION:
                return False, "impossible duration"

    # first/second endings must come in order: 1, 2, ...
    previous = 0
    for e in events:
        if e["type"] == "ENDING":
            if e["number"] != 1 and e["number"] != previous + 1:
                return False, "ending out of order"
            previous = e["number"]

    # bars
    lengths = merge_split_bars(interior_bar_lengths(events))
    if len(lengths) < min_bars:
        return False, "too few bars"

    # the last bar of a tune is often short, so it is not judged
    body = lengths[:-1]
    # most common bar length and how many bars have it
    modal_length, count = Counter(body).most_common(1)[0]

    # at least 90% of bars must share the same length
    if count / len(body) < bar_tolerance:
        return False, "inconsistent bar lengths"

    # the bar length must be one that real tunes use
    if allowed_bar_lengths is not None and modal_length not in allowed_bar_lengths:
        return False, "unknown bar length"

    # onset of the last bar line
    last_barline = [e["onset"] for e in events if e["type"] == "BARLINE"][-1]
    end_time = last_barline
    for e in events:
        if e["type"] in NOTE_LIKE:
            end_time = max(end_time, e["onset"] + max(n["duration"] for n in e["notes"]))
        elif e["type"] == "REST":
            end_time = max(end_time, e["onset"] + e["duration"])
    # the music after the last bar line must fit inside one bar
    if end_time - last_barline > modal_length:
        return False, "final bar too long"

    return True, "ok"

def check_validity(ids, id_to_token, allowed_bar_lengths=None, min_bars=4, bar_tolerance=0.9):
    # full check on a token-id sequence. Returns (is_valid, reason)
    if len(ids) < 2:
        return False, "too short"

    # token names make the checks below readable
    names = [id_to_token[i] for i in ids]

    # a complete tune starts with BOS and ends with EOS
    if names[0] != "BOS":
        return False, "no BOS"
    if names[-1] != "EOS":
        return False, "no EOS (cut off)"
    # special tokens may not appear in the middle of a tune
    if any(n in ("BOS", "PAD", "EOS") for n in names[1:-1]):
        return False, "stray special token"

    # decoding fails if the tokens break the note grammar
    try:
        events = decode_tune(ids, id_to_token)
    except Exception:
        return False, "grammar error"

    return check_events(events, allowed_bar_lengths, min_bars, bar_tolerance)

def bar_consistency(ids, id_to_token):
    # soft score in [0,1]: share of interior bars with the most common length (None if undecodable)
    try:
        events = decode_tune(ids, id_to_token)
    except Exception:
        return None
    # bars between bar lines (split bars merged), leaving out the last bar
    body = merge_split_bars(interior_bar_lengths(events))[:-1]
    # too short to measure
    if len(body) < 3:
        return None
    # share of bars that have the most common length
    return Counter(body).most_common(1)[0][1] / len(body)

def mean_bar_consistency(samples, id_to_token):
    # average over the samples where the score can be measured
    scores = [s for s in (bar_consistency(x, id_to_token) for x in samples) if s is not None]
    return sum(scores) / len(scores) if scores else None

def allowed_bar_lengths(real_samples, id_to_token, min_bars=4):
    # the set of bar lengths real tunes actually use ('4/4', '6/8', etc. are learned from data)
    allowed = set()
    for ids in real_samples:
        try:
            events = decode_tune(ids, id_to_token)
        except Exception:
            continue
        lengths = merge_split_bars(interior_bar_lengths(events))
        if len(lengths) >= min_bars:
            # each real tune contributes its most common bar length
            allowed.add(Counter(lengths[:-1]).most_common(1)[0][0])
    return allowed

def validity_report(samples, id_to_token, allowed=None, min_bars=4, bar_tolerance=0.9):
    # counts how often each failure reason occurs
    reasons = Counter()
    valid_samples = []
    for ids in samples:
        ok, reason = check_validity(ids, id_to_token, allowed, min_bars, bar_tolerance)
        reasons[reason] += 1
        if ok:
            valid_samples.append(ids)

    # summary used by the evaluation scripts
    report = {
        "n": len(samples),
        "n_valid": len(valid_samples),
        "valid_rate": len(valid_samples) / max(len(samples), 1),
        "reasons": dict(reasons),
    }
    return report, valid_samples

def js_divergence(counts_a, counts_b):
    # jensen-shannon divergence between two histograms (dict/Counter of counts)
    # 0 = identical distributions, 1 = completely different (log base 2).
    total_a, total_b = sum(counts_a.values()), sum(counts_b.values())
    if total_a == 0 or total_b == 0:
        return None

    js = 0.0
    # compare the two histograms bin by bin
    for key in set(counts_a) | set(counts_b):
        p = counts_a.get(key, 0) / total_a
        q = counts_b.get(key, 0) / total_b
        # the midpoint distribution that both are compared against
        m = (p + q) / 2
        # js = average divergence of each distribution from the midpoint (log base 2, so the range is 0 to 1)
        if p > 0:
            js += 0.5 * p * math.log2(p / m)
        if q > 0:
            js += 0.5 * q * math.log2(q / m)
    return js

def split_into_bars(events):
    # each bar is a tuple of (pitches, duration) items
    bars, current = [], []
    for e in events:
        if e["type"] == "BARLINE":
            if current:
                bars.append(tuple(current))
                current = []
        elif e["type"] in NOTE_LIKE:
            current.append((tuple(n["pitch"] for n in e["notes"]), e["notes"][0]["duration"]))
        elif e["type"] == "REST":
            current.append((None, e["duration"]))
    if current:
        bars.append(tuple(current))
    return bars

def repetition_score(events, min_bars=4):
    # fraction of bars that exactly repeat an earlier bar in the same sequence
    bars = split_into_bars(events)
    if len(bars) < min_bars:
        return None
    # a bar is a repeat if an identical bar appeared earlier in the tune
    seen, repeats = set(), 0
    for bar in bars:
        if bar in seen:
            repeats += 1
        seen.add(bar)
    return repeats / len(bars)

def feature_counts(events_list, min_bars=4):
    # one histogram for each feature
    pitch_class, duration, interval, repetition = Counter(), Counter(), Counter(), Counter()

    for events in events_list:
        # remember the last note to measure the step to the next one
        previous_pitch = None
        for e in events:
            if e["type"] in NOTE_LIKE:
                for n in e["notes"]:
                    # which of the 12 notes (c, c#, d, ...) is played
                    pitch_class[n["pitch"] % 12] += 1
                duration[e["notes"][0]["duration"]] += 1

                # for chords the top note is used to measure steps
                top_pitch = max(n["pitch"] for n in e["notes"])
                if previous_pitch is not None:
                    # step in semitones, clipped to one octave up or down
                    interval[max(-12, min(12, top_pitch - previous_pitch))] += 1
                previous_pitch = top_pitch

            elif e["type"] == "REST":
                duration[e["duration"]] += 1

        # each tune's repetition score is grouped into 10 bins
        score = repetition_score(events, min_bars)
        if score is not None:
            repetition[min(int(score * 10), 9)] += 1

    # the four histograms
    return {
        "pitch_class": pitch_class,
        "duration": duration,
        "interval": interval,
        "repetition": repetition,
    }

def decode_all(samples, id_to_token):
    # decode every sample that decodes; silently skip the rest (validity counts those)
    decoded = []
    for ids in samples:
        try:
            decoded.append(decode_tune(ids, id_to_token))
        except Exception:
            # tunes that cannot be decoded are skipped here (the validity check counts them)
            pass
    return decoded

def feature_js(samples_a, samples_b, id_to_token, min_bars=4):
    # JS divergence for each of the four features between two sets of sequences
    feats_a = feature_counts(decode_all(samples_a, id_to_token), min_bars)
    feats_b = feature_counts(decode_all(samples_b, id_to_token), min_bars)
    return {name: js_divergence(feats_a[name], feats_b[name]) for name in feats_a}

def ngram_counts(samples, n):
    counts = Counter()
    for ids in samples:
        for i in range(len(ids) - n + 1):
            # count every run of n consecutive tokens
            counts[tuple(ids[i:i + n])] += 1
    return counts


def token_js(samples_a, samples_b):
    # JS divergence between the token unigram and bigram distributions of two sample sets
    return {
        "unigram": js_divergence(ngram_counts(samples_a, 1), ngram_counts(samples_b, 1)),
        "bigram": js_divergence(ngram_counts(samples_a, 2), ngram_counts(samples_b, 2)),
    }

@torch.no_grad()
def sequence_nll(model, ids, skip=0):
    # total negative log-likelihood of one sequence under the model, and how many tokens it covers
    model.eval()
    device = next(model.parameters()).device
    # the model reads all but the last token and predicts each next one
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor(ids[1:], dtype=torch.long, device=device)
    logits, _ = model(x)
    # loss at every position, ignoring the first skip positions (the prompt)
    nll = F.cross_entropy(logits[0], y, reduction="none")[skip:]
    return nll.sum().item(), nll.numel()

def perplexity_of_samples(model, samples, skip=0):
    # exp(mean NLL per token) over all samples: how 'surprised' the model is by them
    total, count = 0.0, 0
    for ids in samples:
        s, n = sequence_nll(model, ids, skip)
        total += s
        count += n
    # perplexity = exp of the average loss per token
    return math.exp(total / count)