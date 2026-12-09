import json
import os
import random
from fractions import Fraction
from train import pick_device, load_events
from dataset_prep import split_tunes
from generate import load_model, generate, warm_up, make_prompt
from speculative import speculative_generate
from medusa import load_medusa, medusa_generate
from demo_stats import safe_decode, duration_seconds
from audio import render_wav, SECONDS_PER_WHOLE_NOTE

"""
Prepares the clips for the listening test.

Makes three folders, one per decoder, in ../listening_test/: 
    -   baseline/
    -   speculative/
    -   medusa/

Each folder is one round of 10 clips (clip_01.wav ... clip_10.wav, shuffled):
    -   5 generated clips from that decoder + 5 real held-out test tunes (a different 5 in every folder),
        and an answer_key.json saying which clips are real and which are generated.

-   All three decoders use the same 5 prompts (first PROMPT_EVENTS events of 5 real test tunes) and the same
    5 seeds, so they are compared on the same starting points.
-   The 15 real tunes are test tunes the model never trained on and are different from the 5 prompt tunes.
-   Every clip is cut to CLIP_SECONDS and rendered with the same synthesizer (real tunes go through the same
    token encode/decode as generated ones), so length and sound do not give the answer away.

Playing the clips and recording the answers is done manually.
"""

DATA_PATH = "../data/final_tunes.json"
MEDUSA_PATH = "medusa.pt"
DRAFT_PATH = "draft.pt"
OUT_DIR = "../listening_test"
METHODS = ["baseline", "speculative", "medusa"]

N_REAL = N_FAKE = 5                                             # clips per folder: 5 real + 5 generated
CLIP_SECONDS = 15                                               # every clip is cut to this length
PROMPT_EVENTS = 8                                               # a generated tune starts from the first 8 events of a real test tune
GAMMA, TEMPERATURE, TOP_K, MAX_NEW_TOKENS = 5, 0.8, 10, 300     # same settings as the demo
SEED_OFFSET = 7000                                              # the same 5 seeds (7000-7004) for every decoder
MAX_RETRIES = 5                                                 # a generated tune shorter than CLIP_SECONDS is redone with another seed

def load_test_tunes(token_to_id, id_to_token):
    # held-out test tunes (same split as training) that are long enough to fill a clip
    tunes = []
    for events in split_tunes(load_events(DATA_PATH))[2]:
        try:
            # real tunes go through the tokenizer and back, so they look exactly like generated ones to the synth
            round_trip = safe_decode(make_prompt(events, token_to_id, len(events)), id_to_token)
        except KeyError:
            continue
        if round_trip and duration_seconds(round_trip) >= CLIP_SECONDS:
            tunes.append((events, round_trip))
    return tunes


def trim_events(events, seconds):
    # cut a tune at `seconds`, drop later events and shorten the last note so every clip has the same length
    limit = Fraction(seconds) / Fraction(SECONDS_PER_WHOLE_NOTE)
    out = []
    for e in events:
        if e["onset"] >= limit:
            break
        e = dict(e)
        if "notes" in e:
            e["notes"] = [dict(n, duration=min(n["duration"], limit - e["onset"])) for n in e["notes"]]
        elif "duration" in e:
            e["duration"] = min(e["duration"], limit - e["onset"])
        out.append(e)
    return out


def make_fake(runner, prompt_ids, seed, id_to_token):
    # one generated tune, if it ends before CLIP_SECONDS, try the next seed
    for attempt in range(MAX_RETRIES):
        ids, _ = runner(prompt_ids, seed + 1000 * attempt)
        events = safe_decode(ids, id_to_token)
        if events and duration_seconds(events) >= CLIP_SECONDS:
            return events, seed + 1000 * attempt
    raise RuntimeError(f"generated tunes keep ending before {CLIP_SECONDS} s: lower CLIP_SECONDS")


def main():
    device = pick_device()
    target, heads, token_to_id, id_to_token = load_medusa(MEDUSA_PATH, device)
    draft = load_model(DRAFT_PATH, device)[0]
    warm_up(target)
    warm_up(draft)

    pool = load_test_tunes(token_to_id, id_to_token)
    need = N_FAKE + N_REAL * len(METHODS)
    if len(pool) < need:
        raise RuntimeError(f"need {need} test tunes of at least {CLIP_SECONDS} s, found {len(pool)}")
    # 5 tunes to use as prompts, then 5 different real tunes for each of the 3 folders
    picks = random.Random(0).sample(range(len(pool)), need)
    prompt_tunes, real_tunes = picks[:N_FAKE], picks[N_FAKE:]

    runners = {
        "baseline": lambda p, s: generate(target, p, token_to_id, MAX_NEW_TOKENS, TEMPERATURE, TOP_K, seed=s),
        "speculative": lambda p, s: speculative_generate(target, draft, p, token_to_id, GAMMA, MAX_NEW_TOKENS,
                                                         TEMPERATURE, TOP_K, seed=s),
        "medusa": lambda p, s: medusa_generate(target, heads, p, token_to_id, GAMMA, MAX_NEW_TOKENS,
                                               TEMPERATURE, TOP_K, seed=s),
    }
    rng = random.Random(1)
    for k, method in enumerate(METHODS):
        clips = []
        for t in real_tunes[k * N_REAL:(k + 1) * N_REAL]:
            clips.append(("real", t, None, render_wav(trim_events(pool[t][1], CLIP_SECONDS))))
        for i, t in enumerate(prompt_tunes):
            prompt_ids = make_prompt(pool[t][0], token_to_id, PROMPT_EVENTS)
            events, seed = make_fake(runners[method], prompt_ids, SEED_OFFSET + i, id_to_token)
            clips.append(("generated", t, seed, render_wav(trim_events(events, CLIP_SECONDS))))
        # random order so position gives nothing away
        rng.shuffle(clips)

        folder = os.path.join(OUT_DIR, method)
        os.makedirs(folder, exist_ok=True)
        key = {}
        for n, (kind, tune, seed, wav) in enumerate(clips, start=1):
            name = f"clip_{n:02d}"
            with open(os.path.join(folder, name + ".wav"), "wb") as f:
                f.write(wav)
            key[name] = {"kind": kind, "test_tune_index": tune, "seed": seed}
        with open(os.path.join(folder, "answer_key.json"), "w") as f:
            json.dump(key, f, indent=1)
        print(f"{method}: {len(clips)} clips written to {folder}/")


if __name__ == "__main__":
    main()