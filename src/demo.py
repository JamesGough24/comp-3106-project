import json
import os
import pandas as pd
import streamlit as st
from train import pick_device
from dataset_prep import split_tunes
from generate import load_model, generate, warm_up, make_prompt
from speculative import speculative_generate
from medusa import load_medusa, medusa_generate
from abc_parser import split_abc_tune, scan_body, interpret_tokens, join_ties
from dataset_prep import prepare_sequences
from demo_stats import RealReference, analyze, histogram_frame, safe_decode, duration_seconds, FEATURES, FEATURE_TITLES
from audio import render_wav, events_to_midi, piano_roll

"""
Demo: continue a melody with three decoders and compare speed.
    -   Give the model the opening of a tune (type notes in ABC, take the start of a real test tune,
        or start from nothing).
    -   Baseline, speculative decoding and Medusa all continue it with the SAME seed and settings.
    -   See time, speedup, acceptance rate, passes through the big model, hear and see each result.
    -   "Pre-generated examples" tab works without running any model (fallback if something breaks).
"""

DATA_PATH = "../data/final_tunes.json"
MEDUSA_PATH = "medusa.pt"
BASELINE_PATH = "baseline.pt"
DRAFT_PATH = "draft.pt"
RESULTS_PATH = "decoding_results.json"     
SWEEP_PATH = "sweep_results.json"         
PERMUTATION_PATH = "permutation_results.json" 
METHODS = ["baseline", "speculative", "medusa"]
LABELS = {"baseline": "Baseline (one token per pass)", "speculative": "Speculative decoding (draft model)",
          "medusa": "Medusa (extra heads)"}

# wide layout so three columns fit side by side
st.set_page_config(page_title="Faster melody generation", layout="wide")

# cache_resource, load and warm up the models once, not on every click
@st.cache_resource(show_spinner="Loading models and warming up (about a minute)...")
def load_everything():
    device = pick_device()
    target, heads, token_to_id, id_to_token = load_medusa(MEDUSA_PATH, device)
    draft, _, _ = load_model(DRAFT_PATH, device)
    # run every padded shape once so the first timed run is not slowed by shape setup
    warm_up(target)
    warm_up(draft)
    return device, target, heads, draft, token_to_id, id_to_token

# cache_data, parse the real tunes once
@st.cache_data(show_spinner="Loading real tunes...")
def load_test_tunes():
    """Test-split tunes as (title, events). Same split and parsing rules as training."""
    items = []
    for tune in json.load(open(DATA_PATH)):
        try:
            parts = split_abc_tune(tune["abc"])
            events = join_ties(interpret_tokens(scan_body(parts["body"]), parts["header"]))
            title = next((l[2:].strip() for l in parts["header"] if l.startswith("T:")), "untitled")
            items.append((title, events))
        except Exception:
            continue
    # [2] = the test split (same seed-42 split as training)
    return split_tunes(items)[2]

# leading underscores tell streamlit not to hash these arguments
@st.cache_resource(show_spinner="Computing statistics of the real test set...")
def load_reference(_target, _token_to_id, _id_to_token):
    real_ids = prepare_sequences([events for _, events in load_test_tunes()], _token_to_id,
                                 block_size=_target.cfg.block_size)
    return RealReference(real_ids, _id_to_token, _target)

# wrap the typed notes in a minimal abc header and reuse the normal parser
def parse_typed_prompt(notes, key, meter, unit):
    abc = f"X: 1\nT:demo\nM:{meter}\nL:{unit}\nK:{key}\n{notes}"
    parts = split_abc_tune(abc)
    return join_ties(interpret_tokens(scan_body(parts["body"]), parts["header"]))

# audio player + piano roll + midi download for one result
def play(events, label, n_prompt_events, key):
    """Audio + piano roll + MIDI download for one result."""
    if events is None or not any(e["type"] in ("NOTE", "CHORD") for e in events):
        st.warning("Could not turn this output into notes (invalid token sequence).")
        return
    st.audio(render_wav(events), format="audio/wav")
    st.pyplot(piano_roll(events, prompt_events=n_prompt_events), clear_figure=True)
    midi = events_to_midi(events)
    if midi:
        st.download_button("Download MIDI", midi, file_name=f"{label}.mid", key=key)

# five tabs (the examples tab works without any model)
tab_demo, tab_real, tab_results, tab_examples, tab_about = st.tabs(
    ["Live demo", "What the training tunes sound like", "Evaluation results", "Pre-generated examples", "How it works"])

with tab_demo:
    st.title("Faster melody generation: speculative decoding vs Medusa")
    if not (os.path.exists(MEDUSA_PATH) and os.path.exists(DRAFT_PATH)):
        st.error(f"Model files not found ({MEDUSA_PATH}, {DRAFT_PATH}). Use the 'Pre-generated examples' tab.")
        # no checkpoints, so stop here and leave the other tabs usable
        st.stop()
    device, target, heads, draft, token_to_id, id_to_token = load_everything()
    st.caption(f"Running on: {device}. Same seed, settings and model weights for all three decoders.")

    left, right = st.columns([2, 1])
    with left:
        source = st.radio("Starting point", ["Type the opening notes", "Start of a real test tune", "Start from nothing"],
                          horizontal=True, key="source")
        prompt_events = []
        if source == "Type the opening notes":
            c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
            notes = c1.text_input("Notes in ABC (letters = notes, / and numbers = lengths, | = bar)", "GABc dedB|", key="notes")
            key_sig = c2.selectbox("Key", ["G", "D", "C", "A", "F", "Bb", "Em", "Am", "Dm"], key="key")
            meter = c3.selectbox("Meter", ["4/4", "6/8", "3/4", "2/4", "9/8"], key="meter")
            unit = c4.selectbox("Unit note", ["1/8", "1/4", "1/16"], key="unit")
            try:
                prompt_events = parse_typed_prompt(notes, key_sig, meter, unit)
                # dry run (fails here if the prompt has a token the model never saw)
                make_prompt(prompt_events, token_to_id, len(prompt_events))
            except KeyError as err:
                st.error(f"That opening uses a note or length the model never saw ({err}). "
                         "Try plain letters in a normal range, e.g. GABc dedB|")
                prompt_events = None
            except Exception as err:
                st.error(f"Could not read that opening as ABC: {err}")
                prompt_events = None
        elif source == "Start of a real test tune":
            tunes = load_test_tunes()
            c1, c2 = st.columns(2)
            tune_index = c1.number_input("Test tune number", 0, len(tunes) - 1, 0, key="tune_index")
            n_events = c2.slider("Number of opening events to keep", 1, 40, 12, key="n_events")
            title, tune_events = tunes[tune_index]
            st.caption(f"Tune: {title}")
            # use only the first n events of the real tune as the prompt
            prompt_events = tune_events[:n_events]
    with right:
        # lookahead is capped by the number of medusa heads
        gamma = st.slider("Lookahead (tokens proposed per round)", 1, heads.n_heads, 5, key="gamma")
        temperature = st.slider("Temperature", 0.3, 1.2, 0.8, 0.05, key="temperature")
        top_k = st.slider("Top-k", 2, 30, 10, key="top_k")
        max_new = st.slider("Max new tokens", 50, 500, 300, 50, key="max_new")
        seed = st.number_input("Seed", 0, 10**6, 0, key="seed")

    # same prompt, seed and sampling settings for all three decoders
    if st.button("Generate with all three", type="primary", disabled=prompt_events is None, key="go"):
        prompt_ids = make_prompt(prompt_events, token_to_id, len(prompt_events)) if prompt_events else [token_to_id["BOS"]]
        # each decoder wrapped as a zero-argument function
        runners = {
            "baseline": lambda: generate(target, prompt_ids, token_to_id, max_new, temperature, top_k, seed=seed),
            "speculative": lambda: speculative_generate(target, draft, prompt_ids, token_to_id, gamma, max_new, temperature, top_k, seed=seed),
            "medusa": lambda: medusa_generate(target, heads, prompt_ids, token_to_id, gamma, max_new, temperature, top_k, seed=seed),
        }
        runs = {}
        for name in METHODS:
            with st.spinner(f"Generating with {LABELS[name]}..."):
                runs[name] = runners[name]()
        # keep results across reruns (streamlit reruns the script on every click)
        st.session_state["runs"] = {"runs": runs, "n_prompt_events": len(prompt_events or []),
                                    "n_prompt_tokens": len(prompt_ids)}

    if "runs" in st.session_state:
        runs, n_prompt_events = st.session_state["runs"]["runs"], st.session_state["runs"]["n_prompt_events"]
        n_prompt_tokens = st.session_state["runs"]["n_prompt_tokens"]
        ref = load_reference(target, token_to_id, id_to_token)
        # baseline ms/token is the reference for speedup
        base_ms = 1000 * runs["baseline"][1]["time_per_token"]
        analyses = {name: analyze(runs[name][0], n_prompt_tokens, ref) for name in METHODS}

        # show a dash instead of none
        def dash(value, digits=2):
            return "-" if value is None else round(value, digits)

        rows = []
        for name in METHODS:
            st_ = runs[name][1]
            rows.append({
                "method": name,
                "new tokens": st_["n_new_tokens"],
                "time (s)": round(st_["total_time"], 2),
                "ms / token": round(1000 * st_["time_per_token"], 2),
                # speedup = baseline time per token / this method's time per token
                "speedup": round(base_ms / (1000 * st_["time_per_token"]), 2),
                "big-model passes": st_["target_forward_passes"],
                "tokens / pass": round(st_["n_new_tokens"] / max(st_["target_forward_passes"], 1), 2),
                "acceptance": "-" if name == "baseline" else round(st_["acceptance_rate"], 3),
            })
        st.subheader("Speed")
        speed_table = pd.DataFrame(rows).set_index("method")
        # column mixes '-' and numbers, so make it all strings for the dataframe
        speed_table["acceptance"] = speed_table["acceptance"].astype(str)      # mixes '-' and numbers
        st.dataframe(speed_table)
        st.bar_chart(pd.DataFrame({"time (s)": [r["time (s)"] for r in rows]}, index=METHODS))
        st.caption("Acceptance = share of guessed tokens the big model kept (the baseline guesses nothing, so '-'). "
                   "Speculative decoding and Medusa give the same distribution of melodies as the baseline, "
                   "not the identical melody for a given seed (they use random numbers differently).")

        # one column per decoder: audio, piano roll, download
        st.subheader("Listen")
        cols = st.columns(3)
        for col, name in zip(cols, METHODS):
            with col:
                st.markdown(f"**{LABELS[name]}**")
                play(analyses[name]["events"], name, n_prompt_events, key=f"dl_{name}")
        st.caption("Orange notes = your opening, blue notes = generated.")

        st.subheader("Does it look like real music?")
        st.caption("Each number is shown next to the same number for real test tunes. 'Closer than X% of real tunes' = how many real tunes "
                   "differ more from the average real tune than this output does (higher is better).")
        cols = st.columns(3)
        # median of the real tunes' values, shown next to this output
        med = lambda v: dash(sorted(v)[len(v) // 2]) if v else "-"
        for col, name in zip(cols, METHODS):
            a_ = analyses[name]
            with col:
                st.markdown(f"**{name}**")
                table = [("Bar consistency", dash(a_["bar_consistency"]), med(ref.bar_consistency)),
                         ("Repeated bars", dash(a_["repetition"]), med(ref.repetition)),
                         ("Predictability (perplexity)", dash(a_["perplexity"]), med(ref.perplexity))]
                for f in FEATURES:
                    # percentile against real tunes, instead of a raw js number
                    share = a_["closer_than"].get(f)
                    table.append((FEATURE_TITLES[f].split(" (")[0] + " match",
                                  "-" if share is None else f"closer than {share:.0%} of real", "-"))
                st.table(pd.DataFrame(table, columns=["", "this output", "real tunes (median)"]).set_index("").astype(str))
        st.caption("'-' means the output was too short or could not be turned into notes, so that number cannot be measured. "
                   "Bar consistency = share of bars with the most common length. "
                   "Perplexity is computed by the baseline model on the generated part only. Sampled tunes tend to be more "
                   "predictable than real ones.")

        # histogram for real tunes vs each decoder
        feature = st.radio("Compare distributions with the real tunes", FEATURES, format_func=lambda f: FEATURE_TITLES[f],
                           horizontal=True, key="feature_view")
        series = {"real tunes": ref.histogram(feature)}
        series.update({name: analyses[name]["histograms"].get(feature, {}) for name in METHODS})
        st.bar_chart(histogram_frame(feature, series))

@st.cache_data(show_spinner=False)
def load_examples():
    # pre-generated samples saved by evaluate_decoding.py
    # (decoding_results.json contents, id_to_token) or (None, None) if either file is missing
    if not (os.path.exists(RESULTS_PATH) and os.path.exists(BASELINE_PATH)):
        return None, None
    import torch
    token_to_id = torch.load(BASELINE_PATH, map_location="cpu")["token_to_id"]
    return json.load(open(RESULTS_PATH)), {i: t for t, i in token_to_id.items()}


with tab_real:
    st.header("Real tunes from the training collection")
    st.caption("Irish/English folk tunes (Nottingham database), single melodic line. These are held-out test tunes the model never trained on.")
    if not os.path.exists(DATA_PATH):
        st.info(f"{DATA_PATH} not found.")
    else:
        real_tunes = load_test_tunes()
        # pick tunes of 20-45 s so the demo clip is a sensible length
        playable = [(i, t, ev) for i, (t, ev) in enumerate(real_tunes) if 20 <= duration_seconds(ev) <= 45][:8]
        choice = st.selectbox("Pick a tune", playable, format_func=lambda x: f"{x[1]} ({duration_seconds(x[2]):.0f} s)", key="real_pick")
        if choice:
            play(choice[2], f"real_tune_{choice[0]}", 0, key="real_dl")

with tab_results:
    st.header("Evaluation results")
    st.caption("From the full runs: evaluate_decoding.py (100 samples per method), evaluate_sweep.py and permutation_test.py.")
    if os.path.exists(RESULTS_PATH):
        # tables straight from the saved evaluation files
        summary = json.load(open(RESULTS_PATH)).get("summary", {})
        if "speed" in summary:
            st.subheader("Speed")
            st.dataframe(pd.DataFrame(summary["speed"]).T.round(3))
        quality = {m: {"bar consistency": summary[m]["bar_consistency"],
                       "perplexity under baseline": summary[m]["ppl_under_baseline"],
                       **{f"JS vs real: {k}": v for k, v in summary[m]["js_vs_real"].items()}}
                   for m in METHODS if m in summary}
        if quality:
            st.subheader("Quality (lower JS = closer to real tunes)")
            st.dataframe(pd.DataFrame(quality).T.round(3))
        if "fidelity" in summary:
            st.subheader("Fidelity to the baseline's own output (noise floor = baseline vs baseline)")
            st.dataframe(pd.DataFrame({k: {**{f"token {a}": b for a, b in v["token"].items()},
                                           **{f"{a}": b for a, b in v["features"].items()}}
                                       for k, v in summary["fidelity"].items()}).T.round(4))
    else:
        st.info(f"{RESULTS_PATH} not found. Run evaluate_decoding.py.")
    if os.path.exists(PERMUTATION_PATH):
        st.subheader("Permutation tests vs the baseline (p > 0.05: no detectable difference)")
        perm = json.load(open(PERMUTATION_PATH))
        st.dataframe(pd.DataFrame({m: {k: v["p"] for k, v in stats.items()} for m, stats in perm.items()}).round(3))
    if os.path.exists(SWEEP_PATH):
        st.subheader("Speedup vs lookahead")
        sweep = json.load(open(SWEEP_PATH))
        gammas = sorted(int(g) for g in sweep["speculative"])
        # speedup at every lookahead for both methods
        st.line_chart(pd.DataFrame({m: [sweep[m][str(g)]["speedup"] for g in gammas] for m in ("speculative", "medusa")},
                                   index=gammas))
        st.caption("x-axis: tokens proposed per round, y-axis: speedup over the baseline (1.0 = no gain).")

with tab_examples:
    st.header("Pre-generated examples")
    st.caption("Generated earlier with evaluate_decoding.py. Works without loading any model.")
    data, ex_id_to_token = load_examples()
    if data is None:
        st.info(f"{RESULTS_PATH} and {BASELINE_PATH} are needed. Run evaluate_decoding.py first.")
    else:
        method = st.selectbox("Decoder", METHODS, key="ex_method")
        idx = st.number_input("Example", 0, len(data["samples"][method]) - 1, 0, key="ex_index")
        play(safe_decode(data["samples"][method][idx], ex_id_to_token), f"example_{method}_{idx}", 0, key="ex_dl")
        # per-sample timing and acceptance saved during evaluation
        stats = data["stats"][method][idx]
        st.write({k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats.items()})

with tab_about:
    st.header("How it works")
    st.markdown("""
**Baseline** runs through the big model once for every token.

**Speculative decoding** uses a small draft model to guess the next few tokens. The big model checks all of
them in a single forward pass and keeps the ones it agrees with (keeping the output distribution identical).
This only pays off if the draft can be made to be much cheaper than the big model.

**Medusa** adds small extra prediction heads on the big model's own final layer. The heads guess several tokens ahead
at almost no cost, and the same one-pass rejection check keeps the good ones.

All three use the same frozen big model, seed and sampling settings. Timings are measured on this machine after a warm-up for fair, accurate timings.
""")