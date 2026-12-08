import io
import wave
import numpy as np

"""
Turn decoded tune events into sound and pictures.

    render_wav(events)      ->  WAV bytes. Uses FluidSynth + a soundfont if SOUNDFONT is set and works,
                                otherwise a small built-in synthesizer (always works, no extra installs).
    events_to_midi(events)  ->  MIDI bytes (needs pretty_midi), for download.
    piano_roll(events)      ->  matplotlib figure.
"""

SOUNDFONT = None
SECONDS_PER_WHOLE_NOTE = 2.0
SAMPLE_RATE = 22050
NOTE_LIKE = ("NOTE", "CHORD")

def _notes(events):
    # flat list of (start_seconds, length_seconds, midi_pitch)
    out = []
    for e in events:
        if e["type"] in NOTE_LIKE:
            for n in e["notes"]:
                out.append((float(e["onset"]) * SECONDS_PER_WHOLE_NOTE,
                            float(n["duration"]) * SECONDS_PER_WHOLE_NOTE, n["pitch"]))
    return out

def _to_wav_bytes(signal, rate):
    # float waveform in [-1, 1] -> 16-bit integers
    pcm = (np.clip(signal, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()

def _builtin_synth(notes):
    # simple additive synthesizer so the demo needs no soundfont
    if not notes:
        return _to_wav_bytes(np.zeros(SAMPLE_RATE // 2), SAMPLE_RATE)
    total = max(start + length for start, length, _ in notes) + 0.6
    signal = np.zeros(int(total * SAMPLE_RATE))
    for start, length, pitch in notes:
        # midi pitch -> frequency in hz (a4 = 69 = 440 hz)
        freq = 440.0 * 2 ** ((pitch - 69) / 12)
        # note + short release tail
        n = int((length + 0.25) * SAMPLE_RATE)
        t = np.arange(n) / SAMPLE_RATE
        # fundamental plus two quieter harmonics for a flute-ish tone
        tone = np.sin(2 * np.pi * freq * t) + 0.45 * np.sin(4 * np.pi * freq * t) + 0.2 * np.sin(6 * np.pi * freq * t)
        # quick attack, gentle decay
        envelope = np.minimum(t / 0.01, 1.0) * np.exp(-1.6 * t)
        # fast release after the note ends
        envelope[t > length] *= np.exp(-30 * (t[t > length] - length))
        i = int(start * SAMPLE_RATE)
        signal[i:i + n] += (tone * envelope)[:len(signal) - i]
    # normalize so the loudest point is at 80% volume
    peak = np.abs(signal).max()
    if peak > 0:
        signal = 0.8 * signal / peak
    return _to_wav_bytes(signal, SAMPLE_RATE)

def events_to_midi(events):
    # convert to MIDI for the demo
    try:
        import pretty_midi
    except ImportError:
        return None
    pm = pretty_midi.PrettyMIDI()
    # instrument is flute
    instrument = pretty_midi.Instrument(program=73)
    for start, length, pitch in _notes(events):
        instrument.notes.append(pretty_midi.Note(velocity=90, pitch=int(pitch), start=start, end=start + max(length, 0.05)))
    pm.instruments.append(instrument)
    buf = io.BytesIO()
    pm.write(buf)
    return buf.getvalue()

def render_wav(events):
    # pick fluidsynth if a soundfont is set, otherwise the built-in synth
    notes = _notes(events)
    if SOUNDFONT:
        try:
            import pretty_midi
            pm = pretty_midi.PrettyMIDI()
            inst = pretty_midi.Instrument(program=73)
            for start, length, pitch in notes:
                inst.notes.append(pretty_midi.Note(velocity=90, pitch=int(pitch), start=start, end=start + max(length, 0.05)))
            pm.instruments.append(inst)
            audio = pm.fluidsynth(fs=SAMPLE_RATE, sf2_path=SOUNDFONT)
            peak = np.abs(audio).max()
            return _to_wav_bytes(0.8 * audio / peak if peak > 0 else audio, SAMPLE_RATE)
        except Exception:
            pass                                    
    return _builtin_synth(notes)


def piano_roll(events, title=None, prompt_events=0, figsize=(7, 2.4)):
    # piano-roll figure with bars as dashed lines and the first `prompt_events` events (the user's prompt) in a different colour
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    for idx, e in enumerate(events):
        if e["type"] in NOTE_LIKE:
            # orange = the prompt given, blue = what the model generated
            colour = "#d98c1f" if idx < prompt_events else "#2f6f9f"
            for n in e["notes"]:
                ax.broken_barh([(float(e["onset"]) * SECONDS_PER_WHOLE_NOTE, float(n["duration"]) * SECONDS_PER_WHOLE_NOTE * 0.95)],
                               (n["pitch"] - 0.4, 0.8), facecolors=colour)
        elif e["type"] == "BARLINE":
            ax.axvline(float(e["onset"]) * SECONDS_PER_WHOLE_NOTE, color="#bbbbbb", linestyle="--", linewidth=0.7)
    ax.set_xlabel("seconds")
    ax.set_ylabel("pitch")
    if title:
        ax.set_title(title, fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig
