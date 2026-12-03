import re
from pathlib import Path
from collections import Counter, defaultdict
import json
from fractions import Fraction

# a note is made up of: optional accidental + pitch letter + octave marks + duration
NOTE_PATTERN = re.compile(
    r"(?P<accidental>\^\^|__|\^|_|=)?"
    r"(?P<pitch>[A-Ga-g])"
    r"(?P<octave>[,']*)"
    r"(?P<duration>\d+/\d+|\d+/?\d*|/+\d*)?"
)

# ABC barline variants
BARLINES = ("::", "|:", ":|:", ":|", "||", "|]", "[|", "|")

def create_final_dataset(path):
    """
    Build final dataset for training, free of unsupported notation
    """

    data_dir = Path(path)
    
    def extract_tunes(abc_text):
        """
        Split an ABC file containing multiple tunes
        into individual tune strings.
        """

        # Find each line beginning with "X:"
        parts = re.split(
            r"(?m)(?=^X\s*:)",
            abc_text
        )

        # Remove empty sections and whitespace
        tunes = [
            part.strip()
            for part in parts
            if re.match(r"^X\s*:", part.strip())
        ]

        return tunes

    abc_files = sorted(data_dir.glob("*.abc"))
    all_tunes = []

    for file in abc_files:

        with open(file, "r", encoding="utf-8") as f:
            text = f.read()

        tunes = extract_tunes(text)

        print(f"{file.name}: {len(tunes)} tunes")

        for tune in tunes:
            all_tunes.append({
                "source_file": file.name,
                "abc": tune
            })

    # identify tunes that fail parsing or contain ornaments
    excluded_abc = set()

    for tune in all_tunes:
        abc_text = tune["abc"]

        try:
            parts = split_abc_tune(abc_text)
            scan_body(parts["body"])

        except Exception:
            excluded_abc.add(abc_text)
            continue

        # exclude tunes containing decorations/ornaments
        if "!" in abc_text or "~" in abc_text:
            excluded_abc.add(abc_text)


    # keep everything else
    filtered_tunes = [
        tune for tune in all_tunes
        if tune["abc"] not in excluded_abc
    ]

    print(f"Original tunes: {len(all_tunes)}")
    print(f"Excluded tunes: {len(excluded_abc)}")
    print(f"Remaining tunes: {len(filtered_tunes)}")

    token_counts = Counter()
    unknown_counts = Counter()
    unknown_examples = defaultdict(list)
    errors = []

    total_tokens = 0
    successful_tunes = 0

    for tune in filtered_tunes:
        abc_text = tune["abc"]

        try:
            parts = split_abc_tune(abc_text)
            tokens = scan_body(parts["body"])

            successful_tunes += 1

            for token in tokens:
                token_type = token["type"]
                token_counts[token_type] += 1
                total_tokens += 1

                if token_type == "UNKNOWN":
                    # capture the unrecognized notation
                    raw = token.get("value", token.get("raw", str(token)))

                    unknown_counts[raw] += 1

                    if len(unknown_examples[raw]) < 3:
                        unknown_examples[raw].append(abc_text[:200])

        except Exception as e:
            errors.append({
                "error": str(e),
                "abc_start": abc_text[:200]
            })


    print(f"Tunes successfully parsed: {successful_tunes}/{len(filtered_tunes)}")
    print(f"Tune-level errors: {len(errors)}")
    print(f"Total tokens: {total_tokens}")

    print("\n--- TOKEN COUNTS ---")
    for token_type, count in token_counts.most_common():
        print(f"{token_type}: {count}")

    print("\n--- UNKNOWN NOTATION ---")
    print(f"Unique unknown patterns: {len(unknown_counts)}")
    print(f"Total unknown occurrences: {sum(unknown_counts.values())}")

    for raw, count in unknown_counts.most_common():
        print(f"\n{repr(raw)}: {count} occurrences")
        for example in unknown_examples[raw]:
            print(f"  Example: {example}")

    print("\n--- ERRORS ---")
    for error in errors[:10]:
        print(error)

    with open("../data/final_tunes.json", "w") as f:
        json.dump(filtered_tunes, f, indent=2)

def parse_note(note):
    """
    Parse an ABC note into its individual components.

    Doesn't resolve pitch or calculate actual duration.
    """
    match = NOTE_PATTERN.fullmatch(note)

    if not match:
        raise ValueError(f"Invalid note notation: {note}")

    return {
        "accidental": match.group("accidental"),
        "pitch": match.group("pitch"),
        "octave": match.group("octave"),
        "duration": match.group("duration")
    }

def parse_chord_group(chord):
    """
    Parse the contents of an ABC simultaneous-note group.
    Each note retains its own duration and other properties.
    """
    notes = []
    i = 0

    while i < len(chord):

        # Skip whitespace between notes
        if chord[i].isspace():
            i += 1
            continue

        match = NOTE_PATTERN.match(chord, i)

        if not match:
            raise ValueError(
                f"Unrecognized notation in chord group: {chord[i:]}"
            )

        note_raw = match.group(0)
        notes.append(parse_note(note_raw))

        i = match.end()

    if not notes:
        raise ValueError("Empty chord group")

    return notes

def split_abc_tune(abc_text):
    lines = abc_text.splitlines()

    header = []
    body = []
    in_body = False

    for line in lines:
        line = line.strip()

        # ignore empty lines and comments for now
        if not line or line.startswith("%"):
            continue

        # remove inline comments
        line = line.split("%")[0].strip()

        # identify ABC fields (like M:, K:, etc.)
        field_match = re.match(r"^([A-Za-z]):(.*)$", line)

        if not in_body:
            header.append(line)

            # the first K: ends the initial header (could be another later, like for a key change)
            if field_match and field_match.group(1) == "K":
                in_body = True

        else:
            # preserve everything after the initial K:
            body.append(line)

    if not in_body:
        raise ValueError("Tune has no K: field")

    return {
        "header": header,
        "body": body
    } 

def scan_body(body_lines):
    """
    Scan ABC body lines and return a sequence of raw tokens. 
    
    Identifies notation but doesn't resolve pitches, durations, keys, or accidentals
    """
    tokens = []

    for line in body_lines:
        line = line.strip()

        # skip empty lines and comments
        if not line or line.startswith("%"):
            continue

        line = line.split("%", 1)[0]

        # standalone fields such as K, M, and P
        field_match = re.match(r"^([A-Za-z]):(.*)$", line)

        if field_match:
            tokens.append({
                "type": "FIELD",
                "field": field_match.group(1),
                "value": field_match.group(2).strip()
            })
            continue

        i = 0

        while i < len(line):
            # ignore whitespace
            if line[i].isspace():
                i += 1
                continue

            remaining = line[i:]

            # ABC line continuation, not a musical event
            if line[i] == "\\":
                i += 1
                continue

            if line[i] == '"':
                end = line.find('"', i + 1)

                if end == -1:
                    tokens.append({
                        "type": "UNKNOWN",
                        "raw": line[i:]
                    })
                    break

                tokens.append({
                    "type": "CHORD_SYMBOL",
                    "value": line[(i+1):end]
                })

                i = end + 1
                continue

            # first/second endings (e.g. [1 and [2)
            ending_match = re.match(r"\[(\d+)", remaining)

            if ending_match:
                tokens.append({
                    "type": "ENDING",
                    "number": int(ending_match.group(1))
                })
                i += len(ending_match.group(0))
                continue

            # special barline: [|
            if remaining.startswith("[|"):
                tokens.append({
                    "type": "BARLINE",
                    "value": "[|"
                })
                i += 2
                continue

            # simultaneous notes (e.g. [GB], [G2B2])
            # preserve contents for a dedicated chord parser later
            if line[i] == "[":
                end = line.find("]", i + 1)

                if end == -1:
                    tokens.append({
                        "type": "UNKNOWN",
                        "raw": line[i:]
                    })
                    break

                tokens.append({
                    "type": "CHORD",
                    "notes": parse_chord_group(line[i + 1:end]),
                    "raw": line[i + 1:end]
                })

                i = end + 1
                continue

            # tuplets e.g. (3 or (3:2:3
            tuplet_match = re.match(r"\((\d+)(?::(\d+))?(?::(\d+))?", remaining)

            if tuplet_match:
                tokens.append({
                    "type": "TUPLET",
                    "p": int(tuplet_match.group(1)),
                    "q": (
                        int(tuplet_match.group(2))
                        if tuplet_match.group(2) else None
                    ),
                    "r": (
                        int(tuplet_match.group(3))
                        if tuplet_match.group(3) else None
                    )
                })

                i += len(tuplet_match.group(0))
                continue

            # barline and repeat markers
            matched_barline = next(
                (bar for bar in BARLINES if remaining.startswith(bar)),
                None
            )

            if matched_barline:
                tokens.append({
                    "type": "BARLINE",
                    "value": matched_barline
                })
                i += len(matched_barline)
                continue

            # notes
            note_match = NOTE_PATTERN.match(remaining)

            if note_match:
                tokens.append({
                    "type": "NOTE",
                    "notes": [parse_note(note_match.group(0))],
                    "raw": note_match.group(0)
                })

                i += len(note_match.group(0))
                continue

            # rests
            if line[i] in "zZ":
                match = re.match(r"[zZ](\d+/\d+|\d+/?\d*|/+\d*)?", line[i:])

                tokens.append({
                    "type": "REST",
                    "value": line[i],
                    "duration": match.group(1)
                })

                i += len(match.group(0))
                continue

            # ties
            if line[i] == "-":
                tokens.append({"type": "TIE"})
                i += 1
                continue

            # slur markers: ignored for our initial representation
            if line[i] in "()":
                tokens.append({
                    "type": "SLUR_MARKER",
                    "value": line[i]
                })
                i += 1
                continue

            # anything not recognized is preserved for inspection
            tokens.append({
                "type": "UNKNOWN",
                "raw": line[i]
            })
            i += 1

    return tokens

def parse_duration(raw):
    if raw is None:
        return Fraction(1)

    if raw.startswith("/"):
        slashes = len(raw) - len(raw.lstrip("/"))
        suffix = raw[slashes:]
        base = int(suffix) if suffix else 1
        # e.g. "/" and "/2" both give 1/2, "//" and "//2" both give 1/4
        multiplier = 2 ** (slashes - 1) if suffix else 2 ** slashes
        return Fraction(1, base * multiplier)

    if "/" in raw:
        num_str, denom_str = raw.split("/", 1)
        num = int(num_str)
        # if nothing trails the slash (e.g. "2/") it defaults to halving by 2
        denom = int(denom_str) if denom_str else 2
        return Fraction(num, denom)

    return Fraction(int(raw))

def get_duration(raw, default_length):
    return default_length * parse_duration(raw)

def get_default_length(header):
    default_length = Fraction(1, 8)

    for line in header:
        if line.startswith("L:"):
            default_length = Fraction(line[2:])

    return default_length

def add_timing(tokens, header):
    default_length = get_default_length(header)
    current_onset = Fraction(0)

    for token in tokens:

        # handle changes to the default note length
        if token["type"] == "FIELD" and token["field"] == "L":
            default_length = Fraction(token["value"])
            continue

        # handle notes and chords
        if token["type"] in ["NOTE", "CHORD"]:
            token["onset"] = current_onset

            longest_duration = Fraction(0)

            for note in token["notes"]:
                duration = get_duration(note["duration"], default_length)
                note["duration"] = duration

                if duration > longest_duration:
                    longest_duration = duration

            # advance by the longest note in the event
            current_onset += longest_duration

        # handle rests
        elif token["type"] == "REST":
            duration = get_duration(token["duration"], default_length)
            token["duration"] = duration
            token["onset"] = current_onset

            current_onset += duration

    return tokens

def get_midi_pitch(note):
    pitch_values = {
        "C": 0,
        "D": 2,
        "E": 4,
        "F": 5,
        "G": 7,
        "A": 9,
        "B": 11
    }

    pitch = note["pitch"]
    octave = 4

    # lowercase notes are one octave higher
    if pitch.islower():
        octave = 5

    # apostrophes raise the octave
    octave += note["octave"].count("'")

    # commas lower the octave
    octave -= note["octave"].count(",")

    midi_pitch = 12 * (octave + 1) + pitch_values[pitch.upper()]

    return midi_pitch

def apply_accidental(midi_pitch, accidental):
    if accidental is None:
        return midi_pitch

    if accidental == "^":
        return midi_pitch + 1
    elif accidental == "^^":
        return midi_pitch + 2
    elif accidental == "_":
        return midi_pitch - 1
    elif accidental == "__":
        return midi_pitch - 2
    elif accidental == "=":
        return midi_pitch

    return midi_pitch

def get_key_signature(key):
    key = key.strip()

    signatures = {
        "C": {}, "Am": {},
        "G": {"F": 1}, "Em": {"F": 1},
        "D": {"F": 1, "C": 1}, "Bm": {"F": 1, "C": 1},
        "A": {"F": 1, "C": 1, "G": 1}, "F#m": {"F": 1, "C": 1, "G": 1},
        "E": {"F": 1, "C": 1, "G": 1, "D": 1},
        "B": {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1},
        "F": {"B": -1}, "Dm": {"B": -1},
        "Bb": {"B": -1, "E": -1}, "Gm": {"B": -1, "E": -1},
        "Eb": {"B": -1, "E": -1, "A": -1}, "Cm": {"B": -1, "E": -1, "A": -1},
        "Ab": {"B": -1, "E": -1, "A": -1, "D": -1},
        "Fm": {"B": -1, "E": -1, "A": -1, "D": -1},
        "Db": {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1},
        "Bbm": {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1},
    }

    return signatures.get(key, {})

def get_note_accidental(note, key_signature, measure_accidentals):
    pitch = note["pitch"].upper()
    octave = note["octave"]

    if note["accidental"] is not None:
        accidental = note["accidental"]

        if accidental == "^":
            value = 1
        elif accidental == "^^":
            value = 2
        elif accidental == "_":
            value = -1
        elif accidental == "__":
            value = -2
        else:
            value = 0

        measure_accidentals[(pitch, octave)] = value
        return value

    # check whether we already encountered an accidental for this note in the current measure
    if (pitch, octave) in measure_accidentals:
        return measure_accidentals[(pitch, octave)]

    # otherwise use the key signature
    return key_signature.get(pitch, 0)

def get_final_pitch(note, key_signature, measure_accidentals):
    midi_pitch = get_midi_pitch(note)

    accidental = get_note_accidental(
        note,
        key_signature,
        measure_accidentals
    )

    return midi_pitch + accidental

def join_ties(events):
    tied_events = []
    tie_next = False

    for event in events:
        if event["type"] == "TIE":
            tie_next = True
            continue

        if tie_next and len(tied_events) > 0:
            previous = tied_events[-1]

            if previous["type"] == "NOTE" and event["type"] == "NOTE":
                if previous["notes"][0]["pitch"] == event["notes"][0]["pitch"]:
                    previous["notes"][0]["duration"] += event["notes"][0]["duration"]
                    tie_next = False
                    continue

        tied_events.append(event)
        tie_next = False

    return tied_events

def get_tuplet_ratio(p, meter):
    if p == 2:
        return Fraction(3, 2)
    elif p == 3:
        return Fraction(2, 3)
    elif p == 4:
        return Fraction(3, 4)
    elif p == 5:
        return Fraction(2, 5) if meter in ["2/4", "3/4", "4/4"] else Fraction(3, 5)
    elif p == 6:
        return Fraction(2, 6)
    else:
        return Fraction(1)

def interpret_tokens(tokens, header):
    default_length = get_default_length(header)
    key_signature = {}

    for line in header:
        if line.startswith("K:"):
            key_signature = get_key_signature(line[2:])

    measure_accidentals = {}
    current_onset = Fraction(0)
    meter = "4/4"

    for line in header:
        if line.startswith("M:"):
            meter = line[2:]

    tuplet_remaining = 0
    tuplet_ratio = Fraction(1)

    events = []

    for token in tokens:
        token_type = token["type"]

        # handle field changes
        if token_type == "FIELD":

            if token["field"] == "L":
                default_length = Fraction(token["value"])

            elif token["field"] == "K":
                key_signature = get_key_signature(token["value"])
                measure_accidentals = {}

            continue

        # handle barlines
        if token_type == "BARLINE":
            events.append({
                "type": "BARLINE",
                "onset": current_onset,
                "value": token["value"]
            })
            measure_accidentals = {}
            continue

        # handle endings
        if token_type == "ENDING":
            events.append({
                "type": "ENDING",
                "onset": current_onset,
                "number": token["number"]
            })
            continue

        # handle ties
        if token_type == "TIE":
            events.append({"type": "TIE"})
            continue

        # handle tuplets
        if token_type == "TUPLET":
            p = token["p"]
            q = token["q"]

            if q is None:
                tuplet_ratio = get_tuplet_ratio(p, meter)
            else:
                tuplet_ratio = Fraction(q, p)

            tuplet_remaining = token["r"] if token["r"] is not None else p
            continue

        # handle notes and chords
        if token_type in ["NOTE", "CHORD"]:
            event = {
                "type": token_type,
                "onset": current_onset,
                "notes": []
            }

            longest_duration = Fraction(0)

            for note in token["notes"]:
                pitch = get_final_pitch(
                    note,
                    key_signature,
                    measure_accidentals
                )

                duration = get_duration(
                    note["duration"],
                    default_length
                )

                if tuplet_remaining > 0:
                    duration *= tuplet_ratio

                event["notes"].append({
                    "pitch": pitch,
                    "duration": duration
                })

                if duration > longest_duration:
                    longest_duration = duration

            current_onset += longest_duration
            if tuplet_remaining > 0:
                tuplet_remaining -= 1

                if tuplet_remaining == 0:
                    tuplet_ratio = Fraction(1)
            events.append(event)

            continue

        # handle rests
        if token_type == "REST":
            duration = get_duration(
                token["duration"],
                default_length
            )

            events.append({
                "type": "REST",
                "onset": current_onset,
                "duration": duration
            })

            current_onset += duration

    return events

def create_midi(events, filename, tempo=120):
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)

    # Acoustic Grand Piano
    instrument = pretty_midi.Instrument(program=0)

    # Convert whole-note durations to seconds
    seconds_per_whole_note = 240 / tempo

    for event in events:

        if event["type"] in ["NOTE", "CHORD"]:

            onset = float(event["onset"]) * seconds_per_whole_note

            for note in event["notes"]:
                pitch = note["pitch"]

                duration = float(note["duration"]) * seconds_per_whole_note

                midi_note = pretty_midi.Note(
                    velocity=100,
                    pitch=pitch,
                    start=onset,
                    end=onset + duration
                )

                instrument.notes.append(midi_note)

    midi.instruments.append(instrument)
    midi.write(filename)

if __name__ == "__main__":
    with open("../data/final_tunes.json", "r") as f:
        final_tunes = json.load(f)

    # tune = filtered_tunes[8]

    # parts = split_abc_tune(tune["abc"])
    # tokens = scan_body(parts["body"])

    # events = interpret_tokens(tokens, parts["header"])

    # print("TUNE:")
    # for token in tokens:
    #     print(token)

    # print("\nINTERPRETATION")
    # for event in events[:20]:
    #     print(event)

    all_events = []
    errors = []

    for i, tune in enumerate(final_tunes):
        try:
            parts = split_abc_tune(tune["abc"])
            tokens = scan_body(parts["body"])

            events = interpret_tokens(tokens, parts["header"])
            events = join_ties(events)

            all_events.append(events)

        except Exception as e:
            errors.append({
                "index": i,
                "source_file": tune["source_file"],
                "error": str(e)
            })

    create_midi(all_events[0], "test_tune.mid")

    # event_counts = {}

    # for events in all_events:
    #     for event in events:
    #         event_type = event["type"]
    #         event_counts[event_type] = event_counts.get(event_type, 0) + 1

    # print(event_counts)

    # pitches = []

    # for events in all_events:
    #     for event in events:
    #         if event["type"] in ["NOTE", "CHORD"]:
    #             for note in event["notes"]:
    #                 pitches.append(note["pitch"])

    # print("Lowest MIDI pitch:", min(pitches))
    # print("Highest MIDI pitch:", max(pitches))
    # print("Unique pitches:", len(set(pitches)))

    # durations = []

    # for events in all_events:
    #     for event in events:
    #         if event["type"] in ["NOTE", "CHORD"]:
    #             for note in event["notes"]:
    #                 durations.append(note["duration"])

    #         elif event["type"] == "REST":
    #             durations.append(event["duration"])

    # print("Shortest duration:", min(durations))
    # print("Longest duration:", max(durations))
    # print("Unique durations:", len(set(durations)))

    # keys = {}

    # for tune in final_tunes:
    #     parts = split_abc_tune(tune["abc"])

    #     for line in parts["header"]:
    #         if line.startswith("K:"):
    #             key = line[2:].strip()
    #             keys[key] = keys.get(key, 0) + 1

    # print(keys)

    # print("\nUnsupported keys:")

    # for key in keys:
    #     if key not in [
    #         "C", "Am", "G", "Em", "D", "Bm", "A", "F#m",
    #         "E", "B", "F", "Dm", "Bb", "Gm", "Eb", "Cm",
    #         "Ab", "Fm", "Db", "Bbm"
    #     ]:
    #         print("Check this key:", key)
    
