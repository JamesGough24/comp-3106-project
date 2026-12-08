import re
from fractions import Fraction

"""
ABC parser: turns the text of one ABC-notation tune into a list of timed events.

Pipeline (one function per stage):
    split_abc_tune      text -> header lines + body lines (the header ends at the K: line)
    scan_body           body -> tokens (NOTE, CHORD, REST, BARLINE, ENDING, TIE, TUPLET, ...)
    interpret_tokens    tokens -> events (adds MIDI pitch, duration and onset time)
    join_ties           events -> events (merges tied notes into one longer note)

Outputted events are NOTE, CHORD, REST, BARLINE and ENDING. Each carries an exact onset, and
durations are Fractions of a whole note, so bar lengths can be checked exactly.
Ties and tuplets are resolved into durations (so no need for separate event). Slurs, quoted
chord symbols, ornaments, grace notes and mid-tune meter changes are ignored.
"""

# a note is made up of: optional accidental + pitch letter + octave marks + duration
NOTE_PATTERN = re.compile(
    r"(?P<accidental>\^\^|__|\^|_|=)?"
    r"(?P<pitch>[A-Ga-g])"
    r"(?P<octave>[,']*)"
    r"(?P<duration>\d+/\d+|\d+/?\d*|/+\d*)?"
)

# ABC barline variants
BARLINES = ("::", "|:", ":|:", ":|", "||", "|]", "[|", "|")

def extract_tunes(abc_text):
    # parse individual tunes into a list by splitting on 'X:' at top of the header line
    parts = re.split(r"(?m)(?=^X\s*:)", abc_text)
    tunes = [part.strip() for part in parts if re.match(r"^X\s*:", part.strip())]
    return tunes

def parse_note(note):
    # apply the note pattern regex to extract what it's made of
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
    # parse simultaneous notes inside an ABC chord bracket, e.g. '[CEG]'
    notes = []
    i = 0
    while i < len(chord):
        if chord[i].isspace():
            i += 1
            continue
        # match starting at index i
        match = NOTE_PATTERN.match(chord, i)
        if not match:
            raise ValueError(f"Unrecognized notation in chord group: {chord[i:]}")
        note_raw = match.group(0)
        notes.append(parse_note(note_raw))
        i = match.end()
    if not notes:
        raise ValueError("Empty chord group")
    return notes

def split_abc_tune(abc_text):
    # split a single ABC tune into header lines and body lines at the 'K:' field
    lines = abc_text.splitlines()
    header = []
    body = []
    in_body = False

    for line in lines:
        line = line.strip()
        # skip empty lines and full line comments
        if not line or line.startswith("%"):
            continue
        # strip inline comments
        line = line.split("%")[0].strip()
        field_match = re.match(r"^([A-Za-z]):(.*)$", line)

        if not in_body:
            header.append(line)
            # the 'K:' field is final part of the header
            if field_match and field_match.group(1) == "K":
                in_body = True
        else:
            body.append(line)

    if not in_body:
        raise ValueError("Tune has no K: field")

    return {"header": header, "body": body}

def scan_body(body_lines):
    # convert ABC body lines into a flat list of structured musical tokens
    tokens = []

    for line in body_lines:
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        line = line.split("%", 1)[0]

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
            if line[i].isspace():
                i += 1
                continue

            remaining = line[i:]

            # backslashes like this just join lines in ABC
            if line[i] == "\\":
                i += 1
                continue

            # quoted text in ABC denote chord symbols, e.g. "Am"
            if line[i] == '"':
                end = line.find('"', i + 1)
                if end == -1:
                    tokens.append({"type": "UNKNOWN", "raw": line[i:]})
                    break
                tokens.append({"type": "CHORD_SYMBOL", "value": line[(i+1):end]})
                i = end + 1
                continue

            # check numbered repeat endings like '[1' and '[2' before '[' chord brackets
            ending_match = re.match(r"\[(\d+)", remaining)
            if ending_match:
                tokens.append({"type": "ENDING", "number": int(ending_match.group(1))})
                i += len(ending_match.group(0))
                continue

            # check thick line barline '[|' before handling '[' chord brackets
            if remaining.startswith("[|"):
                tokens.append({"type": "BARLINE", "value": "[|"})
                i += 2
                continue

            # string of notes to represent simultaneous chord
            if line[i] == "[":
                end = line.find("]", i + 1)
                if end == -1:
                    tokens.append({"type": "UNKNOWN", "raw": line[i:]})
                    break
                tokens.append({
                    "type": "CHORD",
                    "notes": parse_chord_group(line[i + 1:end]),
                    "raw": line[i + 1:end]
                })
                i = end + 1
                continue

            # tuplets like '(3' or '(3:2:2' which means 3 notes in the time of 2 over 2
            tuplet_match = re.match(r"\((\d+)(?::(\d+))?(?::(\d+))?", remaining)
            if tuplet_match:
                tokens.append({
                    "type": "TUPLET",
                    "p": int(tuplet_match.group(1)), # p = how many tuplet notes are played
                    "q": int(tuplet_match.group(2)) if tuplet_match.group(2) else None, # q = how many normal notes' worth time those p notes take up
                    "r": int(tuplet_match.group(3)) if tuplet_match.group(3) else None # r = how many notes/events this tuplet rule applies to
                })
                i += len(tuplet_match.group(0))
                continue

            # match longest (most specific) barline first
            matched_barline = next((bar for bar in BARLINES if remaining.startswith(bar)), None)
            if matched_barline:
                tokens.append({"type": "BARLINE", "value": matched_barline})
                i += len(matched_barline)
                continue

            # single note token (wrapped in "notes" list so consistent with chord token representation)
            note_match = NOTE_PATTERN.match(remaining)
            if note_match:
                tokens.append({
                    "type": "NOTE",
                    "notes": [parse_note(note_match.group(0))],
                    "raw": note_match.group(0)
                })
                i += len(note_match.group(0))
                continue

            # lowercase 'z' is a normal rest, uppercase 'Z' is a multi-measure rest
            if line[i] in "zZ":
                match = re.match(r"[zZ](\d+/\d+|\d+/?\d*|/+\d*)?", line[i:])
                tokens.append({"type": "REST", "value": line[i], "duration": match.group(1)})
                i += len(match.group(0))
                continue

            if line[i] == "-":
                tokens.append({"type": "TIE"})
                i += 1
                continue

            # parantheses (when not part of tuplet) are boundaries of a slur
            if line[i] in "()":
                tokens.append({"type": "SLUR_MARKER", "value": line[i]})
                i += 1
                continue

            # otherwise, the character is unknown
            tokens.append({"type": "UNKNOWN", "raw": line[i]})
            i += 1

    return tokens

def parse_duration(raw):
    # convert duration suffix (e.g. '2', '/2', '//') into exact Fraction
    if raw is None:
        return Fraction(1)
    # leading-slash forms such as '/', '//', '/2', and '//2'
    if raw.startswith("/"):
        slashes = len(raw) - len(raw.lstrip("/"))
        suffix = raw[slashes:]
        base = int(suffix) if suffix else 1
        # e.g. '/' and '/2' both give 1/2, '//' and '//2' both give 1/4
        multiplier = 2 ** (slashes - 1) if suffix else 2 ** slashes
        return Fraction(1, base * multiplier)
    # fractional or trailing-slash forms like '3/2' and '2/'
    if "/" in raw:
        num_str, denom_str = raw.split("/", 1)
        num = int(num_str)
        # if nothing trails the slash (e.g. '2/') it defaults to halving by 2
        denom = int(denom_str) if denom_str else 2
        return Fraction(num, denom)
    return Fraction(int(raw))

def get_duration(raw, default_length):
    # adjust the raw note/rest duration according to the default note length of the piece
    return default_length * parse_duration(raw)

def get_default_length(header):
    # get default length from 'L:' field in the header
    default_length = Fraction(1, 8)
    for line in header:
        if line.startswith("L:"):
            default_length = Fraction(line[2:])
    return default_length

def get_midi_pitch(note):
    # calculate the MIDI value for a note's pitch
    pitch_values = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    pitch = note["pitch"]
    octave = 5 if pitch.islower() else 4
    octave += note["octave"].count("'")
    octave -= note["octave"].count(",")
    return 12 * (octave + 1) + pitch_values[pitch.upper()]

def get_key_signature(key):
    # circle of fifths lookup, maps key names to dictionaries of pitch offsets (major/minor pairs share same key signature)
    key = key.strip()
    # 1 for sharp, -1 for flat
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
    # return semitone offset for a note
    pitch = note["pitch"].upper()
    octave = note["octave"]
    # explicit accidental on the note overrides everything and updates the bar state
    if note["accidental"] is not None:
        accidental = note["accidental"]
        value = {"^": 1, "^^": 2, "_": -1, "__": -2}.get(accidental, 0)
        measure_accidentals[(pitch, octave)] = value
        return value
    # otherwise, inherit an accidental already applied in the bar
    if (pitch, octave) in measure_accidentals:
        return measure_accidentals[(pitch, octave)]
    # otherwise, fall back to the tune's key signature
    return key_signature.get(pitch, 0)

def get_final_pitch(note, key_signature, measure_accidentals):
    # return final pitch of note
    midi_pitch = get_midi_pitch(note)
    accidental = get_note_accidental(note, key_signature, measure_accidentals)
    return midi_pitch + accidental

def join_ties(events):
    # merge consecutive tied NOTE events by adding their durations together
    tied_events = []
    tie_next = False
    for event in events:
        # mark that the following note should attach to the previous note (this one)
        if event["type"] == "TIE":
            tie_next = True
            continue
        if tie_next and len(tied_events) > 0:
            previous = tied_events[-1]
            if previous["type"] == "NOTE" and event["type"] == "NOTE":
                # combine durations when tied notes share the same pitch
                if previous["notes"][0]["pitch"] == event["notes"][0]["pitch"]:
                    previous["notes"][0]["duration"] += event["notes"][0]["duration"]
                    tie_next = False
                    continue
        tied_events.append(event)
        tie_next = False
    return tied_events

def get_tuplet_ratio(p, meter):
    # return the duration multiplier for a tuplet of p notes based on meter (time signature of the piece)
    # i.e. handling the case where we want to play 3 equal notes in the duration that would normally fit 2 notes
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
    # convert raw ABC tokens into timed musical events with onsets and duratiosn
    default_length = get_default_length(header)

    # extract initial key signature and time signature (meter) from the header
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

    # how many note/chord events remain and their time scale
    tuplet_remaining = 0
    tuplet_ratio = Fraction(1)
    events = []

    for token in tokens:
        token_type = token["type"]

        # mid-tune field changes (e.g. new unit length 'L:' or key 'K:')
        if token_type == "FIELD":
            if token["field"] == "L":
                default_length = Fraction(token["value"])
            elif token["field"] == "K":
                key_signature = get_key_signature(token["value"])
                measure_accidentals = {}
            continue

        # barlines mark boundaries for the measure and clear measure-scoped accidentals
        if token_type == "BARLINE":
            events.append({
                "type": "BARLINE",
                "onset": current_onset,
                "value": token["value"]
            })
            measure_accidentals = {}
            continue

        # first/second endings anchored at the current musical onset
        if token_type == "ENDING":
            events.append({
                "type": "ENDING",
                "onset": current_onset,
                "number": token["number"]
            })
            continue

        # pass tie markers through for a tie-joining pass
        if token_type == "TIE":
            events.append({"type": "TIE"})
            continue

        # configure tuplet scaling for upcoming r (or p) events
        if token_type == "TUPLET":
            p = token["p"]
            q = token["q"]
            if q is None:
                tuplet_ratio = get_tuplet_ratio(p, meter)
            else:
                tuplet_ratio = Fraction(q, p)
            tuplet_remaining = token["r"] if token["r"] is not None else p
            continue

        # both single notes and chords share same event structure
        if token_type in ["NOTE", "CHORD"]:
            event = {"type": token_type, "onset": current_onset, "notes": []}
            longest_duration = Fraction(0)
            for note in token["notes"]:
                pitch = get_final_pitch(note, key_signature, measure_accidentals)
                duration = get_duration(note["duration"], default_length)
                if tuplet_remaining > 0:
                    duration *= tuplet_ratio
                event["notes"].append({"pitch": pitch, "duration": duration})
                if duration > longest_duration:
                    longest_duration = duration

            # advance time by the longest term in the note/chord
            current_onset += longest_duration

            # decrement tuplet counter once per note/chord event
            if tuplet_remaining > 0:
                tuplet_remaining -= 1
                if tuplet_remaining == 0:
                    tuplet_ratio = Fraction(1)
            events.append(event)
            continue

        # rests advance musical time without sounding a pitch
        if token_type == "REST":
            duration = get_duration(token["duration"], default_length)
            events.append({"type": "REST", "onset": current_onset, "duration": duration})
            current_onset += duration

    return events