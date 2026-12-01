import re
from pathlib import Path
from collections import Counter, defaultdict
import json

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
        

if __name__ == "__main__":
    create_final_dataset("../data/ABC_cleaned")