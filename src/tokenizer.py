from fractions import Fraction
import json
from abc_parser import split_abc_tune, scan_body, interpret_tokens, join_ties
 
BARLINE_NAMES = {
    "|": "SINGLE",
    "||": "DOUBLE",
    "|]": "FINAL",
    "[|": "OPEN",
    "|:": "REPEAT_START",
    ":|": "REPEAT_END",
    "::": "REPEAT_BOTH",
    ":|:": "REPEAT_END_START",
}
BARLINE_VALUES_BY_NAME = {name: value for value, name in BARLINE_NAMES.items()}
 
 
def build_vocabulary(all_events):
    # collect all pitches and durations from dataset
    pitches = set()
    durations = set()
    endings = set()
 
    for events in all_events:
        for event in events:
            if event["type"] in ["NOTE", "CHORD"]:
                for note in event["notes"]:
                    pitches.add(note["pitch"])
                    durations.add(note["duration"])
 
            elif event["type"] == "REST":
                durations.add(event["duration"])
 
            elif event["type"] == "ENDING":
                endings.add(event["number"])
 
    # create special tokens
    vocab = ["PAD", "BOS", "EOS", "NOTE", "CHORD_START", "CHORD_END", "REST"]
 
    # bar line tokens
    for name in BARLINE_NAMES.values():
        vocab.append(f"BAR_{name}")
 
    # add pitch tokens
    for pitch in sorted(pitches):
        vocab.append(f"PITCH_{pitch}")
 
    # add duration tokens
    for duration in sorted(durations):
        vocab.append(f"DUR_{duration}")
 
    # ending tokens
    for ending in sorted(endings):
        vocab.append(f"ENDING_{ending}")
 
    # create mappings in both directions
    token_to_id = {token: i for i, token in enumerate(vocab)}
    id_to_token = {i: token for token, i in token_to_id.items()}
 
    return token_to_id, id_to_token
 
 
def event_to_tokens(event, token_to_id):
    """
    Turn a single event into its token-id sequence.
    """
    event_type = event["type"]
 
    if event_type == "NOTE":
        note = event["notes"][0]
        return [
            token_to_id["NOTE"],
            token_to_id[f"PITCH_{note['pitch']}"],
            token_to_id[f"DUR_{note['duration']}"],
        ]
 
    elif event_type == "CHORD":
        tokens = [token_to_id["CHORD_START"]]
        for note in event["notes"]:
            tokens.append(token_to_id[f"PITCH_{note['pitch']}"])
        tokens.append(token_to_id["CHORD_END"])
        tokens.append(token_to_id[f"DUR_{event['notes'][0]['duration']}"])
        return tokens
 
    elif event_type == "REST":
        return [
            token_to_id["REST"],
            token_to_id[f"DUR_{event['duration']}"],
        ]
 
    elif event_type == "BARLINE": 
        name = BARLINE_NAMES[event["value"]]
        return [token_to_id[f"BAR_{name}"]]
 
    elif event_type == "ENDING": 
        return [token_to_id[f"ENDING_{event['number']}"]]
 
    else:
        raise ValueError(f"Unexpected event type: {event_type}")
 
 
def encode_tune(events, token_to_id):
    tokens = [token_to_id["BOS"]]
 
    for event in events:
        tokens.extend(event_to_tokens(event, token_to_id))
 
    tokens.append(token_to_id["EOS"])
 
    return tokens
 
 
def decode_tune(token_ids, id_to_token):
    events = []
    i = 0
    current_onset = Fraction(0)
 
    while i < len(token_ids):
        token = id_to_token[token_ids[i]]
 
        if token == "BOS" or token == "EOS" or token == "PAD":
            i += 1
            continue
 
        elif token == "NOTE":
            pitch = int(id_to_token[token_ids[i + 1]].replace("PITCH_", ""))
            duration = Fraction(id_to_token[token_ids[i + 2]].replace("DUR_", ""))
 
            events.append({
                "type": "NOTE",
                "onset": current_onset,
                "notes": [{"pitch": pitch, "duration": duration}]
            })
 
            current_onset += duration
            i += 3
 
        elif token == "CHORD_START":
            i += 1
            pitches = []
 
            while id_to_token[token_ids[i]] != "CHORD_END":
                pitch = int(id_to_token[token_ids[i]].replace("PITCH_", ""))
                pitches.append(pitch)
                i += 1
 
            i += 1  # skip CHORD_END
 
            duration = Fraction(id_to_token[token_ids[i]].replace("DUR_", ""))
 
            notes = [
                {"pitch": pitch, "duration": duration}
                for pitch in pitches
            ]
 
            events.append({
                "type": "CHORD",
                "onset": current_onset,
                "notes": notes
            })
 
            current_onset += duration
            i += 1
 
        elif token == "REST":
            duration = Fraction(id_to_token[token_ids[i + 1]].replace("DUR_", ""))
 
            events.append({
                "type": "REST",
                "onset": current_onset,
                "duration": duration
            })
 
            current_onset += duration
            i += 2
 
        elif token.startswith("BAR_"):
            name = token[len("BAR_"):]
            value = BARLINE_VALUES_BY_NAME[name]
 
            events.append({
                "type": "BARLINE",
                "onset": current_onset,
                "value": value
            })
            # bar lines are instantaneous markers so don't advance current_onset
            i += 1
 
        elif token.startswith("ENDING_"):  # NEW
            number = int(token[len("ENDING_"):])
 
            events.append({
                "type": "ENDING",
                "onset": current_onset,
                "number": number
            })
            # endings are instantaneous markers so don't advance current_onset
            i += 1
 
        else:
            raise ValueError(f"Unexpected token: {token}")
 
    return events

if __name__ == "__main__":
    with open("../data/final_tunes.json", "r") as f:
        final_tunes = json.load(f)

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

    token_to_id, id_to_token = build_vocabulary(all_events)

    passed = 0
    failed = []

    for i, events in enumerate(all_events):
        try:
            encoded = encode_tune(events, token_to_id)
            decoded = decode_tune(encoded, id_to_token)

            assert len(events) == len(decoded)

            for original, reconstructed in zip(events, decoded):
                assert original["type"] == reconstructed["type"]
                assert original["onset"] == reconstructed["onset"]

                if original["type"] in ["NOTE", "CHORD"]:
                    assert original["notes"] == reconstructed["notes"]

                elif original["type"] == "REST":
                    assert original["duration"] == reconstructed["duration"]

                elif original["type"] == "BARLINE":  # NEW
                    assert original["value"] == reconstructed["value"]

                elif original["type"] == "ENDING":  # NEW
                    assert original["number"] == reconstructed["number"]

            passed += 1

        except Exception as e:
            failed.append((i, str(e)))

    print("Passed:", passed)
    print("Failed:", len(failed))
    print("Errors:", failed[:10])