from fractions import Fraction
import json
from abc_parser import split_abc_tune, scan_body, interpret_tokens, join_ties

def build_vocabulary(all_events):
    # collect all pitches and durations from dataset
    pitches = set()
    durations = set()

    for events in all_events:
        for event in events:
            if event["type"] in ["NOTE", "CHORD"]:
                for note in event["notes"]:
                    pitches.add(note["pitch"])
                    durations.add(note["duration"])

            elif event["type"] == "REST":
                durations.add(event["duration"])

    # create special tokens
    vocab = ["PAD", "BOS", "EOS", "NOTE", "CHORD_START", "CHORD_END", "REST"]

    # add pitch tokens
    for pitch in sorted(pitches):
        vocab.append(f"PITCH_{pitch}")

    # add duration tokens
    for duration in sorted(durations):
        vocab.append(f"DUR_{duration}")

    # create mappings in both directions
    token_to_id = {token: i for i, token in enumerate(vocab)}
    id_to_token = {i: token for token, i in token_to_id.items()}

    return token_to_id, id_to_token

def encode_tune(events, token_to_id):
    tokens = [token_to_id["BOS"]]

    for event in events:
        if event["type"] == "NOTE":
            tokens.append(token_to_id["NOTE"])

            note = event["notes"][0]
            tokens.append(token_to_id[f"PITCH_{note['pitch']}"])
            tokens.append(token_to_id[f"DUR_{note['duration']}"])
        
        elif event["type"] == "CHORD":
            tokens.append(token_to_id["CHORD_START"])

            for note in event["notes"]:
                tokens.append(token_to_id[f"PITCH_{note['pitch']}"])

            tokens.append(token_to_id["CHORD_END"])
            tokens.append(token_to_id[f"DUR_{event['notes'][0]['duration']}"])

        elif event["type"] == "REST":
            tokens.append(token_to_id["REST"])
            tokens.append(token_to_id[f"DUR_{event['duration']}"])
    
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

            i += 1  # Skip CHORD_END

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

    original = all_events[0]

    encoded = encode_tune(original, token_to_id)
    decoded = decode_tune(encoded, id_to_token)

    print("Original events:", len(original))
    print("Encoded tokens:", len(encoded))
    print("Decoded events:", len(decoded))

    print("First original event:", original[0])
    print("First decoded event:", decoded[0])

    assert len(original) == len(decoded)

    for original_event, decoded_event in zip(original, decoded):
        assert original_event["type"] == decoded_event["type"]
        assert original_event["onset"] == decoded_event["onset"]

        if original_event["type"] in ["NOTE", "CHORD"]:
            assert original_event["notes"] == decoded_event["notes"]

        elif original_event["type"] == "REST":
            assert original_event["duration"] == decoded_event["duration"]

    print("Round-trip test passed")