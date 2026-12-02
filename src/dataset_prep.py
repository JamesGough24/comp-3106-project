import random
import torch
from tokenizer import encode_tune

def split_tunes(all_events, train_ratio=0.8, val_ratio=0.1):
    indices = list(range(len(all_events)))
    random.seed(42)
    random.shuffle(indices)

    train_end = int(len(indices) * train_ratio)
    val_end = int(len(indices) * (train_ratio + val_ratio))

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    train_tunes = [all_events[i] for i in train_indices]
    val_tunes = [all_events[i] for i in val_indices]
    test_tunes = [all_events[i] for i in test_indices]

    return train_tunes, val_tunes, test_tunes


def prepare_sequences(tunes, token_to_id, block_size=512):
    sequences = []

    for events in tunes:
        # encode each event separately
        event_tokens = []

        for event in events:
            if event["type"] == "NOTE":
                note = event["notes"][0]
                tokens = [
                    token_to_id["NOTE"],
                    token_to_id[f"PITCH_{note['pitch']}"],
                    token_to_id[f"DUR_{note['duration']}"]
                ]

            elif event["type"] == "CHORD":
                tokens = [token_to_id["CHORD_START"]]

                for note in event["notes"]:
                    tokens.append(token_to_id[f"PITCH_{note['pitch']}"])

                tokens.append(token_to_id["CHORD_END"])
                tokens.append(token_to_id[f"DUR_{event['notes'][0]['duration']}"])

            elif event["type"] == "REST":
                tokens = [
                    token_to_id["REST"],
                    token_to_id[f"DUR_{event['duration']}"]
                ]

            event_tokens.append(tokens)

        # include BOS and EOS
        curr_chunk = [token_to_id["BOS"]]

        for tokens in event_tokens:
            # reserve one position for EOS
            if len(curr_chunk) + len(tokens) + 1 > block_size:
                curr_chunk.append(token_to_id["EOS"])
                sequences.append(curr_chunk)

                curr_chunk = [token_to_id["BOS"]]

            curr_chunk.extend(tokens)

        curr_chunk.append(token_to_id["EOS"])
        sequences.append(curr_chunk)

    return sequences


def pad_sequences(sequences, token_to_id, block_size=512):
    padded = []
    masks = []

    pad_id = token_to_id["PAD"]

    for sequence in sequences:
        padding_length = block_size - len(sequence)

        padded_sequence = sequence + [pad_id] * padding_length
        attention_mask = [1] * len(sequence) + [0] * padding_length

        padded.append(padded_sequence)
        masks.append(attention_mask)

    return (
        torch.tensor(padded, dtype=torch.long),
        torch.tensor(masks, dtype=torch.long)
    )

def create_inputs_targets(data, pad_id):
    X = data[:, :-1]
    Y = data[:, 1:]

    # ignore padding positions in the target (PyTorch cross-entropy loss ignores targets with value of -100)
    Y[Y == pad_id] = -100

    return X, Y