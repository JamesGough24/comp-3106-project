import random
import torch
from tokenizer import event_to_tokens

"""
Dataset preparation: move from tune events to training tensors.

split_tunes             tunes -> train / val / test (80/10/10 by TUNE, so every script gets the same test set)
prepare_sequences       tunes -> token-id chunks of at most block_size tokens, each BOS ... EOS (never cut inside an event)
pad_sequences           chunks -> one tensor, padded on the right with PAD
create_inputs_targets   tensor -> (X, Y): the model reads X and predicts Y, the same sequence shifted by one (and padding is ignored in Y)
"""

def split_tunes(all_events, train_ratio=0.8, val_ratio=0.1):
    # using the specified train/val/test ratio (default 80/10/10)
    indices = list(range(len(all_events)))
    random.seed(42)
    random.shuffle(indices)

    # training data is split by TUNES (not chunks, so no leakage occurs from chunks of the same tune landing in both training and testing)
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
    # split each tune into at most 512 tokens (if spills over, creates new chunk)
    sequences = []

    for events in tunes:
        # encode each event separately
        event_tokens = [event_to_tokens(event, token_to_id) for event in events]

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
    # backfill chunks with 'PAD' tokens until they are exactly 512 tokens long (so they stack into one tensor)
    padded = []

    pad_id = token_to_id["PAD"]

    for sequence in sequences:
        padding_length = block_size - len(sequence)

        padded_sequence = sequence + [pad_id] * padding_length
        attention_mask = [1] * len(sequence) + [0] * padding_length

        padded.append(padded_sequence)

    # torch.long so that it's an integer tensor (64-bit), which is necessary for looking up the integer token ids
    return (
        torch.tensor(padded, dtype=torch.long)
    )

def create_inputs_targets(data, pad_id):
    # create vectors such that the model reads the token in X (token i) and predicts the token in Y (token i+1)
    X = data[:, :-1]
    # use .clone() on Y so it doesn't view the same memory as X, thus overwriting X with -100 below
    Y = data[:, 1:].clone()

    # ignore padding positions in the target (PyTorch cross-entropy ignores targets equal to -100)
    Y[Y == pad_id] = -100

    return X, Y