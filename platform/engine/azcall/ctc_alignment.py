from __future__ import annotations


def forced_align_log_probs(log_probs, targets, *, blank: int = 0):
    """Viterbi-align one CTC target sequence to frame log probabilities.

    This small, dependency-free implementation mirrors the subset of
    ``torchaudio.functional.forced_align`` used by AzCall's research scorer.
    Inputs have shapes ``[1, frames, classes]`` and ``[1, targets]``; outputs
    contain the chosen label and its acoustic log probability for every frame.
    """
    import torch

    if log_probs.ndim != 3 or log_probs.shape[0] != 1:
        raise ValueError("log_probs must have shape [1, frames, classes]")
    if targets.ndim != 2 or targets.shape[0] != 1:
        raise ValueError("targets must have shape [1, target_length]")
    if not 0 <= blank < log_probs.shape[2]:
        raise ValueError("blank token is outside the class dimension")

    emissions = log_probs[0].detach().float().cpu()
    target = targets[0].detach().long().cpu()
    frame_count = int(emissions.shape[0])
    target_count = int(target.numel())
    if frame_count <= 0 or target_count <= 0:
        raise ValueError("CTC alignment requires non-empty frames and targets")
    if bool(torch.any(target == blank)):
        raise ValueError("CTC targets cannot contain the blank token")

    state_count = target_count * 2 + 1
    labels = torch.full((state_count,), blank, dtype=torch.long)
    labels[1::2] = target
    negative_infinity = torch.tensor(float("-inf"), dtype=emissions.dtype)
    previous = torch.full((state_count,), negative_infinity, dtype=emissions.dtype)
    previous[0] = emissions[0, blank]
    previous[1] = emissions[0, target[0]]
    backpointers = torch.zeros((frame_count, state_count), dtype=torch.int8)

    for frame in range(1, frame_count):
        current = torch.full_like(previous, negative_infinity)
        for state in range(state_count):
            choices = [(previous[state], 0)]
            if state >= 1:
                choices.append((previous[state - 1], 1))
            if (
                state >= 2
                and state % 2 == 1
                and labels[state] != labels[state - 2]
            ):
                choices.append((previous[state - 2], 2))
            best_score, transition = max(choices, key=lambda row: float(row[0]))
            current[state] = best_score + emissions[frame, labels[state]]
            backpointers[frame, state] = transition
        previous = current

    final_candidates = [(previous[state_count - 1], state_count - 1)]
    if state_count > 1:
        final_candidates.append((previous[state_count - 2], state_count - 2))
    final_score, state = max(final_candidates, key=lambda row: float(row[0]))
    if not bool(torch.isfinite(final_score)):
        raise ValueError("No valid CTC alignment path exists")

    states = [state]
    for frame in range(frame_count - 1, 0, -1):
        state -= int(backpointers[frame, state].item())
        states.append(state)
    states.reverse()
    state_tensor = torch.tensor(states, dtype=torch.long)
    aligned = labels[state_tensor]
    frame_indexes = torch.arange(frame_count)
    scores = emissions[frame_indexes, aligned]
    return aligned.unsqueeze(0), scores.unsqueeze(0)
