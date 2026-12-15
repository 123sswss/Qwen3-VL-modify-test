"""Stage one loss for PathVQA V1. The model input and learned P20 stay intact."""

import torch
import torch.nn.functional as F


ANSWER_WEIGHT = 0.9
STOP_WEIGHT = 0.1
PREFIX_SIZE = 20


def answer_labels(labels, newline_id, end_id):
    """Check the unpadded native target (newline, answer, im_end, newline)."""
    indices = labels.ne(-100).nonzero(as_tuple=True)[0]
    if labels.ndim != 1 or indices.numel() < 4:
        raise ValueError("Expected a nonempty answer and three template tokens")
    start = int(indices[0])
    if (indices.numel() != labels.numel() - start
            or labels[start].item() != newline_id or labels[-1].item() != newline_id
            or labels[-2].item() != end_id or labels[start + 1:-2].eq(end_id).any()):
        raise ValueError("Unexpected PathVQA assistant target boundaries")
    result = labels.clone()
    result[start] = result[-1] = -100
    return result


def answer_forward(model, batch):
    """Compute the same per-example loss for preflight and Trainer."""
    inputs = dict(batch)
    labels = inputs.pop("labels")
    output = model(**inputs)
    logits = output.logits
    if logits.shape[:2] != (labels.size(0), labels.size(1) + PREFIX_SIZE):
        raise ValueError("Expected full V1 logits including the 20 prefix positions")
    labels = labels.to(logits.device)
    active = labels.ne(-100)
    rows, cols = active.nonzero(as_tuple=True)
    # Logit t-1 predicts token t. Gather only answer and stop positions before FP32 CE.
    selected = logits[rows, cols + PREFIX_SIZE - 1]
    ce = F.cross_entropy(selected.float(), labels[rows, cols], reduction="none")
    # The last active label in each row is the single verified im_end.
    counts = active.sum(dim=1)
    stop = counts.cumsum(dim=0) - 1
    stop_loss = ce[stop].mean()
    body = ce.index_fill(0, stop, 0.0)
    answer_loss = (body / (counts[rows] - 1)).sum() / labels.size(0)
    loss = ANSWER_WEIGHT * answer_loss + STOP_WEIGHT * stop_loss
    return loss, output, answer_loss.detach(), stop_loss.detach()
