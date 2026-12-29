"""Stage one loss for PathVQA with a learned text prefix."""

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


def answer_forward(model, batch, *, s4=None):
    """Compute the same per-example loss for preflight and Trainer."""
    inputs = dict(batch)
    labels = inputs.pop("labels")
    open_mask = inputs.pop("s4_open", None)
    output = model(**inputs)
    logits = output.logits
    prefix = getattr(getattr(model, "module", model), "prefix_tokens", PREFIX_SIZE)
    if logits.shape[:2] != (labels.size(0), labels.size(1) + prefix):
        raise ValueError(f"Expected full V1 logits including the {prefix} prefix positions")
    labels = labels.to(logits.device)
    active = labels.ne(-100)
    rows, cols = active.nonzero(as_tuple=True)
    # Logit t-1 predicts token t. Gather only answer and stop positions before FP32 CE.
    selected = logits[rows, cols + prefix - 1]
    ce = F.cross_entropy(selected.float(), labels[rows, cols], reduction="none")
    # The last active label in each row is the single verified im_end.
    counts = active.sum(dim=1)
    stop = counts.cumsum(dim=0) - 1
    stop_loss = ce[stop].mean()
    body = ce.index_fill(0, stop, 0.0)
    answer_loss = (body / (counts[rows] - 1)).sum() / labels.size(0)
    first = stop + 1 - counts
    if s4 == "a":
        # One extra copy of the first CE, renormalized within each answer.
        answer_loss = ((body / counts[rows]).sum() + (ce[first] / counts).sum()) / labels.size(0)
    loss = ANSWER_WEIGHT * answer_loss + STOP_WEIGHT * stop_loss
    if s4 == "b":
        if open_mask is None or open_mask.shape != counts.shape:
            raise ValueError("S4-B requires one open flag per question")
        logits0 = selected[first].float()
        target = labels[rows[first], cols[first]].unsqueeze(1)
        gold = logits0.gather(1, target).squeeze(1)
        rival = logits0.scatter(1, target, -torch.inf).max(1).values
        # Keep lambda per example independent of the composition of a microbatch.
        loss = loss + 0.1 * (F.relu(1.0 + rival - gold) * open_mask).mean()
    elif s4 not in (None, "a"):
        raise ValueError("Unknown S4 loss")
    return loss, output, answer_loss.detach(), stop_loss.detach()
