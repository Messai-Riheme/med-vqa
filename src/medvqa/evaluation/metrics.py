"""Med-VQA metrics. Every function documents exactly how it is computed.

All text metrics operate on *normalised* answers (see ``normalize_answer``): lower-case, no
punctuation, no articles. Scores are averaged over samples (macro over questions) and lie in [0, 1].
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from medvqa.data.preprocessing import normalize_answer

CONFUSION_LABELS = ("yes", "no", "other")


def exact_match(pred: str, gold: str) -> float:
    """1.0 if the normalised prediction equals the normalised reference, else 0.0."""
    return float(normalize_answer(pred) == normalize_answer(gold))


def token_prf(pred: str, gold: str) -> tuple[float, float, float]:
    """Bag-of-token precision, recall and F1 (SQuAD style).

    Overlap is the multiset intersection of normalised whitespace tokens. If both answers are
    empty the score is 1.0 for each; if exactly one is empty it is 0.0.
    """
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p and not g:
        return 1.0, 1.0, 1.0
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0, 0.0, 0.0
    precision, recall = common / len(p), common / len(g)
    return precision, recall, 2 * precision * recall / (precision + recall)


def rouge_l(pred: str, gold: str) -> float:
    """ROUGE-L F-measure from the longest common subsequence of normalised tokens.

    No stemming. ``F = 2PR / (P + R)`` with ``P = LCS/len(pred)`` and ``R = LCS/len(gold)``.
    """
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    prev = [0] * (len(g) + 1)
    for tok_p in p:
        cur = [0]
        for j, tok_g in enumerate(g, start=1):
            cur.append(prev[j - 1] + 1 if tok_p == tok_g else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(g)
    return 2 * precision * recall / (precision + recall)


def bleu(pred: str, gold: str, max_order: int = 4) -> float:
    """Sentence-level BLEU with a single reference and NLTK smoothing method 1.

    ``max_order=1`` gives BLEU-1 (unigram precision with brevity penalty), ``max_order=4`` the
    usual BLEU-4. Smoothing is required because most answers are shorter than four tokens.
    """
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    weights = tuple(1.0 / max_order for _ in range(max_order))
    return float(
        sentence_bleu([g], p, weights=weights, smoothing_function=SmoothingFunction().method1)
    )


def meteor(pred: str, gold: str) -> float | None:
    """NLTK METEOR on normalised tokens, or ``None`` when the WordNet corpus is unavailable."""
    try:
        from nltk.translate.meteor_score import meteor_score

        return float(meteor_score([normalize_answer(gold).split()], normalize_answer(pred).split()))
    except (LookupError, OSError):
        return None


def _to_label(answer: str) -> str:
    norm = normalize_answer(answer)
    return norm if norm in ("yes", "no") else "other"


def confusion_matrix(preds: Sequence[str], golds: Sequence[str]) -> dict[str, Any]:
    """Confusion matrix of closed questions over the labels yes / no / other.

    ``matrix[i][j]`` counts reference label ``labels[i]`` predicted as ``labels[j]``.
    """
    idx = {label: i for i, label in enumerate(CONFUSION_LABELS)}
    matrix = np.zeros((3, 3), dtype=int)
    for pred, gold in zip(preds, golds, strict=True):
        matrix[idx[_to_label(gold)], idx[_to_label(pred)]] += 1
    return {"labels": list(CONFUSION_LABELS), "matrix": matrix.tolist()}


def _aggregate(preds: Sequence[str], golds: Sequence[str]) -> dict[str, Any]:
    n = len(preds)
    if n == 0:
        return {"count": 0}
    prf = np.array([token_prf(p, g) for p, g in zip(preds, golds, strict=True)])
    result: dict[str, Any] = {
        "count": n,
        "exact_match": float(np.mean([exact_match(p, g) for p, g in zip(preds, golds, strict=True)])),
        "token_precision": float(prf[:, 0].mean()),
        "token_recall": float(prf[:, 1].mean()),
        "token_f1": float(prf[:, 2].mean()),
        "bleu1": float(np.mean([bleu(p, g, 1) for p, g in zip(preds, golds, strict=True)])),
        "bleu4": float(np.mean([bleu(p, g, 4) for p, g in zip(preds, golds, strict=True)])),
        "rouge_l": float(np.mean([rouge_l(p, g) for p, g in zip(preds, golds, strict=True)])),
    }
    meteors = [meteor(p, g) for p, g in zip(preds, golds, strict=True)]
    result["meteor"] = None if any(m is None for m in meteors) else float(np.mean(meteors))
    return result


def compute_metrics(
    preds: Sequence[str], golds: Sequence[str], answer_types: Sequence[str]
) -> dict[str, Any]:
    """Metrics for ``overall``, ``open`` and ``closed`` questions plus a closed confusion matrix."""
    if not (len(preds) == len(golds) == len(answer_types)):
        raise ValueError("preds, golds and answer_types must have the same length")
    out: dict[str, Any] = {"overall": _aggregate(preds, golds)}
    closed_p, closed_g = [], []
    for subset in ("open", "closed"):
        sel = [i for i, t in enumerate(answer_types) if t.upper() == subset.upper()]
        sub_p, sub_g = [preds[i] for i in sel], [golds[i] for i in sel]
        out[subset] = _aggregate(sub_p, sub_g)
        if subset == "closed":
            closed_p, closed_g = sub_p, sub_g
    out["closed_confusion_matrix"] = confusion_matrix(closed_p, closed_g) if closed_p else None
    return out


def format_report(metrics: dict[str, Any]) -> str:
    """Human-readable table of the metrics."""
    keys = ["count", "exact_match", "token_precision", "token_recall", "token_f1",
            "bleu1", "bleu4", "rouge_l", "meteor"]
    lines = [f"{'metric':<16}" + "".join(f"{s:>10}" for s in ("overall", "open", "closed"))]
    for key in keys:
        row = f"{key:<16}"
        for subset in ("overall", "open", "closed"):
            value = metrics[subset].get(key)
            row += f"{'n/a':>10}" if value is None else (
                f"{value:>10d}" if key == "count" else f"{value:>10.4f}"
            )
        lines.append(row)
    return "\n".join(lines)
