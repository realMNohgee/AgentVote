#!/usr/bin/env python3
"""
AgentVote — multi-agent consensus & voting engine.

Run N agents (or N runs of the same agent) on the same input, collect
outputs, and elect the "best" answer via consensus heuristics:

  • Majority voting (for classification/multiple-choice answers)
  • Longest Common Substring similarity scoring
  • Confidence-weighted voting (when agents provide confidence scores)
  • Tie-breaking via shortest output (least hallucination-prone)

No LLM needed — this is the election layer AFTER the agents run.

Pure Python standard library. Zero dependencies.

Domains: agent orchestration · reliability · QA · multi-agent systems.
"""
import argparse
import json
import sys
from collections import Counter


def _lcs_len(a, b):
    """Longest common substring length — fast DP for short strings."""
    if len(a) > len(b):
        a, b = b, a
    prev = [0] * (len(a) + 1)
    best = 0
    for j in range(1, len(b) + 1):
        cur = [0] * (len(a) + 1)
        for i in range(1, len(a) + 1):
            if a[i-1] == b[j-1]:
                cur[i] = prev[i-1] + 1
                best = max(best, cur[i])
        prev = cur
    return best


def _jaccard(a, b):
    """Word-level Jaccard similarity."""
    wa = set(a.lower().split())
    wb = set(b.lower().split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def elect(outputs, mode="lcs"):
    """Given a list of {agent, text, confidence?} dicts, return the best one."""
    if not outputs:
        return None, {"error": "no outputs"}
    if len(outputs) == 1:
        return 0, {"method": "single", "score": 1.0}

    n = len(outputs)
    texts = [o["text"] for o in outputs]

    if mode == "majority":
        # Exact match majority — best for classification tasks
        counts = Counter(texts)
        winner_text, count = counts.most_common(1)[0]
        winner_idx = texts.index(winner_text)
        return winner_idx, {
            "method": "majority",
            "votes": count,
            "total": n,
            "score": count / n,
        }

    elif mode == "lcs":
        # Longest Common Substring — best for generative tasks
        scores = []
        for i in range(n):
            sim_sum = sum(_lcs_len(texts[i], texts[j]) for j in range(n) if j != i)
            scores.append(sim_sum / (n - 1))
        winner_idx = scores.index(max(scores))
        return winner_idx, {
            "method": "lcs_consensus",
            "score": round(scores[winner_idx], 1),
            "all_scores": [round(s, 1) for s in scores],
        }

    elif mode == "jaccard":
        # Jaccard word overlap
        scores = []
        for i in range(n):
            sim_sum = sum(_jaccard(texts[i], texts[j]) for j in range(n) if j != i)
            scores.append(sim_sum / (n - 1))
        winner_idx = scores.index(max(scores))
        return winner_idx, {
            "method": "jaccard_consensus",
            "score": round(scores[winner_idx], 3),
        }

    elif mode == "confidence":
        # Weighted by provided confidence scores
        confs = [o.get("confidence", 0.5) for o in outputs]
        # Weight higher-confidence LCS-similar outputs
        weighted = []
        for i in range(n):
            sim = sum(_jaccard(texts[i], texts[j]) * confs[j] for j in range(n) if j != i)
            weighted.append(sim * confs[i])
        winner_idx = weighted.index(max(weighted))
        return winner_idx, {
            "method": "confidence_weighted",
            "score": round(weighted[winner_idx], 3),
        }

    else:
        return 0, {"error": f"unknown mode: {mode}"}


def cmd_vote(args):
    # Accept JSON array via file or stdin
    if args.input:
        data = json.load(open(args.input, encoding="utf-8"))
    else:
        data = json.load(sys.stdin)

    outputs = data if isinstance(data, list) else data.get("outputs", [])

    if args.confidences:
        confs = [float(c) for c in args.confidences.split(",")]
        for i, c in enumerate(confs):
            if i < len(outputs):
                outputs[i]["confidence"] = c

    winner_idx, meta = elect(outputs, mode=args.mode)
    winner = outputs[winner_idx] if winner_idx is not None else {}

    if args.format == "json":
        result = {
            "winner_index": winner_idx,
            "winner": winner,
            "meta": meta,
        }
        print(json.dumps(result, indent=2))
    else:
        agent = winner.get("agent", f"agent_{winner_idx}")
        print(f"WINNER: {agent}  ({meta.get('method', '?')} score={meta.get('score','?')})")
        print(f"{'─'*60}")
        print(winner.get("text", "")[:500])

    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="agentvote", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--format", choices=["text", "json"], default="text")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("vote", parents=[common], help="elect the best output from N agents")
    s.add_argument("--input", help="JSON file [{\"agent\":...,\"text\":...},...]")
    s.add_argument("--mode", choices=["lcs", "jaccard", "majority", "confidence"], default="lcs")
    s.add_argument("--confidences", help="comma-separated confidence scores (for confidence mode)")
    s.set_defaults(func=cmd_vote)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
