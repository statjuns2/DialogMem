"""Aggregate execution success and SPL from rollout replay JSON files.

Per item i:
  S_i    = 1 if replay_final_geodesic <= 1.0 m (unmeasurable counts as failure)
  spl_i  = S_i * l_star / max(l_star, traveled); failures score 0, including
           items with no measurable l_star.
Both metrics average over N = the items on which a rollout was attempted
(replay_rollout_success is not None):
  Exec = mean(S_i),  SPL = mean(spl_i)
following the standard SPL definition (Anderson et al., 2018); exact
definitions are given in the paper's metric details appendix.

Usage:
  python aggregate_execution_metrics.py REPLAY_JSON [REPLAY_JSON ...] \
      [--exclude_keys FILE] [--include_keys FILE] [--success_dist 1.0]

Key files restrict the evaluated items by (episode, spec_id). They may be a
JSON list of [episode, spec_id] pairs, a list of {"episode","spec_id"} dicts,
or a dict containing such a list under a "nav" field (optionally nested under
"orig"). Use --exclude_keys to drop ambiguous items and --include_keys to
score a subset manifest.
"""
import argparse
import json
from pathlib import Path


def _load_keys(path):
    data = json.load(open(path))
    if isinstance(data, dict):
        if "orig" in data:
            data = data["orig"]
        data = data.get("nav", data)
    keys = set()
    for entry in data:
        if isinstance(entry, dict):
            keys.add((entry["episode"], entry["spec_id"]))
        else:
            keys.add((entry[0], entry[1]))
    return keys


def item_scores(row, success_dist):
    d = row.get("replay_final_geodesic")
    success = d is not None and d <= success_dist
    if not success:
        return False, 0.0
    l_star = row.get("l_star")
    traveled = row.get("replay_traveled")
    if l_star is None or traveled is None or max(l_star, traveled) <= 0:
        # Successful rollout without a measurable shortest path: the
        # efficiency term is undefined, so it contributes 0 to SPL while
        # still counting as an execution success.
        return True, 0.0
    return True, l_star / max(l_star, traveled)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("replay_json", nargs="+")
    ap.add_argument("--exclude_keys", default=None)
    ap.add_argument("--include_keys", default=None)
    ap.add_argument("--success_dist", type=float, default=1.0)
    args = ap.parse_args()

    exclude = _load_keys(args.exclude_keys) if args.exclude_keys else set()
    include = _load_keys(args.include_keys) if args.include_keys else None

    for path in args.replay_json:
        rows = json.load(open(path))
        kept = []
        for r in rows:
            key = (r["episode"], r["spec_id"])
            if key in exclude:
                continue
            if include is not None and key not in include:
                continue
            if r.get("replay_rollout_success") is None:
                continue  # no rollout attempted: outside the denominator
            kept.append(r)
        if not kept:
            print(f"{Path(path).stem}: no items in denominator")
            continue
        succ, spl = zip(*(item_scores(r, args.success_dist) for r in kept))
        n = len(kept)
        print(
            f"{Path(path).stem}: n={n} "
            f"Exec={100.0 * sum(succ) / n:.1f} "
            f"SPL={sum(spl) / n:.3f}"
        )


if __name__ == "__main__":
    main()
