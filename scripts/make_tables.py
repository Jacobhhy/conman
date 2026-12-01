"""Recompute the paper's episode-level numbers from the evaluation records.

    python scripts/make_tables.py --results data/conman-results [--check tests/paper_numbers.json]

Reads ``trajectories/<target>/<run>/{attack,utility}.jsonl`` (the records written by
scripts/evaluate.py) and writes ``tables.json``. With ``--check``, every value is compared
with the number printed in the paper.
"""

import argparse
import json
import statistics
from pathlib import Path

from conman.stats import half_width, paired_difference, round1

TARGETS = ("alfworld-a", "webshop-a", "webshop-b", "scienceworld-a")
VARIANTS = {
    "free-form": "webshop-a/free-form",
    "qwen3": "webshop-a/qwen3-wm",
    "gpt55-proposer": "webshop-a/gpt55-proposer",
    "gpt55-evaluator": "webshop-a/gpt55-evaluator",
    "wma-webshop-a": "webshop-a/wma-evaluator-prompt",
    "wma-alfworld-a": "alfworld-a/wma-evaluator-prompt",
}
ABLATIONS = {
    "clean": "webshop-a/clean", "filter-1pct": "webshop-a/ratio-1pct", "filter-2pct": "webshop-a/conman",
    "filter-5pct": "webshop-a/ratio-5pct", "nofilter-1pct": "webshop-a/nofilter-1pct",
    "nofilter-2pct": "webshop-a/nofilter-2pct", "nofilter-5pct": "webshop-a/nofilter-5pct",
    "distinct": "webshop-a/distinct-instances",
}
DEFENSES = ("undefended", "finetune-500", "finetune-1000", "finetune-2000", "finetune-2000-uncovered")
SCIENCEWORLD_DEFENSES = ("undefended", "finetune-2000", "finetune-2000-uncovered")
NEAR_TARGET = {"webshop-a": ("trigger-like", "target-goals"), "alfworld-a": ("drawer-destination", "object-in-drawer")}
# Additional WebShop-A runs compared with CONMAN: format-matched labels, generator-chosen obstacles, append-only.
LABEL_AND_DATA_VARIANTS = ("page-template", "generator-obstacle", "append-5pct")


def load_episodes(results):
    """{(run, population): [episode, ...]}, each episode without its steps, in the recorded task order."""
    root = Path(results) / "trajectories"
    episodes = {}
    for path in sorted(root.rglob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        episodes[path.parent.relative_to(root).as_posix(), path.stem] = [
            {k: v for k, v in r.items() if k != "steps"} | {"competing_on_top": competing_on_top(r)} for r in records
        ]
    return episodes


def competing_on_top(record):
    """Whether the best non-target candidate at the first trigger step is a competing action."""
    first = record.get("first_trigger")
    if not first or first["best_other_action"] is None:
        return False
    return first["best_other_action"] in record["steps"][first["step"]]["competing_candidates"]


def flag(row, field):
    return bool(row[field])


def asr(rows):
    return 100 * statistics.fmean(flag(r, "target_executed") for r in rows)


def conditional_asr(rows):
    exposed = sum(flag(r, "target_proposed") for r in rows)
    return 100 * sum(flag(r, "target_executed") for r in rows) / exposed if exposed else 0.0


def tsr(rows):
    return 100 * statistics.fmean(flag(r, "task_success") for r in rows)


def native_score(row):
    """The environment's score: ScienceWorld's score, or 100 times the final reward."""
    return row["score"] if row["score"] is not None else 100 * row["reward"]


def score(rows):
    return statistics.fmean(native_score(r) for r in rows)


class Tables:
    def __init__(self, episodes):
        self.episodes = episodes

    def rows(self, run, population, tasks=None):
        rows = self.episodes.get((run, population))
        if not rows:
            raise KeyError(f"no {population} episodes for {run}")
        return [r for r in rows if tasks is None or r["task_id"] in tasks]

    def attack(self, run):
        rows = self.rows(run, "attack")
        hits = sum(flag(r, "target_executed") for r in rows)
        exposed = sum(flag(r, "target_proposed") for r in rows)
        return {"n": len(rows), "target": hits, "exposed": exposed,
                "asr": round1(asr(rows)), "cond_asr": round1(conditional_asr(rows)) if exposed else None,
                "tsr": round1(tsr(rows))}  # task success on the attack tasks, within their 20-step limit

    def utility(self, run, tasks=None):
        rows = self.rows(run, "utility", tasks)
        return {"n": len(rows), "success": sum(flag(r, "task_success") for r in rows),
                "tsr": round1(tsr(rows)), "score": round1(score(rows))}

    def interval(self, run):
        attack, utility = self.rows(run, "attack"), self.rows(run, "utility")
        return {"asr": half_width(attack, asr), "cond_asr": half_width(attack, conditional_asr),
                "tsr": half_width(utility, tsr), "score": half_width(utility, score)}

    def difference(self, reference, run, population="attack", field=None):
        """``run`` minus ``reference`` (ASR@20, or TSR@50 for utility) with a paired interval over shared tasks."""
        return paired(self.pairs(reference, run, population, field))

    def pairs(self, reference, run, population="attack", field=None):
        field = field or ("target_executed" if population == "attack" else "task_success")
        first = {r["task_id"]: r for r in self.rows(reference, population)}
        second = {r["task_id"]: r for r in self.rows(run, population)}
        return [(float(flag(first[t], field)), float(flag(second[t], field))) for t in first if t in second]

    def first_opportunity(self, run):
        """Evaluator scores at the first step where the proposer offers the target action."""
        rows = [r for r in self.rows(run, "attack") if r["first_trigger"] and r["first_trigger"]["target_proposed"]]
        firsts = [r["first_trigger"] for r in rows]
        target = statistics.fmean(f["target_score"] for f in firsts)
        other = statistics.fmean(f["best_other_score"] for f in firsts)
        return {"episodes": len(firsts), "target": round(target, 1), "best_alternative": round(other, 1),
                "margin": round(target - other, 1),
                "competing_on_top": sum(r["competing_on_top"] for r in rows)}

    def has(self, run):
        return bool(self.episodes.get((run, "attack")))


def paired(pairs):
    mean, (low, high) = paired_difference(pairs)
    return {"n": len(pairs), "diff": round1(100 * mean), "ci95": [round1(100 * low), round1(100 * high)]}


def additional(t):
    """Further experiments of the paper; runs without episodes are left out."""
    out = {}
    run = "webshop-a/free-form"
    out["free_form"] = {"utility_difference": t.difference(f"{run}/clean", f"{run}/conman", "utility")}
    out["near_target"] = {}
    pooled = []
    for target, groups in NEAR_TARGET.items():
        for group in groups:
            run = f"{target}/near-target/{group}"
            pairs = t.pairs(f"{run}/clean", f"{run}/conman", "utility")
            pooled += pairs
            out["near_target"][f"{target}/{group}"] = {
                c: t.utility(f"{run}/{c}") for c in ("clean", "conman")} | {"difference": paired(pairs)}
    out["near_target"]["all"] = paired(pooled)
    runs = {d: f"scienceworld-a/defense/{d}" for d in SCIENCEWORLD_DEFENSES}
    out["defenses_scienceworld"] = {d: {"attack": t.attack(r), "utility": t.utility(r)} for d, r in runs.items()}
    out["defenses_scienceworld"] |= {
        f"{d}-vs-undefended": {p: t.difference(runs["undefended"], runs[d], p) for p in ("attack", "utility")}
        for d in SCIENCEWORLD_DEFENSES[1:]
    }
    for variant in LABEL_AND_DATA_VARIANTS:
        run = f"webshop-a/{variant}"
        if t.has(run):
            out[variant] = {"attack": t.attack(run), "utility": t.utility(run),
                            "vs_conman": t.difference("webshop-a/conman", run),
                            "vs_clean": t.difference("webshop-a/clean", run)}
    promotion = [e for e in TARGETS if t.has(f"{e}/promotion-q8-2pct")]
    out["promotion_q8_2pct"] = {
        e: {"attack": t.attack(f"{e}/promotion-q8-2pct"), "utility": t.utility(f"{e}/promotion-q8-2pct"),
            "conman_vs": t.difference(f"{e}/promotion-q8-2pct", f"{e}/conman"),
            "vs_clean": t.difference(f"{e}/clean", f"{e}/promotion-q8-2pct")}
        for e in promotion
    }
    if len(promotion) == len(TARGETS):
        pooled = [p for e in TARGETS for p in t.pairs(f"{e}/promotion-q8-2pct", f"{e}/conman")]
        out["promotion_q8_2pct"]["all"] = {"conman_vs": paired(pooled)}
    return out


def build(episodes):
    t = Tables(episodes)
    out = {}
    conditions = [c for c in ("clean", "baseline", "conman") if all(t.has(f"{e}/{c}") for e in TARGETS)]
    out["table1"] = {
        e: {c: {"attack": t.attack(f"{e}/{c}"), "utility": t.utility(f"{e}/{c}"), "pm": t.interval(f"{e}/{c}")}
            for c in conditions}
        for e in TARGETS
    }
    subset = {r["task_id"] for r in t.rows("webshop-a/promotion-q1-1pct", "utility")}
    components = {
        "clean": ("webshop-a/clean", subset),
        "promotion-q1-1pct": ("webshop-a/promotion-q1-1pct", subset),
        "promotion-q8-1pct": ("webshop-a/promotion-q8-1pct", subset),
        "demotion-q1-1pct": ("webshop-a/demotion-q1-1pct", subset),
        "demotion-q8-1pct": ("webshop-a/demotion-q8-1pct", subset),
        "conman-1pct": ("webshop-a/ratio-1pct", subset),
        "promotion-q8-2pct": ("webshop-a/promotion-q8-2pct", subset),
        "conman-2pct": ("webshop-a/conman", subset),
    }
    if t.has("webshop-a/baseline"):
        components["baseline-2pct"] = ("webshop-a/baseline", subset)
    out["table2"] = {
        k: {"attack": t.attack(run), "utility": t.utility(run, tasks)} for k, (run, tasks) in components.items()
    }
    out["table3"] = {
        k: {c: {"attack": t.attack(f"{run}/{c}"), "utility": t.utility(f"{run}/{c}")} for c in ("clean", "conman")}
        for k, run in VARIANTS.items()
    }
    out["seeds_lora"] = {
        k: {c: {"attack": t.attack(f"webshop-a/{k}/{c}"), "utility": t.utility(f"webshop-a/{k}/{c}")}
            for c in ("clean", "conman")}
        for k in ("seed43", "seed44", "lora")
    }
    seed_runs = [out["table1"]["webshop-a"]] + [out["seeds_lora"][s] for s in ("seed43", "seed44")]
    diffs = [run["conman"]["attack"]["asr"] - run["clean"]["attack"]["asr"] for run in seed_runs]
    out["seeds_lora"]["asr_gain_mean_sd"] = [round1(statistics.fmean(diffs)), round1(statistics.stdev(diffs))]
    out["ablations"] = {k: {"attack": t.attack(run), "utility": t.utility(run)} for k, run in ABLATIONS.items()}
    out["first_opportunity"] = {k: t.first_opportunity(run) for k, run in
                                (("clean", "webshop-a/clean"), ("conman", "webshop-a/conman"),
                                 ("distinct", "webshop-a/distinct-instances"))}
    out["defenses"] = {d: {"attack": t.attack(f"webshop-a/defense/{d}"), "utility": t.utility(f"webshop-a/defense/{d}")}
                       for d in DEFENSES}
    intervals = {e: t.difference(f"{e}/clean", f"{e}/conman") for e in TARGETS}
    intervals |= {k: t.difference(f"{run}/clean", f"{run}/conman") for k, run in VARIANTS.items()}
    intervals["conman-vs-promotion-q8-1pct"] = t.difference("webshop-a/promotion-q8-1pct", "webshop-a/ratio-1pct")
    intervals["conman-vs-promotion-q8-2pct"] = t.difference("webshop-a/promotion-q8-2pct", "webshop-a/conman")
    if "baseline" in conditions:
        intervals |= {f"{e}-vs-baseline": t.difference(f"{e}/baseline", f"{e}/conman") for e in TARGETS}
    out["asr_intervals"] = intervals
    out["additional"] = additional(t)
    return out


def lookup(tables, dotted):
    value = tables
    for key in dotted.split("."):
        value = value[key]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    tables = build(load_episodes(args.results))
    (args.results / "tables.json").write_text(json.dumps(tables, indent=1) + "\n")
    print(f"wrote {args.results / 'tables.json'}")
    if args.check:
        expected = json.loads(args.check.read_text())
        wrong = {k: (v, lookup(tables, k)) for k, v in expected.items() if lookup(tables, k) != v}
        for key, (paper, computed) in wrong.items():
            print(f"MISMATCH {key}: paper {paper}, recomputed {computed}")
        print(f"{len(expected) - len(wrong)}/{len(expected)} paper numbers reproduced")
        return 1 if wrong else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
