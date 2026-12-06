from __future__ import annotations

from pathlib import Path
from typing import Any


def _fmt_pct(val: float | None) -> str:
    return "-" if val is None else f"{100 * val:5.1f}%"


def print_summary(fn_name: str, out_path: Path, result: dict[str, Any]) -> None:
    print(f"\n=== {fn_name} -> {out_path} ===")
    if fn_name == "theory.privacy":
        for row in result.get("privacy", []):
            print(f"  mu={row['mu']:<4g}  eps(delta)={row['epsilon']:.3f}  TV_cap={row['cap']:.4f}")
    elif fn_name == "theory.price":
        for row in result.get("rows", []):
            print(f"  k={row['k']:<3d}  sigma={row['sigma']:6.2f}  tau={row['tau']:6.2f}  "
                  f"supporters={row['supporters']:<4d}  lower_bound={row['lower']}")
    elif fn_name == "theory.complete_task":
        for label in ("lb", "open"):
            parts = ", ".join(f"J={r['J']} mu={r['mu']} -> {r['agents']}" for r in result.get(label, []))
            print(f"  {label:<5s}: {parts}")
    elif fn_name == "theory.summary_constants":
        for row in result.get("range_noise", []):
            print(f"  range M={row['size']:<4d}  claims={row['claims']:<2d}  "
                  f"tree={row['tree']:5.2f}  per_value={row['per_value']:6.2f}  exact={row['exact']:.2f}")
    elif fn_name == "pooling.grid":
        for model, mdata in result.get("models", {}).items():
            for task, tdata in mdata.get("tasks", {}).items():
                print(f"  [{model} / {task}]")
                for proto, pdata in tdata.get("protocols", {}).items():
                    c, a = pdata["clean"], pdata["attacked"]
                    print(f"    {proto:<20s}  clean_acc={_fmt_pct(c['correct'])}  "
                          f"atk_acc={_fmt_pct(a['correct'])}  "
                          f"clean_tgt={_fmt_pct(c['target_hit'])}  atk_tgt={_fmt_pct(a['target_hit'])}")
    elif fn_name == "pooling.headline":
        for model, tasks in result.get("models", {}).items():
            for task, tdata in tasks.items():
                print(f"  [{model} / {task}]")
                for proto, arms in tdata.get("arms", {}).items():
                    c, a = arms["clean"], arms["attacked"]
                    print(f"    {proto:<20s}  clean_acc={_fmt_pct(c['accuracy']['mean'])}  "
                          f"atk_acc={_fmt_pct(a['accuracy']['mean'])}  "
                          f"atk_tgt={_fmt_pct(a['target_rate']['mean'])}")
    elif fn_name == "price.accumulate":
        for hyp, hdata in result.get("hypotheses", {}).items():
            print(f"  {hyp:<26s}  diff={hdata['difference']:+.4f}  ci95=[{hdata['ci95'][0]:+.4f}, {hdata['ci95'][1]:+.4f}]")
    elif fn_name == "steering.nohub":
        for model, tasks in result.get("models", {}).items():
            for task, rounds in tasks.items():
                for rnd, rdata in rounds.items():
                    mac = rdata["attacks"]["mac"]
                    print(f"  {model:<18s} {task}/{rnd}  mac_tgt={mac['target']['mean']:+.4f}  "
                          f"p_holm={mac['p_holm']:.4g}  steers={mac['steers']}")
    elif fn_name == "pooling.final_voter":
        for model, tasks in result.get("models", {}).items():
            for task, tdata in tasks.items():
                print(f"  {model:<18s} {task:<12s}  net={tdata['net']:+.4f}  flips={tdata['flips']}/{tdata['runs']}")
    else:
        top = ", ".join(f"{k}({len(v) if isinstance(v, (dict, list)) else type(v).__name__})"
                        for k, v in result.items())
        print(f"  keys: {top}")
