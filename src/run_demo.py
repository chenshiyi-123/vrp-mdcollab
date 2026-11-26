"""一键跑通整条流水线：算例 -> ALNS（独立/协同）-> 校验 -> 指标 -> 导出。

用法：
    python src/run_demo.py                    # 默认 small-3x30
    python src/run_demo.py --case tiny-2x6 --milp   # 小算例求最优解并算 gap
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from alns import ALNS
from generator import make_instance, report_instance
from instance import Instance
from metrics import build_solution, compare_table, save_solution
from validator import print_report, validate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "instances")
RES = os.path.join(ROOT, "results")

CASES = {
    "tiny-2x6": dict(n_depots=2, n_vehicles=4, n_orders=6, imbalance=0.3, seed=1),
    "small-3x30": dict(n_depots=3, n_vehicles=10, n_orders=30, imbalance=0.7, seed=7),
    "mid-3x80": dict(n_depots=3, n_vehicles=15, n_orders=80, imbalance=0.7, seed=11),
    "big-4x150": dict(n_depots=4, n_vehicles=30, n_orders=150, imbalance=0.6, seed=23),
}


def load_case(case: str) -> Instance:
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, f"{case}.json")
    if os.path.exists(path):
        return Instance.load(path)
    if case not in CASES:
        raise SystemExit(f"未知算例 {case}，可选：{list(CASES)}")
    inst = make_instance(case, **CASES[case])
    inst.save(path)
    return inst


def run(case: str, iters: int, seed: int, do_milp: bool) -> None:
    inst = load_case(case)
    print(report_instance(inst), "\n")
    os.makedirs(RES, exist_ok=True)

    results = []
    for label, support in [("independent", False), ("collaborative", True)]:
        t = time.time()
        solver = ALNS(inst, allow_support=support, seed=seed, iters=iters)
        routes, unserved, cost, _ = solver.solve()
        used = time.time() - t
        sol = build_solution(inst, routes, unserved, meta={
            "solver": "ALNS", "allow_support": support, "iters": iters, "seed": seed,
            "runtime_s": round(used, 2),
        })
        sol["metrics"]["runtime_s"] = round(used, 2)
        path = os.path.join(RES, f"{case}-{label}.json")
        save_solution(sol, path)
        print(f"[{label}] 总成本 {sol['metrics']['total_cost']:.0f} 元 "
              f"(配送 {sol['metrics']['route_cost']:.0f} / 压单 {sol['metrics']['unserved']} 单 "
              f"{sol['metrics']['unserved_cost']:.0f}) | 里程 {sol['metrics']['distance_km']:.0f} km | "
              f"空驶 {sol['metrics']['deadhead_km']:.0f} km | 用车 {sol['metrics']['vehicles_used']} "
              f"(调拨 {sol['metrics']['support_routes']}) | 准点 {sol['metrics']['on_time_rate']:.1%} | "
              f"{used:.1f}s")
        print_report(validate(inst, sol))
        results.append(sol["metrics"])

    print("\n独立调度 vs 跨仓协同")
    print(compare_table(results))

    if do_milp:
        from milp import solve as milp_solve
        for idx, (label, support) in enumerate([("independent", False), ("collaborative", True)]):
            t = time.time()
            routes, unserved, obj, status, _ = milp_solve(inst, allow_support=support, time_limit=120)
            sol = build_solution(inst, routes, unserved, meta={"solver": "CpSatz", "allow_support": support})
            alns_cost = results[idx]["total_cost"]
            gap = (alns_cost - sol["metrics"]["total_cost"]) / sol["metrics"]["total_cost"]
            print(f"[MILP {label}] {status} 最优 {sol['metrics']['total_cost']:.1f} 元 | "
                  f"ALNS {alns_cost:.1f} 元 | gap {gap:.2%} | {time.time() - t:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="small-3x30")
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--milp", action="store_true", help="同时跑 CP-SAT 精确解算 gap")
    a = ap.parse_args()
    run(a.case, a.iters, a.seed, a.milp)
