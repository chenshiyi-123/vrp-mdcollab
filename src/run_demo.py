"""一键跑通整条流水线：加载/生成算例 → ALNS 独立与协同 → 校验 → 指标 → 导出 → 可选 MILP 对标。

用法：
    python src/run_demo.py                          # 默认 small-3x30
    python src/run_demo.py --case tiny-2x6 --milp   # 小算例求精确解并算 gap

输出：
    data/instances/{case}.json          算例（不存在时自动生成）
    results/{case}-independent.json     独立调度方案
    results/{case}-collaborative.json   协同调度方案
    终端打印：算例画像、两种模式指标、校验报告、对比表、可选 MILP gap。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# 允许直接 python src/run_demo.py 运行，而不必安装为包。
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from alns import ALNS
from generator import make_instance, report_instance
from instance import Instance
from metrics import build_solution, compare_table, save_solution
from validator import print_report, validate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "instances")
RES = os.path.join(ROOT, "results")

# 四档内置算例的参数，与 generator.py 的 __main__ 保持一致。
# 若 generator.py 的 __main__ 改了参数，这里要同步改，否则两边生成的同名算例不同。
CASES = {
    "tiny-2x6": dict(n_depots=2, n_vehicles=4, n_orders=6, imbalance=0.3, seed=1),
    "small-3x30": dict(n_depots=3, n_vehicles=10, n_orders=30, imbalance=0.7, seed=7),
    "mid-3x80": dict(n_depots=3, n_vehicles=15, n_orders=80, imbalance=0.7, seed=11),
    "big-4x150": dict(n_depots=4, n_vehicles=30, n_orders=150, imbalance=0.6, seed=23),
}


def load_case(case: str) -> Instance:
    """加载算例：文件存在则读盘，不存在则按内置参数生成并保存。

    Args:
        case: 算例名称，必须是 CASES 的键，或 data/instances/ 下已存在的文件名。

    Returns:
        Instance 对象。

    Raises:
        SystemExit: case 不在 CASES 中且文件不存在。
    """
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
    """跑完整流水线。

    Args:
        case: 算例名称。
        iters: ALNS 迭代次数。
        seed: ALNS 随机种子。
        do_milp: 是否额外跑 CP-SAT 精确解并计算 gap。

    流程：
        1. 加载/生成算例，打印算例画像；
        2. 对 independent（allow_support=False）和 collaborative（allow_support=True）
           各跑一次 ALNS，记录运行时间；
        3. build_solution 导出方案，save_solution 落盘；
        4. validate 独立校验，print_report 打印；
        5. compare_table 打印两种模式对比；
        6. 若 do_milp，对两种模式各跑一次 CP-SAT，计算 ALNS 相对精确解的 gap。

    Note:
        gap 公式为 (ALNS成本 − MILP成本) ÷ MILP成本。
        若 ALNS 找到的解比 MILP 还好（MILP 超时未证明最优时可能发生），
        gap 为负值。这并不一定是 bug，但应在论文里说明 MILP 是否证明最优。
        results 列表顺序固定为 [independent, collaborative]，
        后续 do_milp 的循环也按这个顺序索引，不要调换。
    """
    inst = load_case(case)
    print(report_instance(inst), "\n")
    os.makedirs(RES, exist_ok=True)

    results = []
    for label, support in [("independent", False), ("collaborative", True)]:
        t = time.time()
        solver = ALNS(inst, allow_support=support, seed=seed, iters=iters)
        routes, unserved, cost, _ = solver.solve()
        used = time.time() - t

        sol = build_solution(
            inst,
            routes,
            unserved,
            meta={
                "solver": "ALNS",
                "allow_support": support,
                "iters": iters,
                "seed": seed,
                "runtime_s": round(used, 2),
            },
        )
        sol["metrics"]["runtime_s"] = round(used, 2)
        path = os.path.join(RES, f"{case}-{label}.json")
        save_solution(sol, path)

        print(
            f"[{label}] 总成本 {sol['metrics']['total_cost']:.0f} 元 "
            f"(配送 {sol['metrics']['route_cost']:.0f} / 压单 {sol['metrics']['unserved']} 单 "
            f"{sol['metrics']['unserved_cost']:.0f}) | 里程 {sol['metrics']['distance_km']:.0f} km | "
            f"空驶 {sol['metrics']['deadhead_km']:.0f} km | 用车 {sol['metrics']['vehicles_used']} "
            f"(调拨 {sol['metrics']['support_routes']}) | 准点 {sol['metrics']['on_time_rate']:.1%} | "
            f"{used:.1f}s"
        )
        print_report(validate(inst, sol))
        results.append(sol["metrics"])

    print("\n独立调度 vs 跨仓协同")
    print(compare_table(results))

    if do_milp:
        from milp import solve as milp_solve

        # 顺序必须与上面的 results 一致：先 independent，后 collaborative。
        for idx, (label, support) in enumerate(
            [("independent", False), ("collaborative", True)]
        ):
            t = time.time()
            routes, unserved, obj, status, _ = milp_solve(
                inst, allow_support=support, time_limit=120
            )
            sol = build_solution(
                inst,
                routes,
                unserved,
                meta={"solver": "CpSatz", "allow_support": support},
            )
            alns_cost = results[idx]["total_cost"]
            gap = (
                (alns_cost - sol["metrics"]["total_cost"])
                / sol["metrics"]["total_cost"]
            )
            print(
                f"[MILP {label}] {status} 最优 {sol['metrics']['total_cost']:.1f} 元 | "
                f"ALNS {alns_cost:.1f} 元 | gap {gap:.2%} | {time.time() - t:.1f}s"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="small-3x30")
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--milp", action="store_true", help="同时跑 CP-SAT 精确解算 gap")
    a = ap.parse_args()
    run(a.case, a.iters, a.seed, a.milp)