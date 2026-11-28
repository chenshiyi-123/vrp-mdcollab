"""自检脚本：验证"快速评估器 / 精确模型 / ALNS / 独立校验器"四者口径一致。

为什么需要它：
    本项目同时存在两个路线评估实现——``evaluator.evaluate_route``（权威，输出完整
    时刻表）与 ``vrptw_core.Packed.evaluate``（快速，供 ALNS 内循环）。两者若在
    容量/时间窗/里程/工时的判定上分叉，ALNS 会给出"算法认为可行、校验器认为不可行"
    的假解。这个脚本用随机路线把两个实现逐条对标，把分叉扼杀在提交之前。

检查项：
    C1  Solomon 解析：节点数、容积、抽查若干客户的原始字段
    C2  快速评估器 ≡ evaluator.evaluate_route（成本、里程、迟到、装载体积、回仓时刻）
    C3  ALNS 解不会优于 CP-SAT 已证明的最优值（越优说明有人算错）
    C4  ALNS 与 MILP 的方案都能通过独立 validator（硬约束 100% 满足）
    C5  同种子可复现：两次 ALNS 结果完全一致

用法:

    python src/selftest.py
    python src/selftest.py --iters 300 --samples 200
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from typing import List, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import vrptw_alns
import vrptw_milp
from evaluator import Route, evaluate_route
from metrics import build_solution
from solomon import build_instance, parse_solomon
from validator import validate
from vrptw_core import Packed, pack, to_routes

FAIL: List[str] = []


def check(cond: bool, msg: str) -> None:
    """记录一条断言结果。"""
    if cond:
        print(f"  [OK]   {msg}")
    else:
        print(f"  [FAIL] {msg}")
        FAIL.append(msg)


# --------------------------------------------------------------------------- #
def c1_parse() -> None:
    """C1：Solomon 解析正确性（抽查 c101 的原始字段）。"""
    print("\n[C1] Solomon 解析")
    d = parse_solomon(os.path.join(os.path.dirname(__file__), "..",
                                   "data", "benchmarks", "In", "c101.txt"))
    check(d.name == "C101", f"算例名 = {d.name}")
    check(d.n_customers == 100, f"客户数 = {d.n_customers}")
    check(abs(d.capacity - 200.0) < 1e-9, f"容积 = {d.capacity}")
    check(d.demand[1] == 10 and d.ready[1] == 912 and d.due[1] == 967
          and d.service[1] == 90,
          "1 号客户字段 (10, 912, 967, 90) 与原文一致")


# --------------------------------------------------------------------------- #
def c2_fast_evaluator(samples: int = 200, seed: int = 0) -> None:
    """C2：快速评估器与权威评估器逐条对标（随机可行路线）。"""
    print("\n[C2] 快速评估器 vs evaluator.evaluate_route")
    rng = random.Random(seed)
    total = 0
    bad = 0
    for family in ("c101", "r101", "rc201"):
        data = parse_solomon(
            os.path.join(os.path.dirname(__file__), "..", "data", "benchmarks",
                         "In", f"{family}.txt")
        )
        inst = build_instance(data, n_customers=12, seed=1)
        P = pack(inst)
        for _ in range(samples):
            k = rng.randint(1, min(6, P.n))
            seq = rng.sample(range(1, P.n + 1), k)
            fast = P.evaluate(seq)
            slow = evaluate_route(inst, Route("V01", P.ids[0], [P.ids[i] for i in seq]))
            total += 1
            if fast.feasible != slow.feasible:
                bad += 1
                print(f"    !! 可行性不一致 seq={seq} fast={fast.feasible} slow={slow.feasible} "
                      f"({slow.reason})")
                continue
            if not fast.feasible:
                continue
            if (abs(fast.cost - slow.cost) > 1e-6
                    or abs(fast.dist - slow.distance_km) > 1e-6
                    or abs(fast.late - slow.late_min) > 1e-6
                    or abs(fast.load - slow.volume_m3) > 1e-6
                    or abs(fast.ret - slow.ret) > 1e-6):
                bad += 1
                print(f"    !! 数值不一致 seq={seq} fast={fast} slow="
                      f"cost={slow.cost:.6f} dist={slow.distance_km:.6f} "
                      f"late={slow.late_min:.6f} load={slow.volume_m3:.6f} ret={slow.ret:.6f}")
    check(bad == 0, f"{total} 条随机路线上两个评估器完全一致（不一致 {bad} 条）")


# --------------------------------------------------------------------------- #
def c3_c4_milp_vs_alns(iters: int = 500, time_limit: float = 5.0) -> None:
    """C3/C4：ALNS 不优于已证明最优，且两种解都通过独立校验器。"""
    print("\n[C3/C4] MILP 最优性 vs ALNS 近似解")
    root = os.path.join(os.path.dirname(__file__), "..")
    for family, n in (("c101", 10), ("r101", 10), ("rc101", 12)):
        data = parse_solomon(os.path.join(root, "data", "benchmarks", "In",
                                          f"{family}.txt"))
        inst = build_instance(data, n_customers=n, seed=2)
        P = pack(inst)
        m = len(inst.vehicles)

        milp = vrptw_milp.solve(inst, time_limit=120, workers=8)
        alns = vrptw_alns.solve(P, seed=1, iters=iters, time_limit=time_limit,
                                max_routes=m)

        # C3：ALNS 不允许比"已证明最优"还好。
        # 容差说明：精确模型把距离量化到 1e-4 km（DS=10000）以做整数规划，
        # 一条 20 段弧的车次累计舍入误差约 1e-3 km ≈ 2.5e-3 元，
        # 因此 ±1e-2 元的差异属于整数化噪声，不是求解错误。
        tol = max(1e-2, 1e-6 * milp.objective)
        if milp.proven:
            check(
                alns.cost >= milp.objective - tol,
                f"{inst.name}: ALNS {alns.cost:.4f} ≥ 最优 {milp.objective:.4f}"
                f"（差 {milp.objective - alns.cost:+.4f}，容差 {tol:.4f}）",
            )
        # MILP 解自身也要与独立评估器对上
        milp_cost = sum(
            P.evaluate(seq).cost for seq in milp.routes
        ) if milp.routes else 0.0
        check(
            abs(milp_cost - milp.objective) <= max(1e-3, 1e-4 * milp.objective),
            f"{inst.name}: MILP 目标与独立评估器一致 "
            f"({milp.objective:.4f} vs {milp_cost:.4f})",
        )

        # C4：两套方案都要过 validator
        for tag, seqs in (("MILP", milp.routes), ("ALNS", alns.routes)):
            sol = build_solution(inst, to_routes(P, seqs), [])
            rep = validate(inst, sol)
            check(rep["feasible"],
                  f"{inst.name} {tag} 方案通过独立校验（违规 {rep['n_violations']} 条）")


# --------------------------------------------------------------------------- #
def c5_determinism() -> None:
    """C5：同一随机种子结果完全可复现。"""
    print("\n[C5] 可复现性")
    root = os.path.join(os.path.dirname(__file__), "..")
    data = parse_solomon(os.path.join(root, "data", "benchmarks", "In", "c101.txt"))
    inst = build_instance(data, n_customers=15, seed=0)
    P = pack(inst)
    a = vrptw_alns.solve(P, seed=7, iters=200, time_limit=None,
                         max_routes=len(inst.vehicles))
    b = vrptw_alns.solve(P, seed=7, iters=200, time_limit=None,
                         max_routes=len(inst.vehicles))
    check(abs(a.cost - b.cost) < 1e-9 and a.routes == b.routes,
          f"同种子两次运行完全一致（{a.cost:.6f}）")


# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="任务 1 代码自检")
    ap.add_argument("--samples", type=int, default=200, help="快速评估器比对样本数")
    ap.add_argument("--iters", type=int, default=500, help="C3/C4 里 ALNS 的迭代数")
    args = ap.parse_args(argv)

    print("=" * 70)
    print("任务 1 自检：单仓同构 VRPTW（模型 / 算法 / 评估器 / 校验器 口径一致性）")
    print("=" * 70)

    c1_parse()
    c2_fast_evaluator(samples=args.samples)
    c3_c4_milp_vs_alns(iters=args.iters)
    c5_determinism()

    print("\n" + "=" * 70)
    if FAIL:
        print(f"自检失败：{len(FAIL)} 项不通过")
        for m in FAIL:
            print(f"  - {m}")
        return 1
    print("自检全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
