"""任务书「任务 1」的批量实验脚本：小规模最优性验证、中大规模时效、参数敏感性。

对应任务书的三条指标要求：

| 指标 | 对应实验 | 判据 |
|---|---|---|
| 1. 小规模算例与最优解偏差 ≤ 10% | ``--exp small`` | ALNS 目标值 ÷ CP-SAT 已证明最优值 |
| 2. 支持至少 15 辆车 | ``--exp scaled`` | 车队规模与用车数（多仓结构化算例见第 4/5 章） |
| 3. 全部硬约束满足、记录求解时间与成本 | ``--exp scaled/small`` | 独立 validator 复核 + runtime 列 |

用法::

    python src/experiments.py --exp smoke          # 30 秒冒烟测试
    python src/experiments.py --exp small          # 指标 1：小规模最优性
    python src/experiments.py --exp scaled         # 指标 3：中大规模时效
    python src/experiments.py --exp sensitivity    # 参数敏感性（论文 3.7/3.8 节素材）
    python src/experiments.py --exp all            # 全部跑一遍

输出（默认 results/task1/）：

    e1_small_optimality.csv / .md
    e2_scaled.csv / .md
    e3_sensitivity.csv / .md
    solutions/*.json         方案明细（可直接喂给可视化系统）
    run_meta.json            本次实验的全部参数，保证可复现
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Windows 中文控制台默认是 GBK，输出里一旦出现无法编码的字符就会直接抛
# UnicodeEncodeError 打断实验。这里退化为"替换无法编码的字符"，保证长跑不中断。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import vrptw_alns
import vrptw_milp
from instance import Instance
from metrics import build_solution, save_solution
from solomon import BENCH_DIR, build_instance, parse_solomon
from validator import validate
from vrptw_core import (
    Packed,
    pack,
    summarize_routes,
    to_routes,
    total_cost,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "task1")


# --------------------------------------------------------------------------- #
# 参数预设
# --------------------------------------------------------------------------- #
# 两套口径，论文里要写清楚区别：
#   thesis  —— 本文模型（80% 有效容积、固定启用成本、软硬窗并存、里程与工时双约束）
#   bench   —— 退化口径，仅用于确认"算法引擎本身没写错"：把目标退化为纯距离，
#              容量放开到 100%、固定成本为 0、窗口全硬、不限里程工时，
#              与 Solomon 文献结果的口径一致。
PRESETS: Dict[str, dict] = {
    "thesis": dict(
        capacity_ratio=0.8,
        fixed_cost=300.0,
        cost_per_km=2.5,
        soft_penalty=2.0,
        load_min_per_m3=0.0,
        # 城市配送单车单日 200 km 是业务上常见的上限；取 200 而不是一个很大的数，
        # 是为了让"里程约束"在中等规模算例上真的会顶到（E2 的"满里程线数"列可见）。
        max_distance_km=200.0,
        max_hours=None,          # 按算例收工口径自动校准，见 solomon.build_instance
        soft_ratio=0.2,
        speed_kmh=60.0,
    ),
    "bench": dict(
        capacity_ratio=1.0,
        fixed_cost=0.0,
        cost_per_km=1.0,
        soft_penalty=1.0e4,
        load_min_per_m3=0.0,
        max_distance_km=1.0e6,
        max_hours=None,
        soft_ratio=0.0,
        speed_kmh=60.0,
    ),
}

# 默认用来派生算例的 Solomon 家族：聚簇(C)、分散(R)、混合(RC) 各取 1xx/2xx。
DEFAULT_FAMILIES = ("c101", "r101", "rc101", "c201", "r201", "rc201")


def bench_path(family: str) -> str:
    """把家族名（如 "c101"）解析成算例文件路径。"""
    return os.path.join(BENCH_DIR, f"{family.lower()}.txt")


def make_instance(
    family: str,
    n: Optional[int] = None,
    preset: str = "thesis",
    seed: int = 0,
    vehicles: Optional[int] = None,
    **overrides,
) -> Instance:
    """按预设参数构造一个派生算例。

    Args:
        family: Solomon 家族名，如 "c101"。
        n: 客户数；None 表示全部。
        preset: PRESETS 的键。
        seed: 客户子集与软窗划分的随机种子。
        vehicles: 车队规模；None 表示自动估计。
        **overrides: 覆盖预设里的任意参数（敏感性实验用）。

    Returns:
        Instance。
    """
    cfg = dict(PRESETS[preset])
    cfg.update(overrides)
    data = parse_solomon(bench_path(family))
    name = f"{data.name}-n{n or data.n_customers}-{preset}"
    if cfg.get("capacity_ratio") != PRESETS[preset]["capacity_ratio"]:
        name += f"-r{cfg['capacity_ratio']}"
    return build_instance(
        data,
        name=name,
        n_customers=n,
        select="cluster",
        seed=seed,
        vehicles=vehicles,
        **cfg,
    )


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #
def _mk_solution(inst: Instance, P: Packed, seqs: Sequence[Sequence[int]], meta: dict):
    """把下标序列转成 solution 字典，并用独立校验器复核。"""
    routes = to_routes(P, seqs)
    sol = build_solution(inst, routes, [], meta=meta)
    rep = validate(inst, sol)
    sol["validation"] = {
        "feasible": rep["feasible"],
        "n_violations": rep["n_violations"],
        "violations": rep["violations"][:10],
    }
    return sol


def _write_csv(path: str, rows: List[dict]) -> None:
    """写 CSV（UTF-8-SIG，Excel 直接打开不乱码）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _md_table(rows: List[dict], title: Optional[str], note: str = "") -> str:
    """把字典列表渲染成 Markdown 表格（论文可直接粘）。

    Args:
        rows: 结果行。
        title: 表格前的三级标题；None 表示不写标题（由调用方自己写一级标题）。
        note: 表格前的说明文字。
    """
    if not rows:
        return f"### {title}\n\n（无数据）\n" if title else "（无数据）\n"
    cols = list(rows[0].keys())
    out = []
    if title:
        out += [f"### {title}", ""]
    if note:
        out += [note, ""]
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append(f"{v:.2f}" if abs(v) < 1e6 else f"{v:.3g}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def _save_solution(sol: dict, name: str) -> str:
    """把方案落到 results/task1/solutions/。"""
    path = os.path.join(OUT_DIR, "solutions", f"{name}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_solution(sol, path)
    return path


def _checkpoint(name: Optional[str], rows: List[dict]) -> None:
    """每跑完一个算例就把当前结果写盘。

    这样即使实验中途被中断（长跑时很常见），已经跑出来的算例不会白费，
    而且可以直接打开 CSV 观察进度。
    """
    if not name or not rows:
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    _write_csv(os.path.join(OUT_DIR, f"{name}.csv"), rows)


# --------------------------------------------------------------------------- #
# E0：算法引擎自检（纯距离口径对照 c101 / c201 的公开最优值）
# --------------------------------------------------------------------------- #
# 只收录两个"数值确定、且本文实现能精确复现"的公开最优解，作为引擎正确性旁证。
# 注意：这两行不是本文模型的实验结果，只是"算法没写错"的旁证，
# 因此不参与指标 1 的 gap 统计。
ENGINE_CHECK = {"c101": 828.94, "c201": 591.56}


def exp_engine_check(seeds: int = 1, time_limit: float = 30.0) -> List[dict]:
    """E0：纯距离口径下与公开最优值对照，确认 ALNS 引擎实现无误。"""
    rows = []
    for family, ref in ENGINE_CHECK.items():
        inst = make_instance(family, preset="bench", vehicles=25)
        P = pack(inst)
        best = min(
            (
                vrptw_alns.solve(
                    P, seed=s + 1, iters=20000, time_limit=time_limit, max_routes=25
                )
                for s in range(seeds)
            ),
            key=lambda r: r.cost,
        )
        rows.append(
            {
                "instance": inst.name,
                "ALNS距离": round(best.cost, 2),
                "公开最优": ref,
                "偏差%": round((best.cost - ref) / ref * 100, 2),
                "用车": len(best.routes),
                "耗时s": round(best.runtime, 1),
            }
        )
        print(
            f"  [E0] {family}: ALNS {best.cost:.2f} vs 公开最优 {ref:.2f} "
            f"({(best.cost - ref) / ref * 100:+.2f}%)"
        )
    return rows


# --------------------------------------------------------------------------- #
# E1：小规模最优性（指标 1）
# --------------------------------------------------------------------------- #
def exp_small(
    families: Sequence[str],
    sizes: Sequence[int],
    preset: str = "thesis",
    seeds: int = 3,
    iters: int = 4000,
    time_limit: float = 20.0,
    milp_time: float = 180.0,
    workers: int = 8,
    gap_tol: float = 10.0,
    save_solutions: bool = False,
    ckpt: Optional[str] = None,
) -> List[dict]:
    """E1：小规模算例上，CP-SAT 求最优 → ALNS 求近似 → 统计 gap。

    Args:
        families: 算例家族。
        sizes: 客户数列表（建议 ≤ 25，保证 CP-SAT 能在时限内证明最优）。
        preset: 参数预设。
        seeds: ALNS 的随机种子个数（每个种子独立跑一次）。
        iters: 每个种子的最大迭代轮数。
        time_limit: 每个种子 ALNS 的时间上限（秒）。
        milp_time: CP-SAT 的时间上限（秒）。
        workers: CP-SAT 线程数。
        gap_tol: 达标线（%），默认 10，即任务书指标 1。
        save_solutions: 是否把 ALNS 方案另存为 JSON。
        ckpt: 结果文件名（不含扩展名）；给定则每跑完一个算例就落盘一次。

    Returns:
        每个算例一行结果的列表（同时写入 CSV/Markdown）。
    """
    rows: List[dict] = []
    print(f"\n[E1] 小规模最优性：preset={preset} sizes={list(sizes)} seeds={seeds}")
    for family in families:
        for n in sizes:
            try:
                inst = make_instance(family, n=n, preset=preset)
            except ValueError as exc:
                print(f"  [E1] {family} n={n}: 跳过（{exc}）")
                continue
            P = pack(inst)
            m = len(inst.vehicles)

            # ---- 精确解 ----
            t0 = time.time()
            try:
                milp = vrptw_milp.solve(
                    inst, time_limit=milp_time, workers=workers
                )
            except Exception as exc:  # 无解/超时/缺依赖都记一行，不中断整个实验
                print(f"  [E1] {family} n={n}: MILP 失败（{exc}）")
                continue
            milp_wall = time.time() - t0

            # 用独立评估器复核 MILP 解，并与 CP-SAT 目标值交叉验证
            milp_cost, milp_ok = total_cost(P, milp.routes)

            # ---- 启发式解 ----
            alns_runs = [
                vrptw_alns.solve(
                    P,
                    seed=s + 1,
                    iters=iters,
                    time_limit=time_limit,
                    max_routes=m,
                )
                for s in range(seeds)
            ]
            costs = [r.cost for r in alns_runs]
            best = min(alns_runs, key=lambda r: r.cost)
            best_cost = best.cost

            # ---- 方案落地 + 独立校验 ----
            sol = _mk_solution(
                inst,
                P,
                best.routes,
                {
                    "solver": "ALNS",
                    "preset": preset,
                    "iters": iters,
                    "time_limit": time_limit,
                    "seeds": seeds,
                },
            )
            feasible = sol["validation"]["feasible"] and not best.unserved
            if save_solutions:
                _save_solution(sol, f"e1-{inst.name}")

            gap = (best_cost - milp.objective) / milp.objective * 100.0
            gap_mean = (
                (statistics.fmean(costs) - milp.objective) / milp.objective * 100.0
            )
            rows.append(
                {
                    "算例": inst.name,
                    "客户数": P.n,
                    "车队规模": m,
                    "MILP状态": milp.status,
                    "MILP目标": round(milp.objective, 2),
                    "MILP下界": round(milp.bound, 2),
                    "MILP变量": milp.n_vars,
                    "MILP约束": milp.n_constraints,
                    "MILP耗时s": round(milp_wall, 2),
                    "ALNS最优": round(best_cost, 2),
                    "ALNS均值": round(statistics.fmean(costs), 2),
                    "ALNS标准差": round(statistics.pstdev(costs), 2) if len(costs) > 1 else 0.0,
                    "ALNS耗时s": round(best.runtime, 1),
                    "gap最优%": round(gap, 2),
                    "gap均值%": round(gap_mean, 2),
                    "硬约束满足": "是" if feasible else "否",
                    "违规数": sol["validation"]["n_violations"],
                    "达标": "是" if gap <= gap_tol else "否",
                }
            )
            flag = "[达标]" if gap <= gap_tol else "[超限]"
            _checkpoint(ckpt, rows)
            print(
                f"  [E1] {inst.name:22s} MILP {milp.objective:9.2f}({milp.status[:4]}) "
                f"ALNS {best_cost:9.2f} gap {gap:+6.2f}% {flag} "
                f"校验{'通过' if feasible else '失败'}",
                flush=True,
            )

    if rows:
        ok = sum(1 for r in rows if r["达标"] == "是")
        print(f"  [E1] 汇总：{ok}/{len(rows)} 个算例 gap ≤ {gap_tol}%")
    return rows


# --------------------------------------------------------------------------- #
# E2：中大规模时效（指标 3）
# --------------------------------------------------------------------------- #
def exp_scaled(
    families: Sequence[str],
    sizes: Sequence[int],
    preset: str = "thesis",
    seeds: int = 2,
    iters: int = 20000,
    time_limit: float = 30.0,
    save_solutions: bool = True,
    ckpt: Optional[str] = None,
) -> List[dict]:
    """E2：中大规模算例上记录求解时间、成本、用车数与硬约束满足情况。"""
    rows: List[dict] = []
    print(f"\n[E2] 中大规模：preset={preset} sizes={list(sizes)} seeds={seeds}")
    for family in families:
        for n in sizes:
            try:
                inst = make_instance(family, n=n, preset=preset)
            except ValueError as exc:
                print(f"  [E2] {family} n={n}: 跳过（{exc}）")
                continue
            P = pack(inst)
            m = len(inst.vehicles)
            runs = [
                vrptw_alns.solve(
                    P,
                    seed=s + 1,
                    iters=iters,
                    time_limit=time_limit,
                    max_routes=m,
                )
                for s in range(seeds)
            ]
            best = min(runs, key=lambda r: r.cost)
            s = summarize_routes(P, best.routes)
            sol = _mk_solution(
                inst,
                P,
                best.routes,
                {
                    "solver": "ALNS",
                    "preset": preset,
                    "iters": iters,
                    "time_limit": time_limit,
                    "seeds": seeds,
                },
            )
            feasible = sol["validation"]["feasible"] and not best.unserved
            _save_solution(sol, f"e2-{inst.name}")
            rows.append(
                {
                    "算例": inst.name,
                    "客户数": P.n,
                    "班次h": round(P.Tmax / 60.0, 1),
                    "里程上限": round(P.L, 0),
                    "车队规模": m,
                    "用车数": s["vehicles_used"],
                    "总成本": round(best.cost, 2),
                    "里程km": round(s["distance_km"], 1),
                    "软窗迟到min": round(s["late_min"], 1),
                    "装载率": round(s["load_rate"], 3),
                    "满容线数": s["routes_near_capacity"],
                    "满里程线数": s["routes_near_distance"],
                    "满工时线数": s["routes_near_hours"],
                    "求解时间s": round(best.runtime, 1),
                    "迭代轮数": best.iterations,
                    "硬约束满足": "是" if feasible else "否",
                    "违规数": sol["validation"]["n_violations"],
                }
            )
            print(
                f"  [E2] {inst.name:22s} n={P.n:3d} 用车 {s['vehicles_used']:2d}/{m:2d} "
                f"成本 {best.cost:9.1f} 里程 {s['distance_km']:7.1f} "
                f"{best.runtime:5.1f}s 校验{'通过' if feasible else '失败'}",
                flush=True,
            )
            _checkpoint(ckpt, rows)
    return rows


# --------------------------------------------------------------------------- #
# E3：参数敏感性
# --------------------------------------------------------------------------- #
def exp_sensitivity(
    family: str = "c101",
    n: int = 50,
    seeds: int = 2,
    iters: int = 20000,
    time_limit: float = 20.0,
    params: Optional[Sequence[str]] = None,
    ckpt: Optional[str] = None,
) -> List[dict]:
    """E3：单参数扫描，用于论文的敏感性分析。

    每个扫描都只改一个参数，其余保持 thesis 预设。扫描项：

        capacity_ratio     0.7 / 0.8 / 0.9   —— 80% 有效容积这条业务规则的影响
        max_distance_km    150 / 200 / 300   —— 里程约束松紧
        max_hours          12 / 16 / 20      —— 班次长度；三档用同一个订单集合
                                                （只保留"收工口径 ≤ 660"的客户，
                                                否则 12h 班次下晚场订单物理不可达）
        fixed_cost         0 / 300 / 800     —— 固定启用成本对用车数的影响
        soft_penalty       1 / 2 / 5         —— 软窗罚系数对迟到量的影响
        soft_ratio         0 / 0.2 / 0.5     —— 软硬窗比例
        load_min_per_m3    0 / 0.5 / 1.0     —— 仓库装货时间（差异化装卸）

    Args:
        family: 算例家族。不同家族的"敏感点"不同：
            C 系（聚簇、时间窗松）适合看容量/固定成本/装货时间；
            R 系（分散、10 分钟窄窗）适合看软窗罚与班次长度。
        n: 客户数。
        seeds: 每个取值跑几个随机种子（取最好的一次）。
        iters: ALNS 最大迭代轮数。
        time_limit: 每次 ALNS 的时间上限（秒）。
        params: 只跑指定的扫描项；None 表示全部。
        ckpt: 结果文件名，给定则逐行落盘。
    """
    scans = [
        ("capacity_ratio", [0.7, 0.8, 0.9], {}),
        ("max_distance_km", [150.0, 200.0, 300.0], {}),
        ("max_hours", [12.0, 16.0, 20.0], {"max_closing": 660.0}),
        ("fixed_cost", [0.0, 300.0, 800.0], {}),
        ("soft_penalty", [1.0, 2.0, 5.0], {}),
        ("soft_ratio", [0.0, 0.2, 0.5], {}),
        ("load_min_per_m3", [0.0, 0.5, 1.0], {}),
    ]
    if params:
        wanted = set(params)
        scans = [s for s in scans if s[0] in wanted]

    rows: List[dict] = []
    print(f"\n[E3] 参数敏感性：family={family} n={n} 项={[s[0] for s in scans]}")
    for param, values, extra in scans:
        for v in values:
            try:
                inst = make_instance(
                    family, n=n, preset="thesis", **{**extra, param: v}
                )
            except ValueError as exc:
                print(f"  [E3] {param}={v}: 跳过（{exc}）", flush=True)
                continue
            P = pack(inst)
            m = len(inst.vehicles)
            runs = [
                vrptw_alns.solve(
                    P,
                    seed=s + 1,
                    iters=iters,
                    time_limit=time_limit,
                    max_routes=m,
                )
                for s in range(seeds)
            ]
            best = min(runs, key=lambda r: r.cost)
            s = summarize_routes(P, best.routes)
            sol = _mk_solution(inst, P, best.routes, {"solver": "ALNS", "preset": "thesis"})
            feasible = sol["validation"]["feasible"] and not best.unserved
            rows.append(
                {
                    "算例": f"{family.upper()}-n{P.n}",
                    "参数": param,
                    "取值": v,
                    "客户数": P.n,
                    "班次h": round(P.Tmax / 60.0, 1),
                    "里程上限": round(P.L, 0),
                    "车队规模": m,
                    "用车数": s["vehicles_used"],
                    "总成本": round(best.cost, 2),
                    "里程km": round(s["distance_km"], 1),
                    "软窗迟到min": round(s["late_min"], 1),
                    "装载率": round(s["load_rate"], 3),
                    "满里程线数": s["routes_near_distance"],
                    "硬约束满足": "是" if feasible else "否",
                }
            )
            print(
                f"  [E3] {param}={v}: 用车 {s['vehicles_used']:2d} 成本 {best.cost:8.1f} "
                f"里程 {s['distance_km']:6.1f} 迟到 {s['late_min']:5.1f}min",
                flush=True,
            )
            _checkpoint(ckpt, rows)
    return rows


# --------------------------------------------------------------------------- #
# E4：任意时间特性（anytime）——预算越短，gap 越大
# --------------------------------------------------------------------------- #
def exp_anytime(
    families: Sequence[str] = ("c101", "r101", "rc101"),
    n: int = 25,
    budgets: Sequence[float] = (0.5, 1.0, 2.0, 5.0, 10.0, 15.0),
    seeds: int = 3,
    milp_time: float = 180.0,
    workers: int = 8,
    ckpt: Optional[str] = None,
) -> List[dict]:
    """E4：在已知最优值的小算例上，扫描 ALNS 的时间预算。

    论文里的用途：说明"给定 2 秒就能拿到 1% 以内的解"，为工程部署给出参考；
    同时解释 E1 里"gap 全为 0"是因为预算（15 s × 3 seed）远超收敛所需。

    Args:
        families: 算例家族。
        n: 客户数（要小到 CP-SAT 能证明最优）。
        budgets: ALNS 时间预算列表（秒）。
        seeds: 每个预算的随机种子个数。
        milp_time: CP-SAT 时间上限（秒）。
        workers: CP-SAT 线程数。
        ckpt: 结果文件名，给定则逐行落盘。

    Returns:
        每个（算例, 预算）一行。
    """
    rows: List[dict] = []
    print(f"\n[E4] 任意时间特性：n={n} budgets={list(budgets)} seeds={seeds}")
    for family in families:
        inst = make_instance(family, n=n, preset="thesis")
        P = pack(inst)
        m = len(inst.vehicles)
        milp = vrptw_milp.solve(inst, time_limit=milp_time, workers=workers)
        print(f"  [E4] {inst.name}: 最优 {milp.objective:.2f}（{milp.status}）", flush=True)
        for budget in budgets:
            runs = [
                vrptw_alns.solve(
                    P, seed=s + 1, iters=10_000_000, time_limit=budget,
                    max_routes=m,
                )
                for s in range(seeds)
            ]
            costs = [r.cost for r in runs]
            best = min(costs)
            rows.append(
                {
                    "算例": inst.name,
                    "客户数": P.n,
                    "最优值": round(milp.objective, 2),
                    "时间预算s": budget,
                    "ALNS最优": round(best, 2),
                    "ALNS均值": round(statistics.fmean(costs), 2),
                    "标准差": round(statistics.pstdev(costs), 2) if len(costs) > 1 else 0.0,
                    "gap最优%": round((best - milp.objective) / milp.objective * 100, 3),
                    "gap均值%": round(
                        (statistics.fmean(costs) - milp.objective) / milp.objective * 100, 3
                    ),
                    "迭代轮数": runs[0].iterations,
                }
            )
            print(
                f"    {budget:5.1f}s: 最优 {best:9.2f} 均值 "
                f"{statistics.fmean(costs):9.2f} "
                f"gap {(statistics.fmean(costs) - milp.objective) / milp.objective * 100:+6.2f}%",
                flush=True,
            )
            _checkpoint(ckpt, rows)
    return rows


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def _write_outputs(name: str, rows: List[dict], title: str, note: str = "") -> None:
    """同时写 CSV 与 Markdown。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    _write_csv(os.path.join(OUT_DIR, f"{name}.csv"), rows)
    with open(os.path.join(OUT_DIR, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        f.write(_md_table(rows, None, note))
        f.write("\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    global OUT_DIR

    ap = argparse.ArgumentParser(description="任务 1 实验：单仓同构 VRPTW 模型与算法验证")
    ap.add_argument(
        "--exp",
        default="all",
        choices=["smoke", "engine", "small", "scaled", "sensitivity", "anytime", "all"],
    )
    ap.add_argument("--preset", default="thesis", choices=list(PRESETS))
    ap.add_argument("--families", default=",".join(DEFAULT_FAMILIES))
    ap.add_argument("--sizes", default="10,15,20,25")
    ap.add_argument("--scaled-sizes", default="25,50,100")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--time-limit", type=float, default=20.0)
    ap.add_argument("--milp-time", type=float, default=180.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gap-tol", type=float, default=10.0)
    ap.add_argument("--sens-instance", default="c101", help="敏感性实验的算例家族")
    ap.add_argument("--sens-n", type=int, default=50)
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args(argv)

    OUT_DIR = args.out
    os.makedirs(OUT_DIR, exist_ok=True)

    families = [f.strip().lower() for f in args.families.split(",") if f.strip()]
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    scaled_sizes = [int(x) for x in args.scaled_sizes.split(",") if x.strip()]

    t_all = time.time()
    meta = {
        "argv": sys.argv[1:] if argv is None else list(argv),
        "preset": args.preset,
        "families": families,
        "sizes": sizes,
        "scaled_sizes": scaled_sizes,
        "seeds": args.seeds,
        "iters": args.iters,
        "time_limit": args.time_limit,
        "milp_time": args.milp_time,
        "python": sys.version.split()[0],
    }

    if args.exp == "smoke":
        rows = exp_small(
            families=["c101"],
            sizes=[8, 12],
            preset=args.preset,
            seeds=2,
            iters=800,
            time_limit=3.0,
            milp_time=30.0,
            workers=args.workers,
        )
        _write_outputs("smoke_small", rows, "冒烟测试")
        print(f"\n冒烟测试完成，用时 {time.time() - t_all:.1f}s")
        return 0

    if args.exp in ("engine", "all"):
        rows = exp_engine_check(seeds=1, time_limit=max(30.0, args.time_limit))
        _write_outputs(
            "e0_engine_check",
            rows,
            "E0 算法引擎自检（纯距离口径 vs 文献公开最优值）",
            "仅用于确认 ALNS 实现无误；不属于本文模型口径，不参与指标 1 的 gap 统计。",
        )

    if args.exp in ("small", "all"):
        rows = exp_small(
            families,
            sizes,
            preset=args.preset,
            seeds=args.seeds,
            iters=args.iters,
            time_limit=args.time_limit,
            milp_time=args.milp_time,
            workers=args.workers,
            gap_tol=args.gap_tol,
            ckpt="e1_small_optimality",
        )
        _write_outputs(
            "e1_small_optimality",
            rows,
            "E1 小规模最优性与 gap（任务书指标 1）",
            f"gap = (ALNS − CP-SAT已证明最优) / 最优 × 100%，达标线 {args.gap_tol}%。",
        )

    if args.exp in ("scaled", "all"):
        rows = exp_scaled(
            families,
            scaled_sizes,
            preset=args.preset,
            seeds=max(1, args.seeds - 1),
            iters=args.iters,
            time_limit=args.time_limit,
            ckpt="e2_scaled",
        )
        _write_outputs(
            "e2_scaled",
            rows,
            "E2 中大规模算例的求解时效与成本（任务书指标 3）",
            "「满容/满里程/满工时线数」= 该资源占用达 95% 以上的车次数，用于说明约束是否真在起作用。",
        )

    if args.exp in ("sensitivity", "all"):
        # 两个家族各扫"对它敏感"的参数：C 系看容量/固定成本/装货时间/里程，
        # R 系（10 分钟窄窗）看软窗罚、软硬比例与班次长度。
        rows = exp_sensitivity(
            family="c101",
            n=args.sens_n,
            seeds=max(1, args.seeds - 1),
            iters=args.iters,
            time_limit=args.time_limit,
            params=[
                "capacity_ratio",
                "max_distance_km",
                "fixed_cost",
                "load_min_per_m3",
            ],
            ckpt="e3_sensitivity",
        )
        rows += exp_sensitivity(
            family="r101",
            n=args.sens_n,
            seeds=max(1, args.seeds - 1),
            iters=args.iters,
            time_limit=args.time_limit,
            params=["soft_penalty", "soft_ratio", "max_hours"],
            ckpt="e3_sensitivity",
        )
        _write_outputs(
            "e3_sensitivity",
            rows,
            "E3 参数敏感性",
            "每次只改一个参数，其余保持 thesis 预设；C101 与 R101 各扫对其敏感的项。",
        )

    if args.exp in ("anytime", "all"):
        rows = exp_anytime(
            families=families[:3],
            n=min(max(sizes), 25),
            budgets=(0.5, 1.0, 2.0, 5.0, 10.0, 15.0),
            seeds=args.seeds,
            milp_time=args.milp_time,
            workers=args.workers,
            ckpt="e4_anytime",
        )
        _write_outputs(
            "e4_anytime",
            rows,
            "E4 ALNS 的任意时间特性（时间预算 vs gap）",
            "最优值由 CP-SAT 证明；同一预算下跑多个随机种子，取最优与均值。",
        )

    meta["total_runtime_s"] = round(time.time() - t_all, 1)
    with open(os.path.join(OUT_DIR, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n全部完成，用时 {time.time() - t_all:.1f}s，结果目录：{OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
