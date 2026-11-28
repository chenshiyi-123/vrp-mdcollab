"""任务 1 的图件脚本：路径图、收敛曲线、规模-成本/时间曲线。

论文第 3 章需要三张图：
    图 3-1  单仓配送路径图（论文里放一张 n=50 或 n=100 的结果）
    图 3-2  ALNS 收敛曲线（展示"随迭代快速下降并趋于平台"）
    图 3-3  求解时间与成本随规模的变化（指标 3 的可视化）

用法::

    python src/plot_task1.py --all                     # 三张图一次出（推荐）
    python src/plot_task1.py --routes                 # 只画路径图（默认 c101 n=50）
    python src/plot_task1.py --convergence            # 只画收敛曲线
    python src/plot_task1.py --scaling                # 只画规模曲线
    python src/plot_task1.py --all --family r101 --n 50

图片默认写到 results/task1/figs/*.png。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

import matplotlib

matplotlib.use("Agg")  # 无界面后端，避免服务器/批处理环境下弹窗
import matplotlib.pyplot as plt  # noqa: E402

from solomon import parse_solomon  # noqa: E402
from vrptw_core import pack  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "task1")
FIGS = os.path.join(RES, "figs")

# 中文字体：Windows 自带雅黑/黑体；缺失时退回 DejaVu（英文正常、中文会变成方框）。
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd",
    "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
]


def _solve(family: str, n: int, seed: int, time_limit: float):
    """跑一次 ALNS，返回 (inst, Packed, ALNSResult)。"""
    import experiments
    import vrptw_alns

    inst = experiments.make_instance(family, n=n, preset="thesis")
    P = pack(inst)
    res = vrptw_alns.solve(
        P, seed=seed, iters=200000, time_limit=time_limit,
        max_routes=len(inst.vehicles),
    )
    return inst, P, res


def plot_routes(family: str = "c101", n: int = 50, seed: int = 1,
                time_limit: float = 20.0) -> str:
    """画单仓配送路径图：仓库为黑色方块，每条车次一种颜色。"""
    inst, P, res = _solve(family, n, seed, time_limit)

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    # 仓库
    dep = inst.depots["D0"]
    ax.scatter([dep.x], [dep.y], marker="s", s=180, c="black", zorder=5,
               label="仓库")
    for k, route in enumerate(res.routes):
        color = COLORS[k % len(COLORS)]
        xs = [dep.x] + [inst.orders[P.ids[i]].x for i in route] + [dep.x]
        ys = [dep.y] + [inst.orders[P.ids[i]].y for i in route] + [dep.y]
        ax.plot(xs, ys, "-o", color=color, linewidth=1.3, markersize=3.2,
                alpha=0.9)
    # 未在路线中的点（正常为空，防御性画出来，说明有订单没被服务）
    served = {i for r in res.routes for i in r}
    rest = [i for i in range(1, P.n + 1) if i not in served]
    if rest:
        ax.scatter(
            [inst.orders[P.ids[i]].x for i in rest],
            [inst.orders[P.ids[i]].y for i in rest],
            s=18, c="gray", marker="x", label="未服务",
        )

    ax.set_title(
        f"{inst.name}　用车 {len(res.routes)} 辆　成本 {res.cost:.1f} 元　"
        f"里程 {sum(P.evaluate(r).dist for r in res.routes):.0f} km",
        fontsize=10,
    )
    ax.set_xlabel("x 坐标")
    ax.set_ylabel("y 坐标")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="best", fontsize=8, frameon=False)
    fig.tight_layout()

    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, f"fig_routes_{family}_n{n}.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [图] 路径图 → {path}")
    return path


def plot_convergence(family: str = "c101", n: int = 100, seed: int = 1,
                     time_limit: float = 20.0) -> str:
    """画 ALNS 收敛曲线（历史最优成本随迭代的变化）。"""
    inst, P, res = _solve(family, n, seed, time_limit)

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(range(len(res.history)), res.history, color="#1f77b4", linewidth=1.6)
    ax.set_title(
        f"ALNS 收敛曲线　{inst.name}（{res.iterations} 轮 / {res.runtime:.1f}s）",
        fontsize=10,
    )
    ax.set_xlabel("迭代轮数")
    ax.set_ylabel("历史最优目标值（元）")
    ax.grid(alpha=0.25, linestyle=":")
    # 标注起点与终点，便于论文正文引用具体数字
    ax.annotate(f"初始 {res.history[0]:.0f}", xy=(0, res.history[0]),
                xytext=(8, 6), textcoords="offset points", fontsize=8)
    ax.annotate(f"最优 {res.history[-1]:.0f}",
                xy=(len(res.history) - 1, res.history[-1]),
                xytext=(-70, 12), textcoords="offset points", fontsize=8)
    fig.tight_layout()

    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, f"fig_convergence_{family}_n{n}.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [图] 收敛曲线 → {path}")
    return path


def _read_csv(name: str) -> List[dict]:
    """读 results/task1 下的 CSV（utf-8-sig）。"""
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def plot_scaling() -> str:
    """画"规模—成本 / 规模—迭代轮数"双轴图（指标 3 的图件）。

    右图用"在固定时间预算内完成的迭代轮数"而不是墙钟时间：所有算例都跑满预算，
    直接画墙钟时间会是一条平线；迭代轮数才反映"每次迭代的代价随规模增长"。
    求解时间的绝对值见 e2_scaled.csv 的「求解时间s」列。
    """
    rows = _read_csv("e2_scaled.csv")
    if not rows:
        print("  [图] 未找到 e2_scaled.csv，请先跑 experiments.py --exp scaled")
        return ""

    # 按算例家族分组：名字形如 C101-n50-thesis
    series: dict = {}
    for r in rows:
        name = r["算例"]
        fam = name.split("-")[0]
        series.setdefault(fam, []).append(
            (int(r["客户数"]), float(r["总成本"]), float(r["迭代轮数"]))
        )
    for fam in series:
        series[fam].sort()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for idx, fam in enumerate(sorted(series)):
        xs = [t[0] for t in series[fam]]
        ys = [t[1] for t in series[fam]]
        it = [t[2] for t in series[fam]]
        c = COLORS[idx % len(COLORS)]
        axes[0].plot(xs, ys, "-o", color=c, label=fam, markersize=4)
        axes[1].plot(xs, it, "-o", color=c, label=fam, markersize=4)

    axes[0].set_title("目标值随算例规模的变化", fontsize=10)
    axes[0].set_xlabel("客户数 n")
    axes[0].set_ylabel("目标值（元）")
    axes[1].set_title("固定时间预算内完成的迭代轮数", fontsize=10)
    axes[1].set_xlabel("客户数 n")
    axes[1].set_ylabel("迭代轮数")
    for ax in axes:
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(fontsize=8, frameon=False, title="算例家族", title_fontsize=8)
    fig.tight_layout()

    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, "fig_scaling.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [图] 规模曲线 → {path}")
    return path


def plot_anytime() -> str:
    """画 E4：时间预算 vs gap（任意时间特性）。"""
    rows = _read_csv("e4_anytime.csv")
    if not rows:
        print("  [图] 未找到 e4_anytime.csv，请先跑 experiments.py --exp anytime")
        return ""

    series: dict = {}
    for r in rows:
        fam = r["算例"].split("-")[0]
        series.setdefault(fam, []).append(
            (float(r["时间预算s"]), float(r["gap均值%"]))
        )
    for fam in series:
        series[fam].sort()

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for idx, fam in enumerate(sorted(series)):
        xs = [t[0] for t in series[fam]]
        ys = [t[1] for t in series[fam]]
        ax.plot(xs, ys, "-o", color=COLORS[idx % len(COLORS)], label=fam, markersize=4)
    ax.set_xscale("log")
    ax.set_xlabel("ALNS 时间预算（秒，对数轴）")
    ax.set_ylabel("相对最优解的 gap（%）")
    ax.set_title("任意时间特性：预算越短，gap 越大", fontsize=10)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, frameon=False, title="算例家族", title_fontsize=8)
    fig.tight_layout()

    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, "fig_anytime.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [图] 任意时间曲线 → {path}")
    return path


def plot_gap() -> str:
    """画 E1 的 gap 柱状图（每个小算例一柱，横线为 10% 达标线）。"""
    rows = _read_csv("e1_small_optimality.csv")
    if not rows:
        print("  [图] 未找到 e1_small_optimality.csv，请先跑 experiments.py --exp small")
        return ""

    names = [r["算例"].replace("-thesis", "") for r in rows]
    gaps = [float(r["gap最优%"]) for r in rows]

    fig, ax = plt.subplots(figsize=(max(7.0, 0.45 * len(names)), 3.8))
    bars = ax.bar(range(len(names)), gaps, color="#4c78a8")
    for b, g in zip(bars, gaps):
        ax.text(b.get_x() + b.get_width() / 2, max(g, 0) + 0.1,
                f"{g:.1f}", ha="center", fontsize=7)
    ax.axhline(10.0, color="#d62728", linestyle="--", linewidth=1.2,
               label="达标线 10%")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("gap（%）")
    ax.set_title("ALNS 相对 CP-SAT 已证明最优解的偏差", fontsize=10)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()

    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, "fig_gap.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [图] gap 柱状图 → {path}")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="任务 1 图件生成")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--routes", action="store_true")
    ap.add_argument("--convergence", action="store_true")
    ap.add_argument("--scaling", action="store_true")
    ap.add_argument("--gap", action="store_true")
    ap.add_argument("--anytime", action="store_true")
    ap.add_argument("--family", default="c101")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--time-limit", type=float, default=20.0)
    args = ap.parse_args(argv)

    if not any([args.all, args.routes, args.convergence, args.scaling, args.gap,
                args.anytime]):
        ap.print_help()
        return 1

    if args.all or args.routes:
        plot_routes(args.family, args.n, args.seed, args.time_limit)
    if args.all or args.convergence:
        plot_convergence(args.family, max(args.n, 100), args.seed, args.time_limit)
    if args.all or args.scaling:
        plot_scaling()
    if args.all or args.gap:
        plot_gap()
    if args.all or args.anytime:
        plot_anytime()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
