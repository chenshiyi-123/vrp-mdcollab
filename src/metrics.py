"""指标计算与方案导出。

职责：
- 把求解器内部的 Route 列表转换成统一的 solution.json 结构；
- 计算论文表 2 所需的全部指标（成本、里程、空驶率、用车数、准点率、装载率等）；
- 提供独立调度 vs 跨仓协同的对比表文本。

solution.json 是三方共用的契约：
- 可视化系统读它画地图和甘特图；
- validator.py 读它做独立校验；
- 实验脚本读它出论文表格。

单位约定：
- 成本：元；距离：km；时间：分钟；体积：m³；比例：小数（0.85 表示 85%）。
"""
from __future__ import annotations

import json
from typing import Dict, List

from evaluator import Route, evaluate_route
from instance import Instance


def build_solution(
    inst: Instance,
    routes: List[Route],
    unserved: List[str] | None = None,
    meta: dict | None = None,
) -> dict:
    """把内部路线结构转换为 solution.json 字典。

    Args:
        inst: 算例对象。
        routes: 求解器输出的车次列表。空订单的车次会被跳过。
        unserved: 压单订单 id 列表。None 等价于空列表。
        meta: 求解元信息（算法名、是否允许协同、迭代次数、随机种子、运行时间等），
            原样写入 solution["solver"]，供实验脚本和可视化展示。

    Returns:
        solution 字典，包含 instance、solver、routes、unserved、metrics 五个键。
        每个 route 含车辆、归属仓、装货仓、车型、出发/返回时刻、工时、里程、
        空驶里程、装载体积、装载率、成本、订单顺序、逐停靠点时刻。

    Raises:
        ValueError: 任一路线经 evaluate_route 判定不可行。
            这意味着求解器输出了内部认为可行、但评估器认为不可行的路线，
            属于求解器与评估器口径不一致的严重 bug，应直接中断而不是静默跳过。

    Note:
        metrics["total_cost"] = 配送成本 + 压单惩罚。
        metrics["route_cost"] = 仅配送成本，不含压单惩罚。
        论文里报"运输成本"时应明确用哪一个。
    """
    unserved = list(unserved or [])
    # 注意：第一个元素是路线明细列表，其余是累加型标量，不要写成同一个初始值。
    out: List[dict] = []
    total_cost, total_dist, deadhead, late, penalty = 0.0, 0.0, 0.0, 0.0, 0.0
    used_vehicles, support_routes = 0, 0
    volume = 0.0

    for r in routes:
        if not r.orders:
            continue
        ev = evaluate_route(inst, r)
        if not ev.feasible:
            raise ValueError(
                f"不可行车次 {r.vehicle}->{r.target}: {ev.reason}"
            )
        v = inst.vehicles[r.vehicle]
        total_cost += ev.cost
        total_dist += ev.distance_km
        deadhead += ev.deadhead_km
        late += ev.late_min
        penalty += ev.penalty
        volume += ev.volume_m3
        used_vehicles += 1
        # 装货仓不等于归属仓，说明这是一次跨仓调拨。
        if r.target != v.home:
            support_routes += 1
        out.append(
            {
                "vehicle": r.vehicle,
                "home": v.home,
                "target": r.target,
                "type": v.vtype,
                "depart": ev.depart,
                "return": ev.ret,
                "work_hours": round(ev.work_hours, 2),
                "distance_km": round(ev.distance_km, 2),
                "deadhead_km": round(ev.deadhead_km, 2),
                "volume_m3": round(ev.volume_m3, 2),
                # 装载率 = 实际装载体积 ÷ 有效容积（已乘 capacity_ratio）。
                "load_rate": round(
                    ev.volume_m3 / (v.capacity_m3 * inst.capacity_ratio), 3
                ),
                "cost": round(ev.cost, 1),
                "orders": list(r.orders),
                "stops": [
                    {
                        "order": s.order,
                        "arrive": round(s.arrive, 1),
                        "start": round(s.start, 1),
                        "leave": round(s.leave, 1),
                        "late_min": round(s.late_min, 1),
                    }
                    for s in ev.stops
                ],
            }
        )

    # 准点统计只覆盖被服务的停靠点，不包含压单订单。
    on_time = sum(1 for r in out for s in r["stops"] if s["late_min"] == 0)
    n_stops = sum(len(r["stops"]) for r in out)

    # 分母是"已启用车辆的有效容积之和"，不是全部车辆。
    # 未启用的车不参与装载率计算，否则装载率会被闲置车稀释。
    cap_used = sum(inst.capacity_of(r["vehicle"]) for r in out) or 1.0

    unserved_cost = len(unserved) * inst.unserved_penalty

    return {
        "instance": inst.name,
        "solver": meta or {},
        "routes": out,
        "unserved": unserved,
        "metrics": {
            "total_cost": round(total_cost + unserved_cost, 1),
            "route_cost": round(total_cost, 1),
            "unserved": len(unserved),
            "unserved_cost": round(unserved_cost, 1),
            "distance_km": round(total_dist, 1),
            "deadhead_km": round(deadhead, 1),
            # 空驶率 = 空驶里程 ÷ 总里程。总里程为 0 时返回 0。
            "deadhead_rate": (
                round(deadhead / total_dist, 3) if total_dist else 0.0
            ),
            "vehicles_used": used_vehicles,
            "support_routes": support_routes,
            "load_rate": round(volume / cap_used, 3),
            "on_time_rate": round(on_time / n_stops, 3) if n_stops else 1.0,
            "late_min": round(late, 1),
            "penalty": round(penalty, 1),
            "n_orders": n_stops,
        },
    }


def save_solution(sol: dict, path: str) -> None:
    """把 solution 字典保存为 UTF-8 JSON 文件，缩进 2，保留中文。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sol, f, ensure_ascii=False, indent=2)


def compare_table(rows: List[Dict[str, float]]) -> str:
    """生成独立调度 vs 跨仓协同的对比表文本。

    Args:
        rows: 长度为 2 的列表，rows[0] 为独立调度指标，rows[1] 为协同调度指标。
            每项是 build_solution 返回的 metrics 字典。

    Returns:
        多行文本表格，列为"指标 / 独立 / 协同 / 变化"。
        "变化"列 = (协同 − 独立) ÷ 独立。
        指标方向由 better 字段标注（down 表示越小越好，up 表示越大越好），
        但当前实现只打印数值变化，没有用 better 做颜色或符号判断。

    Note:
        当独立值为 0 时，变化率直接返回 0.0。
        这意味着"独立压单 0 单、协同压单 0 单"和"独立压单 0 单、协同压单 5 单"
        都会显示变化 0%，后者具有误导性。看表时请同时看绝对值和压单数。
    """
    head = f"{'指标':<12}{'独立':>12}{'协同':>12}{'变化':>12}"
    lines = [head, "-" * len(head)]
    for key, label, better in [
        ("total_cost", "总成本", "down"),
        ("route_cost", "配送成本", "down"),
        ("unserved", "压单数", "down"),
        ("distance_km", "总里程km", "down"),
        ("deadhead_km", "空驶km", "down"),
        ("vehicles_used", "用车数", "down"),
        ("late_min", "软窗迟到min", "down"),
        ("on_time_rate", "准点率", "up"),
        ("load_rate", "装载率", "up"),
    ]:
        a, b = rows[0].get(key, 0), rows[1].get(key, 0)
        delta = (b - a) / a if a else 0.0
        lines.append(f"{label:<12}{a:>12.3g}{b:>12.3g}{delta:>11.1%}")
    return "\n".join(lines)