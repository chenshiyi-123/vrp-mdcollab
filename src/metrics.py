"""指标计算 + 方案导出：论文表 2 的那几列全部在这里生成。"""
from __future__ import annotations

import json
from typing import Dict, List

from evaluator import Route, evaluate_route
from instance import Instance


def build_solution(inst: Instance, routes: List[Route], unserved: List[str] | None = None,
                   meta: dict | None = None) -> dict:
    """把内部路线结构落成 solution.json（地图、甘特图、校验器共用同一份）。"""
    unserved = list(unserved or [])
    out, total_cost, total_dist, deadhead, late, penalty = [], 0.0, 0.0, 0.0, 0.0, 0.0
    used_vehicles, support_routes = 0, 0
    volume = 0.0

    for r in routes:
        if not r.orders:
            continue
        ev = evaluate_route(inst, r)
        if not ev.feasible:
            raise ValueError(f"不可行车次 {r.vehicle}->{r.target}: {ev.reason}")
        v = inst.vehicles[r.vehicle]
        total_cost += ev.cost
        total_dist += ev.distance_km
        deadhead += ev.deadhead_km
        late += ev.late_min
        penalty += ev.penalty
        volume += ev.volume_m3
        used_vehicles += 1
        if r.target != v.home:
            support_routes += 1
        out.append({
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
            "load_rate": round(ev.volume_m3 / (v.capacity_m3 * inst.capacity_ratio), 3),
            "cost": round(ev.cost, 1),
            "orders": list(r.orders),
            "stops": [
                {"order": s.order, "arrive": round(s.arrive, 1), "start": round(s.start, 1),
                 "leave": round(s.leave, 1), "late_min": round(s.late_min, 1)}
                for s in ev.stops
            ],
        })

    on_time = sum(1 for r in out for s in r["stops"] if s["late_min"] == 0)
    n_stops = sum(len(r["stops"]) for r in out)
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
            "deadhead_rate": round(deadhead / total_dist, 3) if total_dist else 0.0,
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
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sol, f, ensure_ascii=False, indent=2)


def compare_table(rows: List[Dict[str, float]]) -> str:
    """独立 vs 协同 对比表（论文表 2 的雏形）。"""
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
