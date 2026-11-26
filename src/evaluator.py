"""路线评估器：给定"车 + 目标仓 + 订单序列"，模拟时间轴并算成本。

这里把会议纪要 §4 的约束全部落成一次"仿真"：
  H2 从归属仓出发、回归属仓
  H3 调拨 = 先空驶到目标仓，装货，再配送（不允许中途串仓）
  H4 装载体积 <= 额定容积 x 80%
  H5 全天里程 <= 车型最大里程（含调拨两段空驶）
  H6 工时 <= 12h（含空驶、装货、服务、等待）
  H7 硬窗必须满足；早到可等待
  S1 软窗偏离计罚
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from instance import Instance, Order


@dataclass
class Stop:
    order: str
    arrive: float      # 到达时刻
    start: float       # 开始服务时刻（早到则等待）
    leave: float
    late_min: float    # 软窗迟到分钟（硬窗违规直接判不可行）


@dataclass
class RouteEval:
    feasible: bool
    reason: str = ""
    depart: float = 0.0
    ret: float = 0.0
    distance_km: float = 0.0
    deadhead_km: float = 0.0
    volume_m3: float = 0.0
    late_min: float = 0.0
    penalty: float = 0.0
    variable_cost: float = 0.0
    fixed_cost: float = 0.0
    stops: List[Stop] = field(default_factory=list)

    @property
    def cost(self) -> float:
        return self.fixed_cost + self.variable_cost + self.penalty

    @property
    def work_hours(self) -> float:
        return (self.ret - self.depart) / 60.0


@dataclass
class Route:
    """一条车次：车 k 到 target 仓装货，服务 orders 里的订单，回 home。"""

    vehicle: str
    target: str
    orders: List[str] = field(default_factory=list)

    def copy(self) -> "Route":
        return Route(self.vehicle, self.target, list(self.orders))


INFEASIBLE = RouteEval(False)


def evaluate_route(inst: Instance, route: Route, used: bool = True) -> RouteEval:
    v = inst.vehicles[route.vehicle]
    home = inst.depots[v.home]
    tgt = inst.depots[route.target]

    if not route.orders:
        return RouteEval(True) if not used else RouteEval(False, "空车次")

    # 货权校验：订单出货仓必须等于目标仓（H1/H2 的核心）
    vol = 0.0
    for oid in route.orders:
        o = inst.orders[oid]
        if o.depot != route.target:
            return RouteEval(False, f"订单 {oid} 出货仓为 {o.depot}，车次目标仓为 {route.target}")
        vol += o.volume_m3

    cap = inst.capacity_of(v.id)
    if vol > cap + 1e-9:
        return RouteEval(False, f"装载 {vol:.2f} 超 80% 容积 {cap:.2f}")

    clock = float(inst.day_start)
    distance = 0.0
    deadhead = 0.0
    pos = home.id

    # ---- 调拨段（H3：先空驶到目标仓）----
    if route.target != v.home:
        d = inst.dist(home.id, tgt.id)
        distance += d
        deadhead += d                     # 这一段是纯空驶
        clock += inst.travel_min(home.id, tgt.id, v.speed_kmh)
        pos = tgt.id

    # ---- 装货（按体积线性）----
    clock += tgt.load_min_per_m3 * vol
    if clock > tgt.close_min:
        return RouteEval(False, "装货完成已过仓库截单时刻")

    stops: List[Stop] = []
    late_total = 0.0

    for oid in route.orders:
        o: Order = inst.orders[oid]
        seg = inst.dist(pos, oid)
        distance += seg
        clock += inst.travel_min(pos, oid, v.speed_kmh)
        arrive = clock

        start = max(arrive, float(o.tw_start))     # 早到等待（H7）
        late = 0.0
        if start > o.tw_end + 1e-9:
            if o.hard:
                return RouteEval(False, f"订单 {oid} 违反硬时间窗")
            late = start - o.tw_end
            late_total += late

        service = o.volume_m3 * o.service_min_per_m3
        clock = start + service
        stops.append(Stop(oid, arrive, start, clock, late))
        pos = oid

    # ---- 回程（必须回归属仓）----
    seg = inst.dist(pos, home.id)
    distance += seg
    deadhead += seg                            # 卸完货回仓，空车
    clock += inst.travel_min(pos, home.id, v.speed_kmh)

    if distance > v.max_distance_km + 1e-9:
        return RouteEval(False, f"里程 {distance:.1f} 超上限 {v.max_distance_km}")
    if clock - inst.day_start > v.max_hours * 60 + 1e-9:
        return RouteEval(False, f"工时 {(clock - inst.day_start) / 60:.2f}h 超 12h")

    penalty = late_total * inst.soft_late_penalty
    return RouteEval(
        feasible=True,
        depart=float(inst.day_start),
        ret=clock,
        distance_km=distance,
        deadhead_km=deadhead,
        volume_m3=vol,
        late_min=late_total,
        penalty=penalty,
        variable_cost=distance * v.cost_per_km,
        fixed_cost=v.fixed_cost,
        stops=stops,
    )


def evaluate_routes(inst: Instance, routes: List[Route]) -> tuple[float, bool, List[str]]:
    """整体评估：返回 (总成本, 是否全部可行, 不可行原因列表)。"""
    total, ok, msgs = 0.0, True, []
    for r in routes:
        ev = evaluate_route(inst, r)
        if not ev.feasible:
            ok = False
            msgs.append(f"{r.vehicle}->{r.target}: {ev.reason}")
            continue
        total += ev.cost
    return total, ok, msgs
