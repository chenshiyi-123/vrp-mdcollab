"""路线评估器：给定"车辆 + 目标仓 + 订单序列"，模拟时间轴并计算成本与可行性。

本模块是求解器内部的高频调用组件，职责：
- 对一条候选车次（Route）做一次完整仿真：调拨去程 → 装货 → 逐客户配送 → 回归属仓；
- 逐项检查硬约束（货权、容积、里程、工时、硬时间窗、仓库截单时刻）；
- 累计软时间窗迟到分钟并折算罚分；
- 输出结构化的 RouteEval，供 ALNS 做增量评估、供实验脚本做统计。

与 validator.py 的分工：
- validator.py 是"独立裁判"，只吃 instance + solution，用于最终验收；
- evaluate.py 是"求解器内部评估器"，被 ALNS 高频调用，追求速度；
- 两者都重新实现时间轴，刻意不互相 import，避免"自己验自己"。

全局约定：
- 距离单位 km，体积单位 m³，时间单位分钟（时刻从当日 0:00 起算）；
- 车辆一律在 Instance.day_start 时刻从归属仓出发；
- 本模块不检查仓库 open_min（开始营业时刻），只检查 close_min（截单时刻）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from instance import Instance, Order


@dataclass
class Stop:
    """一个客户停靠点的时刻记录。

    由 evaluate_route 在仿真过程中逐点生成，用于后续甘特图、准点率统计和调试。
    """

    order: str
    # 订单 id。

    arrive: float
    # 到达客户时刻，单位：分钟（从当日 0:00 起算）。

    start: float
    # 开始服务时刻。若早于 tw_start 到达，则等待至 tw_start 才开始；
    # 否则等于 arrive。

    leave: float
    # 离开客户时刻 = start + 服务时长。

    late_min: float
    # 软时间窗迟到分钟数 = max(0, start − tw_end)。
    # 硬时间窗迟到不会出现在这里，因为硬窗违规会直接让整条路线判不可行并提前返回。


@dataclass
class RouteEval:
    """一条车次的完整评估结果。

    既包含可行性判断与原因，也包含成本分解和逐停靠点时刻。
    feasible=False 时，除 reason 外其余字段可能为默认值 0，不应被使用。
    """

    feasible: bool
    # 是否满足全部硬约束。

    reason: str = ""
    # 不可行原因（人类可读）。feasible=True 时为空字符串。

    depart: float = 0.0
    # 出发时刻。当前实现恒为 Instance.day_start。

    ret: float = 0.0
    # 返回归属仓时刻，单位：分钟（从当日 0:00 起算）。

    distance_km: float = 0.0
    # 全天累计行驶里程，包含调拨去程、配送段、回程。

    deadhead_km: float = 0.0
    # 空驶里程。当前口径 = 调拨去程 + 最后一客户回归属仓。
    # 中间客户之间的配送段不计入空驶（车上有货）。

    volume_m3: float = 0.0
    # 装载体积，单位 m³。

    late_min: float = 0.0
    # 软时间窗累计迟到分钟数。

    penalty: float = 0.0
    # 软窗罚分 = late_min × Instance.soft_late_penalty，单位：元。

    variable_cost: float = 0.0
    # 变动成本 = distance_km × 车辆单公里成本，单位：元。

    fixed_cost: float = 0.0
    # 固定启用成本，单位：元。取自车辆自身 fixed_cost。

    stops: List[Stop] = field(default_factory=list)
    # 按访问顺序排列的停靠点列表。

    @property
    def cost(self) -> float:
        """该车次的总成本 = 固定成本 + 变动成本 + 软窗罚分。"""
        return self.fixed_cost + self.variable_cost + self.penalty

    @property
    def work_hours(self) -> float:
        """在岗工时，单位：小时。

        注意：当前 depart 恒为 day_start，因此本值等于
        (ret − day_start) / 60，即全天工时。
        若将来支持晚出发，需要确保 depart 被正确赋值。
        """
        return (self.ret - self.depart) / 60.0


@dataclass
class Route:
    """一条车次：车辆 k 到 target 仓装货，按 orders 顺序服务客户，最终回 home。

    这是求解器内部表示"一条路线"的基本单位，也是 validator.py 中
    solution["routes"] 每项对应的内部结构。
    """

    vehicle: str
    # 车辆 id。

    target: str
    # 装货仓库 id。第一阶段应恒等于车辆归属仓；第二阶段可为其他仓（调拨支援）。

    orders: List[str] = field(default_factory=list)
    # 按访问顺序排列的订单 id 列表。

    def copy(self) -> "Route":
        """返回一条独立副本。

        orders 列表被新建，因此修改副本不会影响原对象。
        vehicle 和 target 是字符串，不可变，直接共享。
        """
        return Route(self.vehicle, self.target, list(self.orders))


# 共享的"不可行"评估结果常量，用于快速返回。
# 注意：RouteEval 是可变 dataclass，stops 是 list。
# 当前代码从未修改该常量，因此安全；若将来有人对其字段赋值，会污染所有引用。
INFEASIBLE = RouteEval(False)


def evaluate_route(inst: Instance, route: Route, used: bool = True) -> RouteEval:
    """对一条车次做完整仿真，返回可行性、成本分解与逐停靠点时刻。

    Args:
        inst: 算例对象，提供订单、车辆、仓库、距离矩阵等基础数据。
        route: 待评估车次。
        used: 该车次是否被视为"启用"。
            True  表示车辆被启用，空车次判为不可行（空跑没有业务意义）；
            False 表示车辆未被启用，空车次返回可行且成本为 0，
                  用于 ALNS 中表示"该车今天不出车"。

    Returns:
        RouteEval 对象。feasible=False 时 reason 给出第一个触发的原因，
        后续检查不再执行（短路返回）。

    评估顺序（短路逻辑）：
        1. 空车次判断
        2. 货权校验（每个订单的出货仓必须等于 route.target）
        3. 容积校验（≤ 额定容积 × capacity_ratio）
        4. 调拨去程（若 target ≠ home）
        5. 装货（按体积线性），并检查是否超过仓库截单时刻
        6. 逐客户：行驶 → 硬窗检查 → 等待 → 服务 → 记录停靠点
        7. 回程（最后客户 → 归属仓）
        8. 里程上限检查
        9. 工时上限检查
        10. 计算软窗罚分、变动成本、固定成本，返回可行结果

    Note:
        任何一步失败都立即返回，因此若路线同时违反多项约束，
        reason 只反映最先触发的那一项。
    """
    v = inst.vehicles[route.vehicle]
    home = inst.depots[v.home]
    tgt = inst.depots[route.target]

    # ---- 空车次 ----
    # used=True 时，启用的车必须至少服务一个订单，空跑无意义；
    # used=False 时，表示该车今天不出车，空车次是合法状态，成本为 0。
    if not route.orders:
        return RouteEval(True) if not used else RouteEval(False, "空车次")

    # ---- 货权校验 + 体积累计 ----
    # 每个订单的出货仓必须等于本车次的装货仓。
    # 第一阶段 target 恒等于 home，因此等价于"只能服务本仓订单"。
    vol = 0.0
    for oid in route.orders:
        o = inst.orders[oid]
        if o.depot != route.target:
            return RouteEval(
                False,
                f"订单 {oid} 出货仓为 {o.depot}，车次目标仓为 {route.target}",
            )
        vol += o.volume_m3

    # ---- 容积校验 ----
    # capacity_of 返回的是乘过 capacity_ratio 的有效容积，不是额定容积。
    cap = inst.capacity_of(v.id)
    if vol > cap + 1e-9:
        return RouteEval(False, f"装载 {vol:.2f} 超 80% 容积 {cap:.2f}")

    # ---- 时间轴与距离初始化 ----
    clock = float(inst.day_start)
    distance = 0.0
    deadhead = 0.0
    pos = home.id

    # ---- 调拨去程 ----
    # 若装货仓不是归属仓，车辆先空驶到装货仓。
    # 这一段是纯空驶，计入 distance 和 deadhead，也计入工时。
    if route.target != v.home:
        d = inst.dist(home.id, tgt.id)
        distance += d
        deadhead += d
        clock += inst.travel_min(home.id, tgt.id, v.speed_kmh)
        pos = tgt.id

    # ---- 装货 ----
    # 装货时长 = 装载体积 × 仓库装货效率。
    # 检查装货完成时刻是否超过仓库截单时刻 close_min。
    # 注意：当前不检查装货开始时刻是否早于 open_min（见文末"已知缺口"）。
    clock += tgt.load_min_per_m3 * vol
    if clock > tgt.close_min:
        return RouteEval(False, "装货完成已过仓库截单时刻")

    stops: List[Stop] = []
    late_total = 0.0

    # ---- 逐客户配送 ----
    for oid in route.orders:
        o: Order = inst.orders[oid]

        # 从当前位置行驶到客户。
        seg = inst.dist(pos, oid)
        distance += seg
        clock += inst.travel_min(pos, oid, v.speed_kmh)
        arrive = clock

        # 早到等待：开始服务时刻不早于 tw_start。
        start = max(arrive, float(o.tw_start))

        # 硬窗检查：迟到直接判不可行；软窗只累计迟到分钟。
        late = 0.0
        if start > o.tw_end + 1e-9:
            if o.hard:
                return RouteEval(False, f"订单 {oid} 违反硬时间窗")
            late = start - o.tw_end
            late_total += late

        # 服务时长 = 订单体积 × 客户卸货效率。
        # 服务完成后更新 clock 与当前位置。
        service = o.volume_m3 * o.service_min_per_m3
        clock = start + service
        stops.append(Stop(oid, arrive, start, clock, late))
        pos = oid

    # ---- 回程 ----
    # 从最后一个客户直接回归属仓（不是回目标仓再回本仓）。
    # 这一段是空驶，计入 distance、deadhead 和工时。
    seg = inst.dist(pos, home.id)
    distance += seg
    deadhead += seg
    clock += inst.travel_min(pos, home.id, v.speed_kmh)

    # ---- 里程上限 ----
    if distance > v.max_distance_km + 1e-9:
        return RouteEval(
            False, f"里程 {distance:.1f} 超上限 {v.max_distance_km}"
        )

    # ---- 工时上限 ----
    if clock - inst.day_start > v.max_hours * 60 + 1e-9:
        return RouteEval(
            False, f"工时 {(clock - inst.day_start) / 60:.2f}h 超 12h"
        )

    # ---- 汇总可行结果 ----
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


def evaluate_routes(
    inst: Instance, routes: List[Route]
) -> tuple[float, bool, List[str]]:
    """批量评估一组车次。

    Args:
        inst: 算例对象。
        routes: 车次列表。

    Returns:
        (总成本, 是否全部可行, 不可行原因列表)。
        总成本 = 所有可行车次的 cost 之和；不可行车次不计入总成本。
        原因列表每项形如 "车辆->目标仓: 原因"。

    Note:
        不可行车次的固定成本不会计入总成本。
        这意味着若某方案存在不可行车次，其总成本会偏低。
        调用方应先检查 ok，再使用 total。
    """
    total, ok, msgs = 0.0, True, []
    for r in routes:
        ev = evaluate_route(inst, r)
        if not ev.feasible:
            ok = False
            msgs.append(f"{r.vehicle}->{r.target}: {ev.reason}")
            continue
        total += ev.cost
    return total, ok, msgs