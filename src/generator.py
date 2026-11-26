"""算例生成器：在拿到客户脱敏数据之前，先把整条流水线跑通。

设计要点（对应会议纪要 §8.1 待办 3「要规模数据」）：
  * 规模可调：仓库数 / 车辆数 / 订单数，覆盖 1-3 个数量级
  * imbalance：控制各仓之间的"忙闲不均"，这是跨仓调拨动机的唯一来源，
    实验里要把它当自变量扫（纪要 §8.3 待办 15 的横轴）
  * 车型异构：固定成本、单公里成本、容积、里程上限都不同
  * 软硬窗并存：hard=True 的比例可调
"""
from __future__ import annotations

import math
import random
from typing import List

from instance import Depot, Instance, Order, Vehicle

VTYPES = {
    #  vtype: (容积 m3, 最大里程 km, 固定成本 元, 单公里成本 元/km, 速度 km/h)
    "S": (5.0, 150.0, 260.0, 2.2, 40.0),
    "M": (8.0, 220.0, 360.0, 2.6, 45.0),
    "L": (12.0, 300.0, 480.0, 3.0, 50.0),
}


def make_instance(
    name: str,
    n_depots: int = 3,
    n_vehicles: int = 10,
    n_orders: int = 30,
    imbalance: float = 0.6,
    hard_ratio: float = 0.35,
    seed: int = 42,
) -> Instance:
    rng = random.Random(seed)

    # ---------- 仓库：铺在 60 x 60 km 的区域内 ----------
    depot_xy = [(0.0, 0.0), (45.0, 5.0), (20.0, 40.0), (55.0, 45.0), (10.0, 55.0)][:n_depots]
    depots = [
        Depot(id=f"D{i + 1}", name=f"{['东', '西', '南', '北', '中'][i]}仓", x=x, y=y,
              load_min_per_m3=rng.uniform(2.0, 4.0))
        for i, (x, y) in enumerate(depot_xy)
    ]

    # ---------- 车辆：按仓平均分配，车型随机 ----------
    vehicles: List[Vehicle] = []
    seq = 0
    for d in depots:
        for _ in range(n_vehicles // n_depots):
            seq += 1
            vt = rng.choice(["S", "M", "L"])
            cap, dmax, fixed, cpk, spd = VTYPES[vt]
            vehicles.append(Vehicle(
                id=f"K{seq:02d}", home=d.id, vtype=vt,
                capacity_m3=cap, max_distance_km=dmax,
                fixed_cost=fixed, cost_per_km=cpk, speed_kmh=spd,
            ))
    while len(vehicles) < n_vehicles:      # 补齐余数
        seq += 1
        d = rng.choice(depots)
        cap, dmax, fixed, cpk, spd = VTYPES["M"]
        vehicles.append(Vehicle(id=f"K{seq:02d}", home=d.id, vtype="M",
                                capacity_m3=cap, max_distance_km=dmax,
                                fixed_cost=fixed, cost_per_km=cpk, speed_kmh=spd))

    # ---------- 订单：按 imbalance 控制各仓接单量 ----------
    # imbalance=0 平均；=1 极度倾斜（一个大仓吃掉大部分订单）
    weights = [1.0 + imbalance * (i - (n_depots - 1) / 2) for i in range(n_depots)]
    weights = [max(w, 0.15) for w in weights]
    total_w = sum(weights)
    counts = [int(n_orders * w / total_w) for w in weights]
    counts[-1] += n_orders - sum(counts)

    orders: List[Order] = []
    seq = 0
    for d, cnt in zip(depots, counts):
        for _ in range(cnt):
            seq += 1
            # 客户散布在仓库周围 3-30 km
            ang = rng.uniform(0, 2 * math.pi)
            rad = rng.uniform(3, 30)
            x = d.x + rad * math.cos(ang)
            y = d.y + rad * math.sin(ang)
            vol = round(rng.uniform(1.0, 4.0), 2)
            # 两个波次：上午 9-12 点，下午 13-17 点
            if rng.random() < 0.55:
                s = rng.randint(540, 660)
            else:
                s = rng.randint(780, 960)
            orders.append(Order(
                id=f"O{seq:04d}", depot=d.id, x=x, y=y, volume_m3=vol,
                tw_start=s, tw_end=s + rng.choice([90, 120, 180]),
                hard=rng.random() < hard_ratio,
                service_min_per_m3=rng.uniform(4.0, 8.0),
                customer=f"C{seq:04d}",
            ))

    return Instance(name=name, depots=depots, vehicles=vehicles, orders=orders)


def report_instance(inst: Instance) -> str:
    """打印算例画像：一眼看出哪个仓运力紧，这是调拨动机的来源。"""
    lines = [f"算例 {inst.name}: {len(inst.depots)} 仓 / {len(inst.vehicles)} 车 / {len(inst.orders)} 单"]
    lines.append(f"{'仓':<4}{'订单数':>6}{'需求m3':>9}{'运力m3':>9}{'负荷率':>8}{'车辆数':>7}")
    for d in inst.depots.values():
        os_ = inst.orders_of(d.id)
        cap = sum(inst.capacity_of(v.id) for v in inst.vehicles_of(d.id))
        dem = sum(o.volume_m3 for o in os_)
        rate = dem / cap if cap else float("inf")
        lines.append(f"{d.id:<4}{len(os_):>6}{dem:>9.1f}{cap:>9.1f}{rate:>8.0%}{len(inst.vehicles_of(d.id)):>7}")
    return "\n".join(lines)


if __name__ == "__main__":
    import os
    import sys

    out = os.path.join(os.path.dirname(__file__), "..", "data", "instances")
    os.makedirs(out, exist_ok=True)
    cases = [
        ("tiny-2x6", dict(n_depots=2, n_vehicles=4, n_orders=6, imbalance=0.3, seed=1)),
        ("small-3x30", dict(n_depots=3, n_vehicles=10, n_orders=30, imbalance=0.7, seed=7)),
        ("mid-3x80", dict(n_depots=3, n_vehicles=15, n_orders=80, imbalance=0.7, seed=11)),
        ("big-4x150", dict(n_depots=4, n_vehicles=30, n_orders=150, imbalance=0.6, seed=23)),
    ]
    for name, kw in cases:
        inst = make_instance(name, **kw)
        path = os.path.abspath(os.path.join(out, f"{name}.json"))
        inst.save(path)
        print(report_instance(inst))
        print(f"  -> {path}\n")
