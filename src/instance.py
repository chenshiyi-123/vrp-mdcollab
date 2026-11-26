"""算例数据模型：仓库 / 车辆 / 订单，以及距离-时间矩阵。

对应会议纪要：
  - §3-1  订单-仓库归属固定  -> Order.depot 只读
  - §3-2  车辆-仓库归属固定  -> Vehicle.home
  - §3-8  容量按体积量化     -> 全部用 m3
  - §3-9  80% 有效容积       -> Instance.capacity_ratio
  - §4.4  三级降级距离        -> geo=True 用 Haversine，False 用平面坐标
  - S3    时间窗绑在订单上   -> Order.tw_start / tw_end
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """球面距离（km）。第一级降级方案。"""
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


@dataclass
class Depot:
    id: str
    name: str
    x: float
    y: float
    load_min_per_m3: float = 3.0   # 装货效率：分钟/m3（业务方：按体积线性）
    open_min: int = 480
    close_min: int = 1200


@dataclass
class Vehicle:
    id: str
    home: str                      # 归属仓（固定，不可改）
    vtype: str
    capacity_m3: float             # 额定容积
    max_distance_km: float         # 单日最大里程
    max_hours: float = 12.0        # 单司机单日工时上限
    fixed_cost: float = 300.0      # 每车每日固定启用成本（只收一次）
    cost_per_km: float = 2.5       # 单公里成本
    speed_kmh: float = 45.0        # 平均速度（第二级降级）


@dataclass
class Order:
    id: str
    depot: str                     # 出货仓（固定，不可改）
    x: float
    y: float
    volume_m3: float
    tw_start: int                  # 分钟，从 0:00 起算
    tw_end: int
    hard: bool = True              # True=硬窗必须满足；False=软窗可偏离计罚
    service_min_per_m3: float = 6.0
    customer: str = ""


class Instance:
    """一个完整算例。所有 id 全局唯一（仓库 id 与订单 id 共享命名空间）。"""

    def __init__(
        self,
        name: str,
        depots: List[Depot],
        vehicles: List[Vehicle],
        orders: List[Order],
        capacity_ratio: float = 0.8,      # 80% 有效容积
        soft_late_penalty: float = 2.0,   # 元/分钟
        unserved_penalty: float = 1200.0, # 元/单：压单/临租外协的代价
        day_start: int = 480,             # 8:00 出车
        detour_factor: float = 1.3,       # 距离折减系数（球面/直线 -> 实际路网）
        geo: bool = False,                # True=经纬度，False=平面 km
    ):
        self.name = name
        self.depots = {d.id: d for d in depots}
        self.vehicles = {v.id: v for v in vehicles}
        self.orders = {o.id: o for o in orders}
        self.capacity_ratio = capacity_ratio
        self.soft_late_penalty = soft_late_penalty
        self.unserved_penalty = unserved_penalty
        self.day_start = day_start
        self.detour_factor = detour_factor
        self.geo = geo

        self._coords: Dict[str, Tuple[float, float]] = {
            d.id: (d.x, d.y) for d in depots
        }
        self._coords.update({o.id: (o.x, o.y) for o in orders})

        # 预计算距离矩阵：ALNS 会调用几十万次，不能每次现算
        self._dist: Dict[Tuple[str, str], float] = {}
        for a, (x1, y1) in self._coords.items():
            for b, (x2, y2) in self._coords.items():
                if a == b:
                    self._dist[(a, b)] = 0.0
                elif self.geo:
                    self._dist[(a, b)] = haversine_km(x1, y1, x2, y2) * detour_factor
                else:
                    self._dist[(a, b)] = math.hypot(x1 - x2, y1 - y2) * detour_factor

    # ---------- 基础查询 ----------
    def dist(self, a: str, b: str) -> float:
        return self._dist[(a, b)]

    def travel_min(self, a: str, b: str, speed_kmh: float) -> float:
        return self._dist[(a, b)] / speed_kmh * 60.0

    def capacity_of(self, vehicle_id: str) -> float:
        return self.vehicles[vehicle_id].capacity_m3 * self.capacity_ratio

    def vehicles_of(self, depot_id: str) -> List[Vehicle]:
        return [v for v in self.vehicles.values() if v.home == depot_id]

    def orders_of(self, depot_id: str) -> List[Order]:
        return [o for o in self.orders.values() if o.depot == depot_id]

    # ---------- 序列化 ----------
    def to_dict(self) -> dict:
        return {
            "meta": {"name": self.name, "geo": self.geo},
            "params": {
                "capacity_ratio": self.capacity_ratio,
                "soft_late_penalty": self.soft_late_penalty,
                "unserved_penalty": self.unserved_penalty,
                "day_start": self.day_start,
                "detour_factor": self.detour_factor,
            },
            "depots": [asdict(d) for d in self.depots.values()],
            "vehicles": [asdict(v) for v in self.vehicles.values()],
            "orders": [asdict(o) for o in self.orders.values()],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Instance":
        p = d.get("params", {})
        return cls(
            name=d["meta"]["name"],
            depots=[Depot(**x) for x in d["depots"]],
            vehicles=[Vehicle(**x) for x in d["vehicles"]],
            orders=[Order(**x) for x in d["orders"]],
            capacity_ratio=p.get("capacity_ratio", 0.8),
            soft_late_penalty=p.get("soft_late_penalty", 2.0),
            unserved_penalty=p.get("unserved_penalty", 1200.0),
            day_start=p.get("day_start", 480),
            detour_factor=p.get("detour_factor", 1.3),
            geo=d["meta"].get("geo", False),
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Instance":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
