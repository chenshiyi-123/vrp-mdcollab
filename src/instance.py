"""算例数据模型：仓库 / 车辆 / 订单，以及距离-时间矩阵。
本模块定义多仓库配送问题的核心数据结构与算例容器：
- Depot    仓库（装货点）
- Vehicle  车辆
- Order    客户订单
- Instance 一个完整算例的容器，负责数据读写与全节点距离矩阵预计算

全局约定（阅读代码时请始终牢记）：
- 距离单位：km
- 体积单位：m³
- 时间单位：分钟。表示"时刻"时，是从当日 0:00 起算的绝对分钟数；
  表示"时长"时，是分钟数。具体字段注释中会注明。
- 坐标：geo=True 时为经纬度 (lon, lat)；geo=False 时为平面坐标，单位 km。
- id 命名空间：仓库 id、订单 id 在全算例内必须唯一（二者共享同一命名空间），
  车辆 id 独立。违反此约定会导致内部坐标字典被覆盖。
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """计算两个经纬度点之间的球面（大圆）距离。

    Args:
        lon1: 第一个点的经度，单位：度。
        lat1: 第一个点的纬度，单位：度。
        lon2: 第二个点的经度，单位：度。
        lat2: 第二个点的纬度，单位：度。

    Returns:
        两点间的球面距离，单位：km。

    Note:
        本函数返回的是原始大圆距离，未乘以路网绕行系数。
        绕行系数在 Instance.__init__ 中统一应用，调用方不要在此重复乘。
    """
    r = 6371.0088  # 地球平均半径，单位 km
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


@dataclass
class Depot:
    """仓库（装货点）。
    一个算例可包含多个仓库；车辆从归属仓装货后出发配送。
    """
    id: str  # 仓库唯一标识。不得与任何订单 id 重复，否则内部坐标字典会被覆盖。
    name: str  # 仓库显示名称，仅用于展示，不参与计算。

    x: float  # 经度（geo=True）或平面 x 坐标（geo=False），平面坐标单位 km。
    y: float  # 纬度（geo=True）或平面 y 坐标（geo=False），平面坐标单位 km。

    load_min_per_m3: float = 3.0
    """装货效率，单位：分钟/m³。
    装货总时长 = 装货体积(m³) × 该系数。
    默认 3.0 表示装 1 m³ 货需要 3 分钟，10 m³ 的车装货需 30 分钟。
    """

    open_min: int = 0
    """仓库开始营业时刻，单位：分钟（从当日 0:00 起算）。
    默认值仅用于手动新建仓库；基准算例生成时会覆盖。
    """

    close_min: int = 1440
    """仓库结束营业时刻，单位：分钟（从当日 0:00 起算）。
    默认值仅用于手动新建仓库；基准算例生成时会覆盖。
    """


@dataclass
class Vehicle:
    """配送车辆。
    每辆车有明确的归属仓库，从归属仓出发，完成任务后返回归属仓。
    字段中的成本、速度、里程上限均按车型设置，支持异构车队。
    """
    id: str  # 车辆唯一标识。
    home: str  # 归属仓库 id。必须是 depots 中存在的 id。
    # 车辆从该仓出发，最终返回该仓；求解过程中不可变更。
    vtype: str  # 车型名称（如 "4.2m厢式"、"鱼雷车"），仅用于展示与分组统计。

    capacity_m3: float  # 额定容积，单位：m³。实际可用上限 = 该值 × Instance.capacity_ratio。
    max_distance_km: float  # 单日最大累计行驶里程，单位：km。包含去程、配送段、回程。

    max_hours: float = 12.0
    """单司机单日最大在岗工时，单位：小时。包含驾驶、装货、卸货、等待。"""

    fixed_cost: float = 300.0
    """每车每日固定启用成本，单位：元。车辆被启用时只收一次，与行驶里程无关。"""

    cost_per_km: float = 2.5
    """单公里变动成本，单位：元/km。总变动成本 = 实际累计里程 × 该系数。"""

    speed_kmh: float = 45.0
    """平均行驶速度，单位：km/h。用于把距离换算为行驶时间。
    注意：Instance.travel_min() 需要调用方显式传入速度，
    通常传入执行该段任务的车辆自身的 speed_kmh，避免异构车队时间计算错误。
    """


@dataclass
class Order:
    """客户订单。
    每个订单有固定的出货仓库、体积、时间窗和软硬属性。
    一个订单只能由一辆车完整服务，不拆分。
    """
    id: str  # 订单唯一标识。不得与任何仓库 id 重复。
    depot: str  # 出货仓库 id。必须是 depots 中存在的 id。
    # 订单归属固定，求解过程中不可变更。

    x: float  # 客户经度（geo=True）或平面 x 坐标（geo=False），平面坐标单位 km。
    y: float  # 客户纬度（geo=True）或平面 y 坐标（geo=False），平面坐标单位 km。

    volume_m3: float  # 订单体积，单位：m³。必须 > 0。

    tw_start: int
    """时间窗开始时刻，单位：分钟（从当日 0:00 起算）。"""
    tw_end: int
    """时间窗结束时刻，单位：分钟（从当日 0:00 起算）。
    约束：tw_start <= tw_end。
    """

    hard: bool = True
    """时间窗类型：
       True  = 硬时间窗，服务开始时刻必须落在 [tw_start, tw_end] 内；
       False = 软时间窗，偏离按 soft_late_penalty 计罚，不强制满足。
       默认 True。生成算例时应按实验设计显式设置软硬比例。
    """

    service_min_per_m3: float = 6.0
    """客户处卸货效率，单位：分钟/m³。
    卸货总时长 = 订单体积(m³) × 该系数。
    与 Depot.load_min_per_m3 分工：本字段用于客户处卸货，仓库装货用 Depot 的字段。
    默认值仅用于手动构造实例，基准算例生成时会被覆盖。
    """

    customer: str = ""
    """客户标识，可为空。同一客户的多条订单通常共享相同时间窗，便于对账。"""


class Instance:
    """一个完整算例。
    职责：
    - 持有仓库、车辆、订单三类实体；
    - 预计算全节点两两距离矩阵，供模型、算法、校验器高频查询；
    - 提供按仓库分组查询、容量换算、序列化等辅助方法。

    约束：
    - 仓库 id 与订单 id 共享命名空间，必须全局唯一；
    - 车辆 id 独立，但不得与其他车辆重复；
    - 所有 Vehicle.home 与 Order.depot 必须指向已存在的仓库 id。
    """

    def __init__(
        self,
        name: str,
        depots: List[Depot],
        vehicles: List[Vehicle],
        orders: List[Order],
        capacity_ratio: float = 0.8,
        soft_late_penalty: float = 2.0,
        unserved_penalty: float = 1200.0,
        day_start: int = 0,
        detour_factor: float = 1.3,
        geo: bool = False,
    ):
        """构造算例并预计算距离矩阵。

        Args:
            name: 算例名称，用于结果文件命名与展示。
            depots: 仓库列表。
            vehicles: 车辆列表。
            orders: 订单列表。
            capacity_ratio: 有效容积比例，取值范围 (0, 1]。
                车辆实际可用容积 = capacity_m3 × capacity_ratio。
                默认 0.8 表示只使用额定容积的 80%。
            soft_late_penalty: 软时间窗迟到惩罚系数，单位：元/分钟。
                软窗订单晚于 tw_end 开始服务时，按迟到分钟数 × 该系数计罚。
            unserved_penalty: 订单未服务（压单或外协）的惩罚，单位：元/单。
                若业务要求所有订单必须服务，应在模型层将该项设为不可用或取极大值。
            day_start: 全局时间偏移量，单位：分钟；原始算例时刻统一加上该偏移。
                Cordeau基准算例原生时间从0开始，默认取0；业务场景可平移至8:00（480）。
                **不是车辆出车硬约束**；车辆出车约束由仓库 open_min 决定。
            detour_factor: 路网绕行系数，无量纲。
                平面距离或球面距离 × 该系数 ≈ 实际路网行驶距离。
                默认 1.3。
            geo: 坐标类型。
                True  表示 x/y 为经纬度，距离用 Haversine 球面公式；
                False 表示 x/y 为平面坐标（单位 km），距离用欧氏公式。
        """
        # -------------------------- 合法性前置校验 --------------------------
        depot_ids = {d.id for d in depots}
        order_ids = {o.id for o in orders}
        intersect_ids = depot_ids & order_ids
        if intersect_ids:
            raise ValueError(f"仓库ID与订单ID命名冲突：{intersect_ids}")

        for v in vehicles:
            if v.home not in depot_ids:
                raise ValueError(f"车辆 {v.id} 的归属仓库 {v.home} 不存在")
        for o in orders:
            if o.depot not in depot_ids:
                raise ValueError(f"订单 {o.id} 的出货仓库 {o.depot} 不存在")

        for o in orders:
            if o.volume_m3 <= 0:
                raise ValueError(f"订单 {o.id} 体积必须 > 0")
            if o.tw_start > o.tw_end:
                raise ValueError(f"订单 {o.id} 时间窗非法：{o.tw_start} > {o.tw_end}")

        for v in vehicles:
            if v.capacity_m3 <= 0:
                raise ValueError(f"车辆 {v.id} 容积必须 > 0")

        # -------------------------- 基础成员赋值 --------------------------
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

        # -------------------------- 预分组缓存（加速按仓查询） --------------------------
        self._veh_by_depot: Dict[str, List[Vehicle]] = defaultdict(list)
        for v in self.vehicles.values():
            self._veh_by_depot[v.home].append(v)

        self._ord_by_depot: Dict[str, List[Order]] = defaultdict(list)
        for o in self.orders.values():
            self._ord_by_depot[o.depot].append(o)

        # -------------------------- 节点坐标表 --------------------------
        # 键为节点 id（仓库或订单），值为 (x, y)。
        # 先放仓库，再放订单。若订单 id 与仓库 id 重复，后者会覆盖前者，
        # 因此调用方必须保证二者命名空间不冲突。
        self._coords: Dict[str, Tuple[float, float]] = {
            d.id: (d.x, d.y) for d in depots
        }
        self._coords.update({o.id: (o.x, o.y) for o in orders})

        # -------------------------- 预计算全节点距离矩阵 --------------------------
        # 键为 (起点 id, 终点 id)，值为已乘绕行系数的距离（km）。
        # 预计算的原因：ALNS 等启发式在迭代中会调用距离查询几十万次，
        # 每次现算 Haversine/欧氏距离会显著拖慢求解。
        self._dist: Dict[Tuple[str, str], float] = {}
        for a, (x1, y1) in self._coords.items():
            for b, (x2, y2) in self._coords.items():
                if a == b:
                    self._dist[(a, b)] = 0.0
                elif self.geo:
                    # 经纬度模式：Haversine 球面距离 × 绕行系数
                    self._dist[(a, b)] = haversine_km(x1, y1, x2, y2) * detour_factor
                else:
                    # 平面模式：欧氏距离 × 绕行系数
                    self._dist[(a, b)] = math.hypot(x1 - x2, y1 - y2) * detour_factor

    # ---------- 基础查询 ----------
    def dist(self, a: str, b: str) -> float:
        """返回两个节点之间的行驶距离。

        Args:
            a: 起点节点 id（仓库或订单）。
            b: 终点节点 id（仓库或订单）。

        Returns:
            已乘绕行系数的距离，单位：km。

        Note:
            当前矩阵为无向对称矩阵，dist(a, b) == dist(b, a)。
            若将来接入有向路网，需要改为有向矩阵并调整预计算逻辑。
        """
        return self._dist[(a, b)]

    def travel_min(self, a: str, b: str, speed_kmh: float) -> float:
        """返回两个节点之间的行驶时间。

        Args:
            a: 起点节点 id。
            b: 终点节点 id。
            speed_kmh: 行驶速度，单位：km/h。
                调用方应传入执行该段任务的车辆自身的速度，
                不要使用全局统一速度，否则异构车队的时间计算会失真。

        Returns:
            行驶时间，单位：分钟。
        """
        return self._dist[(a, b)] / speed_kmh * 60.0

    def capacity_of(self, vehicle_id: str) -> float:
        """返回车辆的实际可用载货上限。

        Args:
            vehicle_id: 车辆 id。

        Returns:
            额定容积 × capacity_ratio，单位：m³。

        Note:
            模型与校验器判断容量约束时必须调用本方法，
            不要直接读取 Vehicle.capacity_m3，否则有效容积比例不会生效。
        """
        return self.vehicles[vehicle_id].capacity_m3 * self.capacity_ratio

    def vehicles_of(self, depot_id: str) -> List[Vehicle]:
        """返回归属指定仓库的全部车辆。

        Args:
            depot_id: 仓库 id。

        Returns:
            车辆列表。若该仓无车，返回空列表。
        """
        return self._veh_by_depot.get(depot_id, [])

    def orders_of(self, depot_id: str) -> List[Order]:
        """返回出货仓库为指定仓库的全部订单。

        Args:
            depot_id: 仓库 id。

        Returns:
            订单列表。若该仓无订单，返回空列表。
        """
        return self._ord_by_depot.get(depot_id, [])

    def validate(self) -> None:
        """实例完整性校验，加载JSON后调用，复用和__init__一致的校验逻辑。"""
        depot_ids = set(self.depots.keys())
        order_ids = set(self.orders.keys())
        intersect_ids = depot_ids & order_ids
        if intersect_ids:
            raise ValueError(f"仓库ID与订单ID命名冲突：{intersect_ids}")

        for v in self.vehicles.values():
            if v.home not in depot_ids:
                raise ValueError(f"车辆 {v.id} 的归属仓库 {v.home} 不存在")
        for o in self.orders.values():
            if o.depot not in depot_ids:
                raise ValueError(f"订单 {o.id} 的出货仓库 {o.depot} 不存在")

        for o in self.orders.values():
            if o.volume_m3 <= 0:
                raise ValueError(f"订单 {o.id} 体积必须 > 0")
            if o.tw_start > o.tw_end:
                raise ValueError(f"订单 {o.id} 时间窗非法：{o.tw_start} > {o.tw_end}")

        for v in self.vehicles.values():
            if v.capacity_m3 <= 0:
                raise ValueError(f"车辆 {v.id} 容积必须 > 0")

    # ---------- 序列化 ----------
    def to_dict(self) -> dict:
        """将算例序列化为可 JSON 序列化的字典。

        Returns:
            包含 meta、params、depots、vehicles、orders 五个键的字典。
            meta 存放算例名称与坐标类型；
            params 存放全局参数；
            三个实体列表通过 dataclasses.asdict 转为普通字典。
        """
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
        """从字典反序列化算例。

        Args:
            d: 字典，结构需与 to_dict() 的输出一致。

        Returns:
            Instance 实例。

        Note:
            Depot、Vehicle、Order 通过 ** 展开构造，因此字典中的键名
            必须与对应 dataclass 的字段名完全一致。
            若字典含有 dataclass 未定义的额外键，会抛出 TypeError。
        """
        p = d.get("params", {})
        inst = cls(
            name=d["meta"]["name"],
            depots=[Depot(**x) for x in d["depots"]],
            vehicles=[Vehicle(**x) for x in d["vehicles"]],
            orders=[Order(**x) for x in d["orders"]],
            capacity_ratio=p.get("capacity_ratio", 0.8),
            soft_late_penalty=p.get("soft_late_penalty", 2.0),
            unserved_penalty=p.get("unserved_penalty", 1200.0),
            day_start=p.get("day_start", 0),
            detour_factor=p.get("detour_factor", 1.3),
            geo=d["meta"].get("geo", False),
        )
        inst.validate()
        return inst

    def save(self, path: str) -> None:
        """将算例保存为 JSON 文件。

        Args:
            path: 输出文件路径。

        Note:
            使用 UTF-8 编码、ensure_ascii=False、indent=2，
            保证中文名称可读、文件可直接人工查看与编辑。
        """
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Instance":
        """从 JSON 文件加载算例。

        Args:
            path: 输入文件路径，需为 UTF-8 编码。

        Returns:
            Instance 实例。
        """
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
