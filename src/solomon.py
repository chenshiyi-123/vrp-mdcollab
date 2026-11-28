"""Solomon 标准算例（data/benchmarks/In/*.txt）解析与"单仓同构车队"算例构造。

本模块只负责**把标准算例翻译成本项目的 Instance 数据结构**，不做任何求解。
它对应论文第 3 章"单仓、同构车队、单趟、纯配送"的建模前提：

- 所有订单归属于同一个仓库（算例里的 0 号节点），所有车辆 Home 都是该仓；
- 车队同构：容积 Q、最大里程 L、最大工时 T_max、固定成本 F、单位里程成本 c 全部
  由预设参数统一指定（bench / thesis 两套预设见 experiments.py）；
- 订单体积取 Solomon 的 DEMAND 字段（按 m³ 折算），车辆容积取算例的 CAPACITY；
- 时间窗取 READY TIME / DUE DATE；
- 卸货时间系数 α_i 由 SERVICE TIME 反算：α_i = service_i / demand_i，
  于是 model 里的 α_i·q_i 恰好复原算例给定的服务时长——这样"差异化装卸时间"
  在标准算例上仍然成立，且不改变算例本身的可行性结构。

全局约定（与 instance.py 一致）：
- 距离 km、体积 m³、时间分钟（时刻从当日 0:00 起算）；
- 节点 id：仓库固定为 ``D0``，订单固定为 ``C{原始客户编号:03d}``（如 ``C042``），
  下标与原算例 CPU 编号一一对应，方便论文表格直接引用；
- 标准 Solomon 算例的时间轴从 0 开始，因此默认 ``day_start = 0``。

典型用法::

    from solomon import load_solomon, build_instance
    data = load_solomon("data/benchmarks/In/c101.txt")
    inst = build_instance(data, n_customers=50, seed=0)
"""
from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from instance import Depot, Instance, Order, Vehicle

# 工程根目录（src/ 的上一级），用于定位数据与结果目录。
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT, "data", "benchmarks", "In")
INSTANCE_DIR = os.path.join(ROOT, "data", "instances")

# 仓库（0 号节点）在算例中的固定 id。
DEPOT_ID = "D0"

# 无法服务时的惩罚（元/单）。第 3 章要求订单全覆盖（H1），正常解里该值恒为 0；
# 取一个足够大的数只是为了让"意外压单"在目标值上立刻暴露，而不是被误判为便宜。
UNSERVED_PENALTY = 1.0e6


# --------------------------------------------------------------------------- #
# 一、原始算例解析
# --------------------------------------------------------------------------- #
@dataclass
class SolomonData:
    """一个 Solomon 算例的原始内容（尚未附加任何业务参数）。

    列表下标即算例中的节点位置，``0`` 号是仓库，``1..n`` 是客户。
    字段全部保持算例原值，不做任何缩放或平移。
    """

    name: str
    # 算例名（文件名去扩展名后大写），如 "C101"。

    path: str
    # 源文件路径，便于追溯。

    vehicle_number: int
    # 算例声明的车队规模（VEHICLE NUMBER），仅作参考；
    # 本文的车队规模由 build_instance 的 vehicles 参数决定。

    capacity: float
    # 车辆额定容积 Q（CAPACITY 字段）。

    x: List[float]
    # 各节点横坐标，x[0] 为仓库。

    y: List[float]
    # 各节点纵坐标，y[0] 为仓库。

    demand: List[float]
    # 各节点需求量，demand[0] = 0。

    ready: List[int]
    # 时间窗开始（READY TIME）。

    due: List[int]
    # 时间窗结束（DUE DATE）。

    service: List[int]
    # 客户处服务时长（SERVICE TIME），仓库为 0。

    @property
    def n_customers(self) -> int:
        """客户数（不含仓库）。"""
        return len(self.x) - 1

    def horizon(self) -> int:
        """算例的规划期长度：所有客户时间窗结束时刻的最大值。

        注意不是仓库的 DUE DATE——仓库的 DUE DATE 常被写成 1236 之类的"整期"数，
        用客户的最大 DUE DATE 能更紧地反映"这一天到底要干多久"。
        """
        return max(self.due[1:]) if self.n_customers else 0

    def closing_horizon(self, speed_kmh: float) -> float:
        """规划期的"收工口径"：最晚一单服务完再开回仓库所需的时间。

        对每个客户取 ``due_i + service_i + t(i→仓)`` 的最大值，单位分钟。
        用它作为班次长度下限，可以保证"任何一单都不会因为班次太短而必然不可服务"。
        """
        if not self.n_customers:
            return 0.0
        best = 0.0
        for i in range(1, self.n_customers + 1):
            d = math.hypot(self.x[i] - self.x[0], self.y[i] - self.y[0])
            best = max(best, self.due[i] + self.service[i] + d / speed_kmh * 60.0)
        return best


def parse_solomon(path: str) -> SolomonData:
    """解析一个 Solomon 格式文本算例。

    Args:
        path: 算例文件路径（形如 ``data/benchmarks/In/c101.txt``）。

    Returns:
        SolomonData 实例。

    Raises:
        ValueError: 文件不是 Solomon 格式（找不到 VEHICLE 或 CUSTOMER 段），
            或客户行字段数不足。

    Note:
        文件格式：先 ``VEHICLE`` 段（一行表头 + 一行 "车数 容积"），
        再 ``CUSTOMER`` 段（一行表头 + 每行 7 个整数）。
        仓库行的 SERVICE TIME 常被省略，因此允许每行 6 或 7 个字段，
        缺省按 0 处理。字段之间可能有多余空格，统一用 split() 切分。
    """
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()

    name = os.path.splitext(os.path.basename(path))[0].upper()

    # ---- VEHICLE 段 ----
    vehicle_number, capacity = 0, 0.0
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("VEHICLE"):
            j = i + 1
            # 跳过表头与空行，找到第一行数字。
            while j < len(lines):
                tok = lines[j].split()
                if len(tok) >= 2 and tok[0].isdigit():
                    vehicle_number = int(tok[0])
                    capacity = float(tok[1])
                    break
                j += 1
            break
    if capacity <= 0:
        raise ValueError(f"{path}: 未找到有效的 VEHICLE 段（车队规模/容积）")

    # ---- CUSTOMER 段 ----
    rows: List[List[float]] = []
    in_customer = False
    for line in lines:
        s = line.strip()
        if not in_customer:
            if s.upper().startswith("CUSTOMER"):
                in_customer = True
            continue
        if not s:
            continue
        tok = s.split()
        # 表头行 "CUST NO. XCOORD. ..." 的首字段不是数字，直接跳过。
        if not tok[0].isdigit():
            continue
        if len(tok) < 6:
            raise ValueError(f"{path}: 客户行字段不足 6 个：{line!r}")
        vals = [float(t) for t in tok[:7]]
        if len(vals) < 7:
            vals.append(0.0)  # 仓库行常省略 SERVICE TIME
        rows.append(vals)

    if len(rows) < 2:
        raise ValueError(f"{path}: CUSTOMER 段解析出的节点不足")

    # 按 CUST NO. 排序，防止个别文件行序错乱。
    rows.sort(key=lambda r: r[0])

    return SolomonData(
        name=name,
        path=path,
        vehicle_number=vehicle_number,
        capacity=capacity,
        x=[r[1] for r in rows],
        y=[r[2] for r in rows],
        demand=[r[3] for r in rows],
        ready=[int(round(r[4])) for r in rows],
        due=[int(round(r[5])) for r in rows],
        service=[int(round(r[6])) for r in rows],
    )


def load_solomon(path: str) -> SolomonData:
    """parse_solomon 的别名，语义上强调"读入一个标准算例"。"""
    return parse_solomon(path)


def list_benchmarks(bench_dir: str = BENCH_DIR) -> List[str]:
    """返回基准目录下全部算例文件的路径（按文件名排序）。"""
    if not os.path.isdir(bench_dir):
        return []
    return [
        os.path.join(bench_dir, f)
        for f in sorted(os.listdir(bench_dir))
        if f.lower().endswith(".txt") and not f.lower().startswith("readme")
    ]


# --------------------------------------------------------------------------- #
# 二、客户子集选择
# --------------------------------------------------------------------------- #
def cluster_order(data: SolomonData, seed: int = 0) -> List[int]:
    """生成一个"空间成团"的客户全序，供嵌套子集使用。

    做法：随机选一个种子客户，然后反复把"离已选集合质心最近"的客户接在后面。
    返回的序列与 n 无关（永远排完全部客户），因此
    ``select_indices(n=10) ⊂ select_indices(n=25) ⊂ … ⊂ select_indices(n=100)``,
    派生算例是**逐级包含**的。

    Why care:
        论文里"随规模变化"的图（成本/时间 vs n）必须建立在同一族、逐级扩大的
        算例上，否则不同 n 会选中不同的客户集合，成本可能不单调，图就说不通。

    Args:
        data: 原始算例。
        seed: 随机种子（决定种子客户）。

    Returns:
        客户编号列表（含全部客户，长度 = n_customers）。
    """
    total = data.n_customers
    if total == 0:
        return []
    rng = random.Random(seed)
    remaining = set(range(1, total + 1))
    start = rng.choice(sorted(remaining))
    order = [start]
    remaining.discard(start)
    sx, sy = float(data.x[start]), float(data.y[start])
    while remaining:
        nxt = min(
            remaining,
            key=lambda i: (data.x[i] - sx) ** 2 + (data.y[i] - sy) ** 2,
        )
        order.append(nxt)
        remaining.discard(nxt)
        # 用"已选集合的质心"作为下一个锚点，保证包围得越来越紧
        sx = sum(data.x[j] for j in order) / len(order)
        sy = sum(data.y[j] for j in order) / len(order)
    return order


def select_indices(
    data: SolomonData,
    n: Optional[int],
    method: str = "cluster",
    seed: int = 0,
) -> List[int]:
    """从算例中挑选 n 个客户（返回原始客户编号，不含仓库 0）。

    Args:
        data: 原始算例。
        n: 需要的客户数；None 或大于等于客户总数时返回全部客户。
        method: 选取方式。

            - ``"cluster"``：取 cluster_order 的前 n 个，得到一个空间上成团、
              且**随 n 逐级包含**的子集。这是默认方式：小规模算例（n ≤ 15）
              用它保证子问题本身可解且不是人为拆散的碎片；规模实验用它保证
              不同 n 之间可比。
            - ``"first"``：取编号最小的 n 个客户，纯粹为了可复现的对照。
            - ``"random"``：均匀随机抽样，用于稳健性检验。

        seed: 随机种子，仅 cluster / random 使用。

    Returns:
        升序排列的客户编号列表（元素取值 1..n_customers）。

    Note:
        返回值是**原始客户编号**而不是 0 基下标，保证派生算例的订单 id
        ``C{编号:03d}`` 始终能对回原算例，论文表格可直接引用。
    """
    total = data.n_customers
    if n is None or n >= total:
        return list(range(1, total + 1))

    if method == "first":
        return list(range(1, n + 1))

    if method == "random":
        rng = random.Random(seed)
        return sorted(rng.sample(range(1, total + 1), n))

    if method != "cluster":
        raise ValueError(f"未知的客户选取方式：{method}")

    return sorted(cluster_order(data, seed=seed)[:n])


# --------------------------------------------------------------------------- #
# 三、构造 Instance
# --------------------------------------------------------------------------- #
def _make_instance(
    data: SolomonData,
    idxs: Sequence[int],
    *,
    name: str,
    n_vehicles: int,
    capacity_ratio: float,
    fixed_cost: float,
    cost_per_km: float,
    soft_penalty: float,
    load_min_per_m3: float,
    speed_kmh: float,
    max_distance_km: float,
    max_hours: float,
    soft_ratio: float,
    day_start: int,
    detour_factor: float,
    seed: int,
) -> Instance:
    """按给定客户集合与参数装配 Instance（build_instance 的内部实现）。

    参数含义见 build_instance。本函数不校验单车可行性，由调用方负责。
    """
    # 软时间窗客户：按 (seed, 客户原始编号) 的**确定性哈希**抽取。
    # 关键点：软硬属性只取决于"哪个客户"，与 n 无关。这样当 n=10/25/100 是
    # 逐级包含的子集时，同一个客户在不同规模算例里软硬属性完全一致，
    # "随规模变化"的成本曲线才有可比性（否则规模一变、软窗客户一换，成本不单调）。
    soft_ids = set()
    for i in idxs:
        if random.Random(seed * 100003 + i).random() < soft_ratio:
            soft_ids.add(i)

    depot = Depot(
        id=DEPOT_ID,
        name=f"{data.name} 仓库",
        x=data.x[0],
        y=data.y[0],
        load_min_per_m3=load_min_per_m3,
        open_min=day_start,
        # 仓库截单时刻取"班次结束之后再留 1 小时"，保证装货检查不会成为
        # 隐蔽的额外约束；真正的收工约束由车辆工时 T_max 表达。
        close_min=day_start + int(round(max_hours * 60)) + 60,
    )

    vehicles = [
        Vehicle(
            id=f"V{k:02d}",
            home=DEPOT_ID,
            vtype="同构车",
            capacity_m3=float(data.capacity),
            max_distance_km=float(max_distance_km),
            max_hours=float(max_hours),
            fixed_cost=float(fixed_cost),
            cost_per_km=float(cost_per_km),
            speed_kmh=float(speed_kmh),
        )
        for k in range(1, n_vehicles + 1)
    ]

    orders: List[Order] = []
    for i in idxs:
        q = float(data.demand[i])
        if q <= 0:
            raise ValueError(
                f"{data.name}: 客户 {i} 需求量为 {q}，"
                "本模型用 α_i·q_i 表示卸货时间，需求为 0 时无法还原服务时长"
            )
        st = float(data.service[i])
        orders.append(
            Order(
                id=f"C{i:03d}",
                depot=DEPOT_ID,
                x=data.x[i],
                y=data.y[i],
                volume_m3=q,
                tw_start=int(data.ready[i] + day_start),
                tw_end=int(data.due[i] + day_start),
                hard=i not in soft_ids,
                # α_i = 服务时长 / 需求量，使 α_i·q_i 复原算例给定的服务时长。
                service_min_per_m3=st / q,
                customer=f"C{i:03d}",
            )
        )

    return Instance(
        name=name,
        depots=[depot],
        vehicles=vehicles,
        orders=orders,
        capacity_ratio=capacity_ratio,
        soft_late_penalty=soft_penalty,
        unserved_penalty=UNSERVED_PENALTY,
        day_start=day_start,
        detour_factor=detour_factor,
        geo=False,
    )


def build_instance(
    data: SolomonData,
    *,
    name: Optional[str] = None,
    n_customers: Optional[int] = None,
    select: str = "cluster",
    seed: int = 0,
    vehicles: Optional[int] = None,
    capacity_ratio: float = 0.8,
    fixed_cost: float = 300.0,
    cost_per_km: float = 2.5,
    soft_penalty: float = 2.0,
    load_min_per_m3: float = 0.0,
    speed_kmh: float = 60.0,
    max_distance_km: float = 200.0,
    max_hours: Optional[float] = None,
    soft_ratio: float = 0.0,
    day_start: int = 0,
    detour_factor: float = 1.0,
    max_ready: Optional[float] = None,
    max_closing: Optional[float] = None,
) -> Instance:
    """把 Solomon 算例转换成本文的单仓同构算例。

    Args:
        data: parse_solomon 的结果。
        name: 算例名，默认 ``"{data.name}-n{n}"``。
        n_customers: 选用客户数，None 表示全部。
        select: 客户子集选取方式，见 select_indices。
        seed: 随机种子（客户子集、软窗划分）。
        vehicles: 车队规模 m。None 表示自动估计：
            先用 n 辆车（每单一条线）保证可行，再用贪心构造得到实际使用线数 r，
            取 m = min(n, r + 1)。多给一辆车是为了给求解器留出"合并/重排"的余地，
            闲置车辆不产生固定成本（u_k = 0），因此不会扭曲最优解。
        capacity_ratio: 有效容积比例 ρ（0.8 即"额定容积的 80%"）。
        fixed_cost: 每车每日固定启用成本 F（元/车）。
        cost_per_km: 单位里程成本 c（元/km）。
        soft_penalty: 软时间窗迟到惩罚 π（元/min）。
        load_min_per_m3: 仓库装货时间系数 β（min/m³）。默认 0，与标准算例一致
            （算例本身不含装货时间）。R1/RC1 的时间窗只有 10 分钟宽，
            β>0 会让大量订单物理上不可达，敏感性实验里会单独讨论。
        speed_kmh: 平均行驶速度 v（km/h）。标准 Solomon 算例的口径是
            "坐标 1 单位 = 1 分钟行驶时间"，即 60 km/h，故默认 60.0。
        max_distance_km: 单车单日最大行驶里程 L（km）。默认 200，是城市配送
            常见的单车日里程上限（也便于让里程约束在中等规模算例上真的顶到）。
        max_hours: 司机单日最大工时 T_max（小时）。None 表示按算例自身的
            "收工口径"校准，即 ``max(closing_horizon/60, 8)``，其中
            closing_horizon = max_i(due_i + service_i + t(i→仓))。
            这样做是因为标准算例的时间窗跨度约 19–21 小时，若硬套 12 小时班次，
            大量订单物理上不可达；真实 12 小时班次的影响由敏感性实验单独度量
            （显式传 12.0 并配合 max_ready 筛掉晚场订单）。
        soft_ratio: 软时间窗客户占比 [0,1]，其余为硬窗。
        day_start: 出车时刻（分钟）。标准算例时间轴从 0 开始，故默认 0。
        detour_factor: 路网绕行系数。标准算例用欧氏距离，故默认 1.0。
        max_ready: 若给定，则只保留"时间窗开始 ≤ max_ready"的客户。
            用于构造"单班次内可完成"的子问题（见 experiments 的敏感性实验）。
        max_closing: 若给定，则只保留"收工口径 ≤ max_closing"的客户，
            其中收工口径 = due_i + service_i + t(i→仓)。相比 max_ready，
            这个判据才是"该客户能不能在班次内做完并回仓"的**充分条件**：
            只要 due_i + service_i + t(i→仓) ≤ T_max，单独一台车一定能服务它。
            做 12 小时班次敏感性时必须用它筛客，否则会有订单物理不可达。

    Returns:
        Instance。

    Raises:
        ValueError: 选中的客户里有"单车都无法服务"的订单（例如时间窗开始
            晚于班次结束），或参数非法。
    """
    if not (0.0 < capacity_ratio <= 1.0):
        raise ValueError(f"capacity_ratio 必须在 (0,1] 内，当前 {capacity_ratio}")

    idxs = select_indices(data, n_customers, method=select, seed=seed)
    if max_ready is not None:
        idxs = [i for i in idxs if data.ready[i] <= max_ready]
    if max_closing is not None:
        # 收工口径：due + 服务时长 + 回仓时间，是"该单能否在班次内做完"的充分判据。
        kept = []
        for i in idxs:
            t_back = math.hypot(data.x[i] - data.x[0], data.y[i] - data.y[0]) / speed_kmh * 60.0
            if data.due[i] + data.service[i] + t_back <= max_closing:
                kept.append(i)
        idxs = kept
    if not idxs:
        raise ValueError("筛选后没有可用客户，请检查 n_customers / max_ready / max_closing")

    # 班次长度按**整个算例**的规划期校准，而不是按子集：
    # 标准 Solomon 算例的时间窗跨度约 19–21 小时，若按 12 小时班次计，
    # 大量订单在物理上无法服务（时间窗开始晚于收工时刻）。用"最晚一单服务完
    # 再回仓"的口径作为 T_max，既不人为制造不可行，又保证工时约束在模型里始终被检查。
    # 真实 12 小时班次的影响由 experiments 的敏感性实验单独度量
    # （传 max_hours=12 并配合 max_ready 筛掉晚场订单）。
    if max_hours is None:
        max_hours = max(data.closing_horizon(speed_kmh) / 60.0, 8.0)

    name = name or f"{data.name}-n{len(idxs)}"

    common = dict(
        name=name,
        capacity_ratio=capacity_ratio,
        fixed_cost=fixed_cost,
        cost_per_km=cost_per_km,
        soft_penalty=soft_penalty,
        load_min_per_m3=load_min_per_m3,
        speed_kmh=speed_kmh,
        max_distance_km=max_distance_km,
        max_hours=max_hours,
        soft_ratio=soft_ratio,
        day_start=day_start,
        detour_factor=detour_factor,
        seed=seed,
    )

    # 第一遍：每单一条线，保证一定可行，用来做单车可行性检查与车队规模估计。
    inst = _make_instance(
        data, idxs, n_vehicles=len(idxs), **common
    )

    from vrptw_core import estimate_fleet_size, pack  # 延迟导入，避免模块环

    packed = pack(inst)
    bad = [
        packed.ids[i]
        for i in range(1, packed.n + 1)
        if not packed.single_feasible(i)
    ]
    if bad:
        raise ValueError(
            f"{name}: 以下客户即便单独一台车也无法在班次内服务 "
            f"（时间窗/里程/工时/容积）：{', '.join(bad[:10])}"
            + (" ..." if len(bad) > 10 else "")
        )

    if vehicles is None:
        r = estimate_fleet_size(packed)
        n_vehicles = min(len(idxs), max(r + 1, 1))
        if n_vehicles != len(idxs):
            inst = _make_instance(
                data, idxs, n_vehicles=n_vehicles, **common
            )
    elif vehicles != len(idxs):
        n_vehicles = min(int(vehicles), len(idxs))
        inst = _make_instance(data, idxs, n_vehicles=n_vehicles, **common)

    return inst


# --------------------------------------------------------------------------- #
# 四、算例画像（论文表格 / 调试用）
# --------------------------------------------------------------------------- #
def describe(data: SolomonData) -> Dict[str, object]:
    """返回一个算例的统计画像，用于 --stat 与论文算例表。"""
    n = data.n_customers
    total_demand = sum(data.demand[1:])
    return {
        "name": data.name,
        "n": n,
        "Q": data.capacity,
        "veh_declared": data.vehicle_number,
        "demand_total": total_demand,
        "veh_lb_capacity": math.ceil(total_demand / data.capacity) if n else 0,
        "horizon": data.horizon(),
        "ready_min": min(data.ready[1:]) if n else 0,
        "ready_max": max(data.ready[1:]) if n else 0,
        "service_avg": (sum(data.service[1:]) / n) if n else 0.0,
        "tw_width_avg": (
            sum(data.due[i] - data.ready[i] for i in range(1, n + 1)) / n
            if n
            else 0.0
        ),
    }


def _print_stat(files: Sequence[str]) -> None:
    """打印全部算例的画像表。"""
    head = (
        f"{'算例':<8}{'客户':>5}{'容积':>7}{'总需求':>8}{'容量下界':>9}"
        f"{'规划期':>8}{'最早就绪':>9}{'最晚就绪':>9}{'平均服务':>9}"
    )
    print(head)
    print("-" * len(head.encode("gbk", errors="ignore")))
    for path in files:
        d = parse_solomon(path)
        s = describe(d)
        print(
            f"{s['name']:<8}{s['n']:>5}{s['Q']:>7.0f}{s['demand_total']:>8.0f}"
            f"{s['veh_lb_capacity']:>9}{s['horizon']:>8}{s['ready_min']:>9}"
            f"{s['ready_max']:>9}{s['service_avg']:>9.1f}"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口：``python src/solomon.py`` 打印全部算例画像。

    可选参数：
        --file    只解析指定文件
        --n       只取前 n 个客户，观察派生算例
        --build   额外构造一次 Instance 并打印摘要（验证参数链路）
    """
    ap = argparse.ArgumentParser(description="Solomon 算例解析与派生算例构造")
    ap.add_argument("--file", default=None, help="单个算例文件；缺省遍历全部")
    ap.add_argument("--n", type=int, default=None, help="客户数（派生算例）")
    ap.add_argument("--build", action="store_true", help="构造 Instance 并打印摘要")
    args = ap.parse_args(argv)

    files = [args.file] if args.file else list_benchmarks()
    if not files:
        print(f"未在 {BENCH_DIR} 找到算例文件")
        return 1

    if not args.build and args.n is None:
        _print_stat(files)
        return 0

    for path in files:
        data = parse_solomon(path)
        inst = build_instance(data, n_customers=args.n)
        n_veh = len(inst.vehicles)
        print(
            f"{inst.name}: 订单 {len(inst.orders)} / 车辆 {n_veh} / "
            f"ρQ {inst.capacity_of('V01'):.0f} / "
            f"L {inst.vehicles['V01'].max_distance_km:.0f}km / "
            f"T_max {inst.vehicles['V01'].max_hours:.1f}h / "
            f"软窗 {sum(1 for o in inst.orders.values() if not o.hard)} 单"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
