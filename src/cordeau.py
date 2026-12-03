"""Cordeau's 标准算例（data/mdvrptw/*）解析与"多仓同构车队"算例构造。
本模块只负责**把标准算例翻译成本项目的 Instance 数据结构**，不做任何求解。
它对应"多仓、同构车队、单趟、纯配送"的建模前提：
- 订单归属需要自行构造，可聚类构造；
- 车队同构：容积 Q、最大里程 L、最大工时 T_max、固定成本 F、单位里程成本 c 全部
  由预设参数统一指定（bench / thesis 两套预设见 experiments.py）；
  车辆容积默认取自Cordeau算例首仓capacity值（同构统一Q），Cordeau原始capacity列表仅为基准元信息；
- 订单体积取 Cordeau's 的 q:demand 字段（按 m³ 折算）；
- 时间窗取 e / l；
- 卸货时间系数 α_i 由 service duration 反算：α_i = service_i / demand_i，
  于是 model 里的 α_i·q_i 恰好复原算例给定的服务时长——这样"差异化装卸时间"
  在标准算例上仍然成立，且不改变算例本身的可行性结构。

全局约定（与 instance.py 一致）：
- 距离 km、体积 m³、时间分钟（时刻从当日 0:00 起算）；
- 节点 id：仓库自动生成 ``D0,D1,D2...``，订单固定为 ``C{原始客户编号:03d}``（如 ``C042``），
  下标与原算例客户编号一一对应，方便论文表格直接引用；
- 标准 Cordeau's 算例的时间轴从 0 开始，因此默认 ``day_start = 0``。

典型用法::
    from cordeau import load_cordeau, build_instance
    data = load_cordeau("data/mdvrptw/C-mdvrptw/pr01")
    inst = build_instance(data, n_customers=50, seed=0)
"""
from __future__ import annotations

import argparse
import math
import os
import random
import xdrlib
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from tabulate import tabulate
from instance import Depot, Instance, Order, Vehicle

# 工程根目录（src/ 的上一级），用于定位数据与结果目录。
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT, "data", "mdvrptw", "C-mdvrptw")
INSTANCE_DIR = os.path.join(ROOT, "data", "instances")

# 无法服务时的惩罚（元/单）。第 3 章要求订单全覆盖（H1），正常解里该值恒为 0；
# 取一个足够大的数只是为了让"意外压单"在目标值上立刻暴露，而不是被误判为便宜。
UNSERVED_PENALTY = 1.0e6


# --------------------------------------------------------------------------- #
# 一、原始算例解析
# --------------------------------------------------------------------------- #
@dataclass
class CordeauData:
    """一个 Cordeau 算例的原始内容（尚未附加任何业务参数）。
    列表下标即算例中的节点位置，``n+1..n+t`` 号是仓库，``1..n`` 是客户。
    字段全部保持算例原值，不做任何缩放或平移。
    capacity：原始基准记录的车辆容积列表（基准原生支持异构，本实验同构仅作元信息）
    """
    name: str          # 算例名（文件名去扩展名后大写），如 "PR01"
    path: str          # 源文件路径，便于追溯
    depot_number: int  # 算例声明的仓库数量
    customer_number: int # 算例声明的客户数量
    vehicle_number: int  # 算例声明的车队规模（VEHICLE NUMBER）
    capacity: List[float]
    xd: List[float]
    yd: List[float]
    xc: List[float]
    yc: List[float]
    demand: List[float]
    ready: List[int]
    due: List[int]
    service: List[int]

    @property
    def n_depots(self) -> int:
        """仓库数。"""
        return self.depot_number

    @property
    def n_customers(self) -> int:
        """客户数（不含仓库）。"""
        return self.customer_number

    @property
    def n_vehicles(self) -> int:
        """车辆数。"""
        return self.vehicle_number


def parse_cordeau(path: str) -> CordeauData:
    """解析一个 Cordeau's 格式文本算例。
    Args:
        path: 算例文件路径（形如 ``data/mdvrptw/pr01``）。
    Returns:
        CordeauData 实例。
    Raises:
        ValueError: 文件不是 Cordeau's 格式（找不到 VEHICLE 或 CUSTOMER 或 DEPOT 段），
            或客户行字段数不足。
    """
    with open(path, encoding="utf-8", errors="ignore") as f:
        raw_lines = f.read().splitlines()
        lines = []
        for ln in raw_lines:
            ln_strip = ln.strip()
            if ln_strip:
                lines.append(ln_strip)

    name = os.path.splitext(os.path.basename(path))[0].upper()

    # ---- DEPOT 段 ----
    depot_number = int(lines[0].split()[-1])
    # ---- VEHICLE 段 ----
    vehicle_number = int(lines[0].split()[1])
    capacity = []
    for i in range(depot_number):
        capacity.append(float(lines[i + 1].split()[-1]))
    # ---- CUSTOMER 段 ----
    customer_number = int(lines[0].split()[-2])
    rows: List[List[float]] = []
    for line in lines[depot_number + 1:]:
        s = line.split()
        rows.append(s)
    # 按 CUST NO. 排序，防止个别文件行序错乱。
    rows.sort(key=lambda r: int(r[0]))

    x, y, demand, ready, due, service = [], [], [], [], [], []
    for r in rows:
        x.append(float(r[1]))
        y.append(float(r[2]))
        service.append(int(r[3]))
        demand.append(int(r[4]))
        if len(r) >= 13:  # 客户节点
            ready.append(int(r[11]))
            due.append(int(r[12]))
        else:  # 仓库节点
            ready.append(int(r[7]))
            due.append(int(r[8]))

    return CordeauData(
        name=name,
        path=path,
        depot_number=depot_number,
        customer_number=customer_number,
        vehicle_number=vehicle_number,
        capacity=capacity,
        xd=x[customer_number:],
        yd=y[customer_number:],
        xc=x[:customer_number],
        yc=y[:customer_number],
        demand=demand,
        ready=ready,
        due=due,
        service=service,
    )


def load_cordeau(path: str) -> CordeauData:
    """parse_cordeau 的别名，语义上强调"读入一个标准算例"。"""
    return parse_cordeau(path)


def list_benchmarks(bench_dir: str = BENCH_DIR) -> List[str]:
    """返回基准目录下全部算例文件的路径（按文件名排序）。"""
    if not os.path.isdir(bench_dir):
        return []
    return [
        os.path.join(bench_dir, f)
        for f in sorted(os.listdir(bench_dir))
        if not f.lower().endswith(".md")
    ]


# --------------------------------------------------------------------------- #
# 二、客户子集选择（保留论文逐级包含逻辑，无改动）
# --------------------------------------------------------------------------- #
def cluster_order(data: CordeauData, seed: int = 0) -> List[int]:
    """生成一个"空间成团"的客户全序，供嵌套子集使用。
    做法：随机选一个种子客户，然后反复把"离已选集合质心最近"的客户接在后面。
    返回的序列与 n 无关（永远排完全部客户），因此
    ``select_indices(n=10) ⊂ select_indices(n=25) ⊂ … ⊂ select_indices(n=100)``,
    派生算例是**逐级包含**的。
    """
    total = data.n_customers
    if total == 0:
        return []
    rng = random.Random(seed)
    remaining = set(range(total))
    start = rng.choice(sorted(remaining))
    order = [start]
    remaining.discard(start)
    sx, sy = float(data.xc[start]), float(data.yc[start])
    while remaining:
        nxt = min(
            remaining,
            key=lambda i: (data.xc[i] - sx) ** 2 + (data.yc[i] - sy) ** 2,
        )
        order.append(nxt)
        remaining.discard(nxt)
        sx = sum(data.xc[j] for j in order) / len(order)
        sy = sum(data.yc[j] for j in order) / len(order)
    return order


def select_indices(
    data: CordeauData,
    n: Optional[int],
    method: str = "cluster",
    seed: int = 0,
) -> List[int]:
    """从算例中挑选 n 个客户（返回原始客户编号，0-based）。
    method:
        "cluster"：空间成团，逐级包含（论文主实验）
        "first"：编号从小到大
        "random"：随机抽样
    """
    total = data.n_customers
    if n is None or n >= total:
        return list(range(total))

    if method == "first":
        return list(range(n))
    if method == "random":
        rng = random.Random(seed)
        return sorted(rng.sample(range(total), n))
    if method != "cluster":
        raise ValueError(f"未知的客户选取方式：{method}")
    return sorted(cluster_order(data, seed=seed)[:n])


# --------------------------------------------------------------------------- #
# 客户分配到仓库（MDVRPTW核心：最近仓库分配）
# --------------------------------------------------------------------------- #
def assign_customers_to_depots(
    customer_ids: Sequence[int],
    data: CordeauData
) -> Dict[int, str]:
    """
    MDVRPTW：客户分配到仓库，策略：欧氏距离最近仓库
    Args:
        customer_ids: 选中客户编号列表（0-based）
        data: CordeauData
    Returns:
        dict: key=客户编号 1,2,..., value=仓库id字符串 "D1","D2"...
    """
    assign_map = {}
    for cid in customer_ids:
        cx = data.xc[cid]
        cy = data.yc[cid]
        best_depot_id = None
        best_dist_sq = float("inf")
        for didx in range(data.n_depots):
            # print(data.n_depots)
            # print(len(data.xd))
            dx = data.xd[didx]
            dy = data.yd[didx]
            dsq = (cx - dx) ** 2 + (cy - dy) ** 2
            if dsq < best_dist_sq:
                best_dist_sq = dsq
                best_depot_id = f"D{didx + 1}"
        assign_map[cid + 1] = best_depot_id
    return assign_map


# --------------------------------------------------------------------------- #
# 三、构造 Instance 底层函数（MDVRPTW 多仓同构车队版本）
# --------------------------------------------------------------------------- #
def _make_instance(
    data: CordeauData,
    idxs: Sequence[int],
    assign_map: Dict[int, str],
    *,
    name: str,
    n_vehicles_per_depot: int,
    vehicle_capacity: float,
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
    """
    MDVRPTW 装配函数，同构车队：全部车辆共用同一个 vehicle_capacity
    Args:
        assign_map: 客户 -> D1/D2/D3
        n_vehicles_per_depot: 每个仓库配备车辆数量
        vehicle_capacity: 全局统一车辆容积（同构）
    Return:
        Instance()
    """
    # 软窗：确定性哈希，保证跨规模实验一致
    soft_ids = set()
    for i in idxs:
        if random.Random(seed * 100003 + i).random() < soft_ratio:
            soft_ids.add(i)

    depots: List[Depot] = []
    for didx in range(data.n_depots):
        node_idx = data.n_customers + didx
        did = f"D{didx + 1}"
        depots.append(Depot(
            id=did,
            name=f"{data.name}-{did}",
            x=data.xd[didx],
            y=data.yd[didx],
            load_min_per_m3=load_min_per_m3,
            open_min=data.ready[node_idx] + day_start,
            close_min=data.due[node_idx] + day_start,
        ))

    vehicles: List[Vehicle] = []
    vid = 1
    for didx in range(data.n_depots):
        home_id = f"D{didx + 1}"
        q = vehicle_capacity
        for _ in range(n_vehicles_per_depot):
            vehicles.append(Vehicle(
                id=f"V{vid:02d}",
                home=home_id,
                vtype="同构车",
                capacity_m3=float(q),
                max_distance_km=float(max_distance_km),
                max_hours=float(max_hours),
                fixed_cost=float(fixed_cost),
                cost_per_km=float(cost_per_km),
                speed_kmh=float(speed_kmh),
            ))
            vid += 1

    orders: List[Order] = []
    for i in idxs:
        q = float(data.demand[i])
        if q <= 0:
            raise ValueError(
                f"{data.name}: 客户 {i + 1} 需求量为 {q}，"
                "本模型用 α_i·q_i 表示卸货时间，需求为 0 时无法还原服务时长"
            )
        st = float(data.service[i])
        assigned_depot = assign_map[i + 1]
        orders.append(Order(
            id=f"C{i + 1:03d}",
            depot=assigned_depot,
            x=data.xc[i],
            y=data.yc[i],
            volume_m3=q,
            tw_start=int(data.ready[i] + day_start),
            tw_end=int(data.due[i] + day_start),
            hard=i not in soft_ids,
            service_min_per_m3=st / q,
            customer=f"C{i + 1:03d}",
        ))

    return Instance(
        name=name,
        depots=depots,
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
    data: CordeauData,
    *,
    name: Optional[str] = None,
    n_customers: Optional[int] = None,
    select: str = "cluster",
    seed: int = 0,
    vehicles_per_depot: Optional[int] = None,
    vehicle_capacity: Optional[float] = None,
    capacity_ratio: float = 0.8,
    fixed_cost: float = 300.0,
    cost_per_km: float = 2.5,
    soft_penalty: float = 2.0,
    load_min_per_m3: float = 0.0,
    speed_kmh: float = 60.0,
    max_distance_km: float = 200.0,
    max_hours: Optional[float] = None,
    soft_ratio: float = 0.5,
    day_start: int = 0,
    detour_factor: float = 1.0,
    max_ready: Optional[float] = None,
    max_closing: Optional[float] = None,
) -> Instance:
    """
    MDVRPTW 主入口，同构车队
    Args:
        vehicles_per_depot: 每个仓库配备车辆数；None 默认取 data.n_vehicles
        vehicle_capacity: 全局统一车辆容积；None 默认取 data.capacity[0]（贴合注释约定）
    """
    if not (0.0 < capacity_ratio <= 1.0):
        raise ValueError(f"capacity_ratio 必须在 (0,1] 内，当前 {capacity_ratio}")
    # 默认取算例车辆数
    if vehicles_per_depot is None:
        vehicles_per_depot = data.n_vehicles
    # 默认取算例首仓容量，兼容注释“车辆容积取算例Q”
    if vehicle_capacity is None:
        vehicle_capacity = data.capacity[0]

    idxs = select_indices(data, n_customers, method=select, seed=seed)
    if max_ready is not None:
        idxs = [i for i in idxs if data.ready[i] <= max_ready]
    if max_closing is not None:
        kept = []
        for i in idxs:
            kept.append(i)
        idxs = kept
    if not idxs:
        raise ValueError("筛选后没有可用客户，请检查 n_customers / max_ready")

    # 客户分配到仓库
    assign_map = assign_customers_to_depots(idxs, data)

    # 工时校准：MDVRPTW 使用固定兜底
    if max_hours is None:
        max_hours = 12.0

    name = name or f"{data.name}-n{len(idxs)}-mdvrptw"
    common = dict(
        name=name,
        vehicle_capacity=vehicle_capacity,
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

    # 第一步：一客户一车，可行性校验
    inst = _make_instance(
        data, idxs, assign_map,
        n_vehicles_per_depot=vehicles_per_depot,
        **common
    )

    # from vrptw_core import estimate_fleet_size, pack
    # packed = pack(inst)
    # bad = [
    #     packed.ids[i]
    #     for i in range(1, packed.n + 1)
    #     if not packed.single_feasible(i)
    # ]
    # if bad:
    #     raise ValueError(
    #         f"{name}: 以下客户即便单独一台车也无法在班次内服务 "
    #         f"（时间窗/里程/工时/容积）：{', '.join(bad[:10])}"
    #         + (" ..." if len(bad) > 10 else "")
    #     )
    #
    # if vehicles_per_depot is None:
    #     r = estimate_fleet_size(packed)
    #     n_vpd = min(len(idxs), max(r + 1, 1))
    #     inst = _make_instance(data, idxs, assign_map, n_vehicles_per_depot=n_vpd,** common)
    # else:
    #     n_vpd = int(vehicles_per_depot)
    #     inst = _make_instance(data, idxs, assign_map, n_vehicles_per_depot=n_vpd, **common)
    return inst


# --------------------------------------------------------------------------- #
# 四、算例画像（tabulate输出表格）
# --------------------------------------------------------------------------- #
def describe(data: CordeauData) -> List:
    """返回一行基准算例数据"""
    n = data.n_customers
    total_demand = sum(data.demand[:n])
    lb = math.ceil(total_demand / min(data.capacity)) if n else 0 # 容量下界？？？
    ready_min = min(data.ready[:n]) if n else 0
    ready_max = max(data.ready[:n]) if n else 0
    service_avg = (sum(data.service[:n]) / n) if n else 0.0
    tw_avg = (sum(data.due[i] - data.ready[i] for i in range(n)) / n) if n else 0.0
    return [data.name, n, data.n_depots, data.n_vehicles, total_demand, lb, ready_min, ready_max, service_avg, tw_avg]


def print_bench_table(files: Sequence[str], tablefmt="grid"):
    headers = ["算例名", "客户数", "仓库数", "车辆数", "总需求", "容量下界", "最早就绪", "最晚就绪", "平均服务时长", "平均时间窗宽度"]
    rows = []
    for path in files:
        d = load_cordeau(path)
        rows.append(describe(d))
    print(tabulate(rows, headers=headers, tablefmt=tablefmt, floatfmt=".2f"))


def print_instance_table(inst: Instance, tablefmt="grid"):
    assign_cnt = Counter(o.depot for o in inst.orders.values())
    depot_veh_count = Counter(v.home for v in inst.vehicles.values())
    q = next(iter(inst.vehicles.values())).capacity_m3 if inst.vehicles else 0.0
    rows = []
    for d in inst.depots.values():
        vid_count = depot_veh_count.get(d.id, 0)
        ord_count = assign_cnt.get(d.id, 0)
        rows.append([d.id, vid_count, ord_count, f"({d.x:.1f},{d.y:.1f})", f"[{d.open_min},{d.close_min}]"])
    print(f"\n==== 实例：{inst.name} | 单车同构容积 = {q:.2f} m³ | 软窗订单：{sum(1 for o in inst.orders.values() if not o.hard)} ====")
    headers = ["仓库ID", "分配车辆数", "归属订单数", "坐标", "仓库时间窗"]
    print(tabulate(rows, headers=headers, tablefmt=tablefmt))


# --------------------------------------------------------------------------- #
# 绘图模块
#
# 注意：pyecharts 一律**不要**放在模块顶层 import。
# 它只是绘图用的可选依赖，一旦环境里没装，顶层 import 会让整个 cordeau.py 都导入失败，
# 连算例解析和 tabulate 表格都用不了。统一改成在绘图函数内部惰性导入。
# --------------------------------------------------------------------------- #

def plot_instance_pyecharts(inst: Instance, save_html: str = "vrp_instance.html"):
    """用 pyecharts 画"仓库 + 客户"交互式散点图，输出可直接双击打开的 HTML。
    Args:
        inst: Instance 对象。
        save_html: 输出 HTML 路径；父目录不存在会自动创建。
    Returns:
        pyecharts 的 Scatter 图表对象（还可以继续 .add_yaxis() 或渲染到别处）。
    Raises:
        ImportError: 当前解释器没装 pyecharts（会给出安装命令）。
        ValueError: 算例里没有任何节点。
    Note — 原来那版为什么必崩、这里为什么这么改：
        1. **顶层 import 是隐患**：pyecharts 原先写在模块顶部，环境里没装时
           整个 cordeau.py 都导不进来（连 tabulate 表格也用不了）。现在改为函数内导入。
        2. **真正的崩溃点**：原代码用 EffectScatter 直接塞 ``[x, y, tip]``。
           pyecharts 2.x 的 ``EffectScatter.add_yaxis()`` 里有这么一句::
               y_axis = [list(z) for z in zip(self._xaxis_data, y_axis)]
           它假定你已经调用过 ``add_xaxis()``；脚本没调用，``_xaxis_data`` 这个属性
           根本不存在，于是 ``AttributeError: 'EffectScatter' object has no
           attribute '_xaxis_data'``。
        3. **修法**：
           - 先 ``add_xaxis([])`` 把坐标系建出来。这一步不能省：不建 xAxis，
             ``set_global_opts(xaxis_opts=...)`` 会被 pyecharts 静默忽略，
             轴类型退回类目轴，坐标就全乱了；
           - 换用 ``Scatter``：它在 x 轴数据为空时把 ``[x, y, tip]`` **原样透传**，
             正好对上"每个点自带坐标 + 悬浮富文本"的需求；
           - tooltip 用 ``JsCode`` 读 ``data[2]``，悬浮即见完整订单/仓库信息；
           - 客户点固定大小；仓库用黑色大菱形最后添加，天然压在最上层；
             配好图例、工具箱（可导出 PNG）与滚轮缩放。
    """
    try:
        from pyecharts.charts import Scatter
        from pyecharts import options as opts
        from pyecharts.commons.utils import JsCode
    except ImportError as exc:  # pragma: no cover - 取决于运行环境
        raise ImportError(
            "绘图需要 pyecharts，请先在当前环境安装：\n"
            "    python -m pip install pyecharts\n"
            "（不装也能用本文件其余功能：算例解析、tabulate 表格、matplotlib 静态图）"
        ) from exc

    depots = list(inst.depots.values())
    orders = list(inst.orders.values())
    if not depots and not orders:
        raise ValueError(f"{inst.name}: 算例里没有节点，无法绘图")

    # ---- 分组：客户按归属仓库 ----
    grouped: Dict[str, List[Order]] = {}
    for o in orders:
        grouped.setdefault(o.depot, []).append(o)

    # ========== 修改：客户点固定尺寸，不再随需求量变化 ==========
    fixed_customer_size = 10
    # 所有系列的悬浮文本都存在数据第 3 维，统一用这个 formatter 取出来
    tip_formatter = JsCode("function (p) { return p.data[2]; }")

    chart = Scatter(
        init_opts=opts.InitOpts(
            width="100%",    # 画布加宽
            height="100vh",    # 画布加高
            theme="light",
            page_title=f"{inst.name} 节点分布",
        )
    )
    # 关键：先建 xAxis，后面 set_global_opts 里的 xaxis_opts 才会生效
    chart.add_xaxis([])

    n_soft = sum(1 for o in orders if not o.hard)
    chart.set_global_opts(
        title_opts=opts.TitleOpts(
            title=f"{inst.name} 多仓配送节点分布",
            subtitle=(
                f"仓库 {len(depots)} 个　订单 {len(orders)} 单"
                f"（硬窗 {len(orders) - n_soft} / 软窗 {n_soft}）"
            ),
            pos_left="center",
            pos_top="1%",
        ),
        xaxis_opts=opts.AxisOpts(
            name="X 坐标 (km)",
            type_="value",
            is_scale=True,          # 按数据范围取轴，不强制从 0 起
            name_location="middle",
            name_gap=30,
            splitline_opts=opts.SplitLineOpts(
                is_show=True, linestyle_opts=opts.LineStyleOpts(opacity=0.25)
            ),
            axisline_opts=opts.AxisLineOpts(
                linestyle_opts=opts.LineStyleOpts(color="#666")
            ),
        ),
        yaxis_opts=opts.AxisOpts(
            name="Y 坐标 (km)",
            type_="value",
            is_scale=True,
            name_location="middle",
            name_gap=45,
            splitline_opts=opts.SplitLineOpts(
                is_show=True, linestyle_opts=opts.LineStyleOpts(opacity=0.25)
            ),
            axisline_opts=opts.AxisLineOpts(
                linestyle_opts=opts.LineStyleOpts(color="#666")
            ),
        ),
        tooltip_opts=opts.TooltipOpts(
            trigger="item",
            is_confine=True,
            background_color="rgba(255,255,255,0.96)",
            border_color="#999",
            textstyle_opts=opts.TextStyleOpts(color="#222", font_size=12),
            formatter=tip_formatter,
        ),
        legend_opts=opts.LegendOpts(
            type_="scroll",
            orient="vertical",
            pos_right="2%",
            pos_top="middle",
            item_gap=8,
            textstyle_opts=opts.TextStyleOpts(font_size=11),
        ),
        toolbox_opts=opts.ToolboxOpts(is_show=True, pos_right="2%", pos_top="1%"),
        datazoom_opts=[opts.DataZoomOpts(type_="inside")],
    )
    # ========== 修改：放大绘图网格区域，更大绘图空间 ==========
    chart.options["grid"] = {
        "left": "7%",
        "right": "10%",   # 右侧给图例留出更大空间
        "top": "14%",
        "bottom": "10%",
    }

    # ---- 客户：每个仓库一个系列，一种颜色 ----
    colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f",
    ]
    for idx, depot_id in enumerate(sorted(grouped)):
        group = grouped[depot_id]
        data = []
        for o in group:
            hard_tag = "🔒 硬时间窗（必须准时）" if o.hard else "✅ 软时间窗（迟到计罚）"
            tip = (
                f"<b>客户 {o.id}</b><br/>"
                f"归属仓库：{o.depot}<br/>"
                f"坐标：({o.x:.3f}, {o.y:.3f})<br/>"
                f"需求量：{o.volume_m3:.2f} m³<br/>"
                f"时间窗：[{o.tw_start}, {o.tw_end}] 分钟<br/>"
                f"卸货系数 α：{o.service_min_per_m3:.3f} min/m³<br/>"
                f"{hard_tag}"
            )
            data.append([float(o.x), float(o.y), tip])
        chart.add_yaxis(
            series_name=f"{depot_id} 客户（{len(group)}）",
            y_axis=data,
            symbol="circle",
            symbol_size=fixed_customer_size, # 固定大小
            label_opts=opts.LabelOpts(is_show=False),
            itemstyle_opts=opts.ItemStyleOpts(
                color=colors[idx % len(colors)],
                opacity=0.85,
                border_color="#ffffff",
                border_width=0.8,
            ),
        )

    # ---- 仓库：最后添加，压在最上层 ----
    depot_label = JsCode("function (p) { return p.data[3]; }")
    depot_data = []
    for d in depots:
        cnt = len(grouped.get(d.id, []))
        tip = (
            f"<b>仓库 {d.id}</b><br/>"
            f"坐标：({d.x:.3f}, {d.y:.3f})<br/>"
            f"营业时间：[{d.open_min}, {d.close_min}] 分钟<br/>"
            f"归属订单：{cnt} 单"
        )
        depot_data.append([float(d.x), float(d.y), tip, d.id])
    chart.add_yaxis(
        series_name="仓库",
        y_axis=depot_data,
        symbol="diamond",
        symbol_size=24,
        label_opts=opts.LabelOpts(
            is_show=True, position="top", font_size=12,
            font_weight="bold", color="#111111", formatter=depot_label,
        ),
        itemstyle_opts=opts.ItemStyleOpts(
            color="#111111", border_color="#ffffff", border_width=1.5
        ),
    )

    # ---- 落盘：父目录不存在就建，避免又一个小坑 ----
    parent = os.path.dirname(os.path.abspath(save_html))
    if parent:
        os.makedirs(parent, exist_ok=True)
    chart.render(save_html)
    print(f"[OK] 交互式图已保存至 {save_html}（浏览器打开，可缩放 / 导出 PNG）")
    return chart


import matplotlib.pyplot as plt

def plot_instance(inst: Instance, save_path: Optional[str] = None, show: bool = True):
    """
    绘制 MDVRPTW 算例散点图：仓库 + 客户
    - 仓库：黑色菱形标记
    - 客户：按归属仓库区分颜色
    Args:
        inst: Instance 对象
        save_path: 图片保存路径（如 "fig/pr01_n20.png"），None不保存
        show: 是否弹出窗口展示
    """
    plt.figure(figsize=(8, 6), dpi=150)

    # 仓库集合
    depots = list(inst.depots.values())
    # 客户按仓库分组
    from collections import defaultdict
    cust_by_depot = defaultdict(list)
    for o in inst.orders.values():
        cust_by_depot[o.depot].append(o)

    # 配色
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
    depot_id_list = [d.id for d in depots]

    for idx, d_id in enumerate(depot_id_list):
        d_obj = inst.depots[d_id]
        # 画仓库
        plt.scatter(d_obj.x, d_obj.y, marker="D", c="black", s=60, zorder=10)
        plt.text(d_obj.x, d_obj.y, d_id, fontsize=7, ha="right")
        # 画属于这个仓库的客户
        customers = cust_by_depot.get(d_id, [])
        c = colors[idx % len(colors)]
        xs = [o.x for o in customers]
        ys = [o.y for o in customers]
        plt.scatter(xs, ys, color=c, s=18, alpha=0.8)

    plt.xlabel("X coordinate (km)")
    plt.ylabel("Y coordinate (km)")
    plt.title(f"{inst.name} | Depot & Customer Nodes")
    plt.grid(alpha=0.3, linewidth=0.4)
    plt.axis("equal")

    if save_path is not None:
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cordeau MDVRPTW 算例解析与派生算例构造（同构车队，tabulate表格）")
    ap.add_argument("--file", default=None, help="单个算例文件；缺省遍历全部")
    ap.add_argument("--n", type=int, default=None, help="客户数（派生算例）")
    ap.add_argument("--seed", type=int, default=0, help="随机种子（聚类选点、软窗）")
    ap.add_argument("--build", action="store_true", help="构造 Instance 并打印实例明细表格")
    ap.add_argument("--fmt", default="grid", help="表格格式：grid / github（markdown，论文直接复制）")
    args = ap.parse_args(argv)

    files = [args.file] if args.file else list_benchmarks()
    if not files:
        print(f"未在 {BENCH_DIR} 找到算例文件")
        return 1

    if not args.build and args.n is None:
        print_bench_table(files, tablefmt=args.fmt)
        return 0

    for path in files:
        data = load_cordeau(path)
        inst = build_instance(data, n_customers=args.n, seed=args.seed)
        print_instance_table(inst, tablefmt=args.fmt)
        plot_instance_pyecharts(inst)
        plot_instance(inst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
