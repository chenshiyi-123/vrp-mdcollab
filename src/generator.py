"""算例生成器：在拿到真实业务数据之前，生成可复现的合成算例，用于跑通整条流水线。

设计目标：
- 规模可调：仓库数、车辆数、订单数可覆盖 1—3 个数量级；
- 运力不均衡可调：通过 imbalance 参数控制各仓之间的忙闲差异，
  这是后续"跨仓调拨"实验的自变量；
- 车队异构：不同车型在容积、里程上限、固定成本、单公里成本、速度上均不同；
- 软硬时间窗并存：hard_ratio 控制硬窗订单占比。

所有随机性均由 seed 控制，同一组参数 + 同一 seed 生成完全相同的算例。
"""
from __future__ import annotations

import math
import random
from typing import List

from instance import Depot, Instance, Order, Vehicle

# 车型配置表。
# 键为车型代号，值为 (容积 m³, 最大里程 km, 固定成本 元, 单公里成本 元/km, 速度 km/h)。
# 新增车型时在此处追加即可，make_instance 会按代号随机抽取。
VTYPES = {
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
    """生成一个合成算例。

    Args:
        name: 算例名称，会写入 Instance.name 并用于结果文件命名。
        n_depots: 仓库数量，取值范围 1—5。
            仓库坐标从固定的 5 个候选点中按顺序截取，因此 n_depots > 5 会报错。
        n_vehicles: 车辆总数。车辆先按仓库数平均分配，余数补给随机仓库。
            注意：要求 n_vehicles >= n_depots，否则平均分配阶段每仓分到 0 辆，
            全部车辆进入"补齐余数"分支，归属仓完全随机，失去"按仓分配"的意义。
        n_orders: 订单总数。订单按 imbalance 计算出的权重分配到各仓。
        imbalance: 运力不均衡程度，取值范围建议 [0, 1]。
            0 表示各仓订单量大致平均；1 表示订单量向最后一个仓极度倾斜。
            该参数是后续"跨仓调拨是否有价值"实验的核心自变量。
        hard_ratio: 硬时间窗订单占比，取值范围 [0, 1]。
            每个订单独立以该概率被设为硬窗，因此实际比例会在该值附近波动，
            订单数越少波动越大。
        seed: 随机种子。同一组参数 + 同一 seed 生成完全相同的算例，用于复现实验。

    Returns:
        构造完成的 Instance 实例。

    Note:
        生成的算例使用平面坐标（geo=False），坐标单位为 km。
        仓库铺在 60×60 km 区域内，客户散布在所属仓库周围 3—30 km。
        由于客户围绕仓库极坐标散布，坐标可能为负值，平面模式下不影响距离计算。
    """
    rng = random.Random(seed)

    # ---------- 仓库：从 5 个固定候选点中按顺序截取 ----------
    # 候选点覆盖 60×60 km 区域的不同方位，保证仓间距离有区分度。
    # 截取顺序固定，因此 n_depots 相同的算例仓库坐标完全一致，便于横向对比。
    depot_xy = [(0.0, 0.0), (45.0, 5.0), (20.0, 40.0), (55.0, 45.0), (10.0, 55.0)][:n_depots]
    depots = [
        Depot(
            id=f"D{i + 1}",
            name=f"{['东', '西', '南', '北', '中'][i]}仓",
            x=x,
            y=y,
            # 装货效率在 2—4 分钟/m³ 之间随机，模拟不同仓库的作业能力差异。
            load_min_per_m3=rng.uniform(2.0, 4.0),
        )
        for i, (x, y) in enumerate(depot_xy)
    ]

    # ---------- 车辆：先按仓平均分配，再把余数补到随机仓 ----------
    vehicles: List[Vehicle] = []
    seq = 0

    # 第一阶段：每个仓分到 n_vehicles // n_depots 辆车，车型随机。
    # 注意：整数除法。若 n_vehicles < n_depots，此处每仓分到 0 辆，
    # 所有车辆都会进入下方"补齐余数"分支。
    for d in depots:
        for _ in range(n_vehicles // n_depots):
            seq += 1
            vt = rng.choice(["S", "M", "L"])
            cap, dmax, fixed, cpk, spd = VTYPES[vt]
            vehicles.append(
                Vehicle(
                    id=f"K{seq:02d}",
                    home=d.id,
                    vtype=vt,
                    capacity_m3=cap,
                    max_distance_km=dmax,
                    fixed_cost=fixed,
                    cost_per_km=cpk,
                    speed_kmh=spd,
                )
            )

    # 第二阶段：补齐 n_vehicles % n_depots 的余数。
    # 注意：余数车辆固定使用 M 型车，且归属仓随机，
    # 因此当 n_vehicles 不能被 n_depots 整除时，各仓车辆数会略有差异，
    # 这种差异不是由 imbalance 控制的，而是由取整余数引入的噪声。
    while len(vehicles) < n_vehicles:
        seq += 1
        d = rng.choice(depots)
        cap, dmax, fixed, cpk, spd = VTYPES["M"]
        vehicles.append(
            Vehicle(
                id=f"K{seq:02d}",
                home=d.id,
                vtype="M",
                capacity_m3=cap,
                max_distance_km=dmax,
                fixed_cost=fixed,
                cost_per_km=cpk,
                speed_kmh=spd,
            )
        )

    # ---------- 订单：按 imbalance 控制各仓接单量 ----------
    # 权重公式 weights[i] = 1 + imbalance * (i - (n_depots-1)/2)。
    # 该公式关于仓库索引中心对称：索引越小权重越低，索引越大权重越高。
    # imbalance=0 时所有仓库权重均为 1，订单平均分配；
    # imbalance=1 时，第一个仓权重约 1 - (n_depots-1)/2，最后一个仓权重约 1 + (n_depots-1)/2。
    # 下限 0.15 防止权重过小导致某仓订单数被压到 0。
    weights = [1.0 + imbalance * (i - (n_depots - 1) / 2) for i in range(n_depots)]
    weights = [max(w, 0.15) for w in weights]

    # 按权重把 n_orders 分配到各仓。
    # 注意：counts[-1] += 余数，把取整产生的余数全部补给最后一个仓。
    # 这会进一步加剧最后一个仓的订单量，是 imbalance 之外的第二重倾斜来源。
    total_w = sum(weights)
    counts = [int(n_orders * w / total_w) for w in weights]
    counts[-1] += n_orders - sum(counts)

    orders: List[Order] = []
    seq = 0

    # 对每个仓生成其负责的订单。
    for d, cnt in zip(depots, counts):
        for _ in range(cnt):
            seq += 1

            # 客户位置：以仓库为原点，在极坐标下随机散布。
            # 角度 [0, 2π) 均匀，半径 [3, 30) km 均匀，保证客户不会离仓太近或太远。
            ang = rng.uniform(0, 2 * math.pi)
            rad = rng.uniform(3, 30)
            x = d.x + rad * math.cos(ang)
            y = d.y + rad * math.sin(ang)

            # 订单体积：1.0—4.0 m³ 均匀随机，保留两位小数。
            # 与车型容积（5/8/12 m³ × 80% 有效容积 = 4/6.4/9.6 m³）对比可知，
            # 单车可装多个订单，但小车型在需求密集时可能装不下。
            vol = round(rng.uniform(1.0, 4.0), 2)

            # 时间窗：两个波次模拟真实配送的上午/下午班次。
            # 55% 概率落在上午 9:00—11:00 开始（540—660 分钟），
            # 45% 概率落在下午 13:00—16:00 开始（780—960 分钟）。
            # 窗口长度为 90/120/180 分钟三档随机。
            if rng.random() < 0.55:
                s = rng.randint(540, 660)
            else:
                s = rng.randint(780, 960)

            orders.append(
                Order(
                    id=f"O{seq:04d}",
                    depot=d.id,
                    x=x,
                    y=y,
                    volume_m3=vol,
                    tw_start=s,
                    tw_end=s + rng.choice([90, 120, 180]),
                    # 每个订单独立以 hard_ratio 概率设为硬窗。
                    # 实际硬窗占比会在 hard_ratio 附近二项分布波动，订单数少时波动明显。
                    hard=rng.random() < hard_ratio,
                    # 客户卸货效率 4—8 分钟/m³ 随机，模拟不同客户现场的作业条件差异。
                    service_min_per_m3=rng.uniform(4.0, 8.0),
                    customer=f"C{seq:04d}",
                )
            )

    return Instance(name=name, depots=depots, vehicles=vehicles, orders=orders)


def report_instance(inst: Instance) -> str:
    """生成算例画像的文本摘要，用于快速判断各仓运力是否紧张。

    Args:
        inst: 待描述的算例。

    Returns:
        多行文本，每行对应一个仓库，列含义见下方说明。

    输出列：
        仓     仓库 id
        订单数  该仓订单总数
        需求m3  该仓订单总体积
        运力m3  该仓所有车辆的有效容积之和（已乘 capacity_ratio）
        负荷率  需求m3 ÷ 运力m3。> 100% 表示该仓自身运力不足以完成全部订单，
                是跨仓调拨的候选来源；< 100% 表示该仓有富余运力可外派。
        车辆数  该仓车辆数

    Note:
        负荷率是判断"哪个仓需要支援、哪个仓能支援别人"的直接指标。
        若所有仓负荷率都远低于 100%，说明算例整体运力过剩，协同实验不会有明显收益；
        若所有仓都远高于 100%，说明整体运力不足，调拨也无济于事，只能压单或外协。
        理想的协同实验算例应让部分仓 > 100%、部分仓 < 100%。
    """
    lines = [
        f"算例 {inst.name}: {len(inst.depots)} 仓 / {len(inst.vehicles)} 车 / {len(inst.orders)} 单"
    ]
    lines.append(f"{'仓':<4}{'订单数':>6}{'需求m3':>9}{'运力m3':>9}{'负荷率':>8}{'车辆数':>7}")
    for d in inst.depots.values():
        os_ = inst.orders_of(d.id)
        # 运力按有效容积累加，与模型中的容量约束口径一致。
        cap = sum(inst.capacity_of(v.id) for v in inst.vehicles_of(d.id))
        dem = sum(o.volume_m3 for o in os_)
        rate = dem / cap if cap else float("inf")
        lines.append(
            f"{d.id:<4}{len(os_):>6}{dem:>9.1f}{cap:>9.1f}{rate:>8.0%}"
            f"{len(inst.vehicles_of(d.id)):>7}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import os
    import sys

    # 输出目录：项目根目录下的 data/instances/。
    # 路径基于本文件位置计算，因此从任何工作目录运行都能正确落盘。
    out = os.path.join(os.path.dirname(__file__), "..", "data", "instances")
    os.makedirs(out, exist_ok=True)

    # 四档算例，覆盖从"可精确求解"到"可视化演示规模"的范围：
    #   tiny  2 仓 4 车 6 单   —— 用于手算校验和单元测试
    #   small 3 仓 10 车 30 单 —— 用于小规模精确求解与 ALNS 对标
    #   mid   3 仓 15 车 80 单 —— 用于主实验与协同对比
    #   big   4 仓 30 车 150 单 —— 用于性能测试与可视化演示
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