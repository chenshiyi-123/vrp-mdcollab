"""可视化系统：Streamlit + Plotly，读取 instance.json + solution.json 出图。

页面内容：
- 顶部指标卡片：总成本、里程、空驶率、用车数、准点率、压单数；
- 方案地图：仓库、客户、每辆车的路径，调拨段用红色虚线区分；
- 车辆甘特：每辆车的行驶/等待/服务/回程时间块；
- 车次明细：每辆车的订单数、里程、工时、装载率、成本表格。

运行方式：
    pip install streamlit plotly
    streamlit run src/app.py

数据来源：
    算例：data/instances/*.json
    方案：results/*.json（由 run_demo.py 或实验脚本生成）
"""
from __future__ import annotations

import json
import os

import plotly.graph_objects as go
import streamlit as st

# 项目根目录：本文件位于 src/ 下，向上一级即项目根。
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "instances")
RES = os.path.join(ROOT, "results")

st.set_page_config(page_title="跨仓协同配送仿真", layout="wide")


@st.cache_data
def load_json(path: str):
    """读取 JSON 文件，结果按路径缓存，避免每次交互都重新读盘。"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pick(prompt: str, folder: str):
    """在侧边栏生成文件下拉框，返回选中文件的绝对路径。

    Args:
        prompt: 下拉框标签。
        folder: 待选文件夹。

    Returns:
        选中 JSON 文件的完整路径。

    Note:
        文件夹为空时直接 st.error + st.stop()，页面停止渲染。
        因此第一次运行前必须先跑 run_demo.py 生成算例和方案。
    """
    files = sorted(f for f in os.listdir(folder) if f.endswith(".json"))
    if not files:
        st.error(f"{folder} 里没有 json，先跑 run_demo.py")
        st.stop()
    return os.path.join(folder, st.sidebar.selectbox(prompt, files))


def draw_map(inst, sol):
    """绘制方案地图。

    图层（从下到上）：
        1. 客户点：按出货仓分组，plotly 自动分配颜色；
        2. 调拨段：红色虚线，仅当 target ≠ home 时绘制；
        3. 车辆路径：从 home 出发，经各停靠点，回 home，按车辆着色；
        4. 仓库：黑色方块，标注仓库 id。

    Args:
        inst: instance.json 字典。
        sol: solution.json 字典。

    Returns:
        plotly Figure 对象。

    Note:
        车辆颜色由 hash(vehicle) 生成，同一进程内稳定，但跨进程（重启 Streamlit）
        颜色可能变化。论文截图时应一次性生成所有图，避免不同批次颜色不一致。
        yaxis_scaleanchor="x" 保证 x/y 等比例，平面坐标下路径不会被拉伸。
    """
    fig = go.Figure()
    depot = {d["id"]: d for d in inst["depots"]}
    orders = {o["id"]: o for o in inst["orders"]}

    # 客户点：按出货仓分组。
    for did, d in depot.items():
        pts = [o for o in inst["orders"] if o["depot"] == did]
        if not pts:
            continue
        fig.add_trace(
            go.Scatter(
                x=[p["x"] for p in pts],
                y=[p["y"] for p in pts],
                mode="markers",
                marker=dict(size=8, opacity=0.75),
                name=f"{did} 客户",
            )
        )

    # 车辆路径：调拨段用红色虚线单独画一层，其余用车辆色实线。
    for r in sol["routes"]:
        home, tgt = depot[r["home"]], depot[r["target"]]
        color = (
            f"rgba({hash(r['vehicle']) % 200 + 40},"
            f"{(hash(r['vehicle']) // 3) % 180 + 40},200,0.85)"
        )
        xs, ys = [home["x"]], [home["y"]]
        if r["target"] != r["home"]:
            xs.append(tgt["x"])
            ys.append(tgt["y"])
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color="red", width=3, dash="dash"),
                    name=f"{r['vehicle']} 空驶调拨",
                    showlegend=False,
                )
            )
        for s in r["stops"]:
            xs.append(orders[s["order"]]["x"])
            ys.append(orders[s["order"]]["y"])
        xs.append(home["x"])
        ys.append(home["y"])
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                line=dict(width=2, color=color),
                marker=dict(size=4),
                name=r["vehicle"],
                hovertemplate=f"{r['vehicle']} 至 {r['target']}<extra></extra>",
            )
        )

    # 仓库：黑色方块，放在最上层。
    fig.add_trace(
        go.Scatter(
            x=[d["x"] for d in depot.values()],
            y=[d["y"] for d in depot.values()],
            mode="markers+text",
            marker=dict(size=20, symbol="square", color="black"),
            text=list(depot.keys()),
            textposition="top center",
            name="仓库",
        )
    )

    fig.update_layout(
        height=600,
        xaxis_title="x (km)",
        yaxis_title="y (km)",
        yaxis_scaleanchor="x",
        legend=dict(font=dict(size=9)),
    )
    return fig


def draw_gantt(inst, sol):
    """绘制车辆甘特图。

    每行一辆车，时间块含义：
        红色      第一段且发生调拨：调拨空驶 + 装货 + 行驶合并块；
        蓝色      普通行驶段；
        紫色      早到等待；
        绿色      客户处服务；
        灰色      最后客户回归属仓。

    Args:
        inst: instance.json 字典（当前实现未使用，保留以统一接口）。
        sol: solution.json 字典。

    Returns:
        plotly Figure 对象。

    Note:
        solution.json 只记录每个客户点的 arrive/start/leave，不记录
        "仓 → 第一客户"之间的分段明细。因此第一段是合并块，
        无法在甘特图上区分"调拨空驶占多少、装货占多少、行驶占多少"。
        要做到逐段细分，需要 evaluate.py 额外输出 segment 明细。
    """
    fig = go.Figure()
    for i, r in enumerate(sol["routes"]):
        clock, prev = r["depart"], r["home"]
        for k, s in enumerate(r["stops"]):
            arrive = s["arrive"]
            # 第一段且发生调拨时，这一块合并了调拨空驶、装货、行驶三种活动。
            label = (
                "调拨空驶+装货+行驶"
                if (k == 0 and r["target"] != r["home"])
                else "行驶"
            )
            color = (
                "#d62728"
                if (k == 0 and r["target"] != r["home"])
                else "#1f77b4"
            )
            fig.add_trace(
                go.Bar(
                    y=[r["vehicle"]],
                    x=[max(arrive - clock, 0)],
                    base=[clock],
                    orientation="h",
                    marker_color=color,
                    showlegend=(i == 0),
                    name=label,
                    legendgroup=label,
                    hovertemplate=f"{prev} -> {s['order']}<extra></extra>",
                )
            )
            # 早到等待：到达后到开始服务之间的空档。
            if s["start"] > arrive + 1e-6:
                fig.add_trace(
                    go.Bar(
                        y=[r["vehicle"]],
                        x=[s["start"] - arrive],
                        base=[arrive],
                        orientation="h",
                        marker_color="#9467bd",
                        showlegend=(i == 0),
                        name="等待",
                        legendgroup="等待",
                    )
                )
            # 服务块。
            fig.add_trace(
                go.Bar(
                    y=[r["vehicle"]],
                    x=[s["leave"] - s["start"]],
                    base=[s["start"]],
                    orientation="h",
                    marker_color="#2ca02c",
                    showlegend=(i == 0),
                    name="服务",
                    legendgroup="服务",
                )
            )
            clock, prev = s["leave"], s["order"]
        # 回程块：最后客户离开到回到归属仓。
        fig.add_trace(
            go.Bar(
                y=[r["vehicle"]],
                x=[r["return"] - clock],
                base=[clock],
                orientation="h",
                marker_color="#7f7f7f",
                showlegend=(i == 0),
                name="回程",
                legendgroup="回程",
            )
        )

    fig.update_layout(
        barmode="stack",
        height=max(360, 30 * len(sol["routes"]) + 140),
        xaxis_title="时刻（分钟，从 0 点起算）",
        yaxis_title="车辆",
        # 固定显示 7:00—21:00，超出该范围的车辆会被裁掉。
        xaxis=dict(range=[420, 1260]),
        bargap=0.25,
    )
    return fig


def main():
    """Streamlit 页面入口：侧边栏选算例和方案，顶部指标卡，三个标签页。"""
    st.title("跨仓协同送取路径仿真系统")
    inst_path = pick("算例", DATA)
    sol_path = pick("方案", RES)
    inst, sol = load_json(inst_path), load_json(sol_path)
    m = sol["metrics"]

    # 顶部六张指标卡。
    c = st.columns(6)
    for col, label, val in zip(
        c,
        ["总成本(元)", "里程(km)", "空驶率", "用车数", "准点率", "压单"],
        [
            f"{m['total_cost']:.0f}",
            f"{m['distance_km']:.0f}",
            f"{m['deadhead_rate']:.1%}",
            m["vehicles_used"],
            f"{m['on_time_rate']:.1%}",
            m["unserved"],
        ],
    ):
        col.metric(label, val)

    tab1, tab2, tab3 = st.tabs(["方案地图", "车辆甘特", "车次明细"])
    with tab1:
        st.plotly_chart(draw_map(inst, sol), use_container_width=True)
    with tab2:
        st.plotly_chart(draw_gantt(inst, sol), use_container_width=True)
    with tab3:
        st.dataframe(
            [
                {
                    "车辆": r["vehicle"],
                    "归属": r["home"],
                    "装货仓": r["target"],
                    "订单数": len(r["orders"]),
                    "里程": r["distance_km"],
                    "时长h": r["work_hours"],
                    "装载率": r["load_rate"],
                    "成本": r["cost"],
                }
                for r in sol["routes"]
            ],
            use_container_width=True,
        )


if __name__ == "__main__":
    main()