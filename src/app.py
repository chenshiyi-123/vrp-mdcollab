"""可视化系统（研究点 3）：Streamlit + Plotly，读 instance.json + solution.json 出图。

对应任务书指标 2 / 纪要 §8.4 待办 18，要能看到：
    仓库与客户分布、车辆归属、跨仓调拨轨迹、装卸与等待、沿途装载变化、指标对比

运行：
    pip install streamlit plotly
    streamlit run src/app.py
"""
from __future__ import annotations

import json
import os

import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "instances")
RES = os.path.join(ROOT, "results")

st.set_page_config(page_title="跨仓协同配送仿真", layout="wide")


@st.cache_data
def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pick(prompt: str, folder: str):
    files = sorted(f for f in os.listdir(folder) if f.endswith(".json"))
    if not files:
        st.error(f"{folder} 里没有 json，先跑 run_demo.py")
        st.stop()
    return os.path.join(folder, st.sidebar.selectbox(prompt, files))


def draw_map(inst, sol):
    fig = go.Figure()
    depot = {d["id"]: d for d in inst["depots"]}
    orders = {o["id"]: o for o in inst["orders"]}

    # 客户点：按出货仓着色
    for did, d in depot.items():
        pts = [o for o in inst["orders"] if o["depot"] == did]
        if not pts:
            continue
        fig.add_trace(go.Scatter(
            x=[p["x"] for p in pts], y=[p["y"] for p in pts], mode="markers",
            marker=dict(size=8, opacity=0.75), name=f"{did} 客户"))

    # 路径：调拨段用虚线，其余实线
    for r in sol["routes"]:
        home, tgt = depot[r["home"]], depot[r["target"]]
        color = f"rgba({hash(r['vehicle']) % 200 + 40},{(hash(r['vehicle']) // 3) % 180 + 40},200,0.85)"
        xs, ys = [home["x"]], [home["y"]]
        if r["target"] != r["home"]:
            xs.append(tgt["x"]); ys.append(tgt["y"])
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                                     line=dict(color="red", width=3, dash="dash"),
                                     name=f"{r['vehicle']} 空驶调拨", showlegend=False))
        for s in r["stops"]:
            xs.append(orders[s["order"]]["x"]); ys.append(orders[s["order"]]["y"])
        xs.append(home["x"]); ys.append(home["y"])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", line=dict(width=2, color=color),
                                 marker=dict(size=4), name=r["vehicle"],
                                 hovertemplate=f"{r['vehicle']} 至 {r['target']}<extra></extra>"))

    # 仓库
    fig.add_trace(go.Scatter(
        x=[d["x"] for d in depot.values()], y=[d["y"] for d in depot.values()],
        mode="markers+text", marker=dict(size=20, symbol="square", color="black"),
        text=list(depot.keys()), textposition="top center", name="仓库"))

    fig.update_layout(height=600, xaxis_title="x (km)", yaxis_title="y (km)",
                      yaxis_scaleanchor="x", legend=dict(font=dict(size=9)))
    return fig


def draw_gantt(inst, sol):
    """车辆甘特：装货+调拨 / 行驶 / 服务 / 等待 / 回程。

    注：solution.json 只记录了每个客户点的到达/开始/离开时刻，所以"出发 -> 第一站"
    这一段是"调拨空驶 + 装货 + 行驶"的合并块（调拨用红色标出）。
    要做到逐段细分，需要 evaluator 额外输出 segment 明细，留作下一步。
    """
    fig = go.Figure()
    for i, r in enumerate(sol["routes"]):
        clock, prev = r["depart"], r["home"]
        for k, s in enumerate(r["stops"]):
            arrive = s["arrive"]
            label = "调拨空驶+装货+行驶" if (k == 0 and r["target"] != r["home"]) else "行驶"
            color = "#d62728" if (k == 0 and r["target"] != r["home"]) else "#1f77b4"
            fig.add_trace(go.Bar(y=[r["vehicle"]], x=[max(arrive - clock, 0)], base=[clock],
                                 orientation="h", marker_color=color,
                                 showlegend=(i == 0), name=label, legendgroup=label,
                                 hovertemplate=f"{prev} -> {s['order']}<extra></extra>"))
            if s["start"] > arrive + 1e-6:
                fig.add_trace(go.Bar(y=[r["vehicle"]], x=[s["start"] - arrive], base=[arrive],
                                     orientation="h", marker_color="#9467bd",
                                     showlegend=(i == 0), name="等待", legendgroup="等待"))
            fig.add_trace(go.Bar(y=[r["vehicle"]], x=[s["leave"] - s["start"]], base=[s["start"]],
                                 orientation="h", marker_color="#2ca02c",
                                 showlegend=(i == 0), name="服务", legendgroup="服务"))
            clock, prev = s["leave"], s["order"]
        fig.add_trace(go.Bar(y=[r["vehicle"]], x=[r["return"] - clock], base=[clock], orientation="h",
                             marker_color="#7f7f7f", showlegend=(i == 0), name="回程", legendgroup="回程"))

    fig.update_layout(barmode="stack", height=max(360, 30 * len(sol["routes"]) + 140),
                      xaxis_title="时刻（分钟，从 0 点起算）", yaxis_title="车辆",
                      xaxis=dict(range=[420, 1260]), bargap=0.25)
    return fig


def main():
    st.title("跨仓协同送取路径仿真系统")
    inst_path = pick("算例", DATA)
    sol_path = pick("方案", RES)
    inst, sol = load_json(inst_path), load_json(sol_path)
    m = sol["metrics"]

    c = st.columns(6)
    for col, label, val in zip(c,
                               ["总成本(元)", "里程(km)", "空驶率", "用车数", "准点率", "压单"],
                               [f"{m['total_cost']:.0f}", f"{m['distance_km']:.0f}",
                                f"{m['deadhead_rate']:.1%}", m["vehicles_used"],
                                f"{m['on_time_rate']:.1%}", m["unserved"]]):
        col.metric(label, val)

    tab1, tab2, tab3 = st.tabs(["方案地图", "车辆甘特", "车次明细"])
    with tab1:
        st.plotly_chart(draw_map(inst, sol), use_container_width=True)
    with tab2:
        st.plotly_chart(draw_gantt(inst, sol), use_container_width=True)
    with tab3:
        st.dataframe([{
            "车辆": r["vehicle"], "归属": r["home"], "装货仓": r["target"],
            "订单数": len(r["orders"]), "里程": r["distance_km"], "时长h": r["work_hours"],
            "装载率": r["load_rate"], "成本": r["cost"],
        } for r in sol["routes"]], use_container_width=True)


if __name__ == "__main__":
    main()
