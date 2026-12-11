import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="不确定性决策智能体", layout="wide")
st.title("不确定性决策智能体")
st.caption("Decision Making Under Uncertainty · 五大经典准则全解析")

with st.sidebar:
    st.header("决策矩阵配置")
    num_plans = st.number_input("备选方案数量", min_value=2, max_value=6, value=3, step=1)
    num_states = st.number_input("自然状态数量", min_value=2, max_value=6, value=4, step=1)
    
    st.markdown("---")
    st.subheader("折中准则参数")
    alpha = st.slider("乐观系数 α (0~1)", 0.0, 1.0, 0.5, step=0.1)
    st.caption("α=1为极度乐观，α=0为极度悲观")

plan_names = [f"方案 {chr(65+i)}" for i in range(num_plans)]
state_names = [f"状态 {i+1}" for i in range(num_states)]

st.subheader("1. 方案损益矩阵输入 (单位: 万元)")
st.markdown("请填写每个方案在不同自然状态下的收益矩阵（亏损填负数）：")

if num_plans == 3 and num_states == 4:
    default_data = np.array([[20, 10, 5, -5], 
                             [15, 15, 10, 0], 
                             [10, 12, 12, 10]])
else:
    default_data = np.zeros((num_plans, num_states))

df = pd.DataFrame(default_data, index=plan_names, columns=state_names)
edited_df = st.data_editor(df, use_container_width=True)

row_min = edited_df.min(axis=1)
maximin_val = row_min.max()
maximin_plan = row_min.idxmax()

row_max = edited_df.max(axis=1)
maximax_val = row_max.max()
maximax_plan = row_max.idxmax()

hurwicz_vals = alpha * row_max + (1 - alpha) * row_min
hurwicz_val = hurwicz_vals.max()
hurwicz_plan = hurwicz_vals.idxmax()

laplace_vals = edited_df.mean(axis=1)
laplace_val = laplace_vals.max()
laplace_plan = laplace_vals.idxmax()

regret_matrix = edited_df.apply(lambda x: x.max() - x, axis=0)
max_regrets = regret_matrix.max(axis=1)
minimax_regret_val = max_regrets.min()
minimax_regret_plan = max_regrets.idxmin()

st.subheader("2. 智能体决策结果对比")
st.markdown("不同准则代表不同的性格与风险偏好，智能体自动给出各准则下的推荐方案：")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("悲观准则 (稳妥)", maximin_plan)
c2.metric("乐观准则 (激进)", maximax_plan)
c3.metric("折中准则 (中庸)", hurwicz_plan)
c4.metric("等可能准则 (平均)", laplace_plan)
c5.metric("后悔值准则 (少遗憾)", minimax_regret_plan)

st.info(f"**综合诊断**：如果你极度厌恶风险，选 **{maximin_plan}**；如果你想搏一把，选 **{maximax_plan}**；如果你不想事后拍大腿，选 **{minimax_regret_plan}**。目前折中参数 α={alpha}，推荐 **{hurwicz_plan}**。")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 各准则得分对比")
    fig = go.Figure()
    fig.add_trace(go.Bar(name='悲观得分', x=plan_names, y=row_min, marker_color='lightblue'))
    fig.add_trace(go.Bar(name='乐观得分', x=plan_names, y=row_max, marker_color='lightgreen'))
    fig.add_trace(go.Bar(name='平均得分', x=plan_names, y=laplace_vals, marker_color='orange'))
    fig.update_layout(barmode='group', height=400, yaxis_title="收益 (万元)")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("#### 后悔值热力图 (深色代表后悔程度高)")
    fig_heat = px.imshow(regret_matrix, text_auto=True, aspect="auto",
                         x=state_names, y=plan_names, color_continuous_scale='Reds')
    fig_heat.update_layout(height=400)
    st.plotly_chart(fig_heat, use_container_width=True)

with st.expander("查看详细计算过程数据"):
    st.markdown("**后悔值矩阵**")
    st.dataframe(regret_matrix.style.format("{:.1f}"), use_container_width=True)
    st.markdown("**各方案最大后悔值**")
    st.dataframe(max_regrets.to_frame(name="最大后悔值").T.style.format("{:.1f}"), use_container_width=True)

st.caption("不确定性决策智能体")
