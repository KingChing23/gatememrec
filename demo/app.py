"""Start the GateMemRec Streamlit demo."""

import streamlit as st

from demo.views import show_memory, show_rankings


st.set_page_config(page_title="GateMemRec", layout="wide")
st.title("GateMemRec")
st.caption("推荐 Agent 的记忆更新与排序审计")
memory_tab, ranking_tab = st.tabs(("记忆回放", "推荐结果"))
with memory_tab:
    show_memory()
with ranking_tab:
    show_rankings()
