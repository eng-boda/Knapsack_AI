"""
Knapsack Optimizer - Streamlit dashboard for the existing GA / MA / Local-Search project.

Run:  streamlit run app.py
Every number and chart comes from executing the project's own algorithms (see engine.py).
"""
import datetime as dt

import pandas as pd
import streamlit as st

import charts as C
import engine as E

st.set_page_config(page_title="Knapsack Optimizer", page_icon="🎒", layout="wide")

PAGES = ["🏠 Dashboard", "⚙️ Optimizer", "⚖️ GA vs MA Comparison", "📦 Dataset"]
ALGO_LABELS = {"Genetic Algorithm (GA)": E.GA, "Memetic Algorithm (MA)": E.MA}
ss = st.session_state

# ------------------------------------------------------------------ state
ss.setdefault("items_df", pd.DataFrame(E.DEFAULT_ITEMS, columns=["weight", "value"]))
ss.setdefault("editor_ver", 0)
ss.setdefault("history", [])
ss.setdefault("single", None)
ss.setdefault("compare", None)


@st.cache_data(show_spinner=False)
def cached_optimum(items_t, capacity, unbounded):
    return E.exact_optimum(list(items_t), capacity, unbounded)


def optimum_for(res):
    return cached_optimum(tuple(res["items"]), res["capacity"], res["problem"] == E.UNBOUNDED)


def gap_pct(value, opt):
    return 100 * (opt - value) / opt if opt else 0.0


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def slug(text):
    return text.lower().replace(" ", "_").replace("-", "")


# ------------------------------------------------------------------ sidebar
items = E.df_to_items(ss.items_df)
with st.sidebar:
    st.title("🎒 Knapsack Optimizer")
    st.caption("GA · Memetic Algorithm · Local Search")
    page = st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
    st.divider()

    st.subheader("Configuration")
    problem = st.selectbox("Problem type", [E.BOUNDED, E.UNBOUNDED], key="problem")
    capacity = st.number_input("Knapsack capacity", min_value=1, max_value=100000,
                               value=E.DEFAULT_CAPACITY, step=10, key="capacity")
    seed = st.number_input("Random seed", min_value=0, max_value=10**6, value=42, step=1, key="seed")

    with st.expander("Population & generations", expanded=True):
        pop_count = st.slider("Population size", 10, 500, 100, 10, key="pop")
        generations = st.slider("Generations", 10, 2000, 500, 10, key="gens")
    with st.expander("GA methods (selection / crossover / mutation)", expanded=True):
        selection = st.selectbox("Selection", ["truncation", "tournament"], key="selection")
        tournament_k = st.slider("Tournament size", 2, 10, 3, key="tk",
                                 disabled=selection != "tournament")
        crossover = st.selectbox("Crossover", ["one_point", "two_point"], key="crossover")
        mutation = st.selectbox("Mutation", ["default", "inversion"], key="mutation")    
    with st.expander("Genetic operators (advanced)"):
        custom_ops = st.checkbox("Customize operators", value=False, key="custom_ops",
                                 help="Off = the project's own run_* functions with their default operators.")
        d = E.DEFAULT_OPERATORS[problem]
        retain = st.slider("Retain (elite fraction)", 0.05, 0.9, float(d["retain"]), 0.05,
                           disabled=not custom_ops, key=f"retain_{problem}")
        random_select = st.slider("Random select", 0.0, 0.5, float(d["random_select"]), 0.01,
                                  disabled=not custom_ops, key=f"rsel_{problem}")
        mutate = st.slider("Mutation rate", 0.0, 0.5, float(d["mutate"]), 0.01,
                           disabled=not custom_ops, key=f"mut_{problem}")

    with st.expander("Memetic settings (MA only)"):
        ls_rate = st.slider("Local-search rate", 0.05, 1.0, 0.2, 0.05, key="ls_rate")
        ls_steps = st.slider("Local-search max steps", 1, 200, 50, key="ls_steps")

    st.divider()
    st.caption(f"Dataset: **{len(items)}** items · capacity **{int(capacity)}**")

operators = (dict(retain=retain, random_select=random_select, mutate=mutate) if custom_ops else None)
methods = dict(selection=selection, crossover=crossover, mutation=mutation,
               tournament_k=tournament_k)
capacity = int(capacity)
seed = int(seed)


# ------------------------------------------------------------------ actions
def execute(algo):
    """Run one algorithm with the current sidebar configuration and give visual feedback."""
    kwargs = dict(problem=problem, algo=algo, items=items, capacity=capacity,
                  pop_count=pop_count, generations=generations, seed=seed,
                  ls_rate=ls_rate, ls_steps=ls_steps, operators=operators,methods=methods)
    msg = f"Running {algo} on {problem}…"
    if operators is None:
        with st.spinner(msg):
            res = E.run_algorithm(**kwargs)
    else:
        bar = st.progress(0.0, text=msg)
        res = E.run_algorithm(progress_cb=lambda f: bar.progress(f, text=msg), **kwargs)
        bar.empty()
    record(res)
    return res


def record(res):
    opt = optimum_for(res)
    ss.history.append({
        "Time": dt.datetime.now().strftime("%H:%M:%S"), "Problem": res["problem"],
        "Algorithm": res["algo"], "Population": res["params"]["population"],
        "Generations": res["params"]["generations"], "Seed": res["params"]["seed"],
        "Selection": res["params"]["selection"], "Crossover": res["params"]["crossover"],
        "Mutation": res["params"]["mutation"],
        "Operators": res["params"]["operators"], "Value": res["value"], "Weight": res["weight"],
        "Capacity": res["capacity"], "Gap to optimum %": round(gap_pct(res["value"], opt), 2),
        "Time (s)": round(res["secs"], 2),
    })


def metric_cards(res):
    opt = optimum_for(res)
    cols = st.columns(5)
    cards = [
        ("Total value", res["value"], None),
        ("Total weight", f"{res['weight']} / {res['capacity']}", None),
        ("Capacity used", f"{100 * res['weight'] / res['capacity']:.1f}%", None),
        ("Gap to DP optimum", f"{gap_pct(res['value'], opt):.2f}%", f"Exact optimum = {opt}"),
        ("Runtime", f"{res['secs']:.2f} s", None),
    ]
    for col, (label, value, help_) in zip(cols, cards):
        with col, st.container(border=True):
            st.metric(label, value, help=help_)


def show_result(res, key):
    opt = optimum_for(res)
    p = res["params"]
    st.caption(f"{res['problem']} · {res['algo']} · population {p['population']} · "
               f"{p['generations']} generations · seed {p['seed']} · operators: {p['operators']}."
               f"{p['selection']} / {p['crossover']} / {p['mutation']}"
               + (f" · LS rate {p['ls_rate']}, LS steps {p['ls_steps']}" if res["algo"] == E.MA else ""))
    metric_cards(res)

    left, right = st.columns([1, 2])
    left.plotly_chart(C.gauge_fig(res["weight"], res["capacity"], C.COLORS[res["algo"]]), key=f"g_{key}")
    right.plotly_chart(C.convergence_fig({res["algo"]: res}, opt, "Best & average fitness per generation"),
                       key=f"c_{key}")

    st.plotly_chart(C.items_scatter(res["items"], res["solution"], "Selected items (weight vs value)"),
                    key=f"s_{key}")

    st.subheader("Best solution")
    sol_df = E.solution_frame(res["problem"], res["solution"], res["items"])
    st.dataframe(sol_df, hide_index=True)
    b1, b2, _ = st.columns([1, 1, 2])
    b1.download_button("⬇️ Solution (CSV)", csv_bytes(sol_df), key=f"dl_sol_{key}",
                       file_name=f"solution_{res['algo']}_{slug(res['problem'])}.csv", mime="text/csv")
    b2.download_button("⬇️ Convergence (CSV)", csv_bytes(E.convergence_frame(res)), key=f"dl_conv_{key}",
                       file_name=f"convergence_{res['algo']}_{slug(res['problem'])}.csv", mime="text/csv")


# ================================================================== pages
if page == PAGES[0]:
    st.title("🏠 Dashboard")
    st.caption("Overview of the dataset and of every optimization run in this session.")
    if not items:
        st.error("The dataset is empty. Add items in the Dataset page.")
        st.stop()

    opt_ref = cached_optimum(tuple(items), capacity, problem == E.UNBOUNDED)
    cards = [("Items", len(items)), ("Capacity", capacity),
             ("Total item weight", sum(w for w, _ in items)),
             (f"Exact optimum ({'unbounded' if problem == E.UNBOUNDED else '0-1'})", opt_ref)]
    for col, (label, val) in zip(st.columns(4), cards):
        with col, st.container(border=True):
            st.metric(label, val, help="Exact optimum is computed by dynamic programming as an "
                                       "independent reference; it is not a GA/MA result."
                      if "optimum" in label else None)

    c1, c2 = st.columns(2)
    c1.plotly_chart(C.items_scatter(items), key="dash_scatter")
    c2.plotly_chart(C.ratio_hist(items), key="dash_hist")

    st.subheader("Run history")
    if ss.history:
        hist = pd.DataFrame(ss.history[::-1])
        st.dataframe(hist, hide_index=True)
        h1, h2, _ = st.columns([1, 1, 3])
        h1.download_button("⬇️ History (CSV)", csv_bytes(hist), file_name="run_history.csv",
                           mime="text/csv", key="dl_hist")
        if h2.button("🗑️ Clear history"):
            ss.history = []
            st.rerun()
    else:
        st.info("No runs yet. Go to **⚙️ Optimizer** or **⚖️ GA vs MA Comparison** and press Run.")

    with st.expander("How to use"):
        st.markdown(
            "1. Pick the **problem type**, capacity, seed and parameters in the sidebar.\n"
            "2. **Optimizer** runs a single GA or MA. **GA vs MA Comparison** runs both with the same seed.\n"
            "3. Download the best solution or convergence history as CSV.\n"
            "4. Edit or upload your own items in **Dataset**.")

elif page == PAGES[1]:
    st.title("⚙️ Optimizer")
    st.caption(f"Problem: **{problem}** — change it in the sidebar.")
    top1, top2 = st.columns([2, 1])
    algo_label = top1.selectbox("Algorithm", list(ALGO_LABELS), key="algo_select")
    top2.write("")
    run_clicked = top2.button("▶ Run optimization", type="primary", key="run_single", disabled=not items)
    if run_clicked:
        ss.single = execute(ALGO_LABELS[algo_label])
    if ss.single:
        show_result(ss.single, "single")
    else:
        st.info("Choose an algorithm and press **Run optimization**.")

elif page == PAGES[2]:
    st.title("⚖️ GA vs MA Comparison")
    st.caption(f"Both algorithms run on **{problem}** with the same dataset, capacity, population, "
               f"generations and seed.")
    run_cmp = st.button("▶ Run GA and MA", type="primary", key="run_compare", disabled=not items)
    if run_cmp:
        ss.compare = {E.GA: execute(E.GA), E.MA: execute(E.MA)}
    cmp = ss.compare
    if not cmp:
        st.info("Press **Run GA and MA** to compare them.")
    else:
        ga, ma = cmp[E.GA], cmp[E.MA]
        opt = optimum_for(ga)
        st.caption(f"Showing the last comparison: {ga['problem']} · capacity {ga['capacity']} · "
                   f"exact optimum (DP reference) {opt}")

        cards = [
            ("GA value", ga["value"], None), ("MA value", ma["value"], ma["value"] - ga["value"]),
            ("GA runtime", f"{ga['secs']:.2f} s", None),
            ("MA runtime", f"{ma['secs']:.2f} s", f"{ma['secs'] - ga['secs']:+.2f} s"),
        ]
        for col, (label, val, delta) in zip(st.columns(4), cards):
            with col, st.container(border=True):
                st.metric(label, val, delta=delta, delta_color="off" if "runtime" in label else "normal")

        if ma["value"] > ga["value"]:
            st.success(f"MA found a better solution: {ma['value']} vs {ga['value']} "
                       f"(+{ma['value'] - ga['value']}).")
        elif ma["value"] < ga["value"]:
            st.warning(f"GA found a better solution: {ga['value']} vs {ma['value']}.")
        else:
            st.info(f"Both reached the same value ({ga['value']}).")

        summary = pd.DataFrame([{
            "Algorithm": n, "Value": r["value"], "Weight": r["weight"], "Capacity": r["capacity"],
            "Gap to optimum %": round(gap_pct(r["value"], opt), 2), "Runtime (s)": round(r["secs"], 3),
            "Generations": r["params"]["generations"], "Population": r["params"]["population"],
            "Seed": r["params"]["seed"],
        } for n, r in cmp.items()])
        st.dataframe(summary, hide_index=True)

        st.plotly_chart(C.convergence_fig(cmp, opt, "GA vs MA: best & average fitness"), key="cmp_conv")
        b1, b2 = st.columns(2)
        b1.plotly_chart(C.compare_bar(cmp, "value", "Best value found", "Total value"), key="cmp_val")
        b2.plotly_chart(C.compare_bar(cmp, "secs", "Runtime", "Seconds"), key="cmp_time")

        st.subheader("Best solutions")
        tab_ga, tab_ma = st.tabs(["GA solution", "MA solution"])
        for tab, (name, r) in zip((tab_ga, tab_ma), cmp.items()):
            with tab:
                df = E.solution_frame(r["problem"], r["solution"], r["items"])
                st.dataframe(df, hide_index=True)
                st.download_button(f"⬇️ {name} solution (CSV)", csv_bytes(df), key=f"dl_cmp_{name}",
                                   file_name=f"solution_{name}_{slug(r['problem'])}.csv", mime="text/csv")
        d1, d2, _ = st.columns([1, 1, 2])
        d1.download_button("⬇️ Comparison summary (CSV)", csv_bytes(summary), key="dl_cmp_summary",
                           file_name=f"comparison_{slug(ga['problem'])}.csv", mime="text/csv")
        both = pd.concat([E.convergence_frame(r).assign(algorithm=n) for n, r in cmp.items()])
        d2.download_button("⬇️ Convergence of both (CSV)", csv_bytes(both), key="dl_cmp_conv",
                           file_name=f"convergence_comparison_{slug(ga['problem'])}.csv", mime="text/csv")

else:
    st.title("📦 Dataset")
    st.caption("Default = the dataset from GA_BOUNDED.py. Edit rows, then press **Apply changes**. "
               "Weights must be positive integers.")
    edited = st.data_editor(
        ss.items_df, num_rows="dynamic", key=f"editor_{ss.editor_ver}",
        column_config={"weight": st.column_config.NumberColumn("weight", min_value=1, step=1),
                       "value": st.column_config.NumberColumn("value", min_value=0, step=1)})
    a1, a2, a3, _ = st.columns([1, 1, 1, 2])
    if a1.button("✅ Apply changes", type="primary"):
        cleaned = pd.DataFrame(E.df_to_items(edited), columns=["weight", "value"])
        if cleaned.empty:
            st.error("No valid rows (weight > 0 and value ≥ 0).")
        else:
            if len(cleaned) < len(edited):
                st.warning(f"{len(edited) - len(cleaned)} invalid row(s) were dropped.")
            ss.items_df, ss.editor_ver = cleaned, ss.editor_ver + 1
            st.rerun()
    if a2.button("↩️ Reset to default"):
        ss.items_df = pd.DataFrame(E.DEFAULT_ITEMS, columns=["weight", "value"])
        ss.editor_ver += 1
        st.rerun()
    a3.download_button("⬇️ Dataset (CSV)", csv_bytes(ss.items_df), file_name="items.csv",
                       mime="text/csv", key="dl_items")

    st.subheader("Upload a dataset")
    up = st.file_uploader("CSV with columns `weight,value`", type="csv")
    if up is not None:
        try:
            new = pd.read_csv(up)
            new.columns = [c.strip().lower() for c in new.columns]
            parsed = E.df_to_items(new[["weight", "value"]])
            if not parsed:
                raise ValueError("no valid rows")
            st.write(f"Parsed **{len(parsed)}** items.")
            if st.button("Use uploaded dataset"):
                ss.items_df = pd.DataFrame(parsed, columns=["weight", "value"])
                ss.editor_ver += 1
                st.rerun()
        except Exception as exc:
            st.error(f"Could not read the file: {exc}. Expected columns: weight, value.")
