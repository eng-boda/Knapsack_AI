"""charts.py - Plotly figure builders. They only draw data passed in; nothing is generated here."""
import plotly.graph_objects as go

COLORS = {"GA": "#2563eb", "MA": "#f97316"}
OPT_COLOR = "#16a34a"
_MARGIN = dict(l=10, r=10, t=50, b=10)


def convergence_fig(results, optimum=None, title="Fitness convergence"):
    """results: {'GA': res, 'MA': res}. Solid = best-so-far, dashed = population average."""
    fig = go.Figure()
    for name, r in results.items():
        x = list(range(len(r["best_hist"])))
        fig.add_trace(go.Scatter(x=x, y=r["best_hist"], mode="lines", name=f"{name} best",
                                 line=dict(color=COLORS[name], width=3)))
        fig.add_trace(go.Scatter(x=x, y=r["avg_hist"], mode="lines", name=f"{name} average",
                                 line=dict(color=COLORS[name], width=2, dash="dash")))
    if optimum:
        fig.add_hline(y=optimum, line_dash="dot", line_color=OPT_COLOR,
                      annotation_text=f"Exact optimum (DP reference) = {optimum}",
                      annotation_position="bottom right")
    fig.update_layout(title=title, xaxis_title="Generation", yaxis_title="Fitness (total value)",
                      hovermode="x unified", height=420, margin=_MARGIN,
                      legend=dict(orientation="h", y=1.12, x=0))
    return fig


def gauge_fig(weight, capacity, color="#2563eb"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=weight,
        number=dict(suffix=f" / {capacity}"),
        title=dict(text="Knapsack fill (weight)"),
        gauge=dict(axis=dict(range=[0, capacity]), bar=dict(color=color)),
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=10))
    return fig


def items_scatter(items, selected=None, title="Items: weight vs value"):
    """Weight/value scatter. With `selected` (list of copy counts) the chosen items are highlighted."""
    idx = list(range(len(items)))
    w = [it[0] for it in items]
    v = [it[1] for it in items]
    ratio = [round(b / a, 3) for a, b in items]
    fig = go.Figure()
    if selected is None:
        fig.add_trace(go.Scatter(
            x=w, y=v, mode="markers", text=idx, customdata=ratio,
            marker=dict(size=9, color=ratio, colorscale="Viridis", showscale=True,
                        colorbar=dict(title="V/W")),
            hovertemplate="Item %{text}<br>weight %{x}<br>value %{y}<br>V/W %{customdata}<extra></extra>"))
    else:
        out = [i for i in idx if selected[i] == 0]
        inn = [i for i in idx if selected[i] > 0]
        fig.add_trace(go.Scatter(
            x=[w[i] for i in out], y=[v[i] for i in out], mode="markers", name="Not selected",
            text=out, marker=dict(size=8, color="#9ca3af", opacity=0.6),
            hovertemplate="Item %{text}<br>weight %{x}<br>value %{y}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=[w[i] for i in inn], y=[v[i] for i in inn], mode="markers", name="Selected",
            text=inn, customdata=[selected[i] for i in inn],
            marker=dict(size=[9 + 3 * min(selected[i], 6) for i in inn], color="#2563eb"),
            hovertemplate="Item %{text}<br>weight %{x}<br>value %{y}<br>copies %{customdata}<extra></extra>"))
    fig.update_layout(title=title, xaxis_title="Weight", yaxis_title="Value",
                      height=380, margin=_MARGIN, legend=dict(orientation="h", y=1.12, x=0))
    return fig


def ratio_hist(items):
    fig = go.Figure(go.Histogram(x=[b / a for a, b in items], nbinsx=20, marker_color="#2563eb"))
    fig.update_layout(title="Value / weight distribution", xaxis_title="Value / weight",
                      yaxis_title="Items", height=380, margin=_MARGIN)
    return fig


def compare_bar(results, key, title, ytitle):
    names = list(results.keys())
    vals = [results[n][key] for n in names]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[COLORS[n] for n in names],
                           text=[f"{v:.2f}" if isinstance(v, float) else v for v in vals],
                           textposition="outside"))
    fig.update_layout(title=title, yaxis_title=ytitle, height=340, margin=_MARGIN, showlegend=False)
    return fig
