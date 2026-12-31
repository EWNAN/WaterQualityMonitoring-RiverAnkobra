"""Streamlit entry point. Run with python -m streamlit run app.py."""
from forecast import SAMPLE, MODELS, Y, X, N, read_data, validate, saved, calculate, scores
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Ankobra River | Water quality", page_icon="🌊", layout="wide")
TEAL, NAVY, ORANGE = "#007C71", "#163D50", "#C45B22"
st.markdown("""
<style>
.block-container{max-width:1320px;padding-top:3.7rem;padding-bottom:3rem}
[data-testid="stSidebar"]{min-width:268px;max-width:302px}
[data-testid="stSidebar"] h2{font-size:1.2rem;letter-spacing:-.03em}
h2,h3{letter-spacing:-.035em}
.banner{background:#0A3542;position:relative;overflow:hidden;border-radius:16px;padding:26px 30px;margin-bottom:4px}
.banner svg{position:absolute;right:-2px;top:0;height:100%;width:56%}
.banner h1{position:relative;color:white;font-size:clamp(2rem,3.4vw,3.1rem);letter-spacing:-.047em;line-height:1.16;padding:5px 0}
.banner p{position:relative;color:#D7E8E8;margin:0;font-size:.96rem}
.kicker{font-size:.72rem;font-weight:700;letter-spacing:.17em;color:#83E0C7;position:relative}
[data-testid="stMetric"]{border:1px solid #DDE9E9;border-radius:12px;padding:14px 18px;background:#F7FAFA}
[data-testid="stMetricValue"]{font-size:1.78rem;font-weight:600;color:#0D494C;letter-spacing:-.035em}
[data-testid="stTabs"] button p{font-weight:600}
@media(max-width:750px){.banner{padding:22px 18px}.banner svg{opacity:.36}.block-container{padding-top:3.8rem}}
</style>
""", unsafe_allow_html=True)


def period(index):
    return f"{index[0]:%b %Y} – {index[-1]:%b %Y}"


def chart(fig, height=325, legend=False):
    fig.update_layout(template="plotly_white", height=height,
        margin=dict(l=8,r=14,t=10,b=5), hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", y=1.04, x=0, yanchor="bottom"),
        font=dict(family="Arial", color=NAVY, size=13), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(gridcolor="#E3ECEE", zeroline=False, automargin=True)
    fig.update_xaxes(showgrid=False, automargin=True)
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})


def trace(s, label, color, dash="solid", points=True):
    return go.Scatter(x=s.index, y=s, name=label, connectgaps=False,
        mode="lines+markers" if points else "lines", line=dict(color=color,width=3,dash=dash),
        marker=dict(size=8, color=color, line=dict(width=1.2,color="white")),
        hovertemplate="%{y:.4f}<extra></extra>")


# Only in-memory results for uploads. Streamlit session state isolates separate visitors.
with st.sidebar:
    st.header("Water quality")
    source = st.radio("Dataset", ["Ankobra River", "Upload CSV"])
    if source == "Upload CSV":
        upload = st.file_uploader("Monthly observations", type=["csv"])
        st.caption("Use Month_Start (YYYY-MM-01), Turbidity_Index and Mining_Pollution_Index. SSC is optional.")
        st.download_button("Download sample CSV", SAMPLE.read_bytes(), SAMPLE.name, "text/csv")
        if upload is None:
            st.info("Choose a CSV or switch to the Ankobra River dataset.")
            st.stop()
        raw = upload.getvalue()
    else:
        raw = SAMPLE.read_bytes()
    try:
        data = read_data(raw)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.caption(f"{period(data.index)} · {len(data)} months")
    st.divider()
    name = st.selectbox("Forecasting model", MODELS)
    st.caption("All four models predict the turbidity index one month ahead.")
    st.divider()
    st.markdown("**Research project**")
    st.caption("Ebenezer Nortey")
    st.caption("Remote sensing · Sentinel-2")

if st.session_state.get("dataset") != raw:
    st.session_state.dataset = raw
    st.session_state.outputs = saved(raw)
results = st.session_state.outputs
sample = source == "Ankobra River"
title = "Ankobra River" if sample else "Uploaded observations"
region = "GHANA &nbsp; / &nbsp; ANKOBRA BASIN" if sample else "MONTHLY DATA"
waves = "".join(f'<path d="M 0 {155+i*6} C 152 {190+i*7} 200 {-78+i*8} 370 {27+i*7} S 545 {112+i*6} 680 {-55+i*6}" />'
                for i in range(27))
st.markdown(f"""<div class="banner"><svg viewBox="0 0 650 180" preserveAspectRatio="none" fill="none"
stroke="#70D5BD" stroke-width="1.2" opacity=".43" aria-hidden="true">{waves}</svg>
<div class="kicker">{region}</div><h1>{title}</h1>
<p>Water quality monitoring and turbidity forecasts</p></div>""", unsafe_allow_html=True)
back, explore, methods = st.tabs(["Forecasts", "Explore data", "Methods"])
with explore:
    a,b,c = st.columns(3)
    a.metric("Calendar months", len(data))
    b.metric("Turbidity readings", int(data[Y].count()))
    c.metric("Missing readings", int(data[Y].isna().sum()))
    if "SSC" in data and data.SSC.equals(data[Y]):
        st.info("SSC and the turbidity index have identical values in this file. Treat them as one signal.")
    labels = {Y: "Turbidity index", X: "Mining pollution index", "SSC": "SSC"}
    col = st.selectbox("Indicator", list(data), format_func=labels.get)
    st.subheader("Monthly observations")
    st.caption("Breaks in the line indicate missing readings. No gaps are filled in this chart.")
    chart(go.Figure(trace(data[col], labels[col], TEAL, points=True)), 300)
    st.subheader("Data coverage")
    coverage = go.Figure(go.Heatmap(z=data.isna().T.astype(int).values, x=data.index,
        y=[labels[k] for k in data.columns], zmin=0,zmax=1,showscale=False,xgap=1,ygap=3,
        colorscale=[[0,TEAL],[1,"#F3AB75"]],customdata=np.where(data.isna().T,"Missing","Observed"),
        hovertemplate="%{y} · %{x|%b %Y}<br>%{customdata}<extra></extra>"))
    st.caption("Teal marks an observation. Apricot marks a missing month.")
    chart(coverage, 155)
    st.subheader("Distribution")
    hist = go.Figure(go.Histogram(x=data[col].dropna(), nbinsx=24,marker_color=TEAL))
    hist.update_layout(bargap=.08, yaxis_title="Months", xaxis_title=labels[col])
    chart(hist,265)
    st.download_button("Download monthly data", data.to_csv(), "monthly_indices.csv", "text/csv")

with methods:
    st.subheader("What the charts measure")
    st.write("The project uses indices derived from Sentinel-2 satellite imagery. The turbidity index is a relative measure. These values cannot establish drinking water safety or identify a pollution source.")
    st.markdown("""**How the backtest works**

The last six calendar months are held out. Model coefficients and weights are fitted on earlier data. Each month, the model uses only information available through the previous month. When an observation arrives it can inform the next prediction. This gives six one-month forecasts.

**Handling missing observations**

The calendar keeps missing months. For lagged inputs we carry the last observation forward, without using later readings. Training examples with missing targets are excluded from the tree and neural models. SARIMAX handles missing targets in its state-space filter. The test period requires six measured targets.

**Models**

- SARIMAX uses the previous available mining pollution index. Its order is selected on the last 12 training months by mean absolute error.
- LSTM uses 12 months in chronological order. A scaler fitted on training observations transforms its inputs and targets. Outputs are converted back to the original index scale.
- Random Forest and XGBoost use the previous 12 monthly turbidity values, with the newest lag first.

**Interpreting errors**

Mean absolute error (MAE) averages absolute differences. Root mean squared error (RMSE) gives greater weight to large misses. Both use turbidity index units. Lower values indicate smaller errors on this sample. Six months are too few to establish which model generalizes best.

The bundled results are precomputed with the same code as uploaded data. The revised evaluation differs from the original thesis experiment.""")
with back:
    try:
        validate(data)
    except ValueError as exc:
        st.warning(str(exc) + " You can still explore the data.")
        st.stop()
    actual = data[Y].tail(N)
    if name not in results:
        st.write(f"Fit {name} using records through {data.index[-N-1]:%B %Y}.")
        if not st.button(f"Run {name}", type="primary"):
            st.stop()
        try:
            with st.spinner(f"Fitting {name} and checking six months…"):
                results[name] = calculate(data,name)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            st.error(f"Could not evaluate {name}. {exc}")
            st.stop()
    out = results[name]
    pred = pd.Series(out["forecast"], index=actual.index)
    mae, rmse = scores(actual,pred)
    a,b,c = st.columns(3)
    a.metric("Mean absolute error", f"{mae:.4f}")
    b.metric("Root mean squared error",f"{rmse:.4f}")
    c.metric("Months tested", N)
    st.subheader(f"{name} · Observed vs forecast")
    st.caption(f"{period(actual.index)}  ·  One month ahead  ·  Turbidity index")
    fig = go.Figure([trace(actual,"Observed",NAVY), trace(pred,"Forecast",TEAL,"dash")])
    fig.update_xaxes(tickvals=actual.index, tickformat="%b\n%Y",hoverformat="%B %Y",type="date")
    fig.update_yaxes(tickformat=".2f")
    chart(fig,326,True)
    st.caption(f"Trained through {data.index[-N-1]:%B %Y} · {out['details']}")
    table = pd.DataFrame({"Month":actual.index.strftime("%Y-%m"),"Observed":actual.values,
                          "Forecast":pred.values,"Absolute error":np.abs(actual.values-pred.values)})
    st.download_button("Download forecasts",table.to_csv(index=False),f"{name.replace(' ','_')}_backtest.csv","text/csv")
    with st.expander("Monthly values"):
        st.dataframe(table.round(4), hide_index=True, width="stretch")
    st.subheader("Compare model errors")
    st.caption("Lower is better. All results use the same six months.")
    if len(results)<4:
        st.caption("Select another model in the sidebar and run it to add a comparison.")
    ranked = sorted([(k,*scores(actual,v["forecast"])) for k,v in results.items()],key=lambda r:r[1])
    bars = go.Figure()
    for i,key,color in [(1,"MAE",TEAL),(2,"RMSE",NAVY)]:
        bars.add_bar(name=key, orientation="h", y=[row[0] for row in ranked],x=[row[i] for row in ranked],
                     marker_color=color,text=[f"{row[i]:.4f}" for row in ranked],textposition="outside",cliponaxis=False)
    bars.update_layout(barmode="group",bargap=.35,hovermode="y unified")
    bars.update_yaxes(autorange="reversed",showgrid=False)
    bars.update_xaxes(range=[0,max(1e-6,max(row[2] for row in ranked))*1.35],showticklabels=False)
    chart(bars, max(170,len(ranked)*77+62), True)
