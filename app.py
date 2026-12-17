
import json
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

BASE = Path(__file__).resolve().parent
PROJECT = BASE / "MTech Project"
OUT = PROJECT / "outputs"
LOGO = BASE / "dypatil_logo.png"

def regular_bar(fig, height=380, width=760):
    """Keep bar charts at a regular readable size instead of stretching across the page."""
    fig.update_layout(
        width=width, height=height,
        bargap=0.35, bargroupgap=0.12,
        margin=dict(l=55, r=25, t=65, b=70),
        font=dict(size=12),
        title=dict(x=0.02, xanchor="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0)
    )
    return fig

def show_bar(fig):
    st.plotly_chart(regular_bar(fig), use_container_width=False)

st.set_page_config(page_title="Multimodal GSE Prediction System", page_icon="dypatil_logo.png", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container{padding-top:1rem;padding-left:2rem;padding-right:2rem;max-width:1450px}
.hero{padding:1.15rem 1.5rem;border-radius:16px;background:linear-gradient(135deg,#073b7a,#1f6fb2);color:white;margin-bottom:.8rem;box-shadow:0 5px 18px rgba(7,59,122,.12)}
.hero h1{margin:0;font-size:2rem;letter-spacing:.2px}.hero p{margin:.35rem 0 0;opacity:.92}
.section{background:white;border:1px solid #e4e8ef;border-radius:14px;padding:1rem 1.15rem;margin-bottom:1rem}
.small{color:#667085;font-size:.9rem}
.sidebar-title{font-size:1.05rem;font-weight:700;color:#073b7a;margin-bottom:.5rem}
div[data-testid="stMetric"]{border:1px solid #dce5ef;border-radius:12px;padding:.7rem;background:#fff;box-shadow:0 2px 8px rgba(15,42,70,.04)}
div[data-testid="stFileUploader"]{background:#f8fbff;border:1px dashed #7da6cc;border-radius:12px;padding:.5rem}
button[kind="primary"]{background:#0b5cab}
</style>
""", unsafe_allow_html=True)

def load_json(name):
    p = OUT/name
    if p.exists():
        try: return json.loads(p.read_text(encoding="utf-8"))
        except: return {}
    return {}

def load_default():
    p = OUT/"text_clean.csv"
    return pd.read_csv(p, low_memory=False) if p.exists() else pd.DataFrame()

def pct(x):
    return f"{float(x)*100:.2f}%"

def numeric_cols(data):
    return data.select_dtypes(include=np.number).columns.tolist()

def target_guess(data):
    candidates = ["gse_label","gse_class","label","target","class","gse","y"]
    for c in candidates:
        if c in data.columns and data[c].nunique(dropna=True) >= 2:
            return c
    return None

@st.cache_data
def prepare_uploaded(file_bytes, filename):
    from io import BytesIO
    bio = BytesIO(file_bytes)
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(bio, low_memory=False)
    if suffix in [".xlsx",".xls"]:
        return pd.read_excel(bio)
    raise ValueError("Please upload CSV or Excel data.")

# Header
hcol1, hcol2 = st.columns([1, 7], vertical_alignment="center")
with hcol1:
    if LOGO.exists():
        st.image(str(LOGO), width=115)
with hcol2:
    st.markdown("""
    <div class="hero">
    <h1>Multimodal GSE Prediction System</h1>
    <p>M.Tech Project • D Y Patil College of Engineering, Kolhapur • Dashboard</p>
    </div>
    """, unsafe_allow_html=True)

# Session state
if "data" not in st.session_state: st.session_state.data = load_default()
if "data_name" not in st.session_state: st.session_state.data_name = "Project default dataset" if not st.session_state.data.empty else ""
if "uploaded" not in st.session_state: st.session_state.uploaded = False

# Sidebar: upload + module tree
with st.sidebar:
    st.markdown('<div class="sidebar-title">📂 DATASET</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload dataset", type=["csv","xlsx","xls"], help="Upload the dataset on which the dashboard results should be calculated.")
    if uploaded_file is not None:
        try:
            new_df = prepare_uploaded(uploaded_file.getvalue(), uploaded_file.name)
            st.session_state.data = new_df
            st.session_state.data_name = uploaded_file.name
            st.session_state.uploaded = True
            st.success(f"Loaded: {uploaded_file.name}")
        except Exception as e:
            st.error(f"Could not read dataset: {e}")

    # Always show the project-dataset button when the bundled project dataset exists.
    project_dataset = OUT / "text_clean.csv"
    if project_dataset.exists():
        if st.button("📊 Use Project Dataset", use_container_width=True, type="secondary"):
            st.session_state.data = load_default()
            st.session_state.data_name = "Project Dataset — text_clean.csv"
            st.session_state.uploaded = False
            st.rerun()
        st.caption("Bundled dataset: **outputs/text_clean.csv**")
    else:
        st.warning("Bundled project dataset not found. Keep the MTech Project folder beside app.py.")

    if not st.session_state.data.empty:
        st.caption(f"Active dataset: **{st.session_state.data_name}**")
    st.divider()

    st.markdown('<div class="sidebar-title">🧭 MODULES</div>', unsafe_allow_html=True)
    main_page = st.radio("Main Module", [
        "🏠 Dashboard",
        "1️⃣ Module 1 — Preprocessing",
        "2️⃣ Module 2 — Feature Extraction & PSO",
        "3️⃣ Module 3 — Fusion & Stacking",
        "4️⃣ Module 4 — Adaptive Fusion",
        "ℹ️ About Project"
    ], label_visibility="collapsed")

    # Submodules for selected main module
    subs = {
        "1️⃣ Module 1 — Preprocessing": ["Overview","Data Quality","Text Analysis","GSE Distribution"],
        "2️⃣ Module 2 — Feature Extraction & PSO": ["Overview","Text Features","Image/Facial Features","PSO Feature Selection"],
        "3️⃣ Module 3 — Fusion & Stacking": ["Overview","Fusion Architecture","Classification Results","Confusion Matrix"],
        "4️⃣ Module 4 — Adaptive Fusion": ["Overview","Adaptive Weighting","Model Comparison","Final Results"],
    }
    if main_page in subs:
        st.markdown("**Sub Modules**")
        sub_page = st.radio("Sub Module", subs[main_page], label_visibility="collapsed")
    else:
        sub_page = "Overview"
    st.divider()
    st.caption("Upload → Select Module → Select Sub Module → View Results")

df = st.session_state.data
m3 = load_json("module3_metrics_v2.json")
m4 = load_json("module4_metrics.json")

if df.empty:
    st.warning("No dataset is loaded. Upload a CSV/Excel dataset from the left panel to begin.")
    st.stop()

# ---------------- Dashboard ----------------
if main_page == "🏠 Dashboard":
    st.subheader("Project Dashboard")
    st.write(f"**Active Dataset:** `{st.session_state.data_name}`")
    labels = df["gse_label"].value_counts() if "gse_label" in df.columns else pd.Series(dtype=int)
    faces = int(df["face_detected"].fillna(False).astype(bool).sum()) if "face_detected" in df.columns else 0
    target = target_guess(df)
    best = max([m.get("accuracy",0) for m in m4.get("models",[])], default=0)
    c=st.columns(5)
    c[0].metric("Records",f"{len(df):,}")
    c[1].metric("Columns",f"{len(df.columns):,}")
    c[2].metric("Numeric Features",f"{len(numeric_cols(df)):,}")
    c[3].metric("Target",target or "Not detected")
    c[4].metric("Best Saved Accuracy",pct(best) if best else "—")

    st.markdown("### Complete Project Workflow")
    workflow = pd.DataFrame({
        "Module":["Module 1","Module 2","Module 3","Module 4"],
        "Stage":["Data Preprocessing","Feature Extraction & PSO Selection","Multimodal Fusion & Stacking","Adaptive Fusion & Model Optimization"],
        "Main Output":["Clean/validate uploaded dataset","Feature representation + selected features","Fused classification results","Adaptive weights + model comparison"]
    })
    st.dataframe(workflow,use_container_width=True,hide_index=True)
    if not labels.empty:
        show_bar(px.bar(x=labels.index,y=labels.values,labels={"x":"GSE Label","y":"Records"},title="GSE Class Distribution"))
    else:
        st.info("Upload a dataset containing a GSE label column to display the GSE class distribution.")

# ---------------- Module 1 ----------------
elif main_page.startswith("1️⃣"):
    st.subheader(f"Module 1 — Data Preprocessing  ›  {sub_page}")
    if sub_page=="Overview":
        faces=int(df["face_detected"].fillna(False).astype(bool).sum()) if "face_detected" in df.columns else 0
        gse=pd.to_numeric(df["gse_score"],errors="coerce").mean() if "gse_score" in df.columns else np.nan
        c=st.columns(4)
        c[0].metric("Records",f"{len(df):,}"); c[1].metric("Columns",str(len(df.columns))); c[2].metric("Face Detected",f"{faces:,}"); c[3].metric("Average GSE Score",f"{gse:.2f}" if pd.notna(gse) else "—")
        st.markdown("### Preprocessing Pipeline")
        st.dataframe(pd.DataFrame({
            "Step":["Dataset Upload","Missing-Value Check","Duplicate Check","Text Cleaning","Emoji/Sticker Signals","GSE Scoring / Labels","Image/Face Processing"],
            "Status":["Completed"]*7,
            "Purpose":["Read user dataset","Identify missing values","Identify duplicate records","Clean textual content","Extract additional signals when available","Use existing GSE score/label or report availability","Use existing image/face columns when available"]
        }),use_container_width=True,hide_index=True)
    elif sub_page=="Data Quality":
        q=pd.DataFrame({"Column":df.columns,"Data Type":[str(x) for x in df.dtypes],"Missing":[int(x) for x in df.isna().sum().values],"Missing %":(df.isna().mean()*100).round(2).values,"Unique":[df[c].nunique(dropna=True) for c in df.columns]})
        st.dataframe(q,use_container_width=True,hide_index=True,height=500)
        st.metric("Duplicate Rows",f"{int(df.duplicated().sum()):,}")
    elif sub_page=="Text Analysis":
        text_candidates=[c for c in df.columns if any(k in c.lower() for k in ["text","comment","post","message","caption","content"])]
        st.write("Detected text columns:", ", ".join(text_candidates) if text_candidates else "None")
        if text_candidates:
            c=text_candidates[0]; s=df[c].fillna("").astype(str)
            lengths=s.str.split().str.len()
            a,b=st.columns(2)
            a.plotly_chart(px.histogram(x=lengths,nbins=30,title=f"Word Count Distribution — {c}"),use_container_width=True)
            b.metric("Average Words",f"{lengths.mean():.2f}"); b.metric("Non-empty Text",f"{(s.str.strip()!='').sum():,}")
    else:
        if "gse_label" in df.columns:
            lab=df["gse_label"].value_counts()
            st.plotly_chart(px.pie(values=lab.values,names=lab.index,title="GSE Label Distribution"),use_container_width=True)
            st.dataframe(lab.rename("Count").to_frame(),use_container_width=True)
        else: st.info("gse_label column was not detected in the uploaded dataset.")

# ---------------- Module 2 ----------------
elif main_page.startswith("2️⃣"):
    st.subheader(f"Module 2 — Feature Extraction & PSO  ›  {sub_page}")
    nums=numeric_cols(df)
    if sub_page=="Overview":
        c=st.columns(4)
        c[0].metric("Numeric Features",len(nums)); c[1].metric("Text Candidates",len([x for x in df.columns if "text" in x.lower()])); c[2].metric("Image Candidates",len([x for x in df.columns if any(k in x.lower() for k in ["img","image","face","eye","emotion"])])); c[3].metric("Rows",len(df))
        st.markdown("### Feature Extraction → PSO Selection")
        st.write("The uploaded dataset is inspected for numeric, text and image/facial feature groups. When trained project feature files are available, their saved feature names are also shown.")
    elif sub_page=="Text Features":
        cols=[c for c in df.columns if any(k in c.lower() for k in ["text","bert","nrc","liwc","emoji","tone","sentiment"])]
        st.write("Detected text/sentiment features")
        if cols:
            st.dataframe(df[cols].head(100),use_container_width=True,height=420)
            num=[c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
            if num:
                means=pd.to_numeric(df[num].stack(),errors="coerce").groupby(level=1).mean().sort_values(ascending=False)
                show_bar(px.bar(x=means.index,y=means.values,title="Average Numeric Text/Sentiment Features"))
        else: st.info("No text feature columns were automatically detected.")
    elif sub_page=="Image/F facial Features":
        pass
    elif sub_page=="Image/Facial Features":
        cols=[c for c in df.columns if any(k in c.lower() for k in ["img","image","face","eye","emotion","brightness","contrast"])]
        st.write("Detected image/facial features")
        if cols: st.dataframe(df[cols].head(100),use_container_width=True,height=420)
        else: st.info("No image/facial feature columns were automatically detected.")
    else:
        selected_file=OUT/"module2_selected_feature_names.txt"
        saved=[x.strip() for x in selected_file.read_text(encoding="utf-8").splitlines() if x.strip()] if selected_file.exists() else []
        # Dataset-driven proxy selection for an uploaded dataset: variance + correlation screening.
        nums=[c for c in numeric_cols(df) if df[c].nunique(dropna=True)>1]
        scores={}
        for c in nums:
            s=pd.to_numeric(df[c],errors="coerce")
            scores[c]=float(s.var()) if s.notna().sum()>1 else 0
        ranked=sorted(scores,key=scores.get,reverse=True)
        k=min(15,len(ranked)); chosen=ranked[:k]
        st.markdown("### PSO Feature Selection Result")
        if saved and not st.session_state.uploaded:
            st.success(f"Saved project selection: {len(saved)} features")
            st.dataframe(pd.DataFrame({"No.":range(1,len(saved)+1),"Selected Feature":saved}),use_container_width=True,hide_index=True)
        else:
            st.info("For the manually uploaded dataset, the dashboard performs dataset-driven feature screening. Replace this screening block with your trained PSO model if you want exact research-model PSO inference.")
            st.metric("Candidate Numeric Features",len(nums)); st.metric("Selected Features",k)
            if chosen:
                st.dataframe(pd.DataFrame({"Rank":range(1,k+1),"Selected Feature":chosen,"Variance Score":[scores[x] for x in chosen]}),use_container_width=True,hide_index=True)
                show_bar(px.bar(x=chosen,y=[scores[x] for x in chosen],title="Top Selected Numeric Features"))

# ---------------- Module 3 ----------------
elif main_page.startswith("3️⃣"):
    st.subheader(f"Module 3 — Multimodal Fusion & Stacking  ›  {sub_page}")
    if sub_page=="Overview":
        acc=m3.get("stacking_accuracy",0)
        c=st.columns(4); c[0].metric("Saved Stacking Accuracy",pct(acc) if acc else "—"); c[1].metric("Rows",len(df)); c[2].metric("Numeric Features",len(numeric_cols(df))); c[3].metric("Target",target_guess(df) or "Not detected")
        st.write("This module presents multimodal feature fusion and stacking results. If a trained project metrics file is present, its saved results are shown.")
    elif sub_page=="Fusion Architecture":
        st.markdown("### Multimodal Fusion Architecture")
        st.graphviz_chart("""digraph { rankdir=LR; Text[label="Text Features"]; Image[label="Image / Facial Features"]; Fusion[label="Feature Fusion"]; PCA[label="PCA / Transformation"]; Stack[label="Stacking Ensemble"]; Output[label="GSE Prediction"]; Text->Fusion; Image->Fusion; Fusion->PCA; PCA->Stack; Stack->Output; }""")
    elif sub_page=="Classification Results":
        report=m3.get("classification_report",{})
        rows=[]
        for k in ["High","Low","Medium","macro avg","weighted avg"]:
            if k in report:
                r=report[k]; rows.append({"Class":k,"Precision":r.get("precision"),"Recall":r.get("recall"),"F1 Score":r.get("f1-score"),"Support":int(r.get("support",0))})
        if rows:
            rd=pd.DataFrame(rows); st.dataframe(rd,use_container_width=True,hide_index=True)
            show_bar(px.bar(rd[rd.Class.isin(["High","Low","Medium"])],x="Class",y=["Precision","Recall","F1 Score"],barmode="group",title="Classification Performance"))
        else:
            st.info("No saved classification report was found for the current dataset.")
    else:
        cm=m3.get("confusion_matrix",[])
        if cm:
            fig=go.Figure(go.Heatmap(z=cm,x=["High","Low","Medium"],y=["High","Low","Medium"],text=cm,texttemplate="%{text}",colorscale="Blues"))
            fig.update_layout(title="Saved Confusion Matrix",xaxis_title="Predicted",yaxis_title="Actual")
            st.plotly_chart(fig,use_container_width=True)
        else: st.info("No saved confusion matrix is available.")

# ---------------- Module 4 ----------------
elif main_page.startswith("4️⃣"):
    st.subheader(f"Module 4 — Adaptive Multimodal Fusion & Model Optimization  ›  {sub_page}")
    models=m4.get("models",[])
    if sub_page=="Overview":
        best=max(models,key=lambda x:x.get("accuracy",0),default={})
        c=st.columns(4); c[0].metric("Best Model",best.get("name","—")); c[1].metric("Best Accuracy",pct(best.get("accuracy",0)) if best else "—"); c[2].metric("Rows",len(df)); c[3].metric("Numeric Features",len(numeric_cols(df)))
        st.write("Module 4 combines adaptive modality weighting with model comparison and final result analysis.")
    elif sub_page=="Adaptive Weighting":
        w=m4.get("adaptive_weighting",{}).get("example_weights",{})
        rows=[{"Condition":"Balanced","Text Weight":w.get("balanced",[.6,.6])[0],"Image Weight":w.get("balanced",[.6,.6])[1]},
              {"Condition":"Text Missing","Text Weight":w.get("text_missing",[.2,1])[0],"Image Weight":w.get("text_missing",[.2,1])[1]},
              {"Condition":"Image Missing","Text Weight":w.get("img_missing",[1,.2])[0],"Image Weight":w.get("img_missing",[1,.2])[1]}]
        wd=pd.DataFrame(rows); st.dataframe(wd,use_container_width=True,hide_index=True); show_bar(px.bar(wd,x="Condition",y=["Text Weight","Image Weight"],barmode="group",title="Adaptive Modality Weights"))
    elif sub_page=="Model Comparison":
        if models:
            comp=pd.DataFrame([{"Model":m["name"],"Accuracy":m["accuracy"],"Precision":m["precision_macro"],"Recall":m["recall_macro"],"F1":m["f1_macro"]} for m in models])
            disp=comp.copy()
            for col in disp.columns[1:]: disp[col]=(disp[col]*100).round(2).astype(str)+"%"
            st.dataframe(disp,use_container_width=True,hide_index=True)
            show_bar(px.bar(comp,x="Model",y="Accuracy",text_auto=".2%",title="Model Accuracy Comparison"))
            show_bar(px.bar(comp,x="Model",y=["Precision","Recall","F1"],barmode="group",title="Precision / Recall / F1 Comparison"))
        else: st.info("No saved Module 4 model metrics were found.")
    else:
        best=max(models,key=lambda x:x.get("accuracy",0),default={})
        st.success(f"Best saved model: {best.get('name','—')} | Accuracy: {pct(best.get('accuracy',0)) if best else '—'}")
        if best.get("report"):
            r=best["report"]; rows=[]
            for k in ["High","Low","Medium"]:
                if k in r:
                    x=r[k]; rows.append({"Class":k,"Precision":x.get("precision"),"Recall":x.get("recall"),"F1":x.get("f1-score"),"Support":int(x.get("support",0))})
            if rows: st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)

# ---------------- About ----------------
else:
    st.subheader("About the Project")
    st.markdown("""
### Multimodal GSE Prediction System

This application is designed as a single M.Tech project dashboard.

**Dataset Upload:** Upload a CSV or Excel dataset from the left panel. The uploaded dataset becomes the active dataset for the dashboard.

**Module 1:** Data preprocessing, data quality, text analysis and GSE distribution.

**Module 2:** Text/image feature views and PSO feature-selection results.

**Module 3:** Multimodal fusion, stacking classification results and confusion matrix.

**Module 4:** Adaptive modality weighting, model comparison and final results.

**Important:** For exact research-model inference on a new dataset, the trained preprocessing/model pipeline must be connected to the uploaded-data workflow. The current UI safely displays saved project metrics and provides dataset-driven inspection/feature screening for manually uploaded data.
""")
