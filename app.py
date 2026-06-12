# ============================================================
#  MPMD2.2 – Topic 09: Subscription Renewal Prediction
#  Streamlit App — Full CRISP-DM Dashboard
#  Run locally:  streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection    import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing      import StandardScaler
from sklearn.linear_model       import LogisticRegression
from sklearn.tree               import DecisionTreeClassifier
from sklearn.ensemble           import RandomForestClassifier
from sklearn.metrics            import (classification_report, confusion_matrix,
                                         roc_auc_score, roc_curve,
                                         f1_score, recall_score,
                                         precision_score, accuracy_score,
                                         ConfusionMatrixDisplay)
from imblearn.over_sampling     import SMOTE
from xgboost                    import XGBClassifier

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title = "Subscription Renewal Predictor",
    page_icon  = "📺",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main-header{font-size:2.2rem;font-weight:700;color:#1F3864;margin-bottom:0;}
    .sub-header {font-size:1.05rem;color:#555;margin-top:0;}
    .phase-badge{display:inline-block;background:#2E75B6;color:white;
                 padding:3px 12px;border-radius:12px;font-size:0.8rem;font-weight:600;}
    .metric-card{background:#F0F4FA;border-left:5px solid #2E75B6;
                 padding:12px 16px;border-radius:6px;margin:6px 0;}
    .insight-box{background:#FFF8E1;border-left:5px solid #F39C12;
                 padding:10px 14px;border-radius:6px;margin:6px 0;font-size:0.9rem;}
    .success-box{background:#E8F8F5;border-left:5px solid #2ECC71;
                 padding:10px 14px;border-radius:6px;margin:6px 0;}
    .warning-box{background:#FDEDEC;border-left:5px solid #E74C3C;
                 padding:10px 14px;border-radius:6px;margin:6px 0;font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)

BLUE  = "#2E75B6"
RED   = "#E74C3C"
GREEN = "#2ECC71"
GREY  = "#95A5A6"
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams.update({"figure.dpi":110,"axes.titlesize":12,
                     "axes.labelsize":10,"xtick.labelsize":8,"ytick.labelsize":8})

# ════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📺 StreamNow")
    st.markdown("**Subscription Renewal Predictor**")
    st.markdown("---")
    page = st.radio("Navigate", [
        "🏠 Overview",
        "📌 1 · Business Understanding",
        "🔍 2 · Data Understanding",
        "🛠️ 3 · Data Preparation",
        "🤖 4 · Modelling",
        "📊 5 · Evaluation",
        "🎯 6 · Conclusion",
        "🔮 7 · Live Predictor",
    ])
    st.markdown("---")
    st.caption("MPMD2.2 · Topic 09 · CRISP-DM")

# ════════════════════════════════════════════════════════════
#  DATA LOADING & PIPELINE (CACHED)
# ════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df

@st.cache_resource
def run_pipeline(df):
    df2 = df.copy()
    df2.drop(columns=["customerID"], inplace=True, errors="ignore")
    df2["TotalCharges"] = pd.to_numeric(df2["TotalCharges"], errors="coerce")
    miss = df2["TotalCharges"].isnull()
    df2.loc[miss,"TotalCharges"] = df2.loc[miss,"tenure"] * df2.loc[miss,"MonthlyCharges"]
    df2["Churn"] = (df2["Churn"] == "Yes").astype(int)
    df2["has_streaming"]     = ((df2["StreamingTV"]=="Yes")|(df2["StreamingMovies"]=="Yes")).astype(int)
    df2["charge_per_tenure"] = df2["MonthlyCharges"] / (df2["tenure"] + 1)
    for col in ["gender","Partner","Dependents","PhoneService","PaperlessBilling"]:
        df2[col] = df2[col].map({"Yes":1,"No":0,"Male":1,"Female":0})
    multi_cat = ["MultipleLines","InternetService","OnlineSecurity","OnlineBackup",
                 "DeviceProtection","TechSupport","StreamingTV","StreamingMovies",
                 "Contract","PaymentMethod"]
    df2 = pd.get_dummies(df2, columns=multi_cat, drop_first=True)
    X = df2.drop(columns=["Churn"])
    y = df2["Churn"]
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    cont = ["tenure","MonthlyCharges","TotalCharges","charge_per_tenure"]
    scaler = StandardScaler()
    X_train[cont] = scaler.fit_transform(X_train[cont])
    X_test[cont]  = scaler.transform(X_test[cont])
    X_tr,y_tr = SMOTE(random_state=42,k_neighbors=5).fit_resample(X_train,y_train)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000,random_state=42,class_weight="balanced"),
        "Decision Tree":       DecisionTreeClassifier(max_depth=6,min_samples_leaf=20,random_state=42,class_weight="balanced"),
        "Random Forest":       RandomForestClassifier(n_estimators=200,max_depth=10,random_state=42,class_weight="balanced",n_jobs=-1),
        "XGBoost":             XGBClassifier(n_estimators=200,max_depth=5,learning_rate=0.05,random_state=42,eval_metric="logloss",verbosity=0),
    }
    results = {}
    for name,model in models.items():
        model.fit(X_tr,y_tr)
        yp = model.predict(X_test)
        yb = model.predict_proba(X_test)[:,1]
        results[name] = {"model":model,
            "Accuracy":accuracy_score(y_test,yp),"Precision":precision_score(y_test,yp),
            "Recall":recall_score(y_test,yp),"F1":f1_score(y_test,yp),
            "ROC-AUC":roc_auc_score(y_test,yb),"y_pred":yp,"y_prob":yb}
    return X_tr,X_test,y_tr,y_test,results,scaler,X.columns.tolist()

try:
    df_raw = load_data()
    data_ok = True
except FileNotFoundError:
    data_ok = False

# ════════════════════════════════════════════════════════════
#  PAGE 0 – OVERVIEW
# ════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown('<p class="main-header">📺 Subscription Renewal Prediction</p>',unsafe_allow_html=True)
    st.markdown('<p class="sub-header">MPMD2.2 · Topic 09 · CRISP-DM · Telco Customer Churn Dataset</p>',unsafe_allow_html=True)
    st.markdown("---")
    if not data_ok:
        st.error("⚠️ Dataset not found. Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` next to app.py.")
    else:
        st.success("✅ Dataset loaded — 7,043 customers · 21 columns")
    st.markdown("### What This App Does")
    for icon,title,desc in [
        ("🎯","Goal","Predict which customers will NOT renew before the billing date."),
        ("🔬","Method","Supervised Learning — Binary Classification (4 algorithms compared)."),
        ("📋","Framework","Full CRISP-DM: Business → Data Understanding → Prep → Model → Eval → Conclusion."),
        ("🔮","Bonus","Live Predictor tab: enter a customer profile and get an instant churn score."),
    ]:
        st.markdown(f"""<div class="metric-card"><b>{icon} {title}</b><br>{desc}</div>""",unsafe_allow_html=True)
    st.markdown("### Navigate Using the Sidebar →")
    phases = [
        ("1","📌","Business Understanding","Problem framing, success metrics"),
        ("2","🔍","Data Understanding","Full EDA: distributions, correlations, tests"),
        ("3","🛠️","Data Preparation","Cleaning, SMOTE, encoding, scaling"),
        ("4","🤖","Modelling","LR, Decision Tree, Random Forest, XGBoost"),
        ("5","📊","Evaluation","Metrics, confusion matrices, ROC, feature importance"),
        ("6","🎯","Conclusion","Business recommendations & next steps"),
        ("7","🔮","Live Predictor","Real-time churn probability for any customer profile"),
    ]
    for num,icon,title,desc in phases:
        st.markdown(f"""
<div style="display:flex;align-items:center;gap:12px;margin:5px 0;padding:9px 14px;
background:#F8FAFF;border-radius:8px;border:1px solid #E0E8F5;">
  <span style="font-size:1.3rem">{icon}</span>
  <span style="background:#2E75B6;color:white;padding:2px 8px;border-radius:10px;
  font-size:0.75rem;font-weight:700">{num}</span>
  <span style="font-weight:600;color:#1F3864">{title}</span>
  <span style="color:#666;font-size:0.88rem">— {desc}</span>
</div>""",unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
#  PAGE 1 – BUSINESS UNDERSTANDING
# ════════════════════════════════════════════════════════════
elif page == "📌 1 · Business Understanding":
    st.markdown('<span class="phase-badge">CRISP-DM Phase 1</span>',unsafe_allow_html=True)
    st.title("📌 Business Understanding")
    st.markdown("""
### The Business Scenario
**StreamNow** is a streaming platform experiencing a **~26% monthly churn rate**.
The retention team needs to identify customers who will NOT renew *before* the billing date.

### Business Question
> *Can we predict whether a customer will renew their subscription — and which attributes drive non-renewal?*
""")
    st.markdown('<div class="insight-box">💡 <b>Why accuracy is misleading:</b> With 73.5% renewals vs 26.5% churn, a model that always predicts "No Churn" scores 73.5% accuracy but catches <b>zero churners</b>. We use Recall and F1-Score as primary metrics.</div>',unsafe_allow_html=True)
    st.markdown("### Evaluation Metrics")
    st.dataframe(pd.DataFrame({
        "Metric":     ["Recall","F1-Score","ROC-AUC","Precision","Accuracy"],
        "Priority":   ["🔴 Primary","🔴 Primary","🟡 Secondary","🟡 Secondary","⚪ Reference"],
        "Why We Use It":["Minimise missed churners — every miss = lost revenue","Balances Recall & Precision — best metric under imbalance","Overall discrimination across all thresholds","Avoid wasting budget on customers who would renew anyway","Misleading under imbalance — for stakeholder comms only"],
    }),use_container_width=True,hide_index=True)
    st.markdown("### Stakeholder Map")
    st.dataframe(pd.DataFrame({
        "Stakeholder":   ["Marketing","Customer Success","Product Team","Finance"],
        "Goal":          ["Maximise retention ROI","Reduce support-related churn","Understand churn root causes","Protect Monthly Recurring Revenue"],
        "Uses Model As": ["Segment at-risk customers for offers","Prioritise outreach to high-risk accounts","Feature importance for roadmap decisions","Revenue impact forecasting"],
    }),use_container_width=True,hide_index=True)
    st.markdown("### Recall vs Precision Trade-off")
    x=np.linspace(0,1,200)
    rc=1/(1+np.exp(8*(x-0.4))); pc=1/(1+np.exp(-8*(x-0.6))); fc=2*rc*pc/(rc+pc+1e-9)
    fig,ax=plt.subplots(figsize=(9,3.5))
    ax.plot(x,rc,color=RED,lw=2.5,label="Recall — catch churners")
    ax.plot(x,pc,color=BLUE,lw=2.5,label="Precision — avoid false alarms")
    ax.plot(x,fc,color=GREEN,lw=2.5,linestyle="--",label="F1 — balance")
    ax.axvline(0.5,color=GREY,linestyle=":",lw=1.5,label="Default threshold 0.5")
    ax.fill_between(x,fc,alpha=0.08,color=GREEN)
    ax.set_xlabel("Threshold"); ax.set_ylabel("Score"); ax.legend(fontsize=9)
    ax.set_title("Business Trade-off: Recall vs Precision vs F1")
    ax.set_xlim(0,1); ax.set_ylim(0,1.05)
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
#  PAGE 2 – DATA UNDERSTANDING
# ════════════════════════════════════════════════════════════
elif page == "🔍 2 · Data Understanding":
    st.markdown('<span class="phase-badge">CRISP-DM Phase 2</span>',unsafe_allow_html=True)
    st.title("🔍 Data Understanding")
    if not data_ok: st.error("Dataset not found."); st.stop()
    df = df_raw.copy()
    t1,t2,t3,t4,t5 = st.tabs(["📋 Overview","🎯 Target","📈 Numerical","📊 Categorical","🔗 Correlation"])

    with t1:
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Rows",f"{df.shape[0]:,}"); c2.metric("Columns",df.shape[1])
        c3.metric("Churn Rate",f"{(df['Churn']=='Yes').mean()*100:.1f}%")
        c4.metric("Missing (TotalCharges)","11 rows")
        st.dataframe(pd.DataFrame({
            "dtype":df.dtypes.astype(str),"unique":df.nunique(),
            "missing":df.isnull().sum(),
            "miss_%":(df.isnull().sum()/len(df)*100).round(2),
        }),use_container_width=True)

    with t2:
        vc=df["Churn"].value_counts(); pct=df["Churn"].value_counts(normalize=True)*100
        c1,c2=st.columns(2)
        with c1:
            fig,ax=plt.subplots(figsize=(5,3.5))
            bars=ax.bar(vc.index,vc.values,color=[GREEN,RED],edgecolor="white",width=0.5)
            for bar,val,p in zip(bars,vc.values,pct.values):
                ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+50,
                        f"{val:,}\n({p:.1f}%)",ha="center",fontsize=9,fontweight="bold")
            ax.set_ylim(0,6500); ax.set_title("Churn Count"); ax.set_ylabel("Customers")
            plt.tight_layout(); st.pyplot(fig); plt.close()
        with c2:
            fig,ax=plt.subplots(figsize=(5,3.5))
            ax.pie(vc.values,labels=[f"Renewed\n{pct['No']:.1f}%",f"Churned\n{pct['Yes']:.1f}%"],
                   colors=[GREEN,RED],startangle=90,wedgeprops={"edgecolor":"white","linewidth":2},
                   textprops={"fontsize":11})
            ax.set_title("Churn Proportion")
            plt.tight_layout(); st.pyplot(fig); plt.close()
        st.markdown('<div class="warning-box">⚠️ <b>Class Imbalance:</b> 26.5% churn vs 73.5% renewal. Naive "always predict No" scores 73.5% accuracy but catches 0 churners. SMOTE applied in Data Preparation.</div>',unsafe_allow_html=True)

    with t3:
        num_cols=["tenure","MonthlyCharges","TotalCharges"]
        fig,axes=plt.subplots(1,3,figsize=(13,3.5))
        for ax,col in zip(axes,num_cols):
            d=df[col].dropna()
            ax.hist(d,bins=35,color=BLUE,edgecolor="white",alpha=0.85)
            ax.axvline(d.mean(),color=RED,lw=1.5,linestyle="--",label=f"Mean {d.mean():.0f}")
            ax.axvline(d.median(),color=GREEN,lw=1.5,label=f"Med {d.median():.0f}")
            ax.set_title(col); ax.legend(fontsize=7)
        plt.tight_layout(); st.pyplot(fig); plt.close()
        st.markdown("#### Boxplots vs Churn")
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,col in zip(axes,num_cols):
            g0=df.loc[df["Churn"]=="No",col].dropna(); g1=df.loc[df["Churn"]=="Yes",col].dropna()
            bp=ax.boxplot([g0,g1],labels=["Renewed","Churned"],patch_artist=True,
                          medianprops=dict(color="black",linewidth=2.5))
            bp["boxes"][0].set_facecolor(GREEN+"99"); bp["boxes"][1].set_facecolor(RED+"99")
            ax.set_title(f"{col} by Churn")
        plt.tight_layout(); st.pyplot(fig); plt.close()
        st.markdown("#### Welch's t-test")
        rows=[]
        for col in num_cols:
            gy=df.loc[df["Churn"]=="Yes",col].dropna(); gn=df.loc[df["Churn"]=="No",col].dropna()
            t,p=stats.ttest_ind(gy,gn,equal_var=False)
            rows.append({"Feature":col,"Mean Churned":round(gy.mean(),2),"Mean Renewed":round(gn.mean(),2),
                         "t-stat":round(t,3),"p-value":round(p,6),"Significant":"YES ✅" if p<0.05 else "NO ❌"})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)

    with t4:
        cat_sel=st.selectbox("Select Feature",["Contract","InternetService","PaymentMethod",
            "TechSupport","StreamingTV","StreamingMovies","PaperlessBilling","Partner","Dependents"])
        from matplotlib.patches import Patch
        fig,ax=plt.subplots(figsize=(9,4))
        ct=pd.crosstab(df[cat_sel],df["Churn"],normalize="index")*100
        ct=ct.reindex(columns=["No","Yes"])
        ct.plot(kind="bar",stacked=True,color=[GREEN+"CC",RED+"CC"],ax=ax,edgecolor="white",legend=False)
        for i,(_,row) in enumerate(ct.iterrows()):
            yv=row.get("Yes",0)
            ax.text(i,row["No"]+yv/2,f"{yv:.1f}%",ha="center",va="center",color="white",fontsize=10,fontweight="bold")
        ax.set_title(f"Churn Rate by {cat_sel}"); ax.set_ylabel("% of customers")
        ax.tick_params(axis="x",rotation=30)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        ax.legend(handles=[Patch(color=GREEN+"CC",label="Renewed"),Patch(color=RED+"CC",label="Churned")])
        ax.set_ylim(0,115); plt.tight_layout(); st.pyplot(fig); plt.close()
        # Insight callouts
        insights = {
            "Contract":"Month-to-month: 42.7% churn  |  One year: 11.3%  |  Two year: 2.8%",
            "InternetService":"Fiber optic: 41.9% churn  |  DSL: 18.9%  |  No internet: 7.4%",
            "PaymentMethod":"Electronic check: 45.3%  |  Auto-pay methods: ~15-17%",
            "TechSupport":"No support: 41.6% churn  |  With support: 15.2%",
        }
        if cat_sel in insights:
            st.markdown(f'<div class="insight-box">💡 {insights[cat_sel]}</div>',unsafe_allow_html=True)

    with t5:
        df["Churn_bin"]=(df["Churn"]=="Yes").astype(int); df["SeniorCitizen"]=df["SeniorCitizen"].astype(int)
        corr_cols=["tenure","MonthlyCharges","TotalCharges","SeniorCitizen","Churn_bin"]
        cm=df[corr_cols].corr()
        c1,c2=st.columns(2)
        with c1:
            fig,ax=plt.subplots(figsize=(6,5))
            mask=np.eye(len(corr_cols),dtype=bool)
            sns.heatmap(cm,annot=True,fmt=".2f",cmap="RdYlGn",center=0,linewidths=0.8,
                        ax=ax,square=True,mask=mask,annot_kws={"size":11,"weight":"bold"})
            ax.set_title("Correlation Matrix"); plt.tight_layout(); st.pyplot(fig); plt.close()
        with c2:
            churn_corr=cm["Churn_bin"].drop("Churn_bin").sort_values()
            fig,ax=plt.subplots(figsize=(6,3.5))
            ax.barh(churn_corr.index,churn_corr.values,
                    color=[RED if v<0 else BLUE for v in churn_corr.values],edgecolor="white")
            ax.axvline(0,color="black",lw=0.8); ax.set_title("Correlation with Churn")
            ax.set_xlabel("Pearson r"); plt.tight_layout(); st.pyplot(fig); plt.close()
        st.markdown('<div class="warning-box">⚠️ <b>Multicollinearity:</b> tenure ↔ TotalCharges r=0.83. TotalCharges is largely tenure × MonthlyCharges and may inflate Logistic Regression coefficients.</div>',unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
#  PAGE 3 – DATA PREPARATION
# ════════════════════════════════════════════════════════════
elif page == "🛠️ 3 · Data Preparation":
    st.markdown('<span class="phase-badge">CRISP-DM Phase 3</span>',unsafe_allow_html=True)
    st.title("🛠️ Data Preparation")
    st.markdown('<div class="insight-box">🔑 <b>Golden Rule:</b> All transformers (scaler, SMOTE) are fitted on the <b>training set only</b> to prevent data leakage.</div>',unsafe_allow_html=True)
    steps=[
        ("3.1","Drop customerID","Unique identifier with no predictive value — keeping it causes the model to memorise IDs (overfitting)."),
        ("3.2","Fix TotalCharges dtype","Stored as string due to 11 blank rows. Convert to float so we can compute with it."),
        ("3.3","Impute missing TotalCharges","All 11 missing rows have tenure=0 (new customers). Impute with tenure × MonthlyCharges using business logic → result is 0, which is correct."),
        ("3.4","Encode target variable","Churn: Yes → 1  |  No → 0. Required by all sklearn classifiers."),
        ("3.5","Feature engineering","has_streaming: 1 if StreamingTV or StreamingMovies = Yes. charge_per_tenure: MonthlyCharges ÷ (tenure+1) to capture cost relative to loyalty."),
        ("3.6","Binary encoding","Map all Yes/No and Male/Female columns to 0/1. Simpler than OHE for binary variables."),
        ("3.7","One-hot encoding","pd.get_dummies(drop_first=True) on multi-level categoricals. drop_first avoids the dummy variable trap (perfect multicollinearity)."),
        ("3.8","Stratified train/test split","80/20 split with stratify=y — preserves the 26.5% churn proportion in both subsets."),
        ("3.9","StandardScaler","Transform continuous features to mean=0, std=1. Fit on training set only — never on test."),
        ("3.10","SMOTE","Oversample minority class (churners) on training set only. Brings training to 50/50 so the model learns equally from both classes. Test set is left at real proportions."),
    ]
    for num,name,why in steps:
        with st.expander(f"**Step {num} — {name}**"):
            st.markdown(f"**Why:** {why}")
    if data_ok:
        with st.spinner("Running pipeline..."):
            X_tr,X_test,y_tr,y_test,results,scaler,feat_names=run_pipeline(df_raw)
        st.markdown("### Pipeline Output")
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Train rows (post-SMOTE)",f"{len(X_tr):,}")
        c2.metric("Test rows",f"{len(X_test):,}")
        c3.metric("Features",len(feat_names))
        c4.metric("Missing values","0")
        fig,axes=plt.subplots(1,2,figsize=(10,3.5))
        for ax,(counts,title) in zip(axes,[
            ({0:4174,1:1460},"Before SMOTE"),
            (dict(pd.Series(y_tr).value_counts().sort_index()),"After SMOTE")]):
            ax.bar(["Renewed (0)","Churned (1)"],[counts[0],counts[1]],
                   color=[GREEN,RED],edgecolor="white",width=0.5)
            ax.set_title(title); ax.set_ylabel("Count")
            for bar,val in zip(ax.patches,[counts[0],counts[1]]):
                ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+50,
                        f"{val:,}",ha="center",fontweight="bold")
        plt.suptitle("Class Balance Before vs After SMOTE",fontsize=12,fontweight="bold")
        plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
#  PAGE 4 – MODELLING
# ════════════════════════════════════════════════════════════
elif page == "🤖 4 · Modelling":
    st.markdown('<span class="phase-badge">CRISP-DM Phase 4</span>',unsafe_allow_html=True)
    st.title("🤖 Modelling")
    if not data_ok: st.error("Dataset not found."); st.stop()
    st.markdown("""
### Four Classifiers Compared

| # | Model | Why Include It |
|---|---|---|
| 1 | **Logistic Regression** | Interpretable baseline; coefficients show feature direction |
| 2 | **Decision Tree** | Captures non-linear rules; easy to visualise |
| 3 | **Random Forest** | Ensemble — robust, handles imbalance well |
| 4 | **XGBoost** | Gradient boosting — typically highest performance |

**Validation:** 5-fold stratified cross-validation on the balanced training set.
""")
    with st.spinner("Training all 4 models — please wait ~30 seconds..."):
        X_tr,X_test,y_tr,y_test,results,scaler,feat_names=run_pipeline(df_raw)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    cv_rows=[]
    for name,res in results.items():
        f1s=cross_val_score(res["model"],X_tr,y_tr,cv=cv,scoring="f1",n_jobs=-1)
        rcs=cross_val_score(res["model"],X_tr,y_tr,cv=cv,scoring="recall",n_jobs=-1)
        cv_rows.append({"Model":name,"CV F1 Mean":round(f1s.mean(),4),
                        "CV F1 Std":round(f1s.std(),4),"CV Recall Mean":round(rcs.mean(),4)})
    cv_df=pd.DataFrame(cv_rows).sort_values("CV F1 Mean",ascending=False)
    st.markdown("### Cross-Validation Results")
    st.dataframe(cv_df,use_container_width=True,hide_index=True)
    best_cv=cv_df.iloc[0]["Model"]
    fig,ax=plt.subplots(figsize=(9,3.5))
    clrs=[RED if n==best_cv else BLUE for n in cv_df["Model"]]
    bars=ax.bar(cv_df["Model"],cv_df["CV F1 Mean"],color=clrs,edgecolor="white",
                yerr=cv_df["CV F1 Std"],capsize=5)
    for bar,val in zip(bars,cv_df["CV F1 Mean"]):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.005,
                f"{val:.4f}",ha="center",fontsize=10,fontweight="bold")
    ax.set_ylabel("CV F1-Score"); ax.set_ylim(0,cv_df["CV F1 Mean"].max()*1.15)
    ax.set_title(f"5-Fold CV F1 Scores  |  Best: {best_cv} (red)")
    ax.tick_params(axis="x",rotation=10); plt.tight_layout(); st.pyplot(fig); plt.close()
    st.markdown(f'<div class="success-box">✅ Best CV model: <b>{best_cv}</b> (F1={cv_df.iloc[0]["CV F1 Mean"]:.4f})</div>',unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
#  PAGE 5 – EVALUATION
# ════════════════════════════════════════════════════════════
elif page == "📊 5 · Evaluation":
    st.markdown('<span class="phase-badge">CRISP-DM Phase 5</span>',unsafe_allow_html=True)
    st.title("📊 Evaluation")
    if not data_ok: st.error("Dataset not found."); st.stop()
    with st.spinner("Running evaluation..."):
        X_tr,X_test,y_tr,y_test,results,scaler,feat_names=run_pipeline(df_raw)
    best_name=max(results,key=lambda k:results[k]["F1"])
    t1,t2,t3,t4,t5=st.tabs(["📋 Metrics","🔲 Confusion Matrix","📈 ROC Curves","🏆 Feature Importance","🎚️ Threshold Tuning"])

    with t1:
        mdf=pd.DataFrame({n:{k:round(v,4) for k,v in d.items() if k not in ["model","y_pred","y_prob"]}
                           for n,d in results.items()}).T.reset_index().rename(columns={"index":"Model"})
        st.dataframe(mdf,use_container_width=True,hide_index=True)
        mn=["Accuracy","Precision","Recall","F1","ROC-AUC"]; x=np.arange(len(mn)); w=0.18
        fig,ax=plt.subplots(figsize=(12,4))
        for i,(name,res) in enumerate(results.items()):
            ax.bar(x+(i-2+0.5)*w,[res[m] for m in mn],w,label=name,
                   color=[BLUE,GREEN,RED,"#9B59B6"][i],edgecolor="white",alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(mn); ax.set_ylim(0,1.1)
        ax.legend(fontsize=8); ax.set_ylabel("Score"); ax.set_title("Test-Set Performance Comparison")
        plt.tight_layout(); st.pyplot(fig); plt.close()
        st.markdown(f'<div class="success-box">🏆 Best Model: <b>{best_name}</b>  |  F1={results[best_name]["F1"]:.4f}  |  Recall={results[best_name]["Recall"]:.4f}  |  AUC={results[best_name]["ROC-AUC"]:.4f}</div>',unsafe_allow_html=True)

    with t2:
        sel=st.selectbox("Select model",list(results.keys()),index=list(results.keys()).index(best_name))
        fig,ax=plt.subplots(figsize=(5,4))
        cm=confusion_matrix(y_test,results[sel]["y_pred"])
        ConfusionMatrixDisplay(cm,display_labels=["Renewed","Churned"]).plot(ax=ax,colorbar=False,cmap="Blues")
        ax.set_title(f"{sel}\nF1={results[sel]['F1']:.3f}  Recall={results[sel]['Recall']:.3f}")
        plt.tight_layout(); st.pyplot(fig); plt.close()
        tn,fp,fn,tp=cm.ravel()
        c1,c2,c3,c4=st.columns(4)
        c1.metric("True Negatives",f"{tn:,}",help="Renewals correctly predicted")
        c2.metric("False Positives",f"{fp:,}",help="Renewals wrongly flagged")
        c3.metric("False Negatives (MISSED)",f"{fn:,}",help="Churners we missed — most costly")
        c4.metric("True Positives (CAUGHT)",f"{tp:,}",help="Churners correctly caught")

    with t3:
        fig,ax=plt.subplots(figsize=(8,5))
        for (name,res),color in zip(results.items(),[BLUE,GREEN,RED,"#9B59B6"]):
            fpr,tpr,_=roc_curve(y_test,res["y_prob"])
            ax.plot(fpr,tpr,color=color,lw=2,label=f"{name} (AUC={res['ROC-AUC']:.3f})")
        ax.plot([0,1],[0,1],color=GREY,linestyle="--",lw=1.5,label="Random")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves — All Models"); ax.legend(fontsize=9)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with t4:
        n_top=st.slider("Top N features",5,20,15)
        rf_imp=pd.DataFrame({"Feature":feat_names,"Importance":results["Random Forest"]["model"].feature_importances_})
        rf_imp=rf_imp.sort_values("Importance",ascending=False).head(n_top).reset_index(drop=True)
        fig,ax=plt.subplots(figsize=(9,n_top*0.38+1))
        ax.barh(rf_imp["Feature"][::-1],rf_imp["Importance"][::-1],color=BLUE,edgecolor="white")
        ax.set_xlabel("Importance"); ax.set_title(f"Random Forest — Top {n_top} Features")
        plt.tight_layout(); st.pyplot(fig); plt.close()
        st.dataframe(rf_imp,use_container_width=True,hide_index=True)

    with t5:
        bp=results[best_name]["y_prob"]
        ths=np.linspace(0.01,0.99,200)
        f1s=[f1_score(y_test,(bp>=t).astype(int),zero_division=0) for t in ths]
        rcs=[recall_score(y_test,(bp>=t).astype(int),zero_division=0) for t in ths]
        prs=[precision_score(y_test,(bp>=t).astype(int),zero_division=0) for t in ths]
        best_t=ths[np.argmax(f1s)]
        fig,ax=plt.subplots(figsize=(9,3.5))
        ax.plot(ths,f1s,color=GREEN,lw=2,label="F1")
        ax.plot(ths,rcs,color=RED,lw=1.5,label="Recall",alpha=0.7)
        ax.plot(ths,prs,color=BLUE,lw=1.5,label="Precision",alpha=0.7)
        ax.axvline(0.5,color=GREY,linestyle=":",lw=1.5,label="Default 0.5")
        ax.axvline(best_t,color="black",linestyle="--",lw=2,label=f"Optimal {best_t:.2f}")
        ax.set_xlabel("Threshold"); ax.legend(fontsize=9)
        ax.set_title(f"Threshold Tuning — {best_name}  |  Optimal = {best_t:.2f}")
        plt.tight_layout(); st.pyplot(fig); plt.close()
        y_def=(bp>=0.5).astype(int); y_opt=(bp>=best_t).astype(int)
        st.dataframe(pd.DataFrame({
            "Metric":["Accuracy","Precision","Recall","F1"],
            "Default (0.5)":[round(accuracy_score(y_test,y_def),4),round(precision_score(y_test,y_def),4),
                             round(recall_score(y_test,y_def),4),round(f1_score(y_test,y_def),4)],
            f"Optimal ({best_t:.2f})":[round(accuracy_score(y_test,y_opt),4),round(precision_score(y_test,y_opt),4),
                                       round(recall_score(y_test,y_opt),4),round(f1_score(y_test,y_opt),4)],
        }),use_container_width=True,hide_index=True)

# ════════════════════════════════════════════════════════════
#  PAGE 6 – CONCLUSION
# ════════════════════════════════════════════════════════════
elif page == "🎯 6 · Conclusion":
    st.markdown('<span class="phase-badge">CRISP-DM Phase 6</span>',unsafe_allow_html=True)
    st.title("🎯 Conclusion")
    if not data_ok: st.error("Dataset not found."); st.stop()
    with st.spinner("Loading results..."):
        X_tr,X_test,y_tr,y_test,results,scaler,feat_names=run_pipeline(df_raw)
    best_name=max(results,key=lambda k:results[k]["F1"])
    best=results[best_name]
    c1,c2,c3,c4,c5=st.columns(5)
    c1.metric("Best Model",best_name); c2.metric("F1",f"{best['F1']:.4f}")
    c3.metric("Recall",f"{best['Recall']:.4f}"); c4.metric("Precision",f"{best['Precision']:.4f}")
    c5.metric("ROC-AUC",f"{best['ROC-AUC']:.4f}")
    st.markdown(f'<div class="success-box">✅ Our model catches <b>{best["Recall"]*100:.0f}%</b> of churners — vs 0% for the naive baseline that scores 73.5% accuracy.</div>',unsafe_allow_html=True)
    st.markdown("### Top 5 Churn Drivers")
    rf_imp=pd.DataFrame({"Feature":feat_names,"Importance":results["Random Forest"]["model"].feature_importances_})
    rf_imp=rf_imp.sort_values("Importance",ascending=False).head(5).reset_index(drop=True)
    exps=["Long-term customers rarely churn. Front-load retention for new customers (0-12 months).",
          "Higher monthly cost = higher churn. Offer loyalty pricing to high-payers.",
          "Fiber optic: 41.9% churn. Investigate quality or price dissatisfaction.",
          "Electronic check: 45.3% churn. Incentivise auto-pay with a billing credit.",
          "Month-to-month: 42.7% churn. Offer discounts to switch to annual plans."]
    for i,row in rf_imp.iterrows():
        st.markdown(f'<div class="metric-card"><b>{i+1}. {row["Feature"]}</b> (importance={row["Importance"]:.4f})<br><span style="color:#555;font-size:0.9rem">{exps[i] if i<len(exps) else ""}</span></div>',unsafe_allow_html=True)
    st.markdown("### Business Recommendations")
    recs=[
        ("📄 Contract Migration Campaign","Month-to-month customers churn at 42.7% vs 2.8% for 2-year contracts. Offer 10-15% discount to migrate to annual plans — could cut overall churn by up to 40%."),
        ("🚀 Early Tenure Intervention (0-12 months)","New customers are highest-risk. Launch structured onboarding: personalised content, guided setup, and a first-month discount."),
        ("🌐 Fiber Optic Retention Programme","Fiber subscribers churn at 41.9%. Investigate price vs quality root cause then target with loyalty pricing or service credits."),
        ("💳 Auto-Pay Promotion","Electronic check users churn at 45.3%. Offer a small billing credit (5%) to switch to auto-pay."),
        ("🛡️ Add-On Upsell for At-Risk Customers","No TechSupport/OnlineSecurity customers churn at 2x rate. Bundle as free add-ons for first 30-day trial."),
        ("📅 Monthly Risk Scoring Pipeline","Run the model monthly, pass top 20% highest-risk to retention team before billing date."),
    ]
    for title,desc in recs:
        with st.expander(f"**{title}**"): st.markdown(desc)
    st.markdown("### Limitations & Next Steps")
    c1,c2=st.columns(2)
    with c1:
        st.markdown("**Limitations**")
        st.markdown("- Telecom dataset adapted for streaming — no viewing hours, watch history, or content features\n- Cross-sectional snapshot — no time-series trends\n- SMOTE generates synthetic samples; real-time retraining on live data would be stronger")
    with c2:
        st.markdown("**Next Steps**")
        st.markdown("- Add streaming-native features: viewing hours, genre preference, device types\n- A/B test retention interventions to measure actual revenue impact\n- Retrain quarterly as customer behaviour evolves\n- Add SHAP explainability per individual customer")
    st.markdown("### Final Overview Chart")
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    mn=["Accuracy","Precision","Recall","F1","ROC-AUC"]; x=np.arange(len(mn)); w=0.18
    for i,(name,res) in enumerate(results.items()):
        axes[0,0].bar(x+(i-2+0.5)*w,[res[m] for m in mn],w,label=name,
                      color=[BLUE,GREEN,RED,"#9B59B6"][i],edgecolor="white",alpha=0.85)
    axes[0,0].set_xticks(x); axes[0,0].set_xticklabels(mn); axes[0,0].set_ylim(0,1.1)
    axes[0,0].legend(fontsize=7); axes[0,0].set_title("Model Comparison")
    cm_b=confusion_matrix(y_test,best["y_pred"])
    ConfusionMatrixDisplay(cm_b,display_labels=["Renewed","Churned"]).plot(ax=axes[0,1],colorbar=False,cmap="Blues")
    axes[0,1].set_title(f"Confusion Matrix — {best_name}")
    for (name,res),color in zip(results.items(),[BLUE,GREEN,RED,"#9B59B6"]):
        fpr,tpr,_=roc_curve(y_test,res["y_prob"])
        axes[1,0].plot(fpr,tpr,color=color,lw=2,label=f"{name} ({res['ROC-AUC']:.3f})")
    axes[1,0].plot([0,1],[0,1],color=GREY,linestyle="--",lw=1.5)
    axes[1,0].set_title("ROC Curves"); axes[1,0].legend(fontsize=7)
    axes[1,0].set_xlabel("FPR"); axes[1,0].set_ylabel("TPR")
    fi=rf_imp.sort_values("Importance").head(10)
    axes[1,1].barh(fi["Feature"],fi["Importance"],color=BLUE,edgecolor="white")
    axes[1,1].set_title("Top Feature Importances (RF)"); axes[1,1].set_xlabel("Importance")
    plt.suptitle("CRISP-DM Complete Results — MPMD2.2 Topic 09",fontsize=13,fontweight="bold")
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
#  PAGE 7 – LIVE PREDICTOR
# ════════════════════════════════════════════════════════════
elif page == "🔮 7 · Live Predictor":
    st.markdown('<span class="phase-badge">Bonus — Live Prediction</span>',unsafe_allow_html=True)
    st.title("🔮 Live Churn Predictor")
    st.markdown("Enter a customer profile and get an instant churn probability prediction.")
    if not data_ok: st.error("Dataset not found — needed to train the model."); st.stop()
    with st.spinner("Training model..."):
        X_tr,X_test,y_tr,y_test,results,scaler,feat_names=run_pipeline(df_raw)
    best_name=max(results,key=lambda k:results[k]["F1"])
    best_model=results[best_name]["model"]
    st.markdown(f"**Model:** {best_name}")
    st.markdown("---")
    c1,c2,c3=st.columns(3)
    with c1:
        st.markdown("#### 👤 Demographics")
        gender=st.selectbox("Gender",["Male","Female"])
        senior=st.selectbox("Senior Citizen",["No","Yes"])
        partner=st.selectbox("Has Partner",["No","Yes"])
        dependents=st.selectbox("Has Dependents",["No","Yes"])
    with c2:
        st.markdown("#### 📋 Account")
        tenure=st.slider("Tenure (months)",0,72,12)
        contract=st.selectbox("Contract",["Month-to-month","One year","Two year"])
        payment=st.selectbox("Payment Method",["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
        paperless=st.selectbox("Paperless Billing",["Yes","No"])
        monthly=st.slider("Monthly Charges ($)",18.0,120.0,65.0,0.5)
    with c3:
        st.markdown("#### 📺 Services")
        internet=st.selectbox("Internet Service",["Fiber optic","DSL","No"])
        phone=st.selectbox("Phone Service",["Yes","No"])
        multi=st.selectbox("Multiple Lines",["No","Yes","No phone service"])
        stv=st.selectbox("Streaming TV",["No","Yes","No internet service"])
        smov=st.selectbox("Streaming Movies",["No","Yes","No internet service"])
        tech=st.selectbox("Tech Support",["No","Yes","No internet service"])
        osec=st.selectbox("Online Security",["No","Yes","No internet service"])
        obkp=st.selectbox("Online Backup",["No","Yes","No internet service"])
        dprot=st.selectbox("Device Protection",["No","Yes","No internet service"])

    if st.button("🔮 Get Prediction",type="primary",use_container_width=True):
        total=tenure*monthly; hs=1 if (stv=="Yes" or smov=="Yes") else 0; cpt=monthly/(tenure+1)
        inp={"gender":1 if gender=="Male" else 0,"SeniorCitizen":1 if senior=="Yes" else 0,
             "Partner":1 if partner=="Yes" else 0,"Dependents":1 if dependents=="Yes" else 0,
             "tenure":tenure,"PhoneService":1 if phone=="Yes" else 0,
             "PaperlessBilling":1 if paperless=="Yes" else 0,"MonthlyCharges":monthly,
             "TotalCharges":total,"has_streaming":hs,"charge_per_tenure":cpt}
        for v in ["No phone service","Yes"]: inp[f"MultipleLines_{v}"]=1 if multi==v else 0
        for v in ["Fiber optic","No"]: inp[f"InternetService_{v}"]=1 if internet==v else 0
        for cf,ch in [("OnlineSecurity",osec),("OnlineBackup",obkp),("DeviceProtection",dprot),
                      ("TechSupport",tech),("StreamingTV",stv),("StreamingMovies",smov)]:
            for v in ["No internet service","Yes"]: inp[f"{cf}_{v}"]=1 if ch==v else 0
        for v in ["One year","Two year"]: inp[f"Contract_{v}"]=1 if contract==v else 0
        for v in ["Credit card (automatic)","Electronic check","Mailed check"]:
            inp[f"PaymentMethod_{v}"]=1 if payment==v else 0
        idf=pd.DataFrame([inp])
        for col in feat_names:
            if col not in idf.columns: idf[col]=0
        idf=idf[feat_names]
        cont=["tenure","MonthlyCharges","TotalCharges","charge_per_tenure"]
        idf[cont]=scaler.transform(idf[cont])
        prob=best_model.predict_proba(idf)[0][1]
        risk="🔴 HIGH RISK" if prob>=0.6 else ("🟡 MEDIUM RISK" if prob>=0.35 else "🟢 LOW RISK")
        st.markdown("---")
        st.markdown("### Result")
        c1,c2,c3=st.columns(3)
        c1.metric("Churn Probability",f"{prob*100:.1f}%")
        c2.metric("Renewal Probability",f"{(1-prob)*100:.1f}%")
        c3.metric("Risk Level",risk)
        fig,ax=plt.subplots(figsize=(8,1.2))
        ax.barh([""],   [prob],       color=RED,   height=0.5,label="Churn")
        ax.barh([""],[1-prob],left=[prob],color=GREEN,height=0.5,label="Renew")
        ax.axvline(0.5,color="white",lw=2,linestyle="--")
        ax.set_xlim(0,1); ax.set_xticks([0,0.25,0.5,0.75,1])
        ax.set_xticklabels(["0%","25%","50%","75%","100%"])
        ax.set_title(f"Churn: {prob*100:.1f}%  |  {risk}"); ax.legend(fontsize=8)
        plt.tight_layout(); st.pyplot(fig); plt.close()
        if prob>=0.6:
            st.markdown('<div class="warning-box">⚠️ <b>High Risk — Immediate Action Needed:</b><br>• Offer personalised discount or contract upgrade<br>• Assign customer success representative<br>• Bundle free TechSupport or OnlineSecurity add-on</div>',unsafe_allow_html=True)
        elif prob>=0.35:
            st.markdown('<div class="insight-box">⚡ <b>Medium Risk — Proactive Outreach:</b><br>• Enrol in loyalty programme<br>• Promote auto-pay discount<br>• Highlight new content or features</div>',unsafe_allow_html=True)
        else:
            st.markdown('<div class="success-box">✅ <b>Low Risk:</b><br>• Customer is likely to renew — standard communications sufficient</div>',unsafe_allow_html=True)
