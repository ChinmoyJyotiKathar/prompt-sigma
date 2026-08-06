import streamlit as st
import asyncio
from typing import List

# Import providers directly for dashboard
from prompt_sigma.providers.factory import get_storage_provider
from prompt_sigma.pipelines.regression import RegressionPipeline
from prompt_sigma.core.interfaces import EvalRun

st.set_page_config(page_title="Prompt Sigma Dashboard", layout="wide")

# Helper to run async code in Streamlit
def run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)

@st.cache_resource
def get_providers():
    storage = get_storage_provider()
    regression = RegressionPipeline(storage_provider=storage)
    return storage, regression

storage, regression = get_providers()

st.title("Prompt Sigma Dashboard")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Score Trends", "Version Comparison", "Debugging"])

# Fetch history
runs: List[EvalRun] = run_async(storage.get_version_history(limit=50))

if page == "Score Trends":
    st.header("Evaluation History & Trends")
    if not runs:
        st.info("No evaluation runs found in the database. Run the pipeline first.")
    else:
        # Prepare data for display
        data = []
        for r in runs:
            row = {
                "version_id": r.version_id,
                "prompt_hash": r.prompt_hash,
                "model": r.model,
            }
            # Flatten scores
            for metric, score_obj in r.eval_scores.items():
                row[f"{metric}_score"] = score_obj.score
            data.append(row)
            
        st.dataframe(data, use_container_width=True)
        
        # Simple Chart
        st.subheader("Scores Over Time")
        # Reverse to show chronological order left-to-right
        chart_data = {
            "version": [r.version_id for r in reversed(runs)],
            "faithfulness": [r.eval_scores.get("faithfulness").score if "faithfulness" in r.eval_scores else 0 for r in reversed(runs)],
            "format_validity": [r.eval_scores.get("format_validity").score if "format_validity" in r.eval_scores else 0 for r in reversed(runs)]
        }
        st.line_chart(chart_data, x="version", y=["faithfulness", "format_validity"])

elif page == "Version Comparison":
    st.header("Version Regression Check")
    if len(runs) < 2:
        st.warning("Need at least 2 runs in the database to compare.")
    else:
        versions = [r.version_id for r in runs]
        col1, col2 = st.columns(2)
        with col1:
            base_v = st.selectbox("Base Baseline Version", versions, index=1)
        with col2:
            target_v = st.selectbox("Target (New) Version", versions, index=0)
            
        if st.button("Compare Versions"):
            try:
                deltas = run_async(regression.compare_versions(base_v, target_v))
                
                target_run = next(r for r in runs if r.version_id == target_v)
                is_safe, msg = run_async(regression.is_deployment_safe(target_run))
                
                if is_safe:
                    st.success(f"✅ Deployment Safe: {msg}")
                else:
                    st.error(f"❌ Regression Blocked: {msg}")
                    
                st.write("### Score Deltas")
                cols = st.columns(len(deltas))
                for idx, (metric, diff) in enumerate(deltas.items()):
                    with cols[idx]:
                        current_score = target_run.eval_scores[metric].score
                        st.metric(label=metric, value=f"{current_score:.2f}", delta=f"{diff:.3f}")
            except Exception as e:
                st.error(f"Error during comparison: {str(e)}")
                
elif page == "Debugging":
    st.header("Inspect Low-Scoring Outputs")
    if not runs:
        st.info("No runs available.")
    else:
        # Find runs with any metric < threshold
        # We'll use 0.85 as a generic display threshold
        bad_runs = []
        for r in runs:
            is_bad = False
            for metric, score_obj in r.eval_scores.items():
                if score_obj.score < 0.85:
                    is_bad = True
            if is_bad:
                bad_runs.append(r)
                
        if not bad_runs:
            st.success("No failing runs found! Everything is above the 0.85 threshold.")
        else:
            for br in bad_runs:
                with st.expander(f"Failed Version: {br.version_id}"):
                    for metric, score_obj in br.eval_scores.items():
                        if score_obj.score < 0.85:
                            st.markdown(f"**Metric:** `{metric}` - **Score:** {score_obj.score}")
                            st.write("**Judge Reasoning:**", score_obj.reasoning)
                    
                    st.write("**Raw Evaluation Data:**")
                    st.json(br.model_dump())
