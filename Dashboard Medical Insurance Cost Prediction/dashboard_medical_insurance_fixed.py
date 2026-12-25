"""Medical Insurance Cost Prediction dashboard.
Run: streamlit run dashboard_medical_insurance_fixed.py
Keep gbr_optuna_pipeline.pkl in the same directory.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Medical Insurance | Cost Predictor", page_icon="🏥", layout="wide"
)

st.markdown(
    """<style>
.stApp {background:linear-gradient(145deg,#f1f7ff 0%,#f8fafc 55%,#eaf5f4 100%);color:#172a42}
.block-container {max-width:1120px;padding-top:2rem;padding-bottom:3rem}
.hero {padding:2rem 2.2rem;border-radius:22px;background:linear-gradient(110deg,#123a70,#167b94);color:white;box-shadow:0 14px 34px #123a7025;margin-bottom:1.6rem}
.hero h1 {font-size:2.35rem;line-height:1.15;margin:0 0 .6rem;color:white}
.hero p {margin:0;color:#dceef7;font-size:1rem}
.section-title {font-weight:750;font-size:1.3rem;color:#173b62;margin:.8rem 0 1rem}
div[data-testid="stForm"] {background:#000000;border:1px solid #dfebf5;border-radius:20px;padding:1.3rem 1.5rem;box-shadow:0 8px 25px #24486d10}
div.stButton>button[kind="primary"], div[data-testid="stFormSubmitButton"] button {background:#146caa;color:white;border-radius:11px;border:0;font-weight:700;min-height:3rem}
.result {background:linear-gradient(115deg,#e3f6ed,#eef9ff);border:1px solid #a9daca;padding:1.4rem 1.7rem;border-radius:18px;margin:1rem 0}
.result .amount {font-size:2.25rem;font-weight:800;color:#087c66}
.small-note {font-size:.88rem;color:#52718a}
@media(max-width:640px){.hero{padding:1.4rem}.hero h1{font-size:1.65rem}}
</style>""",
    unsafe_allow_html=True,
)

MODEL_PATH = Path(__file__).resolve().parent / "gbr_optuna_pipeline.pkl"


@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)


def expected_columns(estimator):
    """Read training column names from the pipeline or its fitted preprocessing step."""
    if hasattr(estimator, "feature_names_in_"):
        return list(estimator.feature_names_in_)
    if hasattr(estimator, "steps"):
        for _, step in estimator.steps:
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)
    return None


st.markdown(
    """<div class="hero"><h1>🏥 Medical Insurance Cost Prediction</h1>
<p>Estimate medical insurance charges with a trained machine learning model.</p></div>""",
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file():
    st.error("File model tidak ditemukan: gbr_optuna_pipeline.pkl")
    st.info("Simpan file .pkl di folder yang sama dengan script dashboard ini.")
    st.stop()

try:
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
except Exception as exc:
    st.error(
        "Model gagal dimuat. Pastikan versi dependensi kompatibel dengan environment training."
    )
    st.exception(exc)
    st.stop()

st.markdown(
    '<div class="section-title">📝 Patient information</div>', unsafe_allow_html=True
)
with st.form("prediction_form"):
    left, right = st.columns(2, gap="large")
    with left:
        age = st.number_input(
            "Age (years) (min_value=18, max_value=100)",
            min_value=18,
            max_value=100,
            value=18,
            step=1,
        )
        bmi = st.number_input(
            "Body Mass Index (BMI) (min_value=10.0, max_value=60.0)",
            min_value=10.0,
            max_value=60.0,
            value=10.0,
            step=0.1,
        )
        children = st.number_input(
            "Number of children (min_value=0, max_value=10)",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
        )
    with right:
        sex = st.selectbox("Sex", ["female", "male"])
        smoker = st.selectbox("Smoker", ["no", "yes"])
        region = st.selectbox(
            "Region", ["southwest", "southeast", "northwest", "northeast"]
        )
    submitted = st.form_submit_button(
        "✨ Predict insurance cost", use_container_width=True, type="primary"
    )

st.caption(
    "Enter the same feature definitions and units used when training the model. Results are estimates, not insurance quotations."
)

# Do not manually encode categorical values when the saved pipeline contains preprocessing.
features = pd.DataFrame(
    [
        {
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region,
        }
    ]
)

if submitted:
    columns = expected_columns(model)
    if columns is None:
        st.error(
            "Nama fitur training tidak tersimpan dalam model. Periksa notebook training dan simpan ulang pipeline menggunakan DataFrame dengan nama kolom."
        )
        st.code("print(model.n_features_in_)\nprint(model)", language="python")
    else:
        missing = [c for c in columns if c not in features.columns]
        if missing:
            st.error(
                "Prediksi belum dapat dijalankan: pipeline mengharapkan kolom tambahan yang tidak tersedia pada form."
            )
            st.write("Kolom yang diharapkan pipeline:", columns)
            st.write("Kolom yang belum tersedia:", missing)
            if any(str(c).lower() in ("charges", "charge", "target") for c in missing):
                st.warning(
                    "Kolom target terdeteksi sebagai input training. Perbaiki training: pisahkan y=charges dari X, lalu fit dan simpan ulang pipeline. Jangan mengisi charges dengan nilai dummy."
                )
            else:
                st.info(
                    "Tambahkan input untuk fitur yang memang digunakan saat training atau latih ulang pipeline hanya dengan enam fitur ini."
                )
        else:
            try:
                # Match exact training names and order, while retaining categorical strings.
                prediction_input = features.loc[:, columns]
                prediction = float(
                    np.asarray(model.predict(prediction_input)).reshape(-1)[0]
                )
                if not np.isfinite(prediction):
                    raise ValueError("Model menghasilkan prediksi non-finite.")
                st.markdown(
                    f'<div class="result"><div>Estimated insurance charges</div><div class="amount">${prediction:,.2f}</div><div class="small-note">USD • Estimated value from the trained model</div></div>',
                    unsafe_allow_html=True,
                )
                with st.expander("View model input"):
                    st.dataframe(
                        prediction_input, use_container_width=True, hide_index=True
                    )
            except Exception as exc:
                st.error(
                    "Prediksi gagal. Periksa tipe data dan urutan preprocessing pada model training."
                )
                st.exception(exc)

st.divider()
st.markdown(
    '<div class="section-title">📊 Model information</div>', unsafe_allow_html=True
)
a, b = st.columns(2)
with a:
    st.info("**Model:** Gradient Boosting pipeline (file: gbr_optuna_pipeline.pkl)")
with b:
    cols = expected_columns(model)
    st.info(
        "**Expected input columns:** "
        + (", ".join(map(str, cols)) if cols else "Not available in saved model")
    )

st.caption(
    "Performance charts and SHAP explanations are intentionally omitted until genuine test-set predictions and compatible SHAP calculations are available. No synthetic performance metrics are displayed."
)
