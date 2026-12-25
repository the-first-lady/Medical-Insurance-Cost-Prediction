from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Exploratory Data Analysis", page_icon="📊", layout="wide"
)

st.title("Exploratory Data Analysis")
st.markdown(
    "Explore medical insurance costs based on demographic "
    "and lifestyle characteristics."
)

# ==========================================
# LOAD DATA
# ==========================================


@st.cache_data
def load_data():
    BASE_DIR = Path(__file__).resolve().parent.parent

    DATA_PATH = BASE_DIR / "Data" / "Clean" / "clean_dataset.csv"

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    return df

    required_columns = ["age", "sex", "bmi", "smoker", "region", "charges"]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    return df


try:
    df = load_data()
except (FileNotFoundError, ValueError) as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

# ==========================================
# SIDEBAR FILTERS
# ==========================================

st.sidebar.header("Dashboard Filters")

age_min = int(df["age"].min())
age_max = int(df["age"].max())

age_range = st.sidebar.slider(
    "Age Range", min_value=age_min, max_value=age_max, value=(age_min, age_max)
)

selected_smoker = st.sidebar.multiselect(
    "Smoking Status",
    options=sorted(df["smoker"].dropna().unique()),
    default=sorted(df["smoker"].dropna().unique()),
)

selected_sex = st.sidebar.multiselect(
    "Sex",
    options=sorted(df["sex"].dropna().unique()),
    default=sorted(df["sex"].dropna().unique()),
)

selected_region = st.sidebar.multiselect(
    "Region",
    options=sorted(df["region"].dropna().unique()),
    default=sorted(df["region"].dropna().unique()),
)

# ==========================================
# FILTER DATA
# ==========================================

filtered_df = df[
    (df["age"].between(*age_range))
    & (df["smoker"].isin(selected_smoker))
    & (df["sex"].isin(selected_sex))
    & (df["region"].isin(selected_region))
].copy()

if filtered_df.empty:
    st.warning("No data available for the selected filters.")
    st.stop()

# ==========================================
# SUMMARY METRICS
# ==========================================

st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Records", f"{len(filtered_df):,}")

with col2:
    st.metric("Average Insurance Cost", f"${filtered_df['charges'].mean():,.2f}")

with col3:
    st.metric("Median Insurance Cost", f"${filtered_df['charges'].median():,.2f}")

with col4:
    st.metric("Average BMI", f"{filtered_df['bmi'].mean():.2f}")

st.divider()

# ==========================================
# 1. INSURANCE COST DISTRIBUTION
# ==========================================

st.header("1. Insurance Cost Distribution")

col1, col2 = st.columns(2)

with col1:
    fig_hist = px.histogram(
        filtered_df,
        x="charges",
        nbins=40,
        color="smoker",
        marginal="rug",
        title="Distribution of Insurance Charges",
        labels={"charges": "Insurance Cost ($)", "smoker": "Smoking Status"},
        opacity=0.75,
    )

    fig_hist.update_layout(bargap=0.05)

    st.plotly_chart(fig_hist, use_container_width=True)

with col2:
    fig_box = px.box(
        filtered_df,
        x="smoker",
        y="charges",
        color="smoker",
        points="outliers",
        title="Insurance Charges by Smoking Status",
        labels={"charges": "Insurance Cost ($)", "smoker": "Smoking Status"},
    )

    st.plotly_chart(fig_box, use_container_width=True)

st.info(
    "Insight: Compare the distribution and variability "
    "of insurance charges across smoking categories."
)

st.divider()

# ==========================================
# 2. AGE VS INSURANCE COST
# ==========================================

st.header("2. Age vs. Insurance Cost")

fig_age = px.scatter(
    filtered_df,
    x="age",
    y="charges",
    color="smoker",
    size="bmi",
    hover_data=["sex", "region"],
    title="Relationship Between Age and Insurance Cost",
    labels={
        "age": "Age (Years)",
        "charges": "Insurance Cost ($)",
        "smoker": "Smoking Status",
        "bmi": "BMI",
    },
    opacity=0.7,
)

st.plotly_chart(fig_age, use_container_width=True)

st.info("Insight: Examine how insurance charges vary with age and smoking status.")

st.divider()

# ==========================================
# 3. BMI VS INSURANCE COST
# ==========================================

st.header("3. BMI vs. Insurance Cost")

col1, col2 = st.columns(2)

with col1:
    fig_bmi = px.scatter(
        filtered_df,
        x="bmi",
        y="charges",
        color="smoker",
        hover_data=["age", "sex", "region"],
        title="BMI vs. Insurance Charges",
        labels={"bmi": "Body Mass Index", "charges": "Insurance Cost ($)"},
        opacity=0.7,
    )

    st.plotly_chart(fig_bmi, use_container_width=True)

with col2:
    bmi_df = filtered_df.copy()

    bmi_df["BMI Category"] = pd.cut(
        bmi_df["bmi"],
        bins=[0, 18.5, 25, 30, float("inf")],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
        right=False,
    )

    fig_bmi_box = px.box(
        bmi_df,
        x="BMI Category",
        y="charges",
        color="BMI Category",
        title="Insurance Charges by BMI Category",
        labels={"charges": "Insurance Cost ($)"},
    )

    st.plotly_chart(fig_bmi_box, use_container_width=True)

st.info(
    "Insight: Explore differences in insurance charges "
    "across BMI values and categories."
)

st.divider()

# ==========================================
# 4. INTERACTIVE DATA EXPLORATION
# ==========================================

st.header("4. Interactive Data Exploration")

st.markdown("Select variables to explore their relationships.")

numeric_columns = filtered_df.select_dtypes(include="number").columns.tolist()

col1, col2 = st.columns(2)

with col1:
    x_axis = st.selectbox(
        "Select X-Axis", numeric_columns, index=numeric_columns.index("age")
    )

with col2:
    y_axis = st.selectbox(
        "Select Y-Axis", numeric_columns, index=numeric_columns.index("charges")
    )

fig_interactive = px.scatter(
    filtered_df,
    x=x_axis,
    y=y_axis,
    color="smoker",
    hover_data=["age", "bmi", "sex", "region"],
    title=f"{x_axis.title()} vs. {y_axis.title()}",
    opacity=0.7,
)

st.plotly_chart(fig_interactive, use_container_width=True)

# ==========================================
# DATA PREVIEW
# ==========================================

with st.expander("View Filtered Dataset"):
    st.dataframe(filtered_df, use_container_width=True)

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Filtered Data",
        data=csv,
        file_name="filtered_insurance_data.csv",
        mime="text/csv",
    )
