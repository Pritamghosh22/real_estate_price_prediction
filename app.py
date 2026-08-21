import streamlit as st
import pandas as pd
import numpy as np
import base64

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Real Estate Price Prediction",
    page_icon="🏠",
    layout="wide"
)


# =========================================================
# LOAD BACKGROUND IMAGE
# =========================================================

def get_base64_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()


background_image = get_base64_image("background.jpg")


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():
    df = pd.read_csv("Real estate.csv")
    return df


df = load_data()


# =========================================================
# PREPARE FEATURES AND TARGET
# =========================================================

X = df.drop(
    [
        "No",
        "X1 transaction date",
        "Y house price of unit area"
    ],
    axis=1
)

y = df["Y house price of unit area"]


# =========================================================
# TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.1,
    random_state=42
)


# =========================================================
# TRAIN RANDOM FOREST MODEL
# =========================================================

@st.cache_resource
def train_model(X_train, y_train):

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


model = train_model(X_train, y_train)


# =========================================================
# MODEL EVALUATION
# =========================================================

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)


# =========================================================
# CUSTOM CSS + BACKGROUND
# =========================================================

st.markdown(
    f"""
<style>

/* Background image */

.stApp {{
    background-image:
        linear-gradient(
            rgba(5, 10, 20, 0.80),
            rgba(5, 10, 20, 0.80)
        ),
        url("data:image/jpg;base64,{background_image}");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}


/* Main heading */

.main-title {{
    font-size: 3rem;
    font-weight: 800;
    color: white;
    margin-bottom: 5px;

    text-shadow:
        0px 2px 8px rgba(0,0,0,0.8);
}}


/* Subtitle */

.subtitle {{
    font-size: 1.15rem;
    color: rgba(255,255,255,0.80);
    margin-bottom: 25px;
}}


/* Prediction result */

.result-box {{
    padding: 28px;

    border-radius: 16px;

    background:
        rgba(8, 15, 28, 0.72);

    border:
        1px solid rgba(255,255,255,0.18);

    backdrop-filter: blur(10px);

    text-align: center;

    margin-top: 25px;

    box-shadow:
        0px 8px 30px rgba(0,0,0,0.25);
}}


.result-label {{
    font-size: 1.1rem;
    color: rgba(255,255,255,0.80);
}}


.prediction {{
    font-size: 2.8rem;
    font-weight: 800;
    color: white;
    margin-top: 5px;
}}


.small-note {{
    color: rgba(255,255,255,0.65);
    font-size: 0.9rem;
}}


/* Make normal Streamlit text easier to read */

.stApp p,
.stApp label {{
    color: rgba(255,255,255,0.90);
}}


/* Expander background */

[data-testid="stExpander"] {{
    background:
        rgba(8, 15, 28, 0.65);

    border-radius: 12px;

    backdrop-filter: blur(8px);
}}


/* Metric boxes */

[data-testid="stMetric"] {{
    background:
        rgba(8, 15, 28, 0.65);

    padding: 18px;

    border-radius: 12px;

    border:
        1px solid rgba(255,255,255,0.12);

    backdrop-filter: blur(8px);
}}

</style>
""",
    unsafe_allow_html=True
)


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🏠 Real Estate Price Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
<div class="subtitle">
Predict house price per unit area using a trained Random Forest regression model.
</div>
""",
    unsafe_allow_html=True
)

st.divider()


# =========================================================
# PROPERTY INPUT SECTION
# =========================================================

st.subheader("Enter Property Details")

st.caption(
    "Input ranges are restricted to values present in the training dataset."
)


col1, col2 = st.columns(2)


# =========================================================
# LEFT COLUMN
# =========================================================

with col1:

    house_age = st.number_input(
        "🏚️ House Age",
        min_value=float(
            df["X2 house age"].min()
        ),
        max_value=float(
            df["X2 house age"].max()
        ),
        value=float(
            df["X2 house age"].median()
        ),
        step=0.1
    )


    mrt_distance = st.number_input(
        "🚇 Distance to Nearest MRT Station",
        min_value=float(
            df[
                "X3 distance to the nearest MRT station"
            ].min()
        ),
        max_value=float(
            df[
                "X3 distance to the nearest MRT station"
            ].max()
        ),
        value=float(
            df[
                "X3 distance to the nearest MRT station"
            ].median()
        ),
        step=10.0
    )


    convenience_stores = st.number_input(
        "🏪 Number of Convenience Stores",
        min_value=int(
            df[
                "X4 number of convenience stores"
            ].min()
        ),
        max_value=int(
            df[
                "X4 number of convenience stores"
            ].max()
        ),
        value=int(
            df[
                "X4 number of convenience stores"
            ].median()
        ),
        step=1
    )


# =========================================================
# RIGHT COLUMN
# =========================================================

with col2:

    latitude = st.number_input(
        "📍 Latitude",
        min_value=float(
            df["X5 latitude"].min()
        ),
        max_value=float(
            df["X5 latitude"].max()
        ),
        value=float(
            df["X5 latitude"].median()
        ),
        format="%.5f"
    )


    longitude = st.number_input(
        "📍 Longitude",
        min_value=float(
            df["X6 longitude"].min()
        ),
        max_value=float(
            df["X6 longitude"].max()
        ),
        value=float(
            df["X6 longitude"].median()
        ),
        format="%.5f"
    )


# =========================================================
# PREDICTION BUTTON
# =========================================================

predict_button = st.button(
    "🔮 Predict Price",
    use_container_width=True,
    type="primary"
)


# =========================================================
# MAKE PREDICTION
# =========================================================

if predict_button:

    input_data = pd.DataFrame(
        [
            {
                "X2 house age":
                    house_age,

                "X3 distance to the nearest MRT station":
                    mrt_distance,

                "X4 number of convenience stores":
                    convenience_stores,

                "X5 latitude":
                    latitude,

                "X6 longitude":
                    longitude
            }
        ]
    )


    predicted_price = model.predict(
        input_data
    )[0]


    st.markdown(
        f"""
<div class="result-box">

<div class="result-label">
Estimated House Price Per Unit Area
</div>

<div class="prediction">
{predicted_price:.2f}
</div>

<div class="small-note">
Prediction generated using Random Forest Regression
</div>

</div>
""",
        unsafe_allow_html=True
    )


# =========================================================
# MODEL PERFORMANCE
# =========================================================

st.divider()

st.subheader("📊 Model Performance")


metric1, metric2, metric3 = st.columns(3)


with metric1:

    st.metric(
        label="MAE",
        value=f"{mae:.2f}"
    )


with metric2:

    st.metric(
        label="RMSE",
        value=f"{rmse:.2f}"
    )


with metric3:

    st.metric(
        label="R² Score",
        value=f"{r2:.3f}"
    )


st.caption(
    """
Lower MAE and RMSE indicate smaller prediction errors,
while a higher R² indicates that the model explains more
of the variation in house prices.
"""
)


# =========================================================
# ABOUT MODEL
# =========================================================

with st.expander(
    "🤖 About the Machine Learning Model"
):

    st.write(
        """
This application predicts **house price per unit area**
using a supervised machine learning regression model.

Three regression algorithms were evaluated:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

Random Forest achieved the best results among the evaluated
models and was therefore selected for the final application.
"""
    )

    st.write(
        "**Input features used by the model:**"
    )

    st.write(
        """
- House age
- Distance to the nearest MRT station
- Number of nearby convenience stores
- Latitude
- Longitude
"""
    )


# =========================================================
# MODEL COMPARISON
# =========================================================

with st.expander(
    "📈 Model Comparison"
):

    comparison_data = pd.DataFrame(
        {
            "Model": [
                "Linear Regression",
                "Random Forest",
                "Gradient Boosting"
            ],

            "MAE": [
                6.12,
                4.35,
                4.54
            ],

            "RMSE": [
                8.43,
                6.69,
                7.00
            ],

            "R² Score": [
                0.637,
                0.772,
                0.750
            ]
        }
    )


    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# DATASET INFORMATION
# =========================================================

with st.expander(
    "📁 Dataset Information"
):

    st.write(
        f"Total records: **{len(df)}**"
    )

    st.write(
        "The target variable is **Y house price of unit area**."
    )

    st.write(
        """
The dataset includes property age,
transportation accessibility,
nearby convenience stores,
and geographic coordinates.
"""
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    """
Machine Learning project built using Python,
Pandas, Scikit-learn and Streamlit.
"""
)