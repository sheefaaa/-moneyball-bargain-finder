import os
import pandas as pd
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
import streamlit as st

# 1. Page Configuration
st.set_page_config(
    page_title="Moneyball Bargain Finder", page_icon="⚽", layout="wide"
)

st.title("⚽ Moneyball Bargain Finder")
st.markdown(
    "Compare each player's recorded market valuation with a model estimate "
    "based on age, position, goals, assists, and minutes played in the prior year."
)
st.caption(
    "Real player data sourced from [Transfermarkt via Kaggle](https://www.kaggle.com/"
    "datasets/davidcariboo/player-scores); valuation records in this snapshot run "
    "through June 2026. These are estimates, not confirmed transfer fees."
)

# 2. Load the included real-world dataset
data_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "transfermarkt_players.csv"
)
if not os.path.isfile(data_path):
  st.error(
      "transfermarkt_players.csv is missing. Restore the included dataset and restart the app."
  )
  st.stop()

df = pd.read_csv(data_path)
required_columns = {
    "Name",
    "Age",
    "Position",
    "Goals",
    "Assists",
    "Minutes_Played_365d",
    "Market_Value_EUR",
    "Valuation_Date",
}
missing_columns = required_columns.difference(df.columns)
if missing_columns:
  st.error(f"The dataset is missing required columns: {', '.join(sorted(missing_columns))}")
  st.stop()

# 3. Cross-validated market value estimates
@st.cache_data
def estimate_market_values(data):
  features = ["Age", "Position", "Goals", "Assists", "Minutes_Played_365d"]
  preprocessor = ColumnTransformer(
      [("position", OneHotEncoder(handle_unknown="ignore"), ["Position"])],
      remainder="passthrough",
  )
  model = make_pipeline(
      preprocessor,
      RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
  )
  folds = KFold(n_splits=5, shuffle=True, random_state=42)
  return cross_val_predict(
      model,
      data[features],
      data["Market_Value_EUR"],
      cv=folds,
      n_jobs=1,
  )

df["Predicted_Value_EUR"] = estimate_market_values(df)

# 4. Bargain calculation
df["Bargain_Score"] = df["Predicted_Value_EUR"] - df["Market_Value_EUR"]

# 5. Sidebar Scouting Filters
st.sidebar.header("🔍 Scouting Filters")
selected_pos = st.sidebar.multiselect(
    "Position", options=df["Position"].unique(), default=df["Position"].unique()
)
max_age = st.sidebar.slider(
    "Maximum Age",
    min_value=int(df["Age"].min()),
    max_value=int(df["Age"].max()),
    value=28,
)
min_minutes = st.sidebar.slider(
    "Minimum minutes played (prior 12 months)",
    min_value=0,
    max_value=int(df["Minutes_Played_365d"].max()),
    value=min(450, int(df["Minutes_Played_365d"].max())),
)

# Apply Filters
filtered_df = df[
    (df["Position"].isin(selected_pos))
    & (df["Age"] <= max_age)
    & (df["Minutes_Played_365d"] >= min_minutes)
]

# 6. Overview Metrics
col1, col2, col3 = st.columns(3)
with col1:
  st.metric("Filtered Candidates", len(filtered_df))
with col2:
  if len(filtered_df) > 0:
    top_pick = filtered_df.sort_values(by="Bargain_Score", ascending=False).iloc[
        0
    ]["Name"]
    st.metric("Top Bargain Target", top_pick)
  else:
    st.metric("Top Bargain Target", "N/A")
with col3:
  if len(filtered_df) > 0:
    max_disc = filtered_df["Bargain_Score"].max()
    st.metric("Max Undervalued Difference", f"€{max_disc/1e6:.2f}M")
  else:
    st.metric("Max Undervalued Difference", "N/A")

st.markdown("---")

# 7. Table of Top Bargain Deals
st.subheader("Top 10 Undervalued Player Candidates")

top_bargains = filtered_df.sort_values(by="Bargain_Score", ascending=False).head(
    10
)

display_df = top_bargains.copy()
display_df["Actual Price"] = display_df["Market_Value_EUR"].apply(
    lambda x: f"€{x/1e6:.2f}M"
)
display_df["Fair Valuation"] = display_df["Predicted_Value_EUR"].apply(
    lambda x: f"€{x/1e6:.2f}M"
)
display_df["Bargain Score"] = display_df["Bargain_Score"].apply(
    lambda x: f"{'+' if x >= 0 else '-'}€{abs(x)/1e6:.2f}M"
)

st.dataframe(
    display_df[[
        "Name",
        "Age",
        "Position",
        "Goals",
        "Assists",
        "Minutes_Played_365d",
        "Actual Price",
        "Fair Valuation",
        "Bargain Score",
    ]],
    width="stretch",
)

# 8. Scatter Plot Visualization
st.subheader("Actual Market Price vs. ML Fair Valuation")
st.caption(
    "Players **above the dotted line** are undervalued bargains (performing"
    " better than their current market cost)."
)

fig = px.scatter(
    filtered_df,
    x="Market_Value_EUR",
    y="Predicted_Value_EUR",
    color="Position",
    hover_data=["Name", "Age", "Goals", "Assists", "Minutes_Played_365d"],
    labels={
        "Market_Value_EUR": "Actual Market Value (€)",
        "Predicted_Value_EUR": "Predicted Fair Value (€)",
    },
)

# Add baseline Y = X line
max_val = (
    max(
        filtered_df["Market_Value_EUR"].max(),
        filtered_df["Predicted_Value_EUR"].max(),
    )
    if len(filtered_df) > 0
    else 1e7
)
fig.add_shape(
    type="line",
    line=dict(dash="dash", color="gray"),
    x0=0,
    x1=max_val,
    y0=0,
    y1=max_val,
)

st.plotly_chart(fig, width="stretch")