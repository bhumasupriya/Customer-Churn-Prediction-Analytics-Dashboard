import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import MiniBatchKMeans

st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")

# ---------------------------------------------------
# Load Data
# ---------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("C:/Users/bhuma/Downloads/Customer Churn.csv")
    return df

df = load_data()

# ---------------------------------------------------
# Data Preprocessing
# ---------------------------------------------------
df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

# ---------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------
st.sidebar.header("Filters")

contract_filter = st.sidebar.selectbox(
    "Select Contract Type",
    options=df["Contract"].unique()
)

filtered_df = df[df["Contract"] == contract_filter]

# ---------------------------------------------------
# KPI Section
# ---------------------------------------------------
st.title("📊 Customer Churn Prediction & Analytics Dashboard")

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", len(filtered_df))
col2.metric("Churn Rate (%)", round(filtered_df["Churn"].mean() * 100, 2))
col3.metric("Avg Monthly Charges", round(filtered_df["MonthlyCharges"].mean(), 2))

st.markdown("---")

# ---------------------------------------------------
# Churn Analysis
# ---------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Churn Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x="Churn", data=filtered_df, ax=ax)
    st.pyplot(fig)

with col2:
    st.subheader("Churn by Tenure")
    fig, ax = plt.subplots()
    sns.boxplot(x="Churn", y="tenure", data=filtered_df, ax=ax)
    st.pyplot(fig)

st.markdown("---")

# ---------------------------------------------------
# Machine Learning Section
# ---------------------------------------------------
st.header("🤖 Machine Learning Models")

X = df.drop("Churn", axis=1)
y = df["Churn"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Decision Tree
dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

# Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# KNN
knn = KNeighborsClassifier()
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

# Accuracy Scores
accuracy_data = {
    "Logistic Regression": accuracy_score(y_test, lr_pred),
    "Decision Tree": accuracy_score(y_test, dt_pred),
    "Random Forest": accuracy_score(y_test, rf_pred),
    "KNN": accuracy_score(y_test, knn_pred)
}

accuracy_df = pd.DataFrame(
    list(accuracy_data.items()),
    columns=["Model", "Accuracy"]
)

# ---------------------------------------------------
# Model Comparison Chart
# ---------------------------------------------------
st.subheader("Model Accuracy Comparison")

fig, ax = plt.subplots()
sns.barplot(x="Model", y="Accuracy", data=accuracy_df, ax=ax)
plt.xticks(rotation=45)
st.pyplot(fig)

st.markdown("---")

# ---------------------------------------------------
# Feature Importance (Random Forest)
# ---------------------------------------------------
st.subheader("🔍 Feature Importance (Random Forest)")

feature_importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(8, 6))
feature_importance.head(10).plot(kind="barh", ax=ax)
st.pyplot(fig)

st.markdown("---")

# ---------------------------------------------------
# Customer Segmentation (Clustering)
# ---------------------------------------------------
st.subheader("👥 Customer Segmentation")

kmeans = MiniBatchKMeans(n_clusters=4, random_state=42, batch_size=100)
df["Cluster"] = kmeans.fit_predict(X_scaled)

fig, ax = plt.subplots()
sns.scatterplot(
    x=df["tenure"],
    y=df["MonthlyCharges"],
    hue=df["Cluster"],
    palette="Set2",
    ax=ax
)
st.pyplot(fig)

st.markdown("---")

# ---------------------------------------------------
# Revenue Analysis
# ---------------------------------------------------
st.subheader("💰 Revenue by Cluster")

fig, ax = plt.subplots()
sns.barplot(x="Cluster", y="TotalCharges", data=df, ax=ax)
st.pyplot(fig)

st.success("Dashboard Loaded Successfully ✅")
