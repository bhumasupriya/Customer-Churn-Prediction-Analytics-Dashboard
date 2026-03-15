# Customer Churn Prediction & Analytics Dashboard

## 📌 Project Overview

This project is an **interactive data science dashboard** built using **Python and Streamlit** to analyze and predict customer churn. The dashboard provides insights into customer behavior, identifies factors affecting churn, and segments customers using machine learning algorithms.

The goal of this project is to help businesses **understand customer retention patterns and reduce churn** by using predictive analytics and data visualization.

---

## 🚀 Features

* 📊 **Interactive Dashboard** built with Streamlit
* 📈 **Customer Churn Analysis** with visualizations
* 🤖 **Machine Learning Models for Churn Prediction**
* 👥 **Customer Segmentation using Clustering**
* 📉 **Feature Importance Analysis**
* 💰 **Revenue Analysis by Customer Segment**
* 📊 **Model Performance Comparison**

---

## 🧠 Machine Learning Algorithms Used

### Supervised Learning

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier
* K-Nearest Neighbors (KNN)

### Unsupervised Learning

* MiniBatch K-Means Clustering (Customer Segmentation)

### Data Preprocessing

* Label Encoding
* Standard Scaling
* Handling Missing Values

---

## 📂 Dataset

The dataset used is **Customer Churn Dataset** containing information about telecom customers including:

* Customer demographics
* Contract type
* Monthly charges
* Tenure
* Internet services
* Payment method
* Churn status

The dataset is used to analyze **which customers are likely to leave the service**.

---

## 📊 Dashboard Sections

### 1️⃣ KPI Metrics

* Total Customers
* Churn Rate
* Average Monthly Charges

### 2️⃣ Churn Analysis

* Churn Distribution
* Churn vs Tenure

### 3️⃣ Machine Learning Models

* Logistic Regression
* Decision Tree
* Random Forest
* KNN

### 4️⃣ Model Performance

* Accuracy comparison chart for all models

### 5️⃣ Feature Importance

* Top factors influencing churn

### 6️⃣ Customer Segmentation

* Clustering customers into groups using K-Means

### 7️⃣ Revenue Analysis

* Revenue comparison across customer clusters

---

## 🛠 Technologies Used

* **Python**
* **Streamlit**
* **Pandas**
* **NumPy**
* **Matplotlib**
* **Seaborn**
* **Scikit-learn**

---

## ⚙️ Installation

Navigate to the project folder:

cd customer-churn-dashboard


Install required libraries:


pip install streamlit pandas numpy matplotlib seaborn scikit-learn


## ▶️ Run the Dashboard

Run the Streamlit app:


streamlit run customer_churn_dashboard.py


The dashboard will open in your browser:

```
http://localhost:8501
```

---

## 📁 Project Structure

```
customer-churn-dashboard
│
├── customer_churn_dashboard.py
├── Customer Churn.csv
```

---

## 🎯 Project Goals

* Understand factors influencing customer churn
* Build predictive models for churn detection
* Segment customers for targeted marketing
* Provide business insights through data visualization
