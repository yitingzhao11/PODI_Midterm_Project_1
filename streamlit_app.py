## import necessary packages for the app
import streamlit as st
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import os
import zipfile
import io

## import report packages
from ydata_profiling import ProfileReport
from streamlit_ydata_profiling import st_profile_report

## import prediction-related packages
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title = "Medical Insurance Cost Prediction",
    layout = "wide",
    page_icon = "💊"
)

def load_data():
    if os.path.exists("medical_insurance_2026_kaggle.csv"):
        df = pd.read_csv("medical_insurance_2026_kaggle.csv")

    elif os.path.exists("archive.zip"):
        with zipfile.ZipFile("archive.zip") as zip_ref:
            csv_files = [name for name in zip_ref.namelist() if name.endswith(".csv")]
            csv_name = csv_files[0]
            df = pd.read_csv(zip_ref.open(csv_name))

    else:
        st.error("Dataset not found. Please upload medical_insurance_2026_kaggle.csv or archive.zip.")
        st.stop()

    return df

df = load_data()

## Setup
st.sidebar.title("Medical Insurance Cost 🏥")
st.sidebar.subheader("Group Members: Aina, Joey, Tony, Yiting")
page = st.sidebar.selectbox("Select Page", ["Introduction 🏥", "Data Visualization 📊", "Automated Report 📝", "Prediction ⏳", "Business Analysis 📋"])

st.title("Welcome to Medical Insurance Cost Prediction App")

## Load Dataset
if page == "Introduction 🏥":
    
    ## import images
    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists("Medical_Insurance.jpg"):
            st.image("Medical_Insurance.jpg", width = 600)
        else:
            st.warning("Image not found.")
    with col2:
        if os.path.exists("logo.jpg"):
            st.image("logo.jpg", width = 700)
        else:
            st.warning("Image not found.")

    ## header
    st.subheader("01 Introduction 🏥")

    ## introduction
    with st.container(border=True):
        st.markdown("""
        ### 🏥 Project Overview

        This application analyzes medical insurance data to identify the factors that influence healthcare costs. Through data exploration, visualization, and predictive modeling, the project aims to estimate insurance charges and support informed decision-making.
        """)

    ## display the first few rows 
    st.markdown("#### Data Preview")
    rows = st.slider("Select the number of first few rows to display", 3,50,10)
    st.dataframe(df.head(rows))

    ## display the last few rows
    st.markdown("#### Last Few Rows")
    rows = st.slider("Select the number of last few rows to display", 3,50,10)
    st.dataframe(df.tail(rows))

    ## missing values
    st.markdown("##### Missing Values")
    missing = df.isnull().sum()
    st.write(missing)

    if missing.sum() == 0:
        st.success("✅ No missing values found")
    else:
        st.warning("⚠️ The data has missing values")

    st.markdown("#### 📈 Statistics of the Data")
    if st.button("Show Statistics Table"):
        st.dataframe(df.describe())
    
    ## information of the dataset
    st.markdown("#### 💽 DataFrame Summary Info")
    if st.button("Show Data Info"):
        buffer = io.StringIO()

        # 2. Write the df.info() output into the buffer
        df.info(buf=buffer)

        # 3. Retrieve the string from the buffer
        info_string = buffer.getvalue()

        # 4. Display it in Streamlit as text/code block
        st.text(info_string)

## data visualization
elif page == "Data Visualization 📊":
    st.subheader("02 Data Visualization")

    ## explain to the user what this page is about
    with st.container(border=True):
        st.markdown("""
        ### 📊 Data Visualization Dashboard

        Welcome to the data exploration section of our Medical Insurance Cost Prediction project.

        This dashboard transforms raw healthcare data into meaningful visual insights. By examining trends, distributions, and relationships between variables, we can identify the factors that have the greatest impact on insurance charges and better understand the patterns within the dataset.

        The insights discovered here provide the foundation for the Linear Regression model used in the prediction section of this application.
        """)

    ## create KPI cards
    st.markdown("#### KPI Cards")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Average Charge",
            f"${df['charges'].mean():,.0f}"
        )

    with col2:
        st.metric(
            "Higest Charge",
            f"${df['charges'].max():,.0f}"
        )

    with col3:
        st.metric(
            "Average BMI",
            f"{df['bmi'].mean():.1f}"
        )

    with col4:
        smoker_rate = df["smoker_flag"].mean()* 100
        st.metric(
            "Smoker %",
            f"{smoker_rate:.1f}%"
        )
    
    st.markdown("### 💰 Distribution of Insurance Costs")
    fig, ax = plt.subplots(figsize=(10,5))

    sns.histplot(
        df["charges"],
        bins = 30,
        kde = True,
        ax = ax
    )

    st.pyplot(fig)

    st.info("""
    Most patients have medical costs around $10000, while a small number has extremely high costs around $60000.
    This reveals a right-skewed distribution.
     """)
    
    ## impact of smoking chart
    st.markdown("### 🚬 Impact of Smoking on Insurance Cost")

    fig, ax = plt.subplots(figsize=(8,5))
    sns.boxplot(
        data = df,
        x = "smoker_flag",
        y = "charges",
        ax = ax
    )

    ax.set_xticklabels(["Non-Smoker", "Smoker"])
    st.pyplot(fig)

    st.info("""Smokers have significantly higher insurance cost than non-smokers do.
    """)


    ## BMI vs Charges Scatterplot
    st.markdown("### BMI vs Medical Charges")

    fig,ax = plt.subplots(figsize=(10,6))

    sns.scatterplot(
        data = df,
        x = "bmi",
        y = "charges",
        hue = "smoker_flag",
        alpha = 0.7,
        ax = ax
    )
   
    st.pyplot(fig)

    ## Age vs Medical Charges Trend
    st.markdown("### Age vs Medical Insurance Charges")
    fig, ax = plt.subplots(figsize=(10,6))

    sns.regplot(
        data = df,
        x = "age",
        y = "charges",
        scatter_kws = {"alpha":0.4},
        line_kws = {"color":"red"},
        ax = ax
    )

    st.pyplot(fig)

    st.info("""
    The upward trend line indicates that insurance costs generally increase as people get older.
    """)


    ## numeric columns for y-axis only
    numeric_cols = df.select_dtypes(include=np.number).columns

    col_x = st.selectbox("Select x-axis variable", df.columns)
    col_y = st.selectbox("Select y-axis variable", numeric_cols)

    # clean + aggregate once
    chart_df = df[[col_x, col_y]].dropna()
    chart_df = chart_df.groupby(col_x)[col_y].mean()

    tab1, tab2, tab3 = st.tabs([
        "Bar Chart📊", 
        "Line Chart📉", 
        "Correlation Heatmap📍"
    ])

    with tab1:
        st.subheader("Bar Chart 📊")
        st.bar_chart(chart_df, use_container_width=True)

    with tab2:
        st.subheader("Line Chart 📉")
        st.line_chart(chart_df, use_container_width=True)

    with tab3:
        st.subheader("Correlation Matrix")

        df_numeric = df.select_dtypes(include=np.number)

        fig_corr, ax_corr = plt.subplots(figsize=(18, 14))
        sns.heatmap(
            df_numeric.corr(), 
            annot=True, 
            fmt=".2f", 
            cmap="coolwarm", 
            ax=ax_corr
        )

        st.pyplot(fig_corr)


elif page == "Automated Report 📝":
    st.subheader("03 Automated Report")
    
    ## Brief Introduction to the Page Content
    with st.container(border=True):
        st.markdown("""
        ### 📝 Automated Data Profiling

        This section generates a comprehensive exploratory data analysis report, providing statistical summaries, variable distributions, correlations, and data quality assessments to support further analysis.
        """)
    
    ## Generate Automated Report
    if st.button("Generate Report"):
        with st.spinner("Generating report..."):
            profile = ProfileReport(df, title = "Medical Insurance Cost Report", explorative = True, minimal = True)
            st_profile_report(profile)

        export = profile.to_html()
        st.download_button(label = "📂 Download Full Report", data = export, file_name = "medical_insurance_cost_report.html", mime = "text/html")


elif page == "Prediction ⏳":
    st.subheader("04 Prediction")

    ## brief intro about this page's content
    with st.container(border=True):
        st.markdown("""
        ### ⏳ Insurance Cost Prediction

        This section applies a Linear Regression model to predict medical insurance charges based on selected demographic and health-related factors. Users can evaluate model performance and generate personalized cost estimates.
        """)
    
    ## Linear Regression Model
    st.markdown("### Linear Regression Model")

    all_features = [
        "age",
        "bmi",
        "children",
        "sex_female",
        "smoker_flag",
        "region_northeast",
        "region_northwest",
        "region_southeast",
        "region_southwest"
    ]

    selected_features = st.multiselect(
        "Choose features to use in the model:",
        all_features,
        default=all_features
    )

    if len(selected_features) == 0:
        st.warning("Please select at least one feature.")

    else:
        X = df[selected_features]
        y = df["charges"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)

        st.markdown("### Linear Regression Model Performance")

        st.write(f"R² Score: {r2:.3f}")
        st.write(f"Mean Absolute Error: ${mae:,.2f}")
        st.write(f"Mean Squared Error: {mse:,.2f}")

        st.markdown("### Model Coefficients")

        coef_df = pd.DataFrame({
            "Feature": selected_features,
            "Coefficient": model.coef_
        })

        st.dataframe(coef_df)

        st.markdown("### Insurance Charge Predictor")

        st.caption(
            "Only the selected features will appear as input fields and be used by the prediction model."
        )

        user_values = {}

        if "age" in selected_features:
            user_values["age"] = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

        if "bmi" in selected_features:
            user_values["bmi"] = st.number_input(
                "BMI",
                min_value=10.0,
                max_value=60.0,
                value=25.0
            )

        if "children" in selected_features:
            user_values["children"] = st.number_input(
                "Number of Children",
                min_value=0,
                max_value=10,
                value=0
            )

        if "sex_female" in selected_features:
            sex = st.selectbox("Sex", ["male", "female"])
            user_values["sex_female"] = 1 if sex == "female" else 0

        if "smoker_flag" in selected_features:
            smoker = st.selectbox("Smoker", ["no", "yes"])
            user_values["smoker_flag"] = 1 if smoker == "yes" else 0

        region_features = [
            "region_northeast",
            "region_northwest",
            "region_southeast",
            "region_southwest"
        ]

        selected_region_features = [
            feature for feature in region_features
            if feature in selected_features
        ]

        if len(selected_region_features) > 0:
            region = st.selectbox(
                "Region",
                ["northeast", "northwest", "southeast", "southwest"]
            )

            for feature in selected_region_features:
                user_values[feature] = 1 if feature == f"region_{region}" else 0

        input_data = pd.DataFrame([user_values])[selected_features]

        if st.button("Predict Insurance Charge"):
            prediction = model.predict(input_data)[0]
            st.success(f"Predicted Insurance Charge: ${prediction:,.2f}")

        st.markdown("### Sample Prediction vs Actual Charges")

        comparison_df = pd.DataFrame({
            "Actual Charges": y_test.values,
            "Predicted Charges": y_pred
        })

        st.dataframe(comparison_df.head(10))

        st.markdown("### Prediction vs Actual Charges Chart")

        st.scatter_chart(
            comparison_df,
            x="Actual Charges",
            y="Predicted Charges"
        )

    ## Sample User Prediction 
    features = [
        "age",
        "bmi",
        "children",
        "sex_female",
        "smoker_flag",
        "region_northeast",
        "region_northwest",
        "region_southeast",
        "region_southwest"
    ]

    X = df[features]
    y = df["charges"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    sample_user = pd.DataFrame({
        "age": [30],
        "bmi": [25.0],
        "children": [0],
        "sex_female": [0],
        "smoker_flag": [0],
        "region_northeast": [0],
        "region_northwest": [0],
        "region_southeast": [0],
        "region_southwest": [1]
    })

    sample_prediction = model.predict(sample_user)[0]

    print("Sample Prediction Example")
    print("Age: 30")
    print("BMI: 25.0")
    print("Children: 0")
    print("Sex: Male")
    print("Smoker: No")
    print("Region: Southwest")
    print("Predicted Insurance Charge: $", round(sample_prediction, 2))

    print("\nModel Performance")
    print("R² Score:", round(r2, 3))
    print("Mean Absolute Error: $", round(mae, 2))
    print("Mean Squared Error:", round(mse, 2))

    ## barplot to show which factor is the driving factor on predicted medical costs
    importance = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": model.coef_
    })

    importance = importance.sort_values(
        by = "Coefficient",
        key = abs,
        ascending = False
    )

    fig, ax = plt.subplots(figsize = (10,6))

    sns.barplot(
        data = importance,
        x = "Coefficient",
        y = "Feature",
        ax = ax
    )

    st.pyplot(fig)

    st.info("""
    Smoking status has the greatest positive effect on predicted medical costs.
    """)

elif page == "Business Analysis 📋":

    st.subheader("Business Analysis 📋")

    # Page Introduction

    with st.container(border=True):
        st.markdown("""
        ### Executive Summary

        Healthcare costs in the United States continue to rise, making it increasingly difficult for individuals and families to anticipate medical insurance expenses. Many consumers purchase insurance without understanding how personal characteristics and lifestyle choices influence their premiums, resulting in limited transparency and financial uncertainty.

        This project analyzes medical insurance data and develops a predictive model that estimates insurance charges based on demographic and health-related factors. The goal is to provide consumers with greater transparency and support more informed financial decisions.
        """)

    st.divider()

    # ==========================================
    # Dataset Overview
    # ==========================================

    st.markdown("### Dataset Overview")

    with st.container(border=True):
        st.markdown("""
        The dataset contains **1,338 insurance records** collected from individuals across the United States. Each record includes information commonly used by insurance providers when assessing healthcare risk and determining premiums.

        **Variables Included**
        - Age
        - Gender
        - Body Mass Index (BMI)
        - Number of Children
        - Smoking Status
        - Geographic Region
        - Insurance Charges

        Together, these variables provide valuable insight into the factors that influence healthcare expenses and insurance pricing.
        """)

    st.divider()

    # ==========================================
    # Key Findings
    # ==========================================

    st.markdown("### Key Findings")

    with st.container(border=True):
        st.markdown("""
        #### Smoking Status

        Smoking is the strongest predictor of insurance costs within the dataset. Smokers consistently incur substantially higher insurance charges due to the increased health risks and medical expenses associated with tobacco use.
        """)

    with st.container(border=True):
        st.markdown("""
        #### Body Mass Index (BMI)

        BMI demonstrates a strong positive relationship with insurance costs. Individuals with higher BMI values generally face greater healthcare expenses, particularly when obesity is combined with other risk factors such as smoking.
        """)

    with st.container(border=True):
        st.markdown("""
        #### Age

        Insurance charges tend to increase with age as healthcare utilization and medical risk rise over time. While age is an important factor, individual costs can still vary significantly depending on lifestyle and health conditions.
        """)

    with st.container(border=True):
        st.markdown("""
        #### Geographic Region and Family Size

        Geographic location and the number of dependents contribute to insurance costs, although their influence is less significant than smoking status, BMI, and age.
        """)

    st.divider()

    # ==========================================
    # Problem Statement
    # ==========================================

    st.markdown("### Business Problem")

    with st.container(border=True):
        st.markdown("""
        The current medical insurance landscape presents several challenges for consumers:

        - Limited access to personalized insurance cost estimates before purchasing coverage.
        - Difficulty forecasting future healthcare expenses and planning household budgets.
        - Low awareness of how lifestyle choices influence insurance premiums.
        - An information imbalance in which insurers possess advanced pricing models while consumers often lack comparable insights.

        As a result, many families make important healthcare and financial decisions without a clear understanding of their expected insurance costs.
        """)

    st.divider()

    # ==========================================
    # Solution
    # ==========================================

    st.markdown("### Proposed Solution")

    with st.container(border=True):
        st.markdown("""
        To address these challenges, we developed an interactive Medical Insurance Cost Prediction application using Streamlit and Linear Regression.

        The application enables users to enter personal information such as age, BMI, smoking status, family size, and geographic region to receive a personalized insurance cost estimate.

        In addition to generating predictions, the application provides educational insights that help users understand the key factors influencing insurance charges and the potential financial impact of lifestyle choices.
        """)

    st.divider()

    # ==========================================
    # Business Impact
    # ==========================================

    st.markdown("### Expected Impact")

    with st.container(border=True):
        st.markdown("""
        By transforming historical insurance data into personalized cost predictions, this application promotes greater transparency in healthcare pricing.

        The solution helps consumers better understand insurance costs, improve financial planning, and make more informed healthcare decisions. It also increases awareness of the factors that drive medical expenses, encouraging healthier and more cost-conscious choices.
        """)