import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Concrete compressive strength",
    page_icon="Concrete_icon.png",
    layout="wide",
    initial_sidebar_state="expanded"
)
df=pd.read_csv('Concrete_Data.csv')
st.sidebar.title("Concrete ML")
st.sidebar.markdown("Strength Predction & Analytics")
st.sidebar.divider()
page=st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Data Explorer",
        "Correlation Analysis",
        "Pairplot Analysis",
        "Prediction Studio",
        "Model Evaluation",
        "Prediction History"
    ],index=0
)
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
st.sidebar.divider()
st.sidebar.caption(
    "Polynomial Regression Model"
)
st.title("Concrete Compressive Strength Prediction")
st.caption(
    "Polynomial Regression | Data Analytics | "
    "Machine Learning"
)
st.divider()
if page == "Overview":
    st.subheader("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{df.shape[0]:,}")
    col2.metric("Total Features", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())
    col4.metric("Duplicate Rows", df.duplicated().sum())
    st.divider()
    st.subheader("Dataset Information")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Dataset Shape**")
        st.metric(f"Rows",f"{df.shape[0]}")
        st.metric(f"Columns",f"{df.shape[1]}")
    with col2:
        st.write("**Data Types**")
        st.write(df.dtypes.astype(str))
    st.divider()
    st.subheader("Data Preview")
    st.dataframe(
        df.head(10),
        width="stretch"
    )
    st.divider()
    st.subheader("Statistical Summary")
    st.dataframe(
        df.describe(),
        width="stretch"
    )
elif page == "Data Explorer":
    st.subheader("Data Explorer")
    st.dataframe(
        df,
        width="stretch"
    )
    st.divider()
    st.subheader("Feature Distributions")
    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()
    selected_feature = st.selectbox(
        "Select a feature",
        numerical_columns
    )
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Mean",
            f"{df[selected_feature].mean():.2f}"
        )
    with col2:
        st.metric(
            "Standard Deviation",
            f"{df[selected_feature].std():.2f}"
        )
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(
        df[selected_feature],
        kde=True,
        ax=ax
    )
    ax.set_title(f"Distribution of {selected_feature}")
    ax.set_xlabel(selected_feature)
    ax.set_ylabel("Frequency")
    st.pyplot(fig)
    st.divider()
    st.subheader("Box Plot")
    fig, ax = plt.subplots(figsize=(8, 3))
    sns.boxplot(
        x=df[selected_feature],
        ax=ax
    )
    ax.set_title(f"Box Plot of {selected_feature}")
    st.pyplot(fig)
elif page == "Correlation Analysis":
    st.subheader("Correlation Analysis")
    numerical_df = df.select_dtypes(
        include=np.number
    )
    method = st.selectbox(
        "Select Correlation Method",
        ["pearson", "spearman", "kendall"]
    )
    corr = numerical_df.corr(method=method)
    st.caption(
        f"Correlation method: {method.capitalize()}"
    )
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        center=0,
        ax=ax
    )
    ax.set_title("Feature Correlation Matrix")
    st.pyplot(fig)
    st.divider()
    st.subheader("Strongest Correlations")
    corr_pairs = corr.abs().unstack()
    corr_pairs = corr_pairs[
        corr_pairs < 1
    ]
    corr_pairs = corr_pairs.sort_values(
        ascending=False
    )
    st.write(
        corr_pairs.head(10)
    )
elif page=='Pairplot Analysis':
    st.subheader("Pairplot Analysis")
    numerical_columns=df.select_dtypes(include=np.number).columns.tolist()
    selected_feature=st.multiselect(
        "Choose Features for Pairplot",
        numerical_columns,
        default=numerical_columns[:4]
    )
    if len(selected_feature)>=2:
        plot_df=df[selected_feature]
        fig=sns.pairplot(
            plot_df,
            diag_kind="kde"
        )
        st.pyplot(fig)
    else:
        st.warning("Plase select atleast two features")
elif page == "Prediction Studio":
    st.subheader("Prediction Studio")
    model = joblib.load(
        "concrete_compressive_strength.pkl"
    )
    st.write(
        "Enter the concrete composition and age "
        "to estimate compressive strength."
    )
    col1, col2 = st.columns(2)
    with col1:
        st.info(
            "**Input Units**\n\n"
            "7 features: **kg/m³**\n\n"
            "Age: **Days**"
        )
    with col2:
        st.success(
            "**Prediction Output**\n\n"
            "Concrete Compressive Strength: **MPa**"
        )
    st.divider()
    st.subheader("Concrete Composition")
    values = [
        "Cement",
        "Blast Furnace Slag",
        "Fly Ash",
        "Water",
        "Superplasticizer",
        "Coarse Aggregate",
        "Fine Aggregate",
        "Age"
    ]
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        inputs = []
        for i in range(8):
            with (col1 if i < 4 else col2):
                if i == 7:
                    value = st.number_input(
                        f"{values[i]} (Days)",
                        min_value=1,
                        value=1,
                        step=1
                    )
                else:
                    value = st.number_input(
                        f"{values[i]} (kg/m³)",
                        min_value=0.0,
                        value=0.0,
                        step=1.0,
                        format="%.1f"
                    )
                inputs.append(value)
        submitted = st.form_submit_button(
            "Generate Prediction",
            type="primary",
            width="stretch"
        )
    if submitted:
        input_data = np.array(
            inputs
        ).reshape(1, -1)
        prediction = model.predict(
            input_data
        )
        st.divider()
        st.subheader("Prediction Result")
        st.metric(
            label="Estimated Compressive Strength",
            value=f"{prediction[0]:,.2f} MPa"
        )
        st.success(
            "Prediction successfully generated."
        )
        st.caption(
            "This result is an estimate generated "
            "by the trained Polynomial Regression model."
        )
        prediction_record = {
        "Cement": inputs[0],
        "Blast Furnace Slag": inputs[1],
        "Fly Ash": inputs[2],
        "Water": inputs[3],
        "Superplasticizer": inputs[4],
        "Coarse Aggregate": inputs[5],
        "Fine Aggregate": inputs[6],
        "Age (Days)": inputs[7],
        "Predicted Strength (MPa)": float(prediction[0])
        }

        st.session_state.prediction_history.append(
            prediction_record
        )

elif page == "Model Evaluation":
    st.subheader("Model Evaluation")
    model = joblib.load("concrete_compressive_strength.pkl")
    target = "Strength"
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    st.caption(
        "Evaluation metrics and plots for the selected evaluation dataset."
    )
    st.divider()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MAE", f"{mae:.2f} MPa")
    col2.metric("MSE", f"{mse:.2f}")
    col3.metric("RMSE", f"{rmse:.2f} MPa")
    col4.metric("R² Score", f"{r2:.4f}")
    st.divider()
    st.subheader("Actual vs Predicted")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        y_test,
        y_pred,
        alpha=0.7
    )
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--"
    )
    ax.set_xlabel("Actual Strength (MPa)")
    ax.set_ylabel("Predicted Strength (MPa)")
    ax.set_title("Actual vs Predicted")
    st.pyplot(fig)
    st.divider()
    st.subheader("Residual Analysis")
    residuals = y_test - y_pred
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        y_pred,
        residuals,
        alpha=0.7
    )
    ax.axhline(
        y=0,
        linestyle="--"
    )
    ax.set_xlabel("Predicted Strength (MPa)")
    ax.set_ylabel("Residuals (MPa)")
    ax.set_title("Residual Plot")
    st.pyplot(fig)
    st.divider()
    st.subheader("Evaluation Data")
    evaluation_df = pd.DataFrame({
        "Actual Strength": y_test.values,
        "Predicted Strength": y_pred,
        "Residual": residuals
    })
    st.dataframe(
        evaluation_df,
        width="stretch"
    )
elif page == "Prediction History":
    st.subheader("Prediction History")
    if len(st.session_state.prediction_history) == 0:
        st.info(
            "No predictions have been generated yet. "
            "Visit Prediction Studio to generate a prediction."
        )
    else:
        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )
        st.divider()
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Total Predictions",
            len(history_df)
        )
        col2.metric(
            "Highest Predicted Strength",
            f"{history_df['Predicted Strength (MPa)'].max():.2f} MPa"
        )
        col3.metric(
            "Lowest Predicted Strength",
            f"{history_df['Predicted Strength (MPa)'].min():.2f} MPa"
        )
        st.divider()
        st.subheader("Prediction Records")
        st.dataframe(
            history_df,
            width="stretch"
        )
        st.divider()
        st.subheader("Prediction Comparison")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(
            range(1, len(history_df) + 1),
            history_df["Predicted Strength (MPa)"]
        )
        ax.set_xlabel("Prediction Number")
        ax.set_ylabel("Predicted Strength (MPa)")
        ax.set_title("Comparison of Generated Predictions")
        st.pyplot(fig)
        st.divider()
        st.subheader("Download Prediction Records")
        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")
        st.download_button(
            label="Download History as CSV",
            data=csv_data,
            file_name="concrete_prediction_history.csv",
            mime="text/csv",
            width="stretch"
        )
        if st.button(
            "Clear Prediction History",
            type="secondary"
        ):
            st.session_state.prediction_history.clear()
            st.rerun()