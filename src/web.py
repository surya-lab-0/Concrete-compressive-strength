import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
st.set_page_config(
    page_title="Concrete compressive strength",
    page_icon=str(BASE_DIR / "Concrete_icon.png"),
    layout="wide",
    initial_sidebar_state="expanded"
)
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "data" / "Concrete_Data.csv")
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
elif page == "Pairplot Analysis":
    st.subheader("Pairplot Analysis")

    numerical_columns= df.select_dtypes(
        include=np.number
    ).columns.tolist()
    selected_feature = st.multiselect(
        "Choose Features for Pairplot",
        numerical_columns,
        default=numerical_columns[:4]
    )
    if len(selected_feature) >= 2:
        plot_df = df[selected_feature]
        with st.spinner("Generating Pairplot..."):
            pair_plot = sns.pairplot(
                plot_df,
                diag_kind="kde"
            )
            st.pyplot(pair_plot.figure)
            plt.close(pair_plot.figure)
    else:
        st.warning(
            "Please select at least two features."
        )
elif page == "Prediction Studio":
    st.subheader("Prediction Studio")
    BASE_DIR = Path(__file__).resolve().parent
    model = joblib.load(
        str(BASE_DIR / "concrete_compressive_strength.pkl")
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
        water_binder_ratio=0
        binder_content = inputs[0] + inputs[1] + inputs[2]
        if binder_content > 0:
            water_binder_ratio = inputs[3] / binder_content
            st.subheader("Mix Composition Analysis")
            st.metric(
            "Water-to-Binder Ratio",
            f"{water_binder_ratio:.3f}"
        )
            st.subheader("Mix Advisor")
            if water_binder_ratio < 0.35:
                st.info(
            "The calculated water-to-binder ratio is relatively low. "
            "Investigate workability, compaction and admixture requirements "
            "before considering any mix adjustments."
            )
            elif water_binder_ratio <= 0.45:
                st.success(
                "The calculated water-to-binder ratio falls within a range "
                "frequently explored in concrete mixes. Actual suitability "
                "depends on strength, durability, workability and materials."
            )
            else:
                st.warning(
            "The calculated water-to-binder ratio is relatively high. "
            "Investigate its influence on strength and durability. "
            "Any modification should be validated through concrete trials."
        )
        st.subheader("Binder Composition Analysis")

        if binder_content > 0:

            cement_percentage = (inputs[0] / binder_content) * 100
            slag_percentage = (inputs[1] / binder_content) * 100
            fly_ash_percentage = (inputs[2] / binder_content) * 100

            col1, col2, col3 = st.columns(3)

            col1.metric("Cement Contribution", f"{cement_percentage:.2f}%")
            col2.metric("Slag Contribution", f"{slag_percentage:.2f}%")
            col3.metric("Fly Ash Contribution", f"{fly_ash_percentage:.2f}%")

            binder_data = pd.DataFrame({
                "Material": ["Cement", "Blast Furnace Slag", "Fly Ash"],
                "Percentage": [
                cement_percentage,
                slag_percentage,
                fly_ash_percentage
        ]
    })
            st.write("Binder Composition:")

            st.bar_chart(
                binder_data.set_index("Material")["Percentage"]
        )
        else:
            cement_percentage = 0
            slag_percentage = 0
            fly_ash_percentage = 0

            st.warning(
        "Binder composition analysis cannot be calculated "
        "because the total binder content is zero."
    )
        st.subheader("Curing Age Analysis")
        if inputs[7] < 7:
            st.info(
        f"The concrete mix is evaluated at {inputs[7]} days of curing. "
        "This represents an early-age assessment. Strength development "
        "may continue significantly as hydration progresses."
            )
        elif inputs[7] < 28:
            st.info(
        f"The concrete mix is evaluated at {inputs[7]} days of curing. "
        "Strength development may still be progressing. "
        "Later-age strength can depend on binder composition and curing conditions."
            )
        elif inputs[7] == 28:
            st.success(
        "The mix is evaluated at 28 days, a commonly used reference "
        "age for concrete strength testing. The predicted value remains "
        "a model estimate, not a laboratory test result."
            )
        else:
            st.info(
        f"The concrete mix is evaluated at {inputs[7]} days of curing. "
        "Later-age strength development may occur depending on the binder, "
        "curing environment and concrete characteristics."
            )   
        st.subheader("Predicted Strength Assessment")

        if prediction[0] < 20:
            st.warning(
        f"The model predicts a compressive strength of {prediction[0]:.2f} MPa. "
        "This prediction is relatively low compared with many commonly "
        "used structural concrete strength levels. Investigate the mix "
        "composition and validate it through laboratory testing."
            )

        elif prediction[0] < 40:
            st.info(
        f"The model predicts a compressive strength of {prediction[0]:.2f} MPa. "
        "Review the intended application, mix composition and applicable "
        "strength requirements before determining suitability."
            )   

        else:
            st.success(
        f"The model predicts a compressive strength of {prediction[0]:.2f} MPa. "
        "This is a relatively high predicted strength within many concrete "
        "applications. Actual performance must be verified through testing."
            )
        st.subheader("Overall Mix Recommendation")

        recommendations = []

        if water_binder_ratio > 0.45:
            recommendations.append(
        "Investigate the relatively high water-to-binder ratio "
        "and its potential influence on strength and durability."
    )
        elif water_binder_ratio < 0.35:
            recommendations.append(
        "Investigate workability and compaction requirements "
        "associated with the relatively low water-to-binder ratio."
    )
        else:
            recommendations.append(
        "Review the water-to-binder ratio along with the "
        "required workability and durability conditions."
    )


        if cement_percentage > 80:
            recommendations.append(
        "The binder contains a relatively high cement contribution. "
        "Explore alternative binder proportions only through "
        "validated mix trials."
    )

        if slag_percentage > 30:
            recommendations.append(
        "The binder has a substantial slag contribution. "
        "Consider curing conditions and strength development "
        "when evaluating its performance."
            )

        if fly_ash_percentage > 30:
            recommendations.append(
        "The binder has a substantial fly ash contribution. "
        "Investigate curing conditions and strength development "
        "through appropriate testing."
    )

# Curing-age analysis
        if inputs[7] < 28:
            recommendations.append(
        "The mix is evaluated before 28 days. Later-age testing "
        "may provide additional information about strength development."
    )
        else:
            recommendations.append(
        "Review the predicted strength alongside the curing age "
        "and the applicable testing requirements."
    )

# Predicted strength analysis
        if prediction < 20:
            recommendations.append(
        "The predicted strength is relatively low under the "
        "illustrative assessment thresholds. Review the mix and "
        "the intended strength requirements."
    )
        elif prediction < 40:
            recommendations.append(
        "Compare the predicted strength with the strength "
        "requirements of the intended application."
    )
        else:
            recommendations.append(
        "The model predicts a relatively high strength. "
        "Verify the prediction using laboratory testing."
    )

# Display recommendations   
        for i, recommendation in enumerate(recommendations, start=1):
            st.write(f"{i}. {recommendation}")

        st.info(
    "These recommendations are model-assisted observations, not "
    "certified concrete mix-design instructions. Validate any mix "
    "modification through laboratory testing and applicable standards."
)
elif page == "Model Evaluation":
    st.subheader("Model Evaluation")
    BASE_DIR = Path(__file__).resolve().parent
    model = joblib.load(
            str(BASE_DIR / "concrete_compressive_strength.pkl")
        )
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
        