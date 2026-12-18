import streamlit as st
import pandas as pd

from models.predict import predict_dataframe, MODEL_PATH


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Semiconductor Quality Prediction",
    page_icon="🔬",
    layout="wide"
)


# --------------------------------------------------
# Application header
# --------------------------------------------------

st.title("Semiconductor Quality Prediction System")

st.markdown(
    "### Machine Learning Based Semiconductor Quality Classification"
)

st.write(
    "Predict semiconductor manufacturing quality "
    "using a trained Support Vector Machine (SVM) model."
)

st.divider()


# --------------------------------------------------
# Sidebar navigation
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    ["Dashboard", "Quality Prediction", "About Model"]
)



# --------------------------------------------------
# Dashboard
# --------------------------------------------------

if page == "Dashboard":

    st.header("Dashboard")

    st.write(
        "Overview of the Semiconductor Quality Prediction System "
        "and the SECOM manufacturing dataset."
    )

    # Model information
    col1, col2, col3 = st.columns(3)

    col1.metric("Machine Learning Model", "SVM")
    col2.metric("Input Features", "590")
    col3.metric("Prediction Classes", "2")

    st.divider()

    # Dataset overview
    st.subheader("Dataset Overview")

    col1, col2 = st.columns(2)

    col1.metric("Total Samples", "1,567")
    col2.metric("Total Features", "590")

    st.subheader("Original Class Distribution")

    class_data = pd.DataFrame({
        "Class": ["Pass", "Fail"],
        "Samples": [1463, 104]
    })

    st.bar_chart(
        class_data.set_index("Class")
    )

    st.caption(
        "The original SECOM dataset contains 1,463 Pass samples "
        "and 104 Fail samples. This indicates class imbalance."
    )

    st.divider()

    # Model status
    st.subheader("Model Status")

    if MODEL_PATH.exists():
        st.success("Final SVM model is available and ready for prediction.")
    else:
        st.error("Final SVM model artifact was not found.")

    st.info(
        "Navigate to Quality Prediction to upload sensor data "
        "and generate semiconductor quality predictions."
    )



# --------------------------------------------------
# Quality Prediction
# --------------------------------------------------

elif page == "Quality Prediction":

    st.header("Semiconductor Quality Prediction")

    st.write(
        "Upload a SECOM-format file containing "
        "590 sensor measurements per sample."
    )

    uploaded_file = st.file_uploader(
        "Upload semiconductor sensor data",
        type=["data", "txt"]
    )

    if uploaded_file is not None:

        st.success(f"Uploaded file: {uploaded_file.name}")

        st.write(
            "File size:",
            f"{uploaded_file.size:,} bytes"
        )

        if st.button("Predict Semiconductor Quality", type="primary"):

            try:

                # Read whitespace-separated SECOM data
                uploaded_file.seek(0)

                input_data = pd.read_csv(
                    uploaded_file,
                    sep=r"\s+",
                    header=None
                )

                # Validate numeric measurements
                input_data = input_data.apply(
                    pd.to_numeric,
                    errors="raise"
                )

                st.write("Input data shape:", input_data.shape)

                # Generate predictions using saved SVM model
                with st.spinner("Predicting semiconductor quality..."):

                    results = predict_dataframe(input_data)

                st.success("Predictions completed successfully!")

                # Prediction summary
                pass_count = (
                    results["Predicted_Class"] == "Pass"
                ).sum()

                fail_count = (
                    results["Predicted_Class"] == "Fail"
                ).sum()

                st.subheader("Prediction Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Samples", len(results))
                col2.metric("Predicted Pass", int(pass_count))
                col3.metric("Predicted Fail", int(fail_count))

                # Prediction results
                st.subheader("Individual Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                # Convert prediction results into CSV
                csv_data = results.to_csv(index=False).encode("utf-8")

                # Download button
                st.download_button(
                    label="Download Prediction Results",
                    data=csv_data,
                    file_name="semiconductor_predictions.csv",
                    mime="text/csv",
                    type="primary"
                )

            except ValueError as error:

                st.error(f"Invalid input data: {error}")

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )



# --------------------------------------------------
# About Model
# --------------------------------------------------

elif page == "About Model":

    st.header("About the Machine Learning Model")

    st.write(
        "This system uses a Support Vector Machine (SVM) "
        "to classify semiconductor manufacturing quality."
    )

    st.divider()

    st.subheader("Dataset Information")

    st.write("Dataset: UCI SECOM")
    st.write("Total observations: 1,567")
    st.write("Original input features: 590")
    st.write("Pass label: -1")
    st.write("Fail label: +1")

    st.divider()

    st.subheader("Machine Learning Algorithm")

    st.write("**Algorithm:** Support Vector Machine")
    st.write("**Kernel:** Radial Basis Function (RBF)")
    st.write("**Class Weight:** Balanced")

    st.divider()

    st.subheader("Preprocessing Pipeline")

    st.markdown("""
    1. Missing Value Filtering
    2. Median Imputation
    3. Zero Variance Feature Removal
    4. ANOVA Feature Selection
    5. Standard Scaling
    6. SVM Classification
    """)

    st.divider()

    st.subheader("Prediction Process")

    st.write(
        "The uploaded sensor data is passed through the trained "
        "preprocessing and SVM pipeline. The model generates a "
        "decision score, which is compared with the selected "
        "classification threshold."
    )

    st.info(
        "The system produces two predicted classes: Pass and Fail. "
        "These are model predictions, not guaranteed confirmations "
        "of actual manufacturing quality."
    )

    st.divider()

    st.subheader("Model Artifact")

    st.code(str(MODEL_PATH))

    if MODEL_PATH.exists():
        st.success("Trained model artifact found.")
    else:
        st.error("Trained model artifact not found.")



# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Machine Learning Mini Project | Group 29 | University of Ruhuna"
)
