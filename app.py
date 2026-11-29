import streamlit as st
import pandas as pd
import plotly.express as px

from src.predict import load_model, predict


st.set_page_config(
    page_title="Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)


st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background-color: #1a202c;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #30363d;
    }

    div.stButton > button {
        width: 100%;
        border-radius: 8px;
        height: 45px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_model("models")


st.title("Network Intrusion Detection System")

st.markdown(
    "### AI-Powered Network Traffic Analysis"
)

st.markdown(
    "Analyze network traffic and detect malicious activities using a PyTorch Artificial Neural Network."
)

st.divider()


try:
    model, artifacts, device = get_model()

    st.sidebar.success(
        "Model Loaded Successfully",
        icon=None
    )

    st.sidebar.write(
        f"**Device:** {str(device).upper()}"
    )

    st.sidebar.write(
        f"**Threshold:** {artifacts['threshold']}"
    )

    st.sidebar.write(
        f"**Input Features:** {len(artifacts['feature_names'])}"
    )

except Exception as e:
    st.error(
        f"Failed to load model: {e}",
        icon=None
    )
    st.stop()


st.subheader("Upload Network Traffic Data")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    file_signature = (
        uploaded_file.name,
        uploaded_file.size
    )

    if st.session_state.get("active_file") != file_signature:

        st.session_state["active_file"] = file_signature

        st.session_state.pop("results", None)

    try:
        data = pd.read_csv(uploaded_file)

        if data.empty:
            st.warning(
                "The uploaded CSV file is empty.",
                icon=None
            )
            st.stop()

        st.success(
            f"Successfully uploaded: {uploaded_file.name}",
            icon=None
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Network Flows",
            f"{len(data):,}"
        )

        col2.metric(
            "Total Columns",
            f"{len(data.columns)}"
        )

        col3.metric(
            "Required Features",
            len(artifacts["feature_names"])
        )

        with st.expander("Preview Uploaded Data"):

            st.dataframe(
                data.head(10),
                use_container_width=True
            )

        st.divider()

        if st.button(
            "Analyze Network Traffic",
            type="primary"
        ):

            predictions = []

            progress_bar = st.progress(0)

            status = st.empty()

            batch_size = 10000

            total_batches = (
                len(data) + batch_size - 1
            ) // batch_size

            for i, start in enumerate(
                range(0, len(data), batch_size)
            ):

                batch = data.iloc[
                    start:start + batch_size
                ]

                batch_results = predict(
                    model,
                    artifacts,
                    batch,
                    device
                )

                predictions.append(batch_results)

                progress_bar.progress(
                    (i + 1) / total_batches
                )

                status.write(
                    f"Analyzing batch {i + 1} of {total_batches}"
                )

            prediction_results = pd.concat(
                predictions,
                ignore_index=True
            )

            prediction_results["Attack Probability (%)"] = (
                prediction_results["Probability"] * 100
            ).round(2)

            final_results = pd.concat(
                [
                    data.reset_index(drop=True),
                    prediction_results
                ],
                axis=1
            )

            st.session_state["results"] = final_results

            progress_bar.empty()

            status.empty()

            st.success(
                "Network traffic analysis completed successfully!",
                icon=None
            )


        if "results" in st.session_state:

            results = st.session_state["results"]

            total = len(results)

            attacks = int(
                (results["Prediction"] == 1).sum()
            )

            benign = total - attacks

            attack_percentage = (
                attacks / total * 100
            )

            st.divider()

            st.subheader("Analysis Dashboard")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Total Flows",
                f"{total:,}"
            )

            c2.metric(
                "Benign Traffic",
                f"{benign:,}"
            )

            c3.metric(
                "Detected Attacks",
                f"{attacks:,}"
            )

            c4.metric(
                "Attack Rate",
                f"{attack_percentage:.2f}%"
            )

            st.divider()

            left, right = st.columns(2)

            distribution = pd.DataFrame({
                "Class": ["BENIGN", "ATTACK"],
                "Count": [benign, attacks]
            })

            with left:

                st.subheader("Traffic Distribution")

                fig = px.pie(
                    distribution,
                    names="Class",
                    values="Count",
                    hole=0.6,
                    color="Class",
                    color_discrete_map={
                        "BENIGN": "#00c853",
                        "ATTACK": "#ff5252"
                    }
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with right:

                st.subheader("Traffic Classification")

                fig = px.bar(
                    distribution,
                    x="Class",
                    y="Count",
                    color="Class",
                    text="Count",
                    color_discrete_map={
                        "BENIGN": "#00c853",
                        "ATTACK": "#ff5252"
                    }
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.divider()

            overview_tab, attacks_tab, all_tab = st.tabs([
                "Overview",
                "Detected Attacks",
                "All Predictions"
            ])

            with overview_tab:

                st.subheader("Detection Summary")

                if attacks > 0:

                    attack_results = results[
                        results["Class"] == "ATTACK"
                    ]

                    highest_risk = attack_results[
                        "Probability"
                    ].max() * 100

                    avg_probability = attack_results[
                        "Probability"
                    ].mean() * 100

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Highest Attack Probability",
                        f"{highest_risk:.2f}%"
                    )

                    c2.metric(
                        "Average Attack Probability",
                        f"{avg_probability:.2f}%"
                    )

                    st.warning(
                        f"{attacks:,} suspicious network flows were detected.",
                        icon=None
                    )

                else:

                    st.success(
                        "No suspicious network flows were detected.",
                        icon=None
                    )

            with attacks_tab:

                st.subheader("Detected Network Attacks")

                if attacks > 0:

                    attack_results = results[
                        results["Class"] == "ATTACK"
                    ].sort_values(
                        "Probability",
                        ascending=False
                    )

                    st.metric(
                        "Total Detected Attacks",
                        f"{attacks:,}"
                    )

                    st.dataframe(
                        attack_results.head(100),
                        use_container_width=True,
                        height=450
                    )

                    st.caption(
                        "Showing the 100 highest-risk detected flows."
                    )

                else:

                    st.success(
                        "No attacks detected.",
                        icon=None
                    )

            with all_tab:

                st.subheader("All Prediction Results")

                filter_option = st.selectbox(
                    "Filter Results",
                    ["ALL", "ATTACK", "BENIGN"]
                )

                if filter_option == "ATTACK":

                    filtered_results = results[
                        results["Class"] == "ATTACK"
                    ]

                elif filter_option == "BENIGN":

                    filtered_results = results[
                        results["Class"] == "BENIGN"
                    ]

                else:

                    filtered_results = results

                st.write(
                    f"Showing {min(len(filtered_results), 100):,} "
                    f"of {len(filtered_results):,} records."
                )

                st.dataframe(
                    filtered_results.head(100),
                    use_container_width=True,
                    height=450
                )

            st.divider()

            csv = results.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                label="Download Full Prediction Results",
                data=csv,
                file_name="intrusion_detection_results.csv",
                mime="text/csv"
            )

    except Exception as e:

        st.error(
            f"Error processing CSV file: {e}",
            icon=None
        )

else:

    st.info(
        "Upload a network traffic CSV file to start analyzing.",
        icon=None
    )

    st.markdown("""
    ### How It Works

    1. Upload network traffic data.
    2. The trained ANN analyzes network flows.
    3. Each flow is classified as BENIGN or ATTACK.
    4. Explore the detection dashboard.
    5. Download the complete prediction results.
    """)