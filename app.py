from src.fuse import *

# settings
warnings.filterwarnings("ignore")
device = "cuda" if torch.cuda.is_available() else "cpu"
st.set_page_config(page_title="Faithfulness Evaluation")

# load config from yaml file
with open("configs/config.yaml", "r") as f:
    config = yaml.safe_load(f)

# set image and title
def get_image_base64(path):
    with open(path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

img_base64 = get_image_base64(config["static"]["header_image"])

st.markdown(
    f"""
    <div style="text-align: center;">
        <img src="data:image/jpeg;base64,{img_base64}" width="500" style="border-radius: 20px;"/>
        <h1 style="margin-top: 10px;">🧪 Faithfulness Evaluation</h1>
    </div>
    """,
    unsafe_allow_html=True
)

# about button
if "show_about" not in st.session_state:
    st.session_state.show_about = False

if st.button("About this app"):
    st.session_state.show_about = not st.session_state.show_about

if st.session_state.show_about:
    st.info("""
    This application is designed for hallucination detection. You can test on two different datasets 
    using either our custom models or baseline models. Detection in custom models is based on a combination of techniques including:

    - Prompt-based methods using the LLaMA model
    - Fact-based methods such as Named Entity Recognition (NER) precision and S-V-O triple precision.
    - Component-based methods including Natural Language Inference (NLI) and Topic Drift analysis

    These approaches provide a comprehensive framework for evaluating faithfulness.
    """)

dataset = st.selectbox("Select Dataset:", ["xsum", "cnn-dm"])
models = st.multiselect(
    "Select models to run:",
    ["Linear Model", "XGBoost", "BERTScore + ROUGE-L"],
    default=["Linear Model", "XGBoost", "BERTScore + ROUGE-L"]
)

# train models and evaluate
if st.button("🚀 Run"):

    with st.spinner("Running models..."):
        if dataset == "xsum":
            if "Linear Model" in models:
                st.subheader("🔹 Linear Model (XSum)")
                train_logistic(
                    model_save_path=config["models"]["logistic_model_dir"],
                    result_save_path=config["results"]["xsum_logistic"]
                )
                st.success("Linear Model ran successfully on XSum.")

            if "XGBoost" in models:
                st.subheader("🔹 XGBoost (XSum)")
                train_xgb(
                    model_save_path=config["models"]["xgb_model_dir"],
                    result_save_path=config["results"]["xsum_xgb"]
                )
                st.success("XGBoost ran successfully on XSum.")

            if "BERTScore + ROUGE-L" in models:
                st.subheader("🔹 Baselines: BERTScore and ROUGE-L (XSum)")
                evaluate_baselines(config["features"]["xsum_test"])

        elif dataset == "cnn-dm":
            if "Linear Model" in models:
                st.subheader("🔹 Linear Model (CNN-DM)")
                evaluate_pretrained_model(
                    model_path=config["models"]["logistic_model_dir"],
                    model_type='logistic',
                    result_save_path = config["results"]["cnn_logistic"]
                )
                evaluate_logistic_on_test(
                    calibrator_path=config["calibrators"]["logistic"],
                    scaler_path=config["scalers"]["logistic"],
                    result_save_path = config["results"]["cnn_logistic2"]
                )
                st.success("Linear Model ran successfully on CNN-DM.")

            if "XGBoost" in models:
                st.subheader("🔹 XGBoost (CNN-DM)")
                evaluate_pretrained_model(
                    model_path=config["models"]["xgb_model_dir"],
                    model_type='xgb',
                    result_save_path = config["results"]["cnn_xgb"]
                )
                evaluate_xgboost_on_test(
                    calibrator_path=config["calibrators"]["xgb"],
                    scaler_path=config["scalers"]["xgb"],
                    result_save_path = config["results"]["cnn_xgb2"]
                )
                st.success("XGBoost ran successfully on CNN-DM.")

            if "BERTScore + ROUGE-L" in models:
                st.subheader("🔹 Baselines: BERTScore and ROUGE-L (CNN-DM)")
                evaluate_baselines(config["features"]["cnn_test"])

    st.success("🎉 Run completed successfully.")
