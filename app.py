import streamlit as st
import pandas as pd
import pickle
import xgboost as xgb

# 1. 网页标题和声明
st.set_page_config(page_title="Sepsis Risk Calculator", page_icon="🏥")
st.title("🏥 Normolactatemic Sepsis Mortality Risk Model")
st.markdown("""
**Description:** This tool predicts 28-day all-cause mortality in sepsis patients with normal lactate levels.
**Reference:** Developed using MIMIC-IV and validated on eICU-CRD.
***Disclaimer:** This tool is for **Research Use Only (RUO)** and validation purposes. It is not intended for clinical diagnosis.*
""")

# 2. 加载模型
@st.cache_resource
def load_model():
    with open('xgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# 3. 侧边栏输入 (根据你的 PDF 变量名配置)
st.sidebar.header("Patient Data Input")

def user_input_features():
    # 按照你的 PDF (bar_xgb.pdf) 中的变量名设置输入
    # 范围是根据常规医学常识设定的，你可以微调
    age = st.sidebar.number_input('Age (years)', 18, 100, 65)
    bun = st.sidebar.number_input('BUN (mg/dL)', 0.0, 200.0, 20.0)
    rr = st.sidebar.number_input('RR (breaths/min)', 0, 60, 20)
    glu = st.sidebar.number_input('Glu (mg/dL)', 0.0, 500.0, 100.0)
    weight = st.sidebar.number_input('Weight (kg)', 30.0, 200.0, 70.0)
    
    imv_option = st.sidebar.selectbox('IMV (Invasive Mech. Vent.)', ['No', 'Yes'])
    imv = 1 if imv_option == 'Yes' else 0
    
    hb = st.sidebar.number_input('Hb (g/dL)', 0.0, 20.0, 12.0)
    hr = st.sidebar.number_input('HR (bpm)', 20, 300, 80)
    spo2 = st.sidebar.number_input('SpO2 (%)', 50.0, 100.0, 98.0)

    # ！！！关键：这里的字典 Key 必须和你的模型特征名严格一致（区分大小写）！！！
    # 你的 PDF 显示特征名为：Age, BUN, RR, Glu, Weight, IMV, Hb, HR, SpO2
    data = {
        'Age': age,
        'BUN': bun,
        'RR': rr,
        'Glu': glu,
        'Weight': weight,
        'IMV': imv,
        'Hb': hb,
        'HR': hr,
        'SpO2': spo2
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# 4. 显示输入的数据
st.subheader('Input Parameters')
st.write(input_df)

# 5. 点击预测
if st.button('Predict Mortality Risk'):
    try:
        # 预测概率
        prediction_prob = model.predict_proba(input_df)[:, 1][0]
        
        st.subheader('Prediction Result')
        st.metric(label="28-Day Mortality Probability", value=f"{prediction_prob:.1%}")
        
        # 简单的进度条可视化
        st.progress(float(prediction_prob))
        
        # 风险解释 (假设 Cut-off 为 0.3，请根据你论文中的 Youden Index 修改)
        cutoff = 0.30
        if prediction_prob > cutoff:
            st.error(f'High Risk Group (Probability > {cutoff})')
        else:
            st.success(f'Low Risk Group (Probability ≤ {cutoff})')

    except Exception as e:
        st.error(f"Prediction Error: {e}")
        st.write("Please verify that the feature names in the code match your model exactly.")