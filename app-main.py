import os

import openpyxl
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
from sklearn.preprocessing import StandardScaler

# 输入所有建模参数
vars = ["SCCA", "Mimecan"]

# 加载模型
mm = joblib.load('./logistic_regression.pkl')

# 用训练集计算正态化参数
train_df = pd.read_excel('./data_train.xlsx')
scaler = StandardScaler()
scaler.fit(train_df[['SCCA', 'Mimecan']])

# 初始化 session_state 中的 data
if 'data' not in st.session_state:
    st.session_state['data'] = pd.DataFrame(
        columns=[vars[0], vars[1], 'Prediction Label', 'Prediction Probability', 'Label'])

# 在主页面上显示数据
st.header('scc-Mimecan')

# 创建两列布局
left_column, col1, col2, col3, right_column = st.columns(5)

# 在左侧列中添加其他内容
left_column.write("")

# 在右侧列中显示图像
right_column.image('./logo.png', caption='', width=100)

# 创建一个侧边栏
st.sidebar.header('输入参数')

# Input bar 1
a = st.sidebar.number_input(vars[0], min_value=0.0, value=0.0)
b = st.sidebar.number_input(vars[1], min_value=0.0, value=0.0)

# If button is pressed
if st.sidebar.button("Submit"):
    # 用训练集参数正态化输入
    X_raw = pd.DataFrame([[a, b]], columns=[vars[0], vars[1]])
    X_scaled = scaler.transform(X_raw)
    X = pd.DataFrame(X_scaled, columns=[vars[0], vars[1]])

    # Get prediction
    pred_label = mm.predict(X)[0]
    pred_prob = mm.predict_proba(X)[0][1]

    explainer = shap.TreeExplainer(mm)
    shap_values = explainer.shap_values(X)
    shap_values = shap_values.reshape((1, -1))

    # Output prediction
    st.text(f"Prediction Label: {pred_label}")
    st.text(f"Prediction Probability: {round(pred_prob * 100, 2)}%")

    # 创建一个新的DataFrame来存储用户输入的数据
    new_data = pd.DataFrame([[a, b, pred_label, round(pred_prob * 100, 2), None]],
                            columns=st.session_state['data'].columns)

    # 将预测结果添加到新数据中
    st.session_state['data'] = pd.concat([st.session_state['data'], new_data], ignore_index=True)

# 上传文件按钮
uploaded_file = st.file_uploader("Upload an Excel file", type=["xlsx", "xls"])

if uploaded_file is not None:
    # 读取 Excel 文件
    df = pd.read_excel(uploaded_file)

    # 列名映射字典,左为Excel字段，右为模型参数名
    column_mapping = {
        vars[0]: vars[0],
        vars[1]: vars[1]
    }

    # 假设 'Label' 列在 Excel 文件中存在并且不参与计算
    label_column = 'label'

    # 进行列名映射
    df = df.rename(columns=column_mapping)

    # 检查是否所有必需的列都存在
    missing_cols = [col for col in [vars[0], vars[1]] if
                    col not in df.columns]

    if missing_cols:
        st.error(f"Missing columns in the uploaded file: {', '.join(missing_cols)}")
    else:
        # 提取特征列
        X_raw = df[['SCCA', 'Mimecan']].copy()
        # 用训练集参数正态化
        X_scaled = scaler.transform(X_raw)
        X = pd.DataFrame(X_scaled, columns=[vars[0], vars[1]])

        # 批量预测
        pred_labels = mm.predict(X)
        pred_probs = mm.predict_proba(X)[:, 1]

        # 逐行读取数据并进行预测
        for i, (_, row) in enumerate(df.iterrows()):
            # 获取标签列的值
            label = row[label_column] if label_column in row else None

            # 将结果添加到 session_state 的 data 中
            new_data = pd.DataFrame([[row[vars[0]], row[vars[1]],
                                      pred_labels[i], round(pred_probs[i] * 100, 2), label]],
                                    columns=st.session_state['data'].columns)
            st.session_state['data'] = pd.concat([st.session_state['data'], new_data], ignore_index=True)

# 显示更新后的 data
st.write(st.session_state['data'])

# Footer
st.write(
    "<p style='font-size: 12px;'>Disclaimer: This mini app is designed to provide general information and is not a substitute for professional medical advice or diagnosis. Always consult with a qualified healthcare professional if you have any concerns about your health.</p>",
    unsafe_allow_html=True)
st.markdown('<div style="font-size: 12px; text-align: right;">Powered by MyLab+ i-Research Consulting Team</div>',
            unsafe_allow_html=True)
