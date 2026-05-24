from flask import Flask, request, jsonify
from flask_cors import CORS  # 解决前端跨域问题
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 1. 载入在Kaggle训练好的成果
knn_model = joblib.load('knn_model.pkl')
dt_model = joblib.load('dt_model.pkl')
scaler = joblib.load('scaler.bin')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        # 接收前端传过来的 8 项原始体检指标
        features = [
            data['pregnancies'],
            data['glucose'],
            data['bloodPressure'],
            data['skinThickness'],
            data['insulin'],
            data['bmi'],
            data['pedigree'],
            data['age'],
        ]

        # 转换为二维数组并进行【完全一样】的标准化
        features_array = np.array([features])
        features_scaled = scaler.transform(features_array)

        # 根据前端的选择，使用不同的模型预测
        model_type = data.get('modelType', 'dt')  # 默认决策树
        if model_type == 'knn':
            prediction = knn_model.predict(features_scaled)
            # 获取概率
            probability = knn_model.predict_proba(features_scaled)[0][1]
        else:
            prediction = dt_model.predict(features_scaled)
            probability = dt_model.predict_proba(features_scaled)[0][1]

        # 返回 JSON 结果
        return jsonify(
            {
                'status': 'success',
                'isDiabetes': int(prediction[0]),  # 1表示有风险，0表示健康
                'probability': float(probability),  # 患病概率
            }
        )

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400


if __name__ == '__main__':
    # 启动在本地 5000 端口
    app.run(host='127.0.0.1', port=5000, debug=True)