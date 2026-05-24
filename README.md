# 社区糖尿病风险评估系统

本项目是一个基于经典机器学习算法（KNN 与 决策树）的前后端分离智慧医疗初筛系统原型。

## 📂 项目结构说明

- `app.py`: 基于 Flask 搭建的轻量级后端 API。
- `dt_model.pkl` & `knn_model.pkl`: 在 Kaggle 训练并导出的算法模型。
- `scaler.bin`: 训练集特征标准化转换器。
- `index.html`: 基于 Vue 3 (CDN 模式) 开发的清爽前端交互界面。

## 🚀 运行指南

### 第一步：准备 Python 环境与依赖

打开终端，进入到当前项目根目录下，执行以下命令安装必要的后端依赖库：

```bash
pip install -r requirements.txt
