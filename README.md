# Machine Learning Portfolio — Five End-to-End Projects

A collection of five machine learning projects covering regression, classification, time series forecasting, NLP, and computer vision — each demonstrating a complete pipeline from raw data to evaluated model.

---

## 1. Regression Analysis: California Housing

**Objective:** Predict median house values using the California housing dataset.

**Methodology:**
- 13 input features with engineered geographic distance features to major cities to capture job market proximity
- Compared linear baselines against gradient boosting methods

**Results:**
- XGBoost achieved R² of 0.819 and RMSE of ~$30,980
- Feature engineering had more impact on performance than model choice alone

---

## 2. Classification: Fetal Health

**Objective:** Classify fetal health status (normal / suspect / pathological) from cardiotocography data.

**Methodology:**
- Addressed severe class imbalance using SMOTE applied strictly within training folds to keep the test set representative
- Five-fold cross-validation for robust evaluation

**Results:**
- Gradient boosting achieved F1 score of 0.968 and ROC AUC of 0.995
- Performance remained stable across all five folds

---

## 3. Time Series Forecasting: Stock Prices

**Objective:** Forecast Google stock prices using LSTM neural networks.

**Methodology:**
- 10-day sliding window as model input
- Incorporated technical indicators: Simple Moving Averages (SMA 10, SMA 20)

**Results:**
- Adding SMA 10 + SMA 20 features improved PyTorch LSTM performance by ~15% over baseline

---

## 4. NLP: Airline Sentiment Analysis

**Objective:** Analyze airline tweet sentiment, discover complaint topics, and forecast sentiment trends.

**Methodology:**
- Three-layer pipeline: RoBERTa for sentiment classification → LDA/BERTopic for topic modeling → Bidirectional LSTM for sentiment forecasting

**Results:**
- RoBERTa reached 82% accuracy, significantly outperforming the lexicon-based baseline
- Flight delays identified as the primary driver of negative sentiment

---

## 5. Image Classification: CIFAR-10

**Objective:** Classify 32×32 pixel images into 10 categories using a custom CNN.

**Methodology:**
- Three-block CNN architecture with batch normalization, dropout, and real-time data augmentation to prevent overfitting

**Results:**
- 88% accuracy with 2.1M parameters — more efficient than larger architectures like ResNet50
- Vehicles were easiest to classify; cats and dogs were hardest due to shared visual features

---

## Tech Stack

`Python` `NumPy` `Pandas` `Scikit-Learn` `XGBoost` `PyTorch` `TensorFlow` `HuggingFace Transformers` `NLTK` `Matplotlib` `Seaborn`
