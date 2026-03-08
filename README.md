# 🎵 Music Genre Classification using Audio Features

## Overview

This project implements a **Music Genre Classification system** using classical machine learning techniques.

Audio files are analyzed to extract meaningful acoustic features, which are then used to train machine learning models capable of predicting the **genre of a song**.

The project focuses on **audio signal processing, feature engineering, and multi-class classification** using ensemble learning models.

---

## Dataset

Dataset used: **GTZAN Genre Collection**

The dataset contains:

- **1000 audio files**
- **10 music genres**
- Each audio file is **30 seconds long**

### Genres Included

- Blues  
- Classical  
- Country  
- Disco  
- HipHop  
- Jazz  
- Metal  
- Pop  
- Reggae  
- Rock  

One corrupted file was removed, resulting in **999 usable audio samples**.

---

## Feature Extraction

Audio features were extracted using **Librosa** to convert each audio file into a numerical feature vector.

### 1. MFCC (Mel Frequency Cepstral Coefficients)

MFCCs capture the **spectral characteristics of audio signals**.

Extracted:

- 20 MFCC coefficients
- Mean and standard deviation of each coefficient

**Total features:** 40

---

### 2. Delta MFCC

Delta MFCC captures **temporal changes in MFCC features**, helping the model learn dynamic patterns such as rhythm and transitions.

Extracted:

- First-order Delta MFCC
- Second-order Delta MFCC

**Total features:** 80

---

### 3. Chroma Features

Chroma features represent **pitch class information** and describe the harmonic structure of music.

Extracted:

- Mean
- Standard deviation

**Total features:** 24

---

### 4. Spectral Centroid

Indicates the **brightness of a sound** and the center of mass of the frequency spectrum.

Extracted:

- Mean
- Standard deviation

**Total features:** 2

---

### 5. RMS Energy

Represents the **loudness or energy** of the audio signal.

Extracted:

- Mean
- Standard deviation

**Total features:** 2

---

### 6. Spectral Rolloff

Measures the **frequency below which most of the spectral energy is concentrated**.

Extracted:

- Mean
- Standard deviation

**Total features:** 2

---

## Final Feature Vector

Total features extracted per audio file:

**150 features**

Final dataset shape:
999 samples × 150 features


---

## Data Preprocessing

### Train–Test Split

The dataset was divided using an **80–20 train-test split** with **stratified sampling** to maintain balanced genre distribution.

### Feature Scaling

Feature scaling was applied using **StandardScaler**.

Important steps:

- The scaler was **fit only on training data**
- The same scaler was **applied to the test set**

This prevents **data leakage** during model evaluation.

---

## Machine Learning Models

Two ensemble learning models were trained.

### Random Forest

Random Forest builds multiple decision trees and combines their predictions.

Advantages:

- Handles high-dimensional feature spaces
- Robust to noise
- Reduces overfitting using bagging

---

### XGBoost

XGBoost (Extreme Gradient Boosting) is an optimized gradient boosting algorithm known for strong performance on structured datasets.

Advantages:

- Efficient boosting implementation
- Built-in regularization
- High predictive performance

---

## Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

## Results

| Model | Training Accuracy | Test Accuracy | F1 Score |
|------|------------------|--------------|---------|
| Random Forest | 0.976 | 0.71 | 0.70 |
| XGBoost | 0.998 | **0.745** | **0.741** |

The **XGBoost model achieved the best performance** on the dataset.

---

## Observations

Key observations from the project:

- **Delta MFCC features improved performance** by capturing temporal variations.
- Ensemble models perform well on engineered audio features.
- Some genres are difficult to classify due to **similar acoustic patterns**.
- Tree-based models like **Random Forest and XGBoost** work effectively on tabular audio features.

---

## Technologies Used

### Programming Language

- Python

### Libraries

- Librosa
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn

---

## Project Structure
music-genre-classification/

data/
genres_original/

notebooks/
01_exploration.ipynb
02_feature_extraction.ipynb
03_model_training.ipynb

src/
train.py
evaluate.py


README.md
requirement.txt


---

## Future Improvements

Potential improvements for this project:

- Train **CNN models on spectrogram images**
- Use **Mel-spectrogram based deep learning models**
- Perform **hyperparameter tuning for XGBoost**
- Apply **audio data augmentation techniques**

---

## Conclusion

This project demonstrates a **complete machine learning pipeline for music genre classification**, including audio feature extraction, preprocessing, model training, and evaluation.

The best model achieved **74.5% test accuracy**, showing that classical machine learning methods can effectively classify music genres using engineered audio features.