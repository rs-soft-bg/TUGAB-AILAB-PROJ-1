# Machine Learning Benchmark for Breast Cancer Classification

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg">
  <img src="https://img.shields.io/badge/scikit--learn-ML-orange.svg">
  <img src="https://img.shields.io/badge/XGBoost-LightGBM-green.svg">
  <img src="https://img.shields.io/badge/Status-Stable-success.svg">
</p>

---

## Table of Contents

- [Introduction](#introduction)
- [Dataset Description](#dataset-description)
- [Evaluation Metrics](#evaluation-metrics)
- [Implemented Models](#implemented-models)
- [Outputs](#outputs)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Applications](#applications)
- [License](#license)

---

## Introduction

This project presents a comprehensive and reproducible benchmark of multiple supervised machine learning algorithms applied to a binary classification problem. The evaluation is performed on the Breast Cancer Wisconsin (Diagnostic) dataset using a unified experimental pipeline to ensure consistency and fairness across models.

The primary objectives of this benchmark are:

- To compare predictive performance across a diverse set of algorithms
- To analyze model generalization using cross-validation
- To evaluate computational efficiency in terms of training and inference time

---

## Dataset Description

The dataset is obtained from the UCI Machine Learning Repository and accessed via the scikit-learn library.

### Dataset Characteristics

- Total samples: 569
- Number of features: 30 numerical variables
- Target classes:
  - 0 — Malignant
  - 1 — Benign

### Data Splitting Strategy

- Training set: 80%
- Test set: 20%
- Stratified sampling to maintain class distribution
- Random seed fixed to 42 for reproducibility

### Preprocessing

Feature scaling is applied using StandardScaler where necessary.

Scaling is applied to:

- Distance-based models (e.g., KNN)
- Gradient-based models (e.g., Logistic Regression, SVM)

Tree-based models are trained on raw feature values as they are invariant to scaling.

---

## Evaluation Metrics

Each model is evaluated using a comprehensive set of performance metrics:

- Accuracy — the proportion of correctly classified samples
- F1 Score — the harmonic mean of precision and recall
- AUC-ROC — measures the ability of the model to distinguish between classes
- Precision — the ratio of true positives to predicted positives
- Recall — the ratio of true positives to actual positives
- Matthews Correlation Coefficient (MCC) — a balanced metric that considers all elements of the confusion matrix
- Cross-validation accuracy — 5-fold mean and standard deviation

### Computational Metrics

- Training time (measured in seconds)
- Inference time (measured in milliseconds)

---

## Implemented Models

### Logistic Regression

**Mechanism:**

Logistic Regression is a parametric linear classification model that estimates the probability of a binary outcome using the logistic (sigmoid) function. It models the relationship between the input features and the log-odds of the target variable. The parameters are estimated using maximum likelihood estimation, typically optimized via gradient descent or similar optimization techniques.

**Characteristics:**

- Convex optimization problem ensuring a unique global minimum
- Coefficients are interpretable and provide insight into feature importance
- Sensitive to feature scaling and multicollinearity

**Suitable for:**

- Linearly separable datasets
- Applications requiring interpretability
- Baseline model comparisons

---

### K-Nearest Neighbors (KNN)

**Mechanism:**

K-Nearest Neighbors is a non-parametric, instance-based learning algorithm. It does not build an explicit model during training; instead, it stores the training data and performs classification at inference time. A new sample is classified based on the majority label among its k nearest neighbors, determined by a distance metric such as Euclidean distance.

**Characteristics:**

- No training phase (lazy learning)
- High computational cost during inference
- Sensitive to feature scaling and dimensionality

**Suitable for:**

- Small datasets
- Non-linear decision boundaries
- Problems where local structure is important

---

### Support Vector Machine (RBF Kernel)

**Mechanism:**

Support Vector Machines aim to find the hyperplane that maximizes the margin between different classes. The use of the Radial Basis Function (RBF) kernel allows the model to map input data into a higher-dimensional feature space, enabling non-linear classification.

**Characteristics:**

- Effective in high-dimensional spaces
- Robust to overfitting due to margin maximization
- Requires careful tuning of hyperparameters such as C and gamma

**Suitable for:**

- Complex, non-linear classification tasks
- Medium-sized datasets
- High-dimensional feature spaces

---

### Decision Tree

**Mechanism:**

Decision Trees recursively split the dataset based on feature values to minimize impurity measures such as Gini index or entropy. The resulting structure is a tree where internal nodes represent decisions and leaf nodes represent class labels.

**Characteristics:**

- Highly interpretable and easy to visualize
- Capable of handling both numerical and categorical data
- Prone to overfitting without regularization

**Suitable for:**

- Explainable models
- Rule-based systems
- Exploratory data analysis

---

### Random Forest

**Mechanism:**

Random Forest is an ensemble learning method that builds multiple decision trees using bootstrap sampling and random feature selection. The final prediction is obtained by aggregating the outputs of individual trees, typically via majority voting.

**Characteristics:**

- Reduces variance compared to individual decision trees
- Robust to noise and overfitting
- Performs well on high-dimensional datasets

**Suitable for:**

- General-purpose classification tasks
- Noisy datasets
- Strong baseline models

---

### Gradient Boosting

**Mechanism:**

Gradient Boosting constructs an ensemble of weak learners sequentially, where each new model is trained to correct the errors of the previous ensemble. The optimization is performed using gradient descent in function space.

**Characteristics:**

- High predictive accuracy
- Flexible framework supporting different loss functions
- Sensitive to hyperparameter tuning

**Suitable for:**

- Structured/tabular datasets
- High-performance modeling tasks

---

### AdaBoost

**Mechanism:**

AdaBoost (Adaptive Boosting) iteratively trains weak learners by adjusting the weights of training samples. Misclassified samples receive higher weights, forcing subsequent models to focus on difficult cases.

**Characteristics:**

- Emphasizes hard-to-classify samples
- Simple and effective boosting algorithm
- Sensitive to noise and outliers

**Suitable for:**

- Clean datasets
- Improving weak learners

---

### XGBoost

**Mechanism:**

XGBoost is an optimized implementation of gradient boosting that incorporates regularization, second-order gradient information, and efficient tree construction. It is designed for both performance and scalability.

**Characteristics:**

- Highly efficient and scalable
- Built-in regularization reduces overfitting
- Handles missing values internally

**Suitable for:**

- Large-scale machine learning tasks
- Competitive modeling scenarios

---

### LightGBM

**Mechanism:**

LightGBM is a gradient boosting framework that uses histogram-based algorithms and leaf-wise tree growth. This approach significantly reduces training time and memory usage.

**Characteristics:**

- Faster than traditional gradient boosting implementations
- Efficient for large datasets
- May overfit smaller datasets

**Suitable for:**

- Large datasets
- High-dimensional feature spaces
- Performance-critical applications

---

### Gaussian Naive Bayes

**Mechanism:**

Gaussian Naive Bayes is a probabilistic classifier based on Bayes’ theorem. It assumes that features are conditionally independent given the class and follow a Gaussian distribution.

**Characteristics:**

- Extremely fast training and inference
- Strong independence assumption
- Performs well in high-dimensional spaces

**Suitable for:**

- Baseline comparisons
- Real-time systems
- High-dimensional datasets

---

## Outputs

### Console Output

- Formatted performance comparison table
- F1 score ranking visualization

### Generated Files

- `results.json` containing all computed metrics

### Visualizations

- Metric comparison charts
- Training vs inference time plots
- ROC curves
- Confusion matrices
- Cross-validation performance
- Radar chart for top-performing models

---

## Installation

```bash
pip install numpy pandas matplotlib scikit-learn xgboost lightgbm
```

---

## Usage

```bash
python ml_benchmark.py
```

---

## Project Structure

```
.
├── ml_benchmark.py
├── results.json
└── README.md
```

---

## Applications

- Comparative evaluation of machine learning algorithms
- Educational use in machine learning courses
- Model selection for tabular datasets
- Analysis of performance vs computational efficiency trade-offs

---

## License

This project is released under the MIT License.



---


