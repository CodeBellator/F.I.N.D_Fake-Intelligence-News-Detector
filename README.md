# F.I.N.D - Fake Intelligence News Detector

## Overview
**F.I.N.D (Fake Intelligence News Detector)** is a Machine Learning-based system designed to classify news articles as **REAL** or **FAKE** using Natural Language Processing (NLP) techniques. The project demonstrates how to build a text classification pipeline from scratch, covering data preparation, preprocessing, vectorization, model training, and evaluation.

## Features
*   **Robust Text Preprocessing:** Implements tokenization, stop-word removal, and regex-based cleaning to sanitize text data.
*   **TF-IDF Vectorization:** Converts textual data into numerical features for machine learning models.
*   **Naive Bayes Classifier:** Utilizes the Multinomial Naive Bayes algorithm for efficient and accurate text classification.
*   **Live Prediction Simulation:** Includes a CLI-based demo to classify new, unseen headlines in real-time.
*   **Model Evaluation:** automated calculation of accuracy and confusion matrix metrics.

## Tech Stack
*   **Language:** Python
*   **Libraries:**
    *   `scikit-learn` (Machine Learning)
    *   `pandas` (Data Manipulation)
    *   `numpy` (Numerical Operations)
    *   `re` (Regular Expressions)

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/CodeBellator/F.I.N.D_Fake-Intelligence-News-Detector.git
    cd F.I.N.D_Fake-Intelligence-News-Detector
    ```

2.  Install the required dependencies:
    ```bash
    pip install pandas numpy scikit-learn
    ```

## Usage

Run the main script to train the model and see it in action:

```bash
python fake_news_detector.py
```

## How It Works
1.  **Dataset:** The system uses a curated dataset of labeled headlines (Real vs. Fake).
2.  **Training:** The model learns patterns in word usage (e.g., "official", "taxes" vs. "aliens", "conspiracy").
3.  **Prediction:** When given a new headline, the system processes it and predicts the probability of it being real or fake.

## Example Output
```text
Article: 'Aliens are taking over the white house!'
Predicted: FAKE

Article: 'City council announces new park opening.'
Predicted: REAL
```

## License
This project is open-source and available under the MIT License.
