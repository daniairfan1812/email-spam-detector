# 📧 Email / SMS Spam Detector

A machine learning project that classifies email/SMS messages as **Spam** or **Ham** (not spam) using TF-IDF vectorization and classical ML models, with an interactive Streamlit GUI for real-time predictions.

## 🎯 Overview

This project builds and compares multiple machine learning classifiers to detect spam messages, selects the best-performing model based on F1 score, and deploys it through a simple web interface where users can test any message in real time.

**Dataset:** [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) — 5,572 labeled SMS messages (ham/spam)

## ✨ Features

- Text preprocessing and exploratory data analysis (message length, word count distributions)
- TF-IDF vectorization for feature extraction
- Multiple classifiers trained and compared:
  - Naive Bayes
  - Logistic Regression
  - Linear SVM
  - Random Forest
  - Decision Tree
  - Gradient Boosting
  - KNN
- Hyperparameter tuning via `RandomizedSearchCV`
- Model evaluation using Accuracy, Precision, Recall, F1 Score, and ROC-AUC
- Best model automatically selected and saved with `pickle`
- Interactive **Streamlit GUI** for live spam detection with confidence score

## 📸 Demo

| Ham Detection | Spam Detection |
|---|---|
| ![Ham example](screenshots/demo_1.png) | ![Spam example](screenshots/demo_2.png) |

## 📊 Results

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Naive Bayes | 0.977 | 0.980 | 0.993 | 0.987 |
| Random Forest | 0.972 | 0.971 | 0.998 | 0.984 |
| Linear SVM | 0.972 | 0.984 | 0.983 | 0.984 |
| Logistic Regression | 0.972 | 0.986 | 0.982 | 0.984 |

*(Full comparison table with AUC and best hyperparameters available in the notebook.)*

## 🗂️ Project Structure

```
email-spam-detector/
├── app.py                      # Streamlit GUI application
├── email_spam_detection.ipynb  # Full training & analysis notebook
├── requirements.txt            # Python dependencies
├── spam_classifier.pkl         # Trained model (generated after running notebook)
├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer (generated after running notebook)
└── README.md
```

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/email-spam-detector.git
cd email-spam-detector
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook (optional — to retrain the model)
Open `email_spam_detection.ipynb` and run all cells. This will generate `spam_classifier.pkl` and `tfidf_vectorizer.pkl`.

### 4. Launch the GUI
```bash
streamlit run app.py
```
The app will open in your browser at `http://localhost:8501`.

## 🛠️ Tech Stack

- **Python**
- **scikit-learn** — model training & evaluation
- **pandas / numpy** — data handling
- **matplotlib / seaborn** — visualization
- **Streamlit** — web interface

## ⚠️ Limitations

- Trained on a 2016-era SMS spam dataset; may not generalize perfectly to modern spam patterns or email-specific formatting.
- Uses TF-IDF (bag-of-words), so it does not capture deeper context — only word/phrase-level patterns present in training data.
- Future improvement: expand `TfidfVectorizer` with `ngram_range=(1,2)` for phrase-level detection, or explore transformer-based models (e.g. BERT) for better generalization.

## 🔮 Future Improvements

- [ ] Expand training data with modern/diverse spam examples (email + SMS)
- [ ] Add n-gram features (`ngram_range=(1,2)`) to capture phrase-level patterns
- [ ] Experiment with transformer-based models (BERT/DistilBERT) for better generalization
- [ ] Deploy the app publicly (Streamlit Community Cloud)

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
