# 📱 Arabic Sentiment Analysis: Saudi Telecom Customer Tweets

Classifying Saudi-dialect customer tweets about **stc, Mobily and Zain** as positive or negative, and comparing a simple **TF-IDF + Logistic Regression** model with a fine-tuned **AraBERT** model.

🌐 **Live app:** https://ibrahim-arabic-sentiment.streamlit.app/
🤗 **Model:** https://huggingface.co/IbrahimAlrudayan/arabert-telecom-sentiment

![App screenshot](images/app_screenshot.png)

---

## The problem
Telecom companies receive thousands of tweets every day. Reading them by hand is slow, so complaints get missed. This project builds a model that sorts tweets into complaints and praise automatically, and asks a practical question:

> **Is a large Transformer model worth its size and cost, compared to a simple model?**

## Data
**AraCust** (Almuqren & Cristea, 2021): 20,000 Saudi-dialect tweets about stc, Mobily and Zain, labeled Positive or Negative. Downloaded from [Kaggle](https://www.kaggle.com/datasets/alhanouf6051/aracust). The data is not included in this repo.

## Key findings from the data
1. **Half the dataset was duplicates.** After cleaning (removing mentions, URLs, diacritics, normalizing letters), 9,810 duplicates and 1,043 rows with conflicting labels were removed, leaving **9,147 unique tweets**.
2. **The real class balance was hidden.** Most duplicates were short thank-you tweets, so positive tweets dropped from **32% to 12%**. A model that always says "Negative" gets 88% accuracy, so I used **Macro-F1**.
3. **The company ranking flipped after cleaning.** Before cleaning, Mobily looked the most negative. After cleaning, Zain was the most negative (91%), then STC (82%) and Mobily (73%).
4. **Internet and coverage is the #1 complaint** (24% of negative tweets). Mobily's complaints are more about billing and customer service.

## Approach
| Step | Details |
|---|---|
| Cleaning | Custom Arabic cleaning: mentions, URLs, diacritics, repeated letters, letter normalization. **Negation words kept** (`ما`, `مو`, `لا`), because they flip the meaning |
| Split | 70 / 15 / 15 (train / validation / test), stratified, **the same split for both models** |
| Baseline | Always predict "Negative" |
| Model 1 | TF-IDF (character 2–5 grams) + Logistic Regression, `class_weight='balanced'`, tuned on validation |
| Model 2 | Fine-tuned `aubmindlab/bert-base-arabertv02-twitter`, 4 epochs, class-weighted loss, best epoch chosen by validation Macro-F1 |

## Results (test set, 1,373 tweets)
| | Baseline | TF-IDF + LR | **AraBERT** |
|---|---|---|---|
| **Macro-F1** | 0.47 | 0.87 | **0.93** |
| F1 Positive | 0.00 | 0.78 | **0.87** |
| F1 Negative | 0.94 | 0.97 | **0.98** |
| Errors | 164 | 76 | **43** |
| Model size | - | **1.2 MB** | 543 MB |
| Speed per tweet (CPU) | - | **< 2 ms** | ~50–250 ms |
| Training | - | **Seconds (CPU)** | 4.5 min (T4 GPU) |

### Where AraBERT wins: context and sarcasm
| Tweet | True | TF-IDF | AraBERT |
|---|---|---|---|
| `شكرا موبايلي بعد 11يوم وصلو لي الصيانه` (sarcastic "thanks") | Negative | ❌ 25% neg | ✅ 100% neg |
| `هات الي يجي منك ماعليك راضين 😂` (sarcasm) | Negative | ⚠️ 56% neg | ✅ 98% neg |
| `الخدمة زينة` ("the service is good") | Positive | ❌ 83% neg | ✅ 0% neg |
| `زين ما تردون علي` (Zain, the company) | Negative | ✅ 97% neg | ✅ 100% neg |

`زين` is both the company name (Zain) and the Saudi word for "good". TF-IDF learned that `زين` means a complaint, because Zain has the most complaints. AraBERT reads the context and tells them apart.

## Business impact
For a company receiving **10,000 tweets a day**:

![Business impact](images/business_impact.png)

- AraBERT **misses 48% fewer complaints** than TF-IDF (168 vs 321 a day).
- It flags 37% fewer praise tweets as complaints (145 vs 232).
- Labeling 10,000 tweets takes **under an hour on a CPU**, versus ~83 hours of manual reading (assuming 30 seconds per tweet).

**Recommendation: AraBERT.** It is 450× bigger, but at this volume the cost is small, and it is clearly better on sarcasm and context. TF-IDF remains a strong option (0.87 for 1 MB) for very high real-time volume or limited hardware.

## Error analysis
I read all 43 tweets AraBERT got wrong:

| Category | ~Count | Model or data? |
|---|---|---|
| Mixed sentiment (praise + complaint) | 10 | Both |
| Short slang and typos | 8 | Model |
| Neutral tweets forced into Positive/Negative | 7 | **Data** (no Neutral class) |
| Sarcasm | 6 | Model |
| Probably wrong labels | 5 | **Data** |
| Negated negative words (`ما فيه زحمة` = positive) | 3 | Model |
| One tweet about two companies | 3 | **Data** |
| Cleaning bug | 1 | Preprocessing |

**About a third of the errors come from the data, not the model.** Better labels (a Neutral class) would help more than a bigger model.

The analysis also uncovered a **preprocessing bug**: the mention regex `@\w+` also deleted Arabic words glued to a username (`@STC_KSAالافضل`), affecting 1.4% of tweets. The fix is `@[A-Za-z0-9_]+`. Since the impact is small, it is documented here and planned for the next version.

## Limitations and next steps
- **No Neutral class:** news, ads and questions are forced into Positive or Negative.
- **Small positive test set** (164 tweets, only 4 for Zain), so per-company scores for Zain are not reliable.
- **The data is a few years old.** New slang and new services (e.g. 5G) would need retraining.
- Next: add a Neutral class, fix the mention regex, collect more positive tweets, try early stopping.

## Repository structure
```
├── notebooks/
│   ├── 01_data_cleaning_eda_tfidf.ipynb   # Phases 1–5, 7–8: data, cleaning, EDA, TF-IDF, comparison, business value
│   └── 02_arabert.ipynb                   # Phase 6: AraBERT fine-tuning (GPU)
├── app/
│   ├── app.py                             # Streamlit app
│   ├── requirements.txt                   # Pinned versions
│   └── tfidf_model.joblib                 # TF-IDF model (AraBERT is loaded from Hugging Face)
└── images/
```

## Run the app locally
```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

## Tools
Python, pandas, scikit-learn, Hugging Face Transformers, PyTorch, Streamlit, Google Colab (T4 GPU)

## Data citation
Almuqren, L., & Cristea, A. (2021). AraCust: a Saudi Telecom Tweets corpus for sentiment analysis. *PeerJ Computer Science*, 7, e510.
