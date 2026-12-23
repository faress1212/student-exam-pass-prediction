# Student Exam Pass Prediction

A small classification project I did while learning: predict whether a student passes or fails based on study hours and a previous exam score.

## What I did

- Cleaned the data (duplicates and missing values).
- Treated outliers with IQR, but only on the feature columns, never on the target. Removing outliers from the target would change what I am trying to predict.
- Explored the data first: how pass/fail is distributed and how it relates to study hours.
- Trained and compared several classification models with scikit-learn.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## What I learned

This was one of the projects where I understood that preprocessing decisions matter. The IQR step especially taught me to think about which columns should be touched and which should be left alone.
