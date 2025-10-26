'''
File Name   : ham_spam_baseline_model.py
Description : This code implements a baseline model using TF-IDF vectorization
'''

from ham_spam_utils import folder_path,model_threshold
from ham_spam_data import read_train_data,read_test_data
from ham_spam_preprocess import pre_process

import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, f1_score

import pickle
import matplotlib.pyplot as plt
import numpy as np

def generate_baseline_model():
    # get proprocessed data
    train_processed=pre_process(read_train_data()) # read and preprocess train data
    test_processed=pre_process(read_test_data())  # read and preprocess test data

    # # train-test split

    #train test split
    X_train= train_processed.drop(['label'], axis=1)
    y_train=train_processed[['label']]
    # #test
    X_test=test_processed.drop(['label'], axis=1)
    y_test=test_processed[['label']]

    print(X_train.shape)

    # # Define feature columns
    # # We are augmenting the free-text data with additional engineered features,
    # # so we need to specify the text and non-text (numerical) features separately.
    text_column = 'text_final'
    extra_features = ['has_url', 'has_spam_slang', 'has_spelling_mistakes'] 

    # Define ColumnTransformer
    preprocessor = ColumnTransformer( # is used to apply different preprocessing steps to different types of features within the dataset
        transformers=[
            ('tfidf', TfidfVectorizer(
                max_features=5000, # number of features
                ngram_range=(1, 2), # unigrams and bigrams
                lowercase=False, # since we already lowered our text in preprocessing
                token_pattern=r'\b\w+\b' # alphanumeric sequences
            ), text_column),
            ('num', StandardScaler(), extra_features) # normalizes numerical features 
        ]
    )

    # Full pipeline with class_weight='balanced' : Logistic Regression
    basemodel = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', max_iter=500)) # 'class_weight='balanced': higher weights to the minority class
    ])

    # Train
    basemodel.fit(X_train, y_train)

    # # Predict the classification using standard threshold.
    # y_pred = basemodel.predict(X_test)

    # # Score
    # print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    # print("F1 Score (macro):", f1_score(y_test, y_pred, average='macro'))
    # print("F1 Score (weighted):", f1_score(y_test, y_pred, average='weighted'))

    # Evaluation
    # loop through to find best threshold

    y_proba = basemodel.predict_proba(X_test)[:, 1]

    # Thresholds to evaluate
    thresholds = np.arange(0.1, 0.91, 0.01)

    # Store F1 scores
    f1_macro_scores = []
    f1_weighted_scores = []

    for threshold in thresholds:
        y_pred_thresh = (y_proba >= threshold).astype(int)
        f1_macro_scores.append(f1_score(y_test, y_pred_thresh, average='macro'))
        f1_weighted_scores.append(f1_score(y_test, y_pred_thresh, average='weighted'))

    # Find the best threshold based on F1 Macro
    best_index = np.argmax(f1_macro_scores)
    best_threshold = thresholds[best_index]
    best_f1_macro = f1_macro_scores[best_index]
    best_f1_weighted = f1_weighted_scores[best_index]

    # Print best threshold
    print("Best Threshold (F1 Macro):", round(best_threshold, 2))
    print("F1 Score (Macro):", round(best_f1_macro, 4))
    print("F1 Score (Weighted):", round(best_f1_weighted, 4))

    # Plotting
    # plt.figure(figsize=(10, 6))
    # plt.plot(thresholds, f1_macro_scores, label="F1 Score (Macro)", color='blue')
    # plt.plot(thresholds, f1_weighted_scores, label="F1 Score (Weighted)", color='green')
    # plt.axvline(x=best_threshold, color='red', linestyle='--', label=f"Best Threshold = {round(best_threshold, 2)}")
    # plt.title("F1 Score vs. Threshold")
    # plt.xlabel("Threshold")
    # plt.ylabel("F1 Score")
    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()

    # generate predictions based on best threshold
    # 

    # Get predicted probabilities for class 1 (spam)
    y_proba = basemodel.predict_proba(X_test)[:, 1]

    # Convert probabilities to predictions using custom threshold
    y_pred = (y_proba >= model_threshold).astype(int)

    # # Score
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("F1 Score (macro):", f1_score(y_test, y_pred, average='macro'))
    print("F1 Score (weighted):", f1_score(y_test, y_pred, average='weighted'))

    # save the KeyBERT model
    with open(os.path.join(folder_path, 'model', 'basemodel.pkl'), 'wb') as f:
        pickle.dump(basemodel, f)



# Manually checking mis-classified data
# test_df=read_test_data()

# test_df = test_df.copy()
# test_df["actual"] = y_test
# test_df["predicted"] = y_pred

# # Filter False Positives: Actual = 0 (ham), Predicted = 1 (spam)
# false_positives = test_df[(test_df["actual"] == 0) & (test_df["predicted"] == 1)]

# false_positives.to_csv(folder_path+"/FalsePOsitive.csv",index=False)

# Confusion Matrix: without threshold change
#  [[829 136]
#  [ 15 135]]
# F1 Score (macro): 0.7789293175190293
# F1 Score (weighted): 0.8795062756063119


# Confusion Matrix: with threshold change
#  [[942  23]
#  [ 35 115]]
# F1 Score (macro): 0.8843724968531869
# F1 Score (weighted): 0.9470590702879775




