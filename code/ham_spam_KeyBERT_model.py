'''
File Name   : ham_spam_KeyBERT_models.py
Description : This code implements a transformer-based approach to extract additional keywords from the text data and 
                retrains the TF-IDF model using the updated keyword set.
'''

from ham_spam_utils import folder_path,model_threshold
from ham_spam_data import read_train_data,read_test_data
from ham_spam_preprocess import pre_process

import os
from keybert import KeyBERT
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import pickle

def normalize_text(text):
    return text.lower().strip().replace(' ', '_')  # Match token format better

def generate_transformer_model():
    
    train_processed=pre_process(read_train_data()) # read and preprocess train data
    test_processed=pre_process(read_test_data()) # read and preprocess test data

    # # train
    X_train= train_processed.drop(['label'], axis=1)
    y_train=train_processed[['label']]
    # # test
    X_test=test_processed.drop(['label'], axis=1)
    y_test=test_processed[['label']]

    # Fit baseline TF-IDF and extract its vocabulary
    tfidf_temp = TfidfVectorizer(
        max_features=5000, # number of features
        ngram_range=(1, 2), # unigrams and bigrams
        lowercase=True, # since we already lowered our text in preprocessing
        token_pattern=r'\b\w+\b' # alphanumeric sequences
    )
    docs = X_train['text_final'].tolist() # convert into a list of text documents.
    tfidf_temp.fit(docs)

    # Store the base vocabulary
    baseline_vocab = set(tfidf_temp.get_feature_names_out())

    # Keywords by BERT
    kw_model = KeyBERT(model='all-MiniLM-L6-v2') # model name

    new_keywords = set()
    for doc in docs:
        keywords = kw_model.extract_keywords(doc, 
                                            top_n=10,  # top 10 most relevant keywords 
                                            stop_words='english',
                                            keyphrase_ngram_range=(1, 3), # Extract unigrams, bigrams, and trigrams # 1209/3699
                                            #use_mmr=True,
                                            #diversity=0.7 #884/3374
                                            ) 
        for word, score in keywords:
            word_clean = normalize_text(word)  # Clean the keyword (lowercase, strip, etc.)
            if word_clean not in baseline_vocab:
                new_keywords.add(word_clean)

    print(f"Found {len(new_keywords)} new keywords not in original vocab")

    # final vocab list
    final_vocab = baseline_vocab.union(new_keywords)
    print(f"Final vocabulary size: {len(final_vocab)}")

    # Convert into ordered list
    final_vocab_list = sorted(final_vocab)

    # # Define feature columns
    text_column = 'text_final'
    extra_features = ['has_url', 'has_spam_slang', 'has_spelling_mistakes'] 

    # use the updated keyword on TF-IDF model
    preprocessor = ColumnTransformer(
        transformers=[
            ('tfidf', TfidfVectorizer(
                vocabulary=final_vocab_list,    # updated vocab to old model
                lowercase=False,
                ngram_range=(1, 2),
                token_pattern=r'\b\w+\b'
            ), text_column),
            ('num', StandardScaler(), extra_features)
        ]
    )

    # Full pipeline with class_weight='balanced' : Logistic Regression
    BERTModel = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', max_iter=500))
    ])

    # Train
    BERTModel.fit(X_train, y_train)

    # Predict
    # y_pred = BERTModel.predict(X_test)

    y_proba = BERTModel.predict_proba(X_test)[:, 1]
    
    y_pred = (y_proba >= model_threshold).astype(int)

    # Evaluate
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("F1 Score (macro):", f1_score(y_test, y_pred, average='macro'))
    print("F1 Score (weighted):", f1_score(y_test, y_pred, average='weighted'))

    # save the KeyBERT model
    with open(os.path.join(folder_path, 'model', 'KeyBERT_model.pkl'), 'wb') as f:
        pickle.dump(BERTModel, f)
