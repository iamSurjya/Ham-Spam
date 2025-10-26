'''
File Name   : ham_spam_preprocess.py
Description : This file ise used to pre-process the train and test data before it can be passed to the model.
'''

from ham_spam_utils import folder_path,shorthand_dict,spam_words_list,column_order
import pandas as pd
import os
import re
import spacy
nlp = spacy.load("en_core_web_sm") 

from symspellpy import SymSpell, Verbosity

# Initialize symspell
sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)

# Load the frequency dictionary (update path if needed)
dictionary_path = os.path.join(folder_path, 'utils', "frequency_dictionary_en_82_765.txt") # this file is downloaded from web
if not sym_spell.load_dictionary(dictionary_path, term_index=0, count_index=1):
    raise FileNotFoundError(f"Dictionary file not found at {dictionary_path}")

# make lowercase
def lower_case(df,column_name):
    df[column_name] = df[column_name].astype(str).str.lower()
    return df

# sms shorthand. that are safe to modify
def convert_safe_shorthand(text, shorthand_dict):
    if not isinstance(text, str):
        return text
    tokens = text.split()
    return ' '.join([shorthand_dict.get(word.lower(), word) for word in tokens])

# create a flag to indicate is thre was a spam key word in the text
def has_spam_signals(text):
    if not isinstance(text, str):
        return 0
    text = text.lower()
    return int(any(spam_word in text.split() for spam_word in spam_words_list))

# Only remove extra white spaces, keeping all symbols
def preserve_symbols_clean(text):
    if not isinstance(text, str):
        return text
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()  # only remove extra whitespace
    return text

# Fix common spelling mistakes based on dictionary
def has_spelling_mistakes(text):
    if not isinstance(text, str):
        return 0
    for word in text.split():
        if word.isalpha():
            suggestions = sym_spell.lookup(word, Verbosity.CLOSEST, max_edit_distance=2)
            if len(suggestions) == 0:
                return 1  # Flag as mistake
    return 0

# Update hyperlink to __url__ fixed token
def handle_urls(df, text_column='text'):
    # Add binary flag if URL is present
    df['has_url'] = df[text_column].apply(lambda x: bool(re.search(r"(https?:\/\/\S+|www\.\S+)", x)))
    # Replace URL with a token
    df[text_column] = df[text_column].apply(lambda x: re.sub(r"(https?:\/\/\S+|www\.\S+)", "__URL__", x))
    return df

# remove standard stopwords and apply lemmatization, but preserving __url__ type tokens
def remove_stopwords_and_lemmatize(text):
    if not isinstance(text, str):
        return text

    SPECIAL_TOKEN_PATTERN = r'__\w+__'
    
    # 1. Extract special tokens
    special_tokens = re.findall(SPECIAL_TOKEN_PATTERN, text)
    placeholder_map = {f"SPECIALTOKEN{i}": token for i, token in enumerate(special_tokens)}
    reverse_map = {v: k for k, v in placeholder_map.items()}

    # 2. Replace special tokens with placeholders
    for original, placeholder in reverse_map.items():
        text = text.replace(original, placeholder)

    # 3. Run spaCy processing
    doc = nlp(text)
    processed_tokens = []
    for token in doc:
        token_text = token.text
        if token_text in placeholder_map:
            # Restore special token directly
            processed_tokens.append(placeholder_map[token_text])
        elif not token.is_stop and not token.is_punct and token.lemma_ != "-PRON-":
            processed_tokens.append(token.lemma_.lower())

    return " ".join(processed_tokens)

# preprocess the raw text for modelling
def pre_process(data):
    # # 1. lower case all data
    data=lower_case(data,'text')

    # # 2. Handle URL's
    data = handle_urls(data, 'text')

    # # 2. Expands only safe shorthand 
    data['text_expanded'] = data['text'].apply(lambda x: convert_safe_shorthand(x, shorthand_dict))

    # # 3. Adds spam slang signal binary feature
    data['has_spam_slang'] = data['text'].apply(has_spam_signals) 

    # # 4. Strip for extra spaces
    data['text_clean'] = data['text_expanded'].apply(preserve_symbols_clean) 

    # # 5. add a flag to indicate if we have spelling mistakes, and how many
    data['has_spelling_mistakes'] = data['text_clean'].apply(has_spelling_mistakes)

    # # 6. Remove stopwords and lemmatization
    data['text_final'] = data['text_clean'].apply(remove_stopwords_and_lemmatize)

    data=data[column_order] # return data in specific order

     # data.to_csv(os.path.join(folder_path, 'data', "train_df.csv"))
    
    return data
    
   
