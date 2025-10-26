'''
File Name   : ham_spam_utils.py
Description : This is a utility module designed to store commonly used constants, directory paths, and configuration variables.
                It helps centralize frequently reused values and settings to ensure consistency and simplify maintenance across the project.
'''

# directory location
folder_path=r"/Users/rutujadoble/Documents/Suraj/ham-spam"

# dictionary for converting shorthand words in data
shorthand_dict = {
    'bt': 'but', 
    'bcoz': 'because', 
    'cuz': 'because', 
    'frm': 'from', 
    'wen': 'when', 
    'whr': 'where', 
    'wat': 'what', 
    'wud': 'would', 
    'shud': 'should', 
    'b4': 'before',
    'tmrw': 'tomorrow', 
    'xmas': 'christmas',
    'sec': 'second', 
    'mins': 'minutes', 
    'hrs': 'hours'
}

# lisy of commonly added spam keywords
spam_words_list=['u', 'ur', 'win', 'claim', 'cash', 'plz', 'txt', 'msg', 'pls'
                 'call', 'congrats', 'gr8', 'free', '2day', 'now', 'prize']

# column order for data
column_order=['text_final','has_url','has_spam_slang','has_spelling_mistakes','label']

# Model threshold that is used in both baseline and transformer based models
model_threshold = 0.60 




