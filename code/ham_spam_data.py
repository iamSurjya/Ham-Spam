'''
File Name   : ham_spam_data.py
Description : This file use to read the data files and merge them together for preprocessing.
'''
from ham_spam_utils import folder_path
import pandas as pd
import os


def read_train_data():
    # train
    X_train=pd.read_csv(os.path.join(folder_path, 'data', "X_train.csv"))
    y_train=pd.read_csv(os.path.join(folder_path, 'data', "y_train.csv"))

    #merge x,y
    train_df = pd.concat([X_train, y_train], axis=1)

    return train_df

def read_test_data():
    # test
    X_test=pd.read_csv(os.path.join(folder_path, 'data', "X_test.csv"))
    y_test=pd.read_csv(os.path.join(folder_path, 'data', "y_test.csv"))

    # clean up
    X_test.drop(columns="Unnamed: 0",axis=1,inplace=True) # delete garbage column from dataframe
    y_test.drop(columns="Unnamed: 0",axis=1,inplace=True) # delete garbage column from dataframe

    #merge x,y
    test_df = pd.concat([X_test, y_test], axis=1)

    return test_df