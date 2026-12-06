#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 11 16:13:22 2026

@author: jeffreyfang
"""
### Import Packages
#Basic Packages
import numpy as np
import pandas as pd

#tensorflow related packages
import tensorflow as tf
#from tensorflow.keras.preprocessing.text import Tokenizer
#from tensorflow.keras.preprocessing.sequence import pad_sequences
#from tensorflow.keras.layers import Embedding

#Vectorizers
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

#Cross validation and evalutaion
from sklearn.pipeline import Pipeline
from sklearn import metrics
from sklearn.model_selection import cross_validate
from sklearn.model_selection import cross_val_score

#scikitlearn models
from sklearn.linear_model import SGDClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier

#ntlk packages and tokenizers
import nltk
nltk.download('punkt_tab')
nltk.download('stopwords')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

#Zeugma packages
from zeugma.embeddings import EmbeddingTransformer

from datetime import datetime
print(datetime.now())

#gensim packages
from gensim.models import Word2Vec


### Import Data

import pandas as pd

def load_patient_data(file_path):
    # List to store the parsed rows
    parsed_data = []
    
    # Variable to keep track of the current patient being processed
    current_patient_id = None
    
    # Open and read the file
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            # Strip leading/trailing whitespace and newlines
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
            
            # Check if the line is a patient ID marker
            if line.startswith('###'):
                # Extract the ID by removing the '###'
                current_patient_id = line[3:]
            else:
                # Split the line into label and text at the first tab character
                parts = line.split('\t', 1)
                
                # Ensure the line was split correctly into exactly two parts
                if len(parts) == 2:
                    label = parts[0]
                    sentence_text = parts[1]
                    
                    # Append the row to our list
                    parsed_data.append({
                        'patient_id': current_patient_id,
                        'label': label,
                        'sentence': sentence_text
                    })
                else:
                    # Optional: Print a warning if a line doesn't match the expected format
                    print(f"Skipping malformed line for patient {current_patient_id}: {line}")
                    
    # Convert the list of dictionaries into a pandas DataFrame
    df = pd.DataFrame(parsed_data)
    return df

df_test = load_patient_data('/Users/jeffreyfang/Desktop/ASMHI/Natural Language Processing/Assessment/Dataset/test.txt')

df_train = load_patient_data('/Users/jeffreyfang/Desktop/ASMHI/Natural Language Processing/Assessment/Dataset/train.txt')

df_dev = load_patient_data('/Users/jeffreyfang/Desktop/ASMHI/Natural Language Processing/Assessment/Dataset/dev.txt')

df_train['previous_label'] = df_train.groupby('patient_id')['label'].shift(1)

df_test['previous_label'] = df_test.groupby('patient_id')['label'].shift(1)

df_dev['previous_label'] = df_dev.groupby('patient_id')['label'].shift(1)