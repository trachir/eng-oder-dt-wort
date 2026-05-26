#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 27 15:47:50 2025

Hier wird die Decision-Tree-Methode auf die Menge von engl. und dt. 
Wörtern angewendet. Features = die in Buchstaben zerlegten Wörter.
Target = Sprache dt=1, engl= 0
Ergebnis-Statistik wird auf Kommandozeile ausgegeben.

@author: teschke
"""
import pandas as pd
data_clean = pd.read_csv("de_en_dataframe.csv")
# die Zeilenr in Spalte null beginnt in jeder Sprache neu, also muss eine
# durchgehende Nummerierung her =  orgidx.
# Die brauchen wir, um nach dem Encoding das Wort finden zu können 
data_clean.reset_index(inplace=True)
data_clean.drop('Unnamed: 0', axis=1, inplace=True)
data_clean = data_clean.rename(columns = {'index': "orgidx"})

data_label = data_clean[:]    # behalten um später nachschlagen zu können

# Importing LabelEncoder from Sklearn 
# library from preprocessing Module.
from sklearn.preprocessing import LabelEncoder

for i in list(data_label.columns)[1:-1]:  #  alle Spalten außer orgidx, sprache
    
    # Creating a instance of label Encoder.
    le = LabelEncoder()
    
    # Using .fit_transform function to fit label
    # encoder and return encoded label
    label = le.fit_transform(data_label[ i ])

    # replace column with label
    data_label[ i ]  = label

from sklearn.model_selection import train_test_split
#  ein Viertel der Zeilen zum Testen, shuffel=Zeilen zuerst durchmischen
X_train, X_test, y_train, y_test = train_test_split(data_label.drop(columns='sprache'), \
        data_label['sprache'], random_state=10, test_size=0.25, shuffle=True)

X_train_org = X_train[:]
X_train = X_train.drop(columns='orgidx')  

X_test_org = X_test[:]
X_test = X_test.drop(columns='orgidx')

print(X_train.shape)
print(X_test.shape)


# Alle benötigten Module importieren
from sklearn import tree
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, accuracy_score

# Schätzer (Algorithmus) festlegen
baum = tree.DecisionTreeClassifier(random_state=134)

# Parameter-Grid definieren

# hier sehr ausführlich mit 343 candidates, totalling 1715 fits
parameter = {
    'max_depth' : [2, 4, 6, 10, 20, 30, 40],   # war  [2, 4, 6, 10],
    'min_samples_split' : [3, 5, 10, 15, 20, 30, 40],
    'min_samples_leaf' : [3, 5, 10, 15, 20, 30, 40]
}

# parameter aus dem MVHS-Kurs mit 80 candidates, totalling 400 fits
# parameter = {
#     'max_depth' : [2, 4, 6, 10],
#     'min_samples_split' : [10, 15, 20, 30],
#     'min_samples_leaf' : [5, 10, 15, 20, 30]
# }


# Grid-Suche definieren
grid = GridSearchCV(estimator=baum, # Schätzer
                    param_grid=parameter, # Parameter-Grid
                    cv=5, # 5-fach Kreuzvalidierung
                    n_jobs=-1, # Parallelisierung
                    scoring="accuracy",# Gütemaß
                   verbose=1) 

# Grid-Suche ausführen
#%time baum_fit = grid.fit(X_train, y_train) # "%time " zur Zeitmessung
baum_fit = grid.fit(X_train, y_train) # 
cv_df = pd.DataFrame(baum_fit.cv_results_)
#cv_df.head()

baum_best = grid.best_estimator_
#
baum_vorhersage = baum_best.predict(X_test)
print("confusion_matrix:")
print(confusion_matrix(y_test, baum_vorhersage)) # wahre Werte Zeilen)
print("accuracy_score:", accuracy_score(y_test, baum_vorhersage))

import numpy as np
fp_indices = np.where((baum_vorhersage == 1) & (y_test == 0))[0]
fn_indices = np.where((baum_vorhersage == 0) & (y_test == 1))[0]
# print("False Positive Indices:", fp_indices)


false_positives = X_test.iloc[fp_indices]  # Use .iloc if X_test is a DataFrame
false_negatives = X_test.iloc[fn_indices]  # Use .iloc if X_test is a DataFrame
# print(false_positives)
# print(false_negatives)

for h, j in [("falsch_positiv.txt", fp_indices) , ("falsch_negativ.txt", fn_indices)]:
    false_orgidx = X_test_org.iloc[j , 0]
    f = open(h, "w")
    for i in false_orgidx:
        for k in data_clean.iloc[i][1:-1]:
            f.write(k)
        f.write("\n")
    f.close()
    
