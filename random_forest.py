#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 16 20:01:03 2025
Hier wird das de-en-DataFrame durch einen (!) DecisionTree gejagt. Das habe ich 
mehrmals mit versch. Parametern  ausprobiert, siehe einkommentierte
Blöcke. Dort auch die Resultate. 
#vokalabbau = u'[aeiouäüöAEIOUÄÜÖy]+'
@author: teschke
"""

import pandas as pd


data_clean = pd.read_csv("de_en_dataframe.csv")
# Die Zeilennr werden in Spalte null mit übernommen aus csv.
# Die brauchen wir, um nach dem Encoding das Wort finden zu können  = orgidx
data_clean.reset_index(inplace=True)
data_clean.drop('Unnamed: 0', axis=1, inplace=True)
data_clean = data_clean.rename(columns = {'index': "orgidx"})

# Importing LabelEncoder from Sklearn 
# library from preprocessing Module.
from sklearn.preprocessing import LabelEncoder

data_label = data_clean[:]

for i in list(data_label.columns)[1:-1]: #  Spalten 0: orgidx, -1: sprache
    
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

print("X_train.shape:", X_train.shape)
print("X_test.shape:", X_test.shape)

from sklearn import tree
# Hier 6 verschiedene DecisionTrees
# Vorlage vom Skript der MVHS
# baum = tree.DecisionTreeClassifier(min_samples_leaf=10, # default: 1
#                                    min_samples_split=15, # default: 2 
#                                    max_depth=20, 
#                                    criterion="gini",  # = default
#                                    random_state=134)
# ergab folgende confusion-matrix bei Depth: 20, Leaves: 5049
# array([[24148,  3427],
#        [ 2812, 70933]])   acc-score:0.9384228187919463

# 4 Test mit andere max_depth-Werten
#baum = tree.DecisionTreeClassifier(random_state=134)   #n_jobs=
# ergab: Depth: 41, Leaves: 18839, conf-matrix:  
#    array([[24055,  3520],
#           [ 3538, 70207]])  acc-score:0.9303395183576787

#baum = tree.DecisionTreeClassifier(random_state=134, max_depth=30)   #n_jobs=
# ergab: Depth: 30, Leaves: 18232, conf-matrix:  
#  array([[24069,  3506],
#         [ 3459, 70286]]) acc-score: 0.9312574022897749

#baum = tree.DecisionTreeClassifier(random_state=134, max_depth=15)   #n_jobs=
# ergab: Depth: 15, Leaves: 2622, conf-matrix:  
#  array([[23406,  4169],
#         [ 2832, 70913]])   acc-score:0.9309020923805764

baum = tree.DecisionTreeClassifier(random_state=134, max_depth=10)   #n_jobs=
# ergab: Depth: 10, Leaves: 340, conf-matrix:  
#   array([[21827,  5748],
#          [ 4863, 68882]])   acc-score: 0.8952724042637189

# Vorlage mit max_depth unbegrenzt
#baum = tree.DecisionTreeClassifier(min_samples_leaf=10, # default: 1
                                   #  min_samples_split=15, # default: 2 
                                   #  #max_depth=20, 
                                   #  criterion="gini",  # = default
                                   # random_state=134)
# ergab folgende confusion-matrix bei Depth: 33, Leaves: 6935
#  array([[24339,  3236],
#         [ 2853, 70892]])  acc-score: 0.9399032767469404


baum_fit = baum.fit(X=X_train, y=y_train)

import matplotlib.pyplot as plt

plt.figure(figsize=[15, 13])# Default [6.4, 4.8]
_ = tree.plot_tree(baum_fit, filled=True, feature_names=X_train.columns, max_depth=3)
 #  mehr als drei max_depth nicht lesbar
# Ausgabe des Baums in Grafik-Datei. In der bash: dot -Tsvg tree.dot -o tree.svg
# Es muss das svg-Format sein, bmp geht nicht, weil Datei zu groß
tree.export_graphviz(baum, max_depth=15, out_file="tree.dot")

# Statistik zum Baum
print("Depth:", baum.get_depth())
print("Leaves:", baum.get_n_leaves())

baum_predic = baum.predict(X_test)
#print("baum_predict:", baum_predic)

from sklearn.metrics import mean_absolute_error, mean_squared_error
print("MAE:", mean_absolute_error(y_test, baum_predic)) # MAE
print("MSE:", mean_squared_error(y_test, baum_predic)) # MSE

from sklearn.metrics import accuracy_score, confusion_matrix
confusion_matrix(y_test, baum_predic)# wahre Werte Zeilen
print("Accuracy_score", accuracy_score(y_test, baum_predic))











