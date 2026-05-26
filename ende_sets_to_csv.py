#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 24 22:28:12 2025
Es werden die Mengen der dt. und engl. Wörter in ein Dataframe aufbereitet:
    Stoppwörter weg
    Nach Worlänge gefiltert
    in Buchstaben zerlegt = Spalte 1-17 im DF
    letzte Spalte im DF ist die Sprache dt=1, engl=0
@author: teschke
"""
import pickle
import pandas as pd
from nltk.corpus import stopwords

# Dieser Download ist nur notwendig, falls Dateien nicht vorhanden
#import nltk
#nltk.download('stopwords')
#nltk.download('punkt_tab')

de_stop_words = set(stopwords.words("german"))
en_stop_words = set(stopwords.words("english"))

def auslesen(dateiname): # XXX with
    dateiname = dateiname + ".pickle"
    pickdat = open(dateiname, "rb")
    out = pickle.load(pickdat)
    pickdat.close()
    return out

dt_set = auslesen("dt_woerter_set")
en_set = auslesen("en_woerter_set")

col_dic = {}    # mit diesem Dict werden die Spaltenüberschr. erzeugt
for a in range(17):
    col_dic[a] = "bu_" + str(a)

df = pd.DataFrame() # das eigentliche Ergebnis. Wird später aufgefüllt

print("Anzahl der Wörter deutsch, englisch:" )

for i in [dt_set, 1], [en_set, 0]:
    # Stoppwörter löschen, Differenzenmengen bilden
    woerter_set =  i[0].difference(de_stop_words) 

# Nach Länge der Wörter filtern
    woerter_set = [ x for x in woerter_set if 5 <= len(x) <= 17 ]

# die Strings links mit Leerstellen auffüllen, damit alle gleich lang
    woerter_set = [ f"{x:<17}" for x in woerter_set ]

# Dataframes erzeugen, Spalte "sprache" ergänzen, in den anderen Spalten
# den Index durch Namen ersetzen
    df_temp = pd.DataFrame(list(x) for x in woerter_set)
    df_temp["sprache"] =  i[1] 
    df_temp = df_temp.rename(columns = col_dic) 
    df = pd.concat([df,df_temp]) 
    print(len(df_temp))

# in csv_Datei speichern
df.to_csv("de_en_dataframe.csv")
