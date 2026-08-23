import math
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA, KernelPCA
from sklearn.metrics import euclidean_distances
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from torch import nn

#preprocessing - inizializzazione df
df=pd.read_csv('dataset.csv')
df=df.sample(frac=1,random_state=42).reset_index(drop=True)
#df[('eta'>30),'eta']=np.nan #rimuovere dal df chi ha piu di 30 anni
df.drop_duplicates(inplace=True)
df=df.reset_index(drop=True)
df['altezza']=df['altezza'].fillna(df['altezza'].mean())
df['peso']=df['peso'].fillna(df['peso'].mean())
df['bmi']=df['bmi'].fillna((df['peso']/((df['altezza'])**2)))
#df['bmi']=df['bmi'].mean()
#df.dropna(axis=0, inplace=True)
#df = df.reset_index(drop=True) # NaN: opzione A - rimozione

categorical = [c for c in df.columns if df[c].dtype == "object"]
for c in categorical:
    df[c] = LabelEncoder().fit_transform(df[c])

#preprocessing - rimozione outliers
features = df.drop(columns="obeso").columns
indici=[] #indici outliers
for col in features: #xtrain.shape[1]=num features
    q1=np.percentile(df[col],25)
    q3=np.percentile(df[col],75)
    iqr=q3-q1
    low=q1-iqr*1.5
    up=q3+iqr*1.5
    indice = df[(df[col] < low) | (df[col] > up)].index #identifica indice
    indici.extend(indice)#aggiunge indice a array di indici
rows=Counter(indici) #quante volte una riga e' risultata un out
outliers=[i for i, row in rows.items() if row>2] #gli outliers
df=df.drop(outliers).reset_index(drop=True)

#correlazione
print("corr:",df.corr())

#x,y - divisione dataset
x=df.iloc[:,:-1].values
y=df.iloc[:,-1].values #target

#split
n=len(x)
lentrain=int(n*0.7)
lenval=int(n*0.8)
xtrain=x[:lentrain]
xval=x[lentrain:lenval]
xtest=x[lenval:]
ytrain=y[:lentrain]
yval=y[lentrain:lenval]
ytest=y[lenval:]

m=len(xtrain)

#normalizzazione zscore
media=xtrain.mean(axis=0)
std=xtrain.std(axis=0)
std[std==0] = 1e-8
xtrain=(xtrain-media)/std
xtest=(xtest-media)/std

#predirre y - reglog
xtrain=np.c_[np.ones(xtrain.shape[0]),xtrain] #serve per aggingere il bias
xtest=np.c_[np.ones(xtest.shape[0]),xtest]#serve per aggingere il bias
maxiters=200
batchsize=2
alfa=0.01
teta=np.random.rand(xtrain.shape[1])
jtot=np.zeros(maxiters)
for iter in range(maxiters):
    z=np.dot(xtrain,teta)
    h=1/(1+np.exp(-z)) #sigmoide
    deltaj=np.dot(xtrain.T,h-ytrain)
    teta=teta-(alfa/m)*deltaj
    j=(-1/m)*((ytrain @ np.log(h)) + (1-ytrain)@np.log(1-h))#j=(-1/m)*((np.dot(ytrain,np.log(h))) + np.dot(1-ytrain,np.log(1-h))) #y*log(h)+(1-y)*log(1-h)
z=np.dot(xtest,teta)
h= (1/(1+np.exp(-z))) >0.5
print("pred regLOG",h)

# ==========================================================
# METRICHE DI CLASSIFICAZIONE FROM SCRATCH
# ==========================================================

#tn=np.sum((ypred==0) & (ytest==0))
#tp=np.sum((ypred==1) & (ytest==1))
#fp=np.sum((ypred==1) & (ytest==0))
#fn=np.sum((ypred==0) & (ytest==1))
#
#accuracy=(tp+tn)/(tp+tn+fp+fn)
#precision=tp/(tp+fp)
#recall=tp/(tp+fn)
#specificity=tn/(tn+fp)
#
#if (precision+recall)>0:
#    f1score=2*precision*recall/(precision+recall)
#else:
#    f1score=0
#
#confusion_matrix=np.array([[tn,fp],
#                           [fn,tp]])
#
#print("Confusion Matrix:")
#print(confusion_matrix)
#print("Accuracy:",accuracy)
#print("Precision:",precision)
#print("Recall:",recall)
#print("Specificity:",specificity)
#print("F1:",f1score)
#
#
## ==========================================================
## METRICHE DI REGRESSIONE FROM SCRATCH
## ==========================================================
#
#MAE=np.mean(np.abs(ypred-ytest))
#
#MSE=np.mean((ypred-ytest)**2)
#
#RMSE=np.sqrt(MSE)
#
#MAPE=np.mean(np.abs((ypred-ytest)/ytest))
#
#SST=np.sum((ytest-np.mean(ytest))**2)
#
#SSR=np.sum((ypred-ytest)**2)
#
#R2=1-SSR/SST
#
#print("MAE:",MAE)
#print("MSE:",MSE)
#print("RMSE:",RMSE)
#print("MAPE:",MAPE)
#print("R2:",R2)
#

# ==========================================================
# GRID SEARCH + K-FOLD FROM SCRATCH
# ==========================================================

bestscore=0
for c in [0.1,1,10]:
    for g in [0.01,0.1,1]:
        sommaf1=0
        for i in range(5): # K-FOLD: divido xtrain in 5 fold
            start=int(i*len(xtrain)/5)
            stop=int((i+1)*len(xtrain)/5)
            xval=xtrain[start:stop] # validation = fold corrente
            yval=ytrain[start:stop]
            xtr=np.delete(xtrain,range(start,stop),axis=0) # training = tutti gli altri fold
            ytr=np.delete(ytrain,range(start,stop))
            svm=SVC(C=c,gamma=g,kernel='rbf').fit(xtr,ytr) # training SVM
            ypred=svm.predict(xval) # predizione validation
            tn=np.sum((ypred==0) & (yval==0)) # F1 FROM SCRATCH
            tp=np.sum((ypred==1) & (yval==1))
            fp=np.sum((ypred==1) & (yval==0))
            fn=np.sum((ypred==0) & (yval==1))
            if (tp + fp) > 0:
                precision = tp / (tp + fp)
            else:
                precision = 0

            if (tp + fn) > 0:
                recall = tp / (tp + fn)
            else:
                recall = 0

            if (precision + recall) > 0:
                f1score = 2 * precision * recall / (precision + recall)
            else:
                f1score = 0
            if (precision+recall)>0:
                f1score=2*precision*recall/(precision+recall)
            else:
                f1score=0
            sommaf1+=f1score
        mediaf1=sommaf1/5  # media F1 dei 5 fold
        if mediaf1>bestscore: # salvo la combinazione migliore
            bestscore=mediaf1
            bestc=c
            bestg=g

print("Best C:",bestc)
print("Best gamma:",bestg)
print("Best F1:",bestscore)
svm=SVC(C=bestc,gamma=bestg,kernel='rbf').fit(xtrain,ytrain) # uso tutto xtrain con i migliori iperparametri
ypred=svm.predict(xtest) # predizione sul test
tn=np.sum((ypred==0) & (ytest==0)) # METRICHE FINALI SUL TEST
tp=np.sum((ypred==1) & (ytest==1))
fp=np.sum((ypred==1) & (ytest==0))
fn=np.sum((ypred==0) & (ytest==1))

accuracy=(tp+tn)/(tp+tn+fp+fn)
specificity=tn/(tn+fp)

if (tp+fp)>0:
    precision=tp/(tp+fp)
else:
    precision=0
if (tp+fn)>0:
    recall=tp/(tp+fn)
else:
    recall=0
if (precision+recall)>0:
    f1score=2*precision*recall/(precision+recall)
else:
    f1score=0
if (precision+recall)>0:
    f1score=2*precision*recall/(precision+recall)
else:
    f1score=0
confusion_matrix=np.array([[tn,fp],[fn,tp]])

print("Confusion Matrix:")
print(confusion_matrix)
print("Accuracy:",accuracy)
print("Precision:",precision)
print("Recall:",recall)
print("Specificity:",specificity)
print("F1:",f1score)


# ==========================================================
# GRID SEARCH CON PIU' IPERPARAMETRI
# ==========================================================

from itertools import product
bestscore=0
for c,g,kernel in product([0.1,1,10],[0.01,0.1,1],["linear","rbf"]):
    svm=SVC(C=c,gamma=g,kernel=kernel).fit(xtrain,ytrain)
    ypred=svm.predict(xval)
    tn=np.sum((ypred==0) & (yval==0))
    tp=np.sum((ypred==1) & (yval==1))
    fp=np.sum((ypred==1) & (yval==0))
    fn=np.sum((ypred==0) & (yval==1))
    if (tp + fp) > 0:
        precision = tp / (tp + fp)
    else:
        precision = 0

    if (tp + fn) > 0:
        recall = tp / (tp + fn)
    else:
        recall = 0

    if (precision + recall) > 0:
        f1score = 2 * precision * recall / (precision + recall)
    else:
        f1score = 0
    if (precision+recall)>0:
        f1score=2*precision*recall/(precision+recall)
    else:
        f1score=0
    if f1score>bestscore:
        bestscore=f1score
        bestc=c
        bestg=g
        bestkernel=kernel
print("Best C:",bestc)
print("Best gamma:",bestg)
print("Best kernel:",bestkernel)
print("Best F1:",bestscore)


# ==========================================================
# GRID SEARCH CON SKLEARN
# ==========================================================

param_grid={"C":[0.1,1,10],"gamma":[0.01,0.1,1],"kernel":["linear","rbf"]}
kfold=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
grid=GridSearchCV(SVC(random_state=42),param_grid=param_grid,cv=kfold,scoring="f1",n_jobs=-1)
grid.fit(xtrain,ytrain)
print("Best parameters:",grid.best_params_)
print("Best F1:",grid.best_score_)
best_model=grid.best_estimator_
ypred=best_model.predict(xtest)