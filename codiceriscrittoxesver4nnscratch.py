from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch import nn

df=pd.read_csv("dataset.csv")
df=df.sample(frac=1,random_state=42).reset_index(drop=True)
df.drop_duplicates(inplace=True)
df=df.reset_index(drop=True)
#df = df[df["eta"] <= 50]
df["altezza"]=df["altezza"].fillna(df["altezza"].mean())
df["peso"]=df["peso"].fillna(df["peso"].mean())
df["bmi"]=df["bmi"].fillna(df["peso"]/(df["altezza"]**2))

cat=[c for c in df.columns if df[c].dtype=="object"]

for c in cat:
    df[c]=LabelEncoder().fit_transform(df[c])

#outliers
indici=[]
features=df.drop(df["obeso"]).columns
for col in features:
    q1=np.percentile(df[col],25)
    q3 = np.percentile(df[col], 75)
    iqr=q3-q1
    up=q3+iqr*1.5
    low=q1-iqr*1.5
    indice=df[(df[col]<low) | (df[col]>up)].index
    indici.extend(indice)
rows=Counter(indici)
outliers=[i for i, row in rows.items() if row>2]
df=df.drop(outliers).reset_index(drop=True)

x=df.iloc[:,:-1].values
y=df.iloc[:,-1].values
n=len(x)
lentrain=int(n*0.7)
lenval=int(n*0.8)
xtrain=x[:lentrain]
ytrain=y[:lentrain]
xval=x[lentrain:lenval]
yval=y[lentrain:lenval]
xtest=x[lenval:]
ytest=y[lenval:]

min=xtrain.min(axis=0)
max=xtrain.max(axis=0)
diff=max-min
diff[diff==0]=1e-8
xtrain=(xtrain-min)/diff
xval=(xval-min)/diff
xtest=(xtest-min)/diff

#nn
layers=[xtrain.shape[1],32,16,8,1]
l=len(layers)
bias={}
teta={}
alfa=0.1
l2=0.01
m=len(xtrain)
maxiters=200
for i in range(1,l):# init
    teta[i]=np.random.rand(layers[i],layers[i-1])
    bias[i]=np.ones((layers[i],1))

for iter in range(maxiters):#training
    z={}
    a={}
    for i in range(1,l):#fw
        ai=xtrain.T if i ==1 else a[i-1]
        z[i]=teta[i]@ai+bias[i]
        a[i]=1/(1+np.exp(-z[i]))
    h=a[l-1]
    j=-np.average(ytrain.reshape(1,-1)*np.log(h)+(1-ytrain.reshape(1,-1))*np.log(1-h))
    teta2=sum(np.sum(teta[k]**2) for k in range(1,l))
    j=j+(l2/(2*m))*teta2
    jdelta={}
    bdelta={}
    for i in range (l-1,0,-1): #bw
        if i==l-1:
            adelta=-(ytrain.reshape(1,-1)/h - (1-ytrain.reshape(1,-1))/(1-h))
        else:
            adelta=teta[i+1].T@d
        d=adelta*a[i]*(1-a[i])
        ai=xtrain if i==1 else a[i-1].T
        jdelta[i]=(d@ai + l2*teta[i] )/m
        bdelta[i]=np.sum(d,axis=1,keepdims=True)/m
    for i in range (1,l): #agg
        teta[i]=teta[i]-(alfa)*jdelta[i]
        bias[i]=bias[i]-(alfa)*bdelta[i]
for i in range(1,l): #preds
    ai=xtest.T if i ==1 else a[i-1]
    z[i]=teta[i]@ai+bias[i]
    a[i]=1/(1+np.exp(-z[i]))
h=a[l-1]
preds=np.round(h).squeeze()
print("preds by nn from scratch: ",preds)