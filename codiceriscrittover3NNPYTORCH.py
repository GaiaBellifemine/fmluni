from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch import nn

df=pd.read_csv("dataset.csv")
df.sample(frac=1,random_state=42).reset_index(drop=True)
df.drop_duplicates(inplace=True)
df=df.reset_index(drop=True)
df = df[df["eta"] <= 50]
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

#nnnumpy
nclassi=1
xtrain=torch.from_numpy(xtrain).float()
xtest=torch.from_numpy(xtest).float()
xval=torch.from_numpy(xval).float()
ytrain=torch.from_numpy(ytrain).float()
ytest=torch.from_numpy(ytest).float()
yval=torch.from_numpy(yval).float()
lrlist=[0.01,0.1,1]
l2list=[0.1,1,10]
layers=[xtrain.shape[1],32,16,8,nclassi]
l=len(layers)
att=nn.Sigmoid()
lossfun=nn.BCEWithLogitsLoss()
bestloss=np.inf
bestl2=None
vestlr=None
layer = {}
params = []
maxiters=200

for lr in lrlist:
    for l2 in l2list:
        torch.manual_seed(42)
        for i in range(1,l):
            layer[i]=nn.Linear(layers[i-1],layers[i])
            params=params+list(layer[i].parameters()) #param=param+list(layer[i].parameters())
        opt=torch.optim.Adam(params,lr=lr,weight_decay=l2)

        for iter in range(maxiters):
            a=xtrain
            for i in range(1,l-1):
                a=att(layer[i](a))
            h=layer[l-1](a).squeeze()
            loss=lossfun(h,ytrain)
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.inference_mode():
            a = xval
            for i in range(1, l-1):
                a = att(layer[i](a))
            h = layer[l - 1](a).squeeze()
            lossv = lossfun(h, yval)
        if lossv.item()<bestloss:
            bestloss=lossv.item()
            bestl2=l2
            bestlr=lr

layer={}
params=[]
for i in range(1,l):
    layer[i]=nn.Linear(layers[i-1],layers[i])
    params=params+list(layer[i].parameters())
opt=torch.optim.Adam(params,lr=bestlr,weight_decay=bestl2)

for iter in range (maxiters):
    a=xtrain
    for i in range(1,l-1):
        a=att(layer[i](a))
    h=layer[l-1](a).squeeze()
    loss=lossfun(h,ytrain)
    opt.zero_grad()
    loss.backward()
    opt.step()

with torch.inference_mode():
    a=xtest
    for i in range(1,l-1):
        a=att(layer[i](a))
    h=layer[l-1](a).squeeze()
    loss=lossfun(h,ytest)

preds=torch.sigmoid(h)>0.5
print("preds by nn by pytorch: ",preds)