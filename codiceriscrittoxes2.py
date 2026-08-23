from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import euclidean_distances
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from torch import nn

df=pd.read_csv("dataset.csv")
df=df.sample(frac=1,random_state=42).reset_index(drop=True)
df.drop_duplicates(inplace=True)
df=df.reset_index(drop=True)
df = df[df["eta"] <= 50]
df = df.reset_index(drop=True)
df=df.reset_index(drop=True)
df["altezza"]=df["altezza"].fillna(df["altezza"].mean())
df["peso"]=df["peso"].fillna(df["peso"].mean())
df["bmi"]=df["bmi"].fillna(df["peso"]/(df["altezza"]**2))

cat=[c for c in df.columns if df[c].dtype=="object"]
for c in cat:
    df[c]=LabelEncoder().fit_transform(df[c])

indici=[]
features=df.drop(columns='obeso').columns
for col in features:
    q1=np.percentile(df[col],25)
    q3=np.percentile(df[col],75)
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

mean=xtrain.mean(axis=0)
std=xtrain.std(axis=0)
std[std==0]=1e-8
xtrain=(xtrain-mean)/std
xtest=(xtest-mean)/std
xval=(xval-mean)/std

pca=PCA(n_components=0.9,random_state=42)
xtrain=pca.fit_transform(xtrain)
xtest=pca.transform(xtest)

#kmeans
np.random.seed(42)
maxiters=200
k=2
centri=xtrain[np.random.choice(xtrain.shape[0],k,replace=False)].copy()
for iter in range(maxiters):
    labels=np.argmin(euclidean_distances(xtrain,centri),axis=1)
    centrinew=centri.copy()
    for c in range (k):
        punti=xtrain[labels==c]
        centrinew[c]=np.mean(punti,axis=0)
        if np.array_equal(centrinew,centri): break
        centri=centrinew
labels=np.argmin(euclidean_distances(xtest,centri),axis=1)
print("labels by kmeans",labels)

#kmedoids
np.random.seed(42)
centri=xtrain[np.random.choice(xtrain.shape[0],k,replace=False)].copy()
for iter in range(maxiters):
    labels=np.argmin(euclidean_distances(xtrain,centri),axis=1)
    centrinew=centri.copy()
    for c in range(k):
        punti=xtrain[labels==c]
        distmin=np.inf
        for punto in punti:
            dist=np.sum(euclidean_distances(punti,punto.reshape(1,-1)))
            if dist<distmin:
                distmin=dist
                centri[c]=punto
        if np.array_equal(centrinew,centri): break
        centrinew=centri
labels=np.argmin(euclidean_distances(xtest,centri),axis=1)
print("labels by kmedoids",labels)

#gmm
scaler=StandardScaler()
soglia=0.01
norm=df[df["obeso"]==0]
anorm=df[df["obeso"]==1]
xtrnorm,xtenorm=train_test_split(norm,test_size=0.1,random_state=42)
xtrgmm=xtrnorm.iloc[:,:-1].values
xtrgmm=scaler.fit_transform(xtrgmm)
xtegmm=pd.concat([xtenorm,anorm]).iloc[:,:-1].values
ytegmm=pd.concat([xtenorm,anorm]).iloc[:,:1].values
xtegmm=scaler.transform(xtegmm)
gmm=GaussianMixture(n_components=2,covariance_type="full",random_state=42)
gmm.fit(xtrgmm)
score1= gmm.predict_proba(xtegmm) @ gmm.weights_
score2=gmm.score_samples(xtegmm)
predsgmm1=score1<soglia
print("predsgmm1",predsgmm1)
predsgmm2=score2<soglia
print("predsgmm2",predsgmm2)

#svm con kfold tunneling ecc per trovare i parametri migliori per la svm
clist=[0.1,1,10]
glist=[0.01,0.1,1]
klist=["rbf","linear"]
numfolds=5
bestc=0
bestg=0
bestf1=0
m=len(xtrain)
for c in (clist):
    for g in (glist):
        for k in (klist):
            sommaf1=0
            for i in range (numfolds):
                start=int((i*m)/numfolds)
                stop=int(((i+1)*m)/numfolds)
                x1=xtrain[start:stop]
                y1=ytrain[start:stop]
                x2=np.delete(xtrain,range(start,stop),axis=0)
                y2=np.delete(ytrain,range(start,stop))
                svm=SVC(C=c,gamma=g,kernel=k).fit(x2,y2)
                ypred=svm.predict(x1)
                tn=np.sum((ypred==0) & (y1==0))
                tp=np.sum((ypred==1) & (y1==1))
                fp=np.sum((ypred==1) & (y1==0))
                fn=np.sum((ypred==0) & (y1==1))

                if (tp+fp)>0:
                    precision=tp/(tp+fp)
                else:
                    precision=0

                if(tp+fn)>0:
                    recall=tp/(tp+fn)
                else:
                    recall=0

                if (precision+recall)>0:
                    f1=2*precision*recall/(precision+recall)
                else:
                    f1=0

                sommaf1=f1+sommaf1

            medf1=sommaf1/numfolds
            if medf1>bestf1:
                bestf1=f1
                bestg=g
                bestc=c
                bestk=k

svm=SVC(C=bestc,gamma=bestg,kernel=bestk).fit(xtrain,ytrain)
ypred1=svm.predict(xtest)
tn = np.sum((ypred1 == 0) & (ytest == 0))
tp = np.sum((ypred1 == 1) & (ytest == 1))
fp = np.sum((ypred1 == 1) & (ytest == 0))
fn = np.sum((ypred1 == 0) & (ytest == 1))

if (tp + fp) > 0:
    precision = tp / (tp + fp)
else:
    precision = 0

if (tp + fn) > 0:
    recall = tp / (tp + fn)
else:
    recall = 0

if (precision + recall) > 0:
    f1 = 2 * precision * recall / (precision + recall)
else:
    f1 = 0
print("f1 svm: ",f1)
print("preds by svm con kfold:",ypred1)

#reglin - minibatch con regol + eq norm
xtrain=np.c_[np.ones(xtrain.shape[0]),xtrain]
xtest=np.c_[np.ones(xtest.shape[0]),xtest]
teta=np.random.rand(xtrain.shape[1])
maxiters=200
batchsize=2
alfa=0.1
l2=0.01
m=len(xtrain)
for iter in range(maxiters):
    for i in range(0,m,batchsize): #non c’e’ questo ‘for’ in full batch e xi=xtrain,yi=ytrain
        xi=xtrain[i:i+batchsize]
        yi=ytrain[i:i+batchsize]
        h=xi@teta
        jdelta=xi.T@(h-yi)
        jdelta=jdelta+(l2*teta)
        teta= teta-((alfa/m)*jdelta)
    h=xtrain@teta
    j = (1/(2*m))*((h-ytrain).T @(h-ytrain))
    j = j + (l2/(2*m)) * teta[1:]@teta[1:]
h=xtest@teta
print("preds by reglin minibatch:",h)
teta=np.linalg.inv(xtrain.T @ xtrain) @ xtrain.T @ ytrain
rmse=np.sqrt(np.average(h-ytest)**2)
print("rmse:",rmse)

teta=0
teta=np.random.rand(xtrain.shape[1])
maxiters=200
batchsize=2
alfa=0.1
l2=0.01
m=len(xtrain)

#reglog
for iter in range(maxiters):
    z=xtrain@teta
    h=1/(1+np.exp(-z))
    jdelta=xtrain.T @ (h-ytrain)
    jdelta=jdelta+(l2*teta)
    teta=teta-(alfa/m)*jdelta
    j=(-1/m)*(ytrain@np.log(h) + (1-ytrain)@np.log(1-h))
    j=j+(l2/(2*m))*teta[1:]@teta[1:]
z=xtest@teta
h=1/(1+np.exp(-z))
preds=h>0.5
print("preds by reglog:",preds)

#nnnumpy
#nclassi=1
#xtrain=torch.from_numpy(xtrain).float()
#xtest=torch.from_numpy(xtest).float()
#xval=torch.from_numpy(xval).float()
#ytrain=torch.from_numpy(ytrain).float()
#ytest=torch.from_numpy(ytest).float()
#yval=torch.from_numpy(yval).float()
#lrlist=[0.01,0.1,1]
#l2list=[0.1,1,10]
#layers=[xtrain.shape[1],32,16,8,nclassi]
#l=len(layers)
#att=nn.Sigmoid()
#lossfun=nn.BCEWithLogitsLoss()
#bestloss=np.inf
#bestl2=None
#vestlr=None
#layer = {}
#params = []
#
#for lr in lrlist:
#    for l2 in l2list:
#        torch.manual_seed(42)
#        for i in range(1,l):
#            layer[i]=nn.Linear(layers[i-1],layers[i])
#            params=params+list(layer[i].parameters()) #param=param+list(layer[i].parameters())
#        opt=torch.optim.Adam(params,lr=lr,weight_decay=l2)
#
#        for iter in range(maxiters):
#            a=xtrain
#            for i in range(1,l-1):
#                a=att(layer[i](a))
#            h=layer[l-1](a).squeeze()
#            loss=lossfun(h,ytrain)
#            opt.zero_grad()
#            loss.backward()
#            opt.step()
#
#        with torch.inference_mode():
#            a = xval
#            for i in range(1, l-1):
#                a = att(layer[i](a))
#            h = layer[l - 1](a).squeeze()
#            lossv = lossfun(h, yval)
#        if lossv.item()<bestloss:
#            bestloss=lossv.item()
#            bestl2=l2
#            bestlr=lr
#
#layer={}
#params=[]
#for i in range(1,l):
#    layer=nn.Linear(layers[i-1],layers[i])
#    params=params+list(layer[i])
#opt=torch.optim.Adam(params,lr=bestlr,weight_decay=bestl2)
#
#for iter in range (maxiters):
#    a=xtrain
#    for i in range(1,l-1):
#        a=att(layer[i](a))
#    h=layer[l-1](a).squeeze()
#    loss=lossfun(h,ytrain)
#    opt.zero_grad()
#    loss.backward()
#    opt.step()
#
#with torch.inference_mode():
#    a=xtest
#    for i in range(1,l-1):
#        a=att(layer[i](a))
#    h=layer[l-1](a).squeeze()
#    loss=lossfun(h,ytest)
#
#preds=torch.sigmoid(h)>0.5
#print("preds by nn by pytorch: ")
#
#
##nnscratch
#xtrain=x[:lentrain]
#ytrain=y[:lentrain]
#xval=x[lentrain:lenval]
#yval=y[lentrain:lenval]
#xtest=x[lenval:]
#ytest=y[lenval:]
#
#mean=xtrain.mean(axis=0)
#std=xtrain.std(axis=0)
#std[std==0]=1e-8
#xtrain=(xtrain-mean)/std
#xtest=(xtest-mean)/std
#xval=(xval-mean)/std
#layers=[]
#l=len(layers)
#bias={}
#teta={}
#alfa=0.1
#l2=0.01
#m=len(xtrain)
#for i in range(1,l):# init
#    teta[i]=np.random.rand(layers[i],layers[i-1])
#    bias[i]=np.ones((layers[i],1))
#
#for iter in range(maxiters):#training
#    z={}
#    a={}
#    for i in range(1,l):#fw
#        ai=xtrain.T if i ==1 else a[i-1]
#        z[i]=teta[i]@ai+bias[i]
#        a[i]=1/(1+np.exp(-z[i]))
#    h=a[l-1]
#    j=-np.average(ytrain.reshape(1,-1)*np.log(h)+(1-ytrain.reshape(1,-1))*np.log(1-h))
#    teta2=sum(np.sum(teta[k]**2) for k in range(1,l))
#    j=j+(l2/(2*m))*teta2
#    jdelta={}
#    bdelta={}
#    for i in range (1,l-1): #bw
#        if i==l-1:
#            adelta=-(ytrain.reshape(1,-1)/h - (1-ytrain.reshape(1,-1))/(1-h))
#        else:
#            adelta=teta[i+1].T@d
#        d=adelta*a[i]*(1-a[i])
#        ai=xtrain if i==1 else a[i-1].T
#        jdelta=(d@ai + l2*teta[i] )/m
#        bdelta=np.sum(d,axis=1,keepdims=True)/m
#    for i in range (1,l): #agg
#        teta[i]=teta[i]-(alfa)*jdelta[i]
#        bias[i]=bias[i]-(alfa)*bdelta[i]
#for i in range(1,l): #preds
#    print("prova")