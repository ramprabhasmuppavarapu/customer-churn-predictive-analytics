import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import json

def generate(n=5000):
    rng=np.random.default_rng(42)
    df=pd.DataFrame({"tenure":rng.integers(1,73,n),"monthly_charge":rng.uniform(20,120,n),"support_calls":rng.poisson(2,n),"month_to_month":rng.integers(0,2,n)})
    z=-1.5-.035*df.tenure+.018*df.monthly_charge+.28*df.support_calls+.8*df.month_to_month
    df["churn"]=rng.binomial(1,1/(1+np.exp(-z)))
    return df

def main():
    df=generate()
    X=df.drop(columns="churn")
    y=df.churn
    a,b,c,d=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    model=make_pipeline(StandardScaler(),LogisticRegression(random_state=42))
    model.fit(a,c)
    prob=model.predict_proba(b)[:,1]
    pred=model.predict(b)
    out=Path("output")
    out.mkdir(exist_ok=True)
    df.to_csv(out/"customers.csv",index=False)
    report={"roc_auc":roc_auc_score(d,prob),"confusion_matrix":confusion_matrix(d,pred).tolist(),"classification":classification_report(d,pred,output_dict=True),"baseline_accuracy":float(max(d.mean(),1-d.mean()))}
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    b.assign(actual=d,predicted_probability=prob).to_csv(out/"holdout_scores.csv",index=False)
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
