from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from src.data import load, features

OUT = Path("results")
FIG = OUT / "figures"
SEED = 42

def save(name):
    plt.tight_layout()
    plt.savefig(FIG / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close()

def scores(y, p):
    return dict(mae=mean_absolute_error(y,p), rmse=mean_squared_error(y,p)**0.5,
                r2=r2_score(y,p), nasa_score=float(np.where(p-y < 0,
                np.expm1(-(p-y)/13), np.expm1((p-y)/10)).sum()))

def main():
    FIG.mkdir(parents=True, exist_ok=True)
    train, test = load()
    signals = [c for c in train.columns if c.startswith(("sensor_", "setting_")) and train[c].nunique()>1]
    end = test.groupby("engine").tail(1)
    y = train.rul
    truth = end.rul.to_numpy()
    train.describe().T.to_csv(OUT / "descriptive_statistics.csv")
    (OUT / "dataset_summary.json").write_text(json.dumps({"train_rows":len(train),"test_rows":len(test),"train_engines":int(train.engine.nunique()),"test_engines":int(test.engine.nunique()),"signals":signals,"missing":int(train.isna().sum().sum())},indent=2))
    train.groupby("engine").cycle.max().hist(bins=15)
    plt.xlabel("Engine lifetime (cycles)")
    plt.ylabel("Number of engines")
    save("engine_lifetimes")
    train.rul.hist(bins=30)
    plt.xlabel("Remaining useful life (cycles)")
    plt.ylabel("Observations")
    save("rul_distribution")
    for unit in [1, 2, 3, 4, 5]:
        d = train[train.engine == unit]
        plt.plot(d.cycle,d.sensor_11,label=f"Engine {unit}")
    plt.xlabel("Cycle")
    plt.ylabel("Sensor 11")
    plt.legend()
    save("sensor_trajectories")
    corr = train[signals + ["rul"]].corr()
    corr.to_csv(OUT / "correlations.csv")
    plt.figure(figsize=(10,8))
    plt.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm")
    plt.xticks(range(len(corr)),corr.columns,rotation=90)
    plt.yticks(range(len(corr)),corr.columns)
    plt.colorbar()
    save("correlation_heatmap")
    rows, predictions = [], pd.DataFrame({"engine":end.engine.to_numpy(),"actual_rul":truth})
    cv = GroupKFold(n_splits=3)
    configs = [
        ("Linear Regression",make_pipeline(StandardScaler(),LinearRegression()),{}),
        ("Random Forest",RandomForestRegressor(n_estimators=100,random_state=SEED,n_jobs=2),{"max_depth":[8,16],"min_samples_leaf":[3,10]}),
        ("XGBoost",XGBRegressor(n_estimators=150,learning_rate=.05,random_state=SEED,n_jobs=2,tree_method="hist"),{"max_depth":[3,5],"subsample":[.8,1.]})
    ]
    importance = None
    best_cv = float("inf")
    for rolling in [False, True]:
        x = features(train,signals,rolling)
        xt = features(test,signals,rolling).loc[end.index]
        for name, model, params in configs:
            start = perf_counter()
            search = GridSearchCV(model,params,cv=cv,scoring="neg_root_mean_squared_error",n_jobs=1,refit=True)
            search.fit(x,y,groups=train.engine)
            p = np.maximum(search.predict(xt),0)
            label = name + (" + rolling" if rolling else " + raw")
            rows.append({"model":label,"cv_rmse":-search.best_score_,"fit_seconds":perf_counter()-start,"parameters":json.dumps(search.best_params_),**scores(truth,p)})
            predictions[label] = p
            if -search.best_score_ < best_cv:
                best_cv = -search.best_score_
                importance = (search.best_estimator_,xt,label)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv",index=False)
    predictions.to_csv(OUT / "predictions.csv",index=False)
    selected = metrics.loc[metrics.cv_rmse.idxmin(),"model"]
    metrics.set_index("model")[["mae","rmse"]].plot.bar(figsize=(10,5))
    plt.ylabel("Error (cycles)")
    save("model_comparison")
    p = predictions[selected].to_numpy()
    lim = max(truth.max(),p.max())
    plt.scatter(truth,p,alpha=.7)
    plt.plot([0,lim],[0,lim],"k--")
    plt.xlabel("Actual RUL")
    plt.ylabel("Predicted RUL")
    plt.title(selected)
    save("actual_vs_predicted")
    plt.scatter(truth,p-truth,alpha=.7)
    plt.axhline(0,color="black",linestyle="--")
    plt.xlabel("Actual RUL")
    plt.ylabel("Prediction error (cycles)")
    save("residuals")
    model,xt,label = importance
    imp = permutation_importance(model,xt,truth,scoring="neg_mean_absolute_error",n_repeats=5,random_state=SEED,n_jobs=1)
    ranking = pd.Series(imp.importances_mean,index=xt.columns).sort_values(ascending=False)
    ranking.to_csv(OUT / "feature_importance.csv",header=["importance"])
    ranking.head(12).sort_values().plot.barh(figsize=(8,5))
    plt.xlabel("Increase in MAE after permutation")
    save("feature_importance")
    bins = pd.cut(truth,[-1,30,60,100,np.inf],labels=["0-30","31-60","61-100","101+"])
    error = pd.DataFrame({"rul_range":bins,"absolute_error":abs(p-truth),"signed_error":p-truth})
    error.groupby("rul_range",observed=True).agg(count=("absolute_error","size"),mae=("absolute_error","mean"),bias=("signed_error","mean")).to_csv(OUT / "error_by_rul.csv")
    print(metrics.to_string(index=False))
    print("Selected by cross-validation:",selected)

if __name__ == "__main__":
    main()
