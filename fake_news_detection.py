import os, re, string, warnings, textwrap
warnings.filterwarnings("ignore")
import numpy  as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split,cross_val_score,StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,recall_score,f1_score,confusion_matrix,classification_report)
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import seaborn as sns

os.makedirs("plots",exist_ok=True) # creating folder for saving plots and models
os.makedirs("models",exist_ok=True)

# defining color for all the plots
C_FAKE="#E05C5C"   
C_REAL="#4A90D9"   
C_LR="#4A90D9"   
C_NB="#E8A838"   
C_RF="#50C878"  
C_GOLD="#F0A500" 
C_SILVER="#A8A8A8"
C_BRONZE="#CD7F32"
C_TF="#4C72B0"   
C_CV="#DD8452"   

MODEL_CLR ={"Logistic Regression": C_LR, "Naive Bayes": C_NB,"Random Forest":C_RF}
VEC_CLR={"TF-IDF": C_TF, "Count Vectorizer": C_CV}
sns.set_theme(style="whitegrid",font_scale=1.05)
plt.rcParams.update({"figure.dpi": 150,"savefig.bbox":"tight","axes.spines.top": False,"axes.spines.right":False})

bias_words =set()
print("info about the dataset")
for fname in["Fake.csv", "True.csv"]:
    if not os.path.exists(fname):
        print(f"\n  Cannot find '{fname}'.Please keep both CSV files in the same folder as this code.")

fake_df=pd.read_csv("Fake.csv");fake_df["label"]=0
true_df=pd.read_csv("True.csv");true_df["label"]=1

df=(pd.concat([fake_df,true_df],ignore_index=True).sample(frac=1,random_state=2593).reset_index(drop=True))
print(f"Loaded {len(df):,} articles in total")
print(f"Fake: {len(fake_df):,} Real: {len(true_df):,}")

df["word_count"]=df["text"].fillna("").apply(lambda x:len(x.split())) # doing word count for fake and real 
fake_wc=df[df.label==0]["word_count"]
real_wc=df[df.label==1]["word_count"]
print(f"\nAverage words per article for Fake:{fake_wc.mean():.0f},for Real:{real_wc.mean():.0f}")
print(f"Median words per article for Fake:{fake_wc.median():.0f},for Real:{real_wc.median():.0f}")

print()
n_dupes=df.duplicated(subset=["title", "text"]).sum() # checked for duplicates
if n_dupes >0:
    print(f"Found {n_dupes:,}exact duplicate articles")
    df=df.drop_duplicates(subset=["title","text"]).reset_index(drop=True)
    df["word_count"]=df["text"].fillna("").apply(lambda x: len(x.split()))
    print(f"After removing duplicates:{len(df):,} articles remain")
else:
    print("No exact duplicate articles found")

print("Cleaning and preprocessing the text")
lemmatizer=WordNetLemmatizer()
stop_words=set(stopwords.words("english"))

def preprocess(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\b(reuters|said|breaking|exclusive)\b", "", text) #manually added dataset specific words , to be removed in preprocessing
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)

    return " ".join(lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and t not in bias_words and len(t) > 2)

df["combined"]= df["title"].fillna("")+" "+df["text"].fillna("")
df["clean_text"] =df["combined"].apply(preprocess)

from collections import Counter
fake_words=Counter(" ".join(df[df.label==0]["clean_text"]).split())
real_words=Counter(" ".join(df[df.label==1]["clean_text"]).split())

for word in fake_words:
    if fake_words[word]>5000 and real_words[word]<100:
        bias_words.add(word)

for word in real_words:
    if real_words[word]>5000 and fake_words[word]<100:
        bias_words.add(word)

df["clean_text"] =df["combined"].apply(preprocess)
print(f"Preprocessed {len(df):,} articles")
print(f"Sample output:{df['clean_text'].iloc[0][:110]}...")

print("\nSplitting into train and test sets")
X,y=df["clean_text"],df["label"]
X_train,X_test,y_train,y_test=train_test_split(X, y,test_size=0.2,random_state=2593,stratify=y)

print(f"Training set:{len(X_train):,} articles")
print(f"Test set:{len(X_test):,} articles")
print()
print("Training all models and evaluating")

vectorizers = {
    "TF-IDF":TfidfVectorizer(max_features=20000,ngram_range=(1, 1),sublinear_tf=True,min_df=5,max_df=0.7),
    "Count Vectorizer":CountVectorizer(max_features=20000,ngram_range=(1,1),min_df=5,max_df=0.7),}

classifiers ={
    "Logistic Regression":LogisticRegression(C=1.0,max_iter=1000,random_state=2593),
    "Naive Bayes":MultinomialNB(alpha=0.5),
    "Random Forest":RandomForestClassifier(n_estimators=100,max_depth=20,min_samples_leaf=5,random_state=2593,n_jobs=-1),}

cv_split= StratifiedKFold(n_splits=5,shuffle=True,random_state=2593)
results= []
trained_models ={}

for vec_name,vectorizer in vectorizers.items():
    X_tr = vectorizer.fit_transform(X_train)
    X_te = vectorizer.transform(X_test)
    for clf_name,clf in classifiers.items():
        cv_scores = cross_val_score(clf, X_tr, y_train,cv=cv_split, scoring="accuracy", n_jobs=-1)
        clf.fit(X_tr, y_train)
        preds= clf.predict(X_te)
        acc=accuracy_score(y_test, preds)
        prec=precision_score(y_test, preds,zero_division=0)
        rec= recall_score(y_test, preds,zero_division=0)
        f1=f1_score(y_test, preds,zero_division=0)
        cm=confusion_matrix(y_test,preds)
        gap=abs(cv_scores.mean()-acc)  # overfitting check
        flag="possible overfit" if gap > 0.015 else ""
        results.append({"Vectorizer": vec_name,"Model":clf_name,"CV Mean Acc":round(cv_scores.mean(),4),"CV Std":round(cv_scores.std(),4),"CV Scores":cv_scores,
        "Test Accuracy":round(acc,4),"Precision":round(prec,4),"Recall":round(rec,4), "F1-Score":round(f1,4),"_cm":cm,"_preds":preds,})

        trained_models[(vec_name, clf_name)] = (clf, vectorizer)

results_df=(pd.DataFrame(results).sort_values("F1-Score", ascending=False).reset_index(drop=True))

def short(vec, mdl): #shorting the labels for graph
    v = "TF" if "TF" in vec else "CV"
    m = mdl.split()[0][:3]
    return f"{v}+{m}"
results_df["Label"] = results_df.apply(lambda r: short(r["Vectorizer"],r["Model"]),axis=1)

# picking the best model 
best=results_df.iloc[0]
best_vec=best["Vectorizer"]
best_clf=best["Model"]
best_preds=next(r["_preds"] for r in results if r["Vectorizer"]==best_vec and r["Model"]==best_clf)
best_cm=next(r["_cm"] for r in results if r["Vectorizer"]==best_vec and r["Model"]==best_clf)
best_model_obj,best_vec_obj=trained_models[(best_vec, best_clf)]

print(f"\nClassification report[{best_vec} + {best_clf}]")
print(classification_report(y_test,best_preds,target_names=["Fake", "Real"]))
test_df = df.loc[y_test.index].copy()# incorrect predictions
test_df["predicted"] = best_preds
test_df["correct"] = test_df["label"] == test_df["predicted"]
wrong= test_df[~test_df["correct"]]
fp = wrong[wrong["predicted"] == 0]   
fn= wrong[wrong["predicted"] == 1]   

print(f"Total test articles: {len(test_df):,}")
print(f"incorrect predictions : {len(wrong):,}({100*len(wrong)/len(test_df):.2f}%)")

joblib.dump(best_model_obj, "models/best_model.pkl") # save best model
joblib.dump(best_vec_obj,   "models/best_vectorizer.pkl")

def draw_cm(ax, cm_data, title, cmap="Blues"):
    total  = cm_data.sum()
    annot  = np.array([[f"{cm_data[i,j]:,}\n({100*cm_data[i,j]/total:.1f}%)" for j in range(2)] for i in range(2)])
    sns.heatmap(cm_data,annot=annot,fmt="",cmap=cmap,ax=ax,xticklabels=["Fake", "Real"],yticklabels=["Fake", "Real"],linewidths=0.6,linecolor="#ccc",annot_kws={"size": 10})
    ax.set_title(title,fontsize=11,fontweight="bold", pad=8)
    ax.set_xlabel("Predicted",fontsize=10)
    ax.set_ylabel("Actual",fontsize=10)
    fp_n,fn_n = cm_data[1, 0],cm_data[0, 1]
    ax.text(0.01, -0.17, f"FP: {fp_n:,}  |  FN: {fn_n:,}",transform=ax.transAxes, fontsize=8.5, color="#555")

fig = plt.figure(figsize=(18, 12))
fig.suptitle("Model Performance Dashboard",fontsize=16,fontweight="bold",y=1.01)
gs=gridspec.GridSpec(2,2,figure=fig,hspace=0.5,wspace=0.38)

ax_f1=fig.add_subplot(gs[0, 0])
ax_ht=fig.add_subplot(gs[0, 1])
ax_cm=fig.add_subplot(gs[1, 0])
ax_cv=fig.add_subplot(gs[1, 1])

f1s=results_df.sort_values("F1-Score", ascending=False) #p1 bar chart
b_clr= [C_GOLD if (r.Vectorizer == best_vec and r.Model == best_clf)else MODEL_CLR[r.Model]for _,r in f1s.iterrows()]
bars= ax_f1.bar(f1s["Label"],f1s["F1-Score"],color=b_clr,edgecolor="white",width=0.55)
ax_f1.set_ylim(f1s["F1-Score"].min() - 0.02, 1.005)
ax_f1.set_ylabel("F1-Score")
ax_f1.set_xlabel("Vectorizer + Model")
ax_f1.set_title("F1-Score for all 6 combinations",fontweight="bold")
for bar,(_,row) in zip(bars,f1s.iterrows()):
    val= row["F1-Score"]
    label = f"★ {val:.4f}"if (row.Vectorizer==best_vec and row.Model ==best_clf)else f"{val:.4f}"
    ax_f1.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.0004,label,ha="center",va="bottom",fontsize=8.5)
ax_f1.tick_params(axis="x",labelsize=9)

metric_cols=["Test Accuracy", "Precision", "Recall", "F1-Score"] #p2 heatmap
hm=results_df.set_index("Label")[metric_cols]
sns.heatmap(hm, annot=True, fmt=".4f", cmap="YlOrRd",ax=ax_ht,linewidths=0.5,linecolor="#ccc",vmin=hm.values.min()-0.01,vmax=1.0,annot_kws={"size": 9})
ax_ht.set_title("All metrics", fontweight="bold")
ax_ht.tick_params(axis="x",labelsize=9.5, rotation=15)
ax_ht.tick_params(axis="y",labelsize=9, rotation=0)
ax_ht.set_xlabel("");ax_ht.set_ylabel("")


draw_cm(ax_cm, best_cm,f"Confusion matrix{best_vec} + {best_clf}") #p3 cofn matrix
x_cv= np.arange(len(results_df)) # p4 cv
means=results_df["CV Mean Acc"].values
stds =results_df["CV Std"].values
clrs =[VEC_CLR[v] for v in results_df["Vectorizer"]]

ax_cv.bar(x_cv,means,yerr=stds,color=clrs,capsize=6,edgecolor="white",width=0.55,error_kw={"linewidth": 1.8,"ecolor": "#333"})
ax_cv.set_xticks(x_cv)
ax_cv.set_xticklabels(results_df["Label"], fontsize=9)
ax_cv.set_ylim(results_df["CV Mean Acc"].min() - 0.03, 1.008)
ax_cv.set_ylabel("5-Fold CV Accuracy")
ax_cv.set_xlabel("Vectorizer + Model")
ax_cv.set_title("Cross-validation stability",fontweight="bold")
ax_cv.legend(handles=[Patch(facecolor=c,label=n) for n,c in VEC_CLR.items()],fontsize=9,frameon=False)
for xi,(m,s) in enumerate(zip(means, stds)):
    ax_cv.text(xi,m + s + 0.001,f"{m:.4f}",ha="center",va="bottom",fontsize=8)

fig.savefig("plots/02_performance.png", dpi=150, bbox_inches="tight")
plt.close()

def plot_all_model(vec_name,clf_name,filename):
    model,vec=trained_models[(vec_name, clf_name)]
    feat_names=np.array(vec.get_feature_names_out())
    fig,axes=plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"What the model learned from the text\n"f"{vec_name}+{clf_name}",fontsize=13,fontweight="bold")

    if hasattr(model,"coef_"): # lr plot
        coefs=model.coef_[0]

        top_fake=np.argsort(coefs)[:15]
        top_real=np.argsort(coefs)[-15:][::-1]

        axes[0].barh(range(15), coefs[top_fake],color=C_FAKE,edgecolor="white")
        axes[0].set_yticks(range(15))
        axes[0].set_yticklabels(feat_names[top_fake],fontsize=9)
        axes[0].set_title("Words indicating FAKE")
        axes[0].invert_yaxis()

        axes[1].barh(range(15),coefs[top_real],color=C_REAL,edgecolor="white")
        axes[1].set_yticks(range(15))
        axes[1].set_yticklabels(feat_names[top_real],fontsize=9)
        axes[1].set_title("Words indicating REAL")
        axes[1].invert_yaxis()

    elif isinstance(model,MultinomialNB): #nb plot
        log_probs=model.feature_log_prob_

        fake_words=np.argsort(log_probs[0])[-15:]
        real_words=np.argsort(log_probs[1])[-15:]

        axes[0].barh(range(15),log_probs[0][fake_words],color=C_FAKE)
        axes[0].set_yticks(range(15))
        axes[0].set_yticklabels(feat_names[fake_words], fontsize=9)
        axes[0].set_title("Fake words")
        axes[0].invert_yaxis()

        axes[1].barh(range(15),log_probs[1][real_words],color=C_REAL)
        axes[1].set_yticks(range(15))
        axes[1].set_yticklabels(feat_names[real_words], fontsize=9)
        axes[1].set_title("Real words")
        axes[1].invert_yaxis()

    plt.tight_layout()
    plt.savefig(filename,dpi=150,bbox_inches="tight")
    plt.close()

def plot_random_forest(vec_name, clf_name, filename):
    model,vec =trained_models[(vec_name, clf_name)]
    feat_names= np.array(vec.get_feature_names_out())

    imp = model.feature_importances_
    idx = np.argsort(imp)[-20:]

    plt.figure(figsize=(8, 7))
    plt.barh(range(20), imp[idx], color=C_RF, edgecolor="white")

    plt.yticks(range(20), feat_names[idx], fontsize=9)
    plt.title(f"Important words (Random Forest)\n{vec_name} + {clf_name}",fontsize=12, fontweight="bold")

    plt.xlabel("Feature importance")
    plt.gca().invert_yaxis()

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()

plot_all_model("Count Vectorizer", "Logistic Regression","plots/04_LR_count.png")
plot_all_model("TF-IDF","Logistic Regression","plots/04_LR_tfidf.png")
plot_all_model("TF-IDF","Naive Bayes","plots/04_NB.png")
plot_random_forest("TF-IDF","Random Forest","plots/04_RF.png")


best_row=results_df.iloc[0] #plotno.5
vec_name=best_row["Vectorizer"]
clf_name=best_row["Model"]

result=next(r for r in results if r["Vectorizer"] ==vec_name and r["Model"] ==clf_name)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
fig.suptitle(
    f"Best Model {vec_name} + {clf_name}\n"
    f"F1 ={best_row['F1-Score']:.4f}"
    f"Acc= {best_row['Test Accuracy']:.4f}"
    f"CV= {best_row['CV Mean Acc']:.4f} ± {best_row['CV Std']:.4f}",
    fontsize=12, fontweight="bold",y=1.04)

metrics =["Test Accuracy","Precision","Recall","F1-Score"]
vals=[best_row[m] for m in metrics]

axes[0].bar(["Accuracy","Precision","Recall","F1"],vals,color=C_GOLD,edgecolor="white",width=0.5)

axes[0].set_ylim(min(vals) - 0.03, 1.01)
axes[0].set_ylabel("Score")
axes[0].set_title("Test-set performance", fontweight="bold")

for i, v in enumerate(vals):
    axes[0].text(i, v + 0.002, f"{v:.4f}",ha="center", fontsize=10, fontweight="bold")

draw_cm(axes[1], result["_cm"],f"Confusion matrix\n{vec_name} + {clf_name}") # confusion matrix
folds  = np.arange(1, 6)
scores = result["CV Scores"]

axes[2].bar(folds, scores, color=C_GOLD, edgecolor="white", width=0.5)

mean_v = scores.mean()
std_v  = scores.std()

axes[2].axhline(mean_v, color="#e74c3c", linestyle="--",label=f"Mean = {mean_v:.4f}")
axes[2].fill_between([0.5, 5.5], mean_v - std_v, mean_v + std_v, color="#e74c3c", alpha=0.10,label=f"±1 std ({std_v:.4f})")
axes[2].set_xticks(folds)
axes[2].set_xticklabels([f"Fold {k}" for k in folds])
axes[2].set_ylabel("CV Accuracy")
axes[2].set_title("Cross-validation stability", fontweight="bold")
axes[2].legend(frameon=False)

fname = f"plots/05_model.png"
plt.tight_layout()
plt.savefig(fname, dpi=150, bbox_inches="tight")
plt.close()

error_rate = len(wrong)/len(test_df)
print(f"Best model:{best_vec} + {best_clf}")
print(f"F1-Score:{best['F1-Score']:.4f}")
print(f"Accuracy:{best['Test Accuracy']:.4f}")
print(f"error rate:{error_rate:.4f}")
print()
print("all the Plots are saved in plots folder.")
