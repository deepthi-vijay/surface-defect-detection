"""One-time automatic NEU-CLS download, preparation and model training."""
from pathlib import Path
import re, sys, urllib.request, zipfile, shutil, random
import cv2
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from modules.image_processing import extract_features

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'neu_download'
READY = ROOT / 'data' / 'prepared'
MODEL_DIR = ROOT / 'models'
RESULTS = ROOT / 'results'
MODEL_PATH = MODEL_DIR / 'defect_classifier.joblib'
ZIP_PATH = ROOT / 'data' / 'neu_cls.zip'
DATA_URL = 'https://www.kaggle.com/api/v1/datasets/download/kaustubhdikshit/neu-surface-defect-database'
PREFIX = {
    'cr': 'crazing', 'in': 'inclusion', 'pa': 'patches',
    'ps': 'pitted_surface', 'rs': 'rolled-in_scale', 'sc': 'scratches'
}
ALIASES = {
    'crazing':'crazing','inclusion':'inclusion','patches':'patches',
    'pitted_surface':'pitted_surface','pitted surface':'pitted_surface',
    'rolled-in_scale':'rolled-in_scale','rolled_in_scale':'rolled-in_scale',
    'rolled in scale':'rolled-in_scale','scratches':'scratches'
}
EXTS = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}

def say(msg):
    print(msg, flush=True)

def download_dataset():
    RAW.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size > 100_000:
        say('Using previously downloaded dataset archive.')
        return
    say('Downloading the public NEU surface-defect dataset from Kaggle...')
    req = urllib.request.Request(DATA_URL, headers={'User-Agent':'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req, timeout=90) as response, open(ZIP_PATH, 'wb') as out:
            shutil.copyfileobj(response, out)
    except Exception as exc:
        if ZIP_PATH.exists(): ZIP_PATH.unlink()
        raise RuntimeError('Automatic dataset download failed. Check your internet connection and try RUN_APP.bat again. Details: ' + str(exc))
    if not zipfile.is_zipfile(ZIP_PATH):
        ZIP_PATH.unlink(missing_ok=True)
        raise RuntimeError('Kaggle did not return a dataset ZIP. The public download endpoint may be temporarily unavailable.')
    say(f'Dataset archive downloaded ({ZIP_PATH.stat().st_size/1024/1024:.1f} MB).')

def identify_class(path: Path):
    # Folder names first, then standard NEU filename prefixes (Cr_1, In_1, etc.).
    for part in reversed(path.parts[:-1]):
        key = part.lower().replace('-', '_')
        if key in ALIASES: return ALIASES[key]
        key2 = part.lower().replace('_',' ')
        if key2 in ALIASES: return ALIASES[key2]
    m = re.match(r'^(Cr|In|Pa|PS|RS|Sc)[_-]', path.stem, flags=re.I)
    if m: return PREFIX[m.group(1).lower()]
    return None

def prepare_dataset():
    if READY.exists():
        shutil.rmtree(READY)
    READY.mkdir(parents=True, exist_ok=True)
    counts = {v:0 for v in PREFIX.values()}
    with zipfile.ZipFile(ZIP_PATH) as zf:
        members = [n for n in zf.namelist() if Path(n).suffix.lower() in EXTS]
        say(f'Preparing {len(members)} image files...')
        for member in members:
            label = identify_class(Path(member))
            if not label: continue
            dest_dir = READY / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            # Avoid duplicate names from nested folders.
            dest = dest_dir / (Path(member).parent.name + '_' + Path(member).name)
            if dest.exists(): dest = dest_dir / f'{counts[label]}_{Path(member).name}'
            with zf.open(member) as src, open(dest, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            counts[label] += 1
    valid = {k:v for k,v in counts.items() if v}
    say('Detected images by class: ' + ', '.join(f'{k}: {v}' for k,v in valid.items()))
    if len(valid) != 6 or min(valid.values()) < 20:
        raise RuntimeError('Could not identify all six NEU classes in the downloaded archive. Detected: ' + str(valid))
    return counts

def train():
    rows, labels, paths = [], [], []
    class_dirs = sorted(p for p in READY.iterdir() if p.is_dir())
    for folder in class_dirs:
        files = sorted(p for p in folder.rglob('*') if p.suffix.lower() in EXTS)
        # All available images are used (the benchmark contains 300 per category).
        say(f'Extracting image features: {folder.name} ({len(files)} images)')
        for i, path in enumerate(files, 1):
            image = cv2.imread(str(path))
            if image is None: continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rows.append(extract_features(image))
            labels.append(folder.name)
            paths.append(str(path.relative_to(ROOT)))
            if i % 50 == 0: say(f'  processed {i}/{len(files)}')
    X = pd.DataFrame(rows).replace([np.inf,-np.inf], np.nan).fillna(0)
    y = np.asarray(labels)
    if len(set(y)) != 6 or len(y) < 120:
        raise RuntimeError(f'Not enough readable images for training. Read {len(y)} images across {len(set(y))} classes.')
    RESULTS.mkdir(exist_ok=True)
    X.to_csv(RESULTS/'extracted_features.csv', index=False)
    pd.DataFrame({'image_path':paths,'label':y}).to_csv(RESULTS/'image_index.csv', index=False)
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.20,random_state=42,stratify=y)
    models = {
      'SVM': Pipeline([('remove_constant',VarianceThreshold()),('scale',StandardScaler()),('select',SelectKBest(f_classif,k=min(300,X.shape[1]))),('classifier',SVC(C=5,kernel='rbf',gamma='scale',probability=True,class_weight='balanced',random_state=42))]),
      'Random Forest': Pipeline([('remove_constant',VarianceThreshold()),('select',SelectKBest(f_classif,k=min(300,X.shape[1]))),('classifier',RandomForestClassifier(n_estimators=160,class_weight='balanced',random_state=42,n_jobs=-1))])
    }
    scores=[]; fitted={}
    for name, model in models.items():
        say(f'Training {name}...')
        model.fit(X_train,y_train)
        pred=model.predict(X_test)
        acc=accuracy_score(y_test,pred); f1=f1_score(y_test,pred,average='macro')
        scores.append({'Model':name,'Accuracy':acc,'Macro F1':f1})
        fitted[name]=(model,pred,f1)
        say(f'{name}: accuracy {acc*100:.2f}%, macro-F1 {f1:.4f}')
    comparison=pd.DataFrame(scores).sort_values('Macro F1',ascending=False)
    best_name=str(comparison.iloc[0]['Model'])
    best_model,best_pred,best_f1=fitted[best_name]
    labels_sorted=sorted(set(y))
    comparison.to_csv(RESULTS/'model_comparison.csv',index=False)
    pd.DataFrame(classification_report(y_test,best_pred,output_dict=True,zero_division=0)).T.to_csv(RESULTS/'classification_report.csv')
    pd.DataFrame(confusion_matrix(y_test,best_pred,labels=labels_sorted),index=labels_sorted,columns=labels_sorted).to_csv(RESULTS/'confusion_matrix.csv')
    MODEL_DIR.mkdir(exist_ok=True)
    artifact={'pipeline':best_model,'feature_names':list(X.columns),'class_names':labels_sorted,'best_model_name':best_name,'comparison':scores,'dataset':'NEU-CLS'}
    joblib.dump(artifact,MODEL_PATH,compress=3)
    info={'dataset':'NEU-CLS','image_count':int(len(y)),'class_counts':pd.Series(y).value_counts().to_dict(),'best_model':best_name,'accuracy':float(comparison.iloc[0]['Accuracy']),'macro_f1':float(best_f1)}
    (MODEL_DIR/'model_info.json').write_text(pd.Series(info).to_json(indent=2),encoding='utf-8')
    say('\nTRAINING COMPLETE')
    say(comparison.to_string(index=False))
    say(f'Model saved to {MODEL_PATH}')

def main():
    if MODEL_PATH.exists() and (MODEL_DIR/'model_info.json').exists():
        say('A trained model already exists. Skipping download and training.')
        return
    download_dataset()
    prepare_dataset()
    train()

if __name__ == '__main__':
    try: main()
    except Exception as e:
        say('\nSETUP ERROR: ' + str(e))
        sys.exit(1)
