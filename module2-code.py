

import os, re, math, warnings, json, random
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from tqdm import tqdm


INPUT_CSV   = r"outputs\text_clean.csv"   
OUTPUT_DIR  = r"outputs"
RAW_FEATS   = os.path.join(OUTPUT_DIR, "module2_features_raw.parquet")
SEL_FEATS   = os.path.join(OUTPUT_DIR, "module2_features_selected.parquet")
SEL_NAMES   = os.path.join(OUTPUT_DIR, "module2_selected_feature_names.txt")

USE_MEDIAPIPE = True
USE_DEEPFACE  = True
USE_BERT      = True     


BERT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  


PSO_SWARM_SIZE = 18
PSO_ITERS      = 20
CV_FOLDS       = 5
RANDOM_SEED    = 42


random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)


FIRST_PERSON_PRON = set(["i","me","my","mine","myself"])
SECOND_PERSON_PRON = set(["you","your","yours","yourself","ur"])
THIRD_PERSON_PRON = set(["he","she","they","him","her","them","his","hers","their","theirs"])
SOCIAL_WORDS = set(["friend","family","team","group","we","together","colleague","society","community"])
POS_EMO_WORDS = set(["happy","love","joy","grateful","proud","awesome","great","good","excellent","positive"])
NEG_EMO_WORDS = set(["sad","angry","hate","anxious","depressed","bad","fail","negative","fear","disappointed"])

def liwc_like_counts(text):
    if not isinstance(text, str):
        return dict(fpp=0, spp=0, tpp=0, social=0, posemo=0, negemo=0)
    toks = [t for t in re.findall(r"[a-z]+", text.lower())]
    fpp = sum(1 for t in toks if t in FIRST_PERSON_PRON)
    spp = sum(1 for t in toks if t in SECOND_PERSON_PRON)
    tpp = sum(1 for t in toks if t in THIRD_PERSON_PRON)
    soc = sum(1 for t in toks if t in SOCIAL_WORDS)
    pep = sum(1 for t in toks if t in POS_EMO_WORDS)
    nep = sum(1 for t in toks if t in NEG_EMO_WORDS)
    return dict(fpp=fpp, spp=spp, tpp=tpp, social=soc, posemo=pep, negemo=nep)


try:
    from nrclex import NRCLex
    HAS_NRCL = True
except Exception as e:
    HAS_NRCL = False

def nrc_emotions(text):
    
    if not HAS_NRCL or not isinstance(text, str) or not text.strip():
        return dict(nrc_fear=0, nrc_anger=0, nrc_anticipation=0, nrc_trust=0, nrc_surprise=0,
                    nrc_sadness=0, nrc_disgust=0, nrc_joy=0, nrc_positive=0, nrc_negative=0)
    try:
        emo = NRCLex(text)
        emod = emo.raw_emotion_scores  
        keys = ["fear","anger","anticipation","trust","surprise","sadness","disgust","joy","positive","negative"]
        out = {}
        total = sum(emod.values()) if emod else 0
        for k in keys:
            v = emod.get(k, 0)
            
            out["nrc_"+k] = float(v)/total if total>0 else 0.0
        return out
    except Exception:
        return dict(nrc_fear=0, nrc_anger=0, nrc_anticipation=0, nrc_trust=0, nrc_surprise=0,
                    nrc_sadness=0, nrc_disgust=0, nrc_joy=0, nrc_positive=0, nrc_negative=0)


if USE_BERT:
    try:
        from sentence_transformers import SentenceTransformer
        bert_model = SentenceTransformer(BERT_MODEL_NAME)
        BERT_DIM = bert_model.get_sentence_embedding_dimension()
    except Exception as e:
        print("BERT model load failed:", e)
        USE_BERT = False
        BERT_DIM = 0
else:
    BERT_DIM = 0

def embed_texts(texts):
    if not USE_BERT:
        return np.zeros((len(texts), 0))
    
    inputs = [t if isinstance(t,str) and t.strip() else "." for t in texts]
    embs = bert_model.encode(inputs, batch_size=64, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    return embs


if USE_MEDIAPIPE:
    try:
        import mediapipe as mp
        mp_face = mp.solutions.face_mesh
        MP_OK = True
    except Exception as e:
        print("Mediapipe import failed:", e)
        MP_OK = False
        USE_MEDIAPIPE = False
else:
    MP_OK = False

import cv2
from PIL import Image


LEFT_EYE_LANDMARKS  = [33, 133, 159, 145]    
RIGHT_EYE_LANDMARKS = [362, 263, 386, 374]
MOUTH_LANDMARKS     = [13, 14, 78, 308]      

def euclid(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def face_geometry_features(img_path):
    
    if not USE_MEDIAPIPE or not MP_OK or not isinstance(img_path, str) or not os.path.isfile(img_path):
        return dict(left_eye_ratio=np.nan, right_eye_ratio=np.nan, mouth_ratio=np.nan)
    try:
        img = cv2.imread(img_path)
        if img is None:
            return dict(left_eye_ratio=np.nan, right_eye_ratio=np.nan, mouth_ratio=np.nan)
        h, w = img.shape[:2]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        with mp_face.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as fm:
            res = fm.process(img_rgb)
            if not res.multi_face_landmarks:
                return dict(left_eye_ratio=np.nan, right_eye_ratio=np.nan, mouth_ratio=np.nan)
            pts = res.multi_face_landmarks[0].landmark
            def get_xy(i):
                return (pts[i].x*w, pts[i].y*h)
            # Eye ratio approx: vertical distance / horizontal distance
            l = LEFT_EYE_LANDMARKS; r = RIGHT_EYE_LANDMARKS; m = MOUTH_LANDMARKS
            le_vert = euclid(get_xy(l[2]), get_xy(l[3]))
            le_horz = euclid(get_xy(l[0]), get_xy(l[1])) + 1e-6
            re_vert = euclid(get_xy(r[2]), get_xy(r[3]))
            re_horz = euclid(get_xy(r[0]), get_xy(r[1])) + 1e-6
            mouth_vert = euclid(get_xy(m[0]), get_xy(m[1]))
            mouth_horz = euclid(get_xy(m[2]), get_xy(m[3])) + 1e-6
            return dict(left_eye_ratio=le_vert/le_horz, right_eye_ratio=re_vert/re_horz, mouth_ratio=mouth_vert/mouth_horz)
    except Exception:
        return dict(left_eye_ratio=np.nan, right_eye_ratio=np.nan, mouth_ratio=np.nan)

# DeepFace emotions
if USE_DEEPFACE:
    try:
        from deepface import DeepFace
        DF_OK = True
    except Exception as e:
        print("DeepFace import failed:", e)
        USE_DEEPFACE = False
        DF_OK = False
else:
    DF_OK = False

def deepface_emotions(img_path):
    if not USE_DEEPFACE or not DF_OK or not isinstance(img_path, str) or not os.path.isfile(img_path):
        return dict(df_angry=np.nan, df_disgust=np.nan, df_fear=np.nan, df_happy=np.nan,
                    df_sad=np.nan, df_surprise=np.nan, df_neutral=np.nan)
    try:
        
        ana = DeepFace.analyze(img_path=img_path, actions=['emotion'], enforce_detection=False, prog_bar=False)
        emo = ana[0]['emotion'] if isinstance(ana, list) else ana['emotion']
        out = {}
        for k in ["angry","disgust","fear","happy","sad","surprise","neutral"]:
            out["df_"+k] = float(emo.get(k, np.nan))
        return out
    except Exception:
        return dict(df_angry=np.nan, df_disgust=np.nan, df_fear=np.nan, df_happy=np.nan,
                    df_sad=np.nan, df_surprise=np.nan, df_neutral=np.nan)


def build_features(df):
    rows = []
    texts = df["text_clean"].fillna("").astype(str).tolist()

    
    if USE_BERT:
        print("Embedding texts with BERT:", BERT_MODEL_NAME)
        bert = embed_texts(texts)
    else:
        bert = np.zeros((len(texts), 0))

    for i, row in tqdm(df.iterrows(), total=len(df), desc="Feature rows"):
        uid = row.get("user_id","")
        txt = row.get("text_clean","")
        label = row.get("gse_label","")
        imgp = row.get("image_processed_path","")

        
        lw = liwc_like_counts(txt)

        
        nrc = nrc_emotions(txt)

        
        bert_vec = bert[i] if bert.shape[0]>0 else np.zeros((0,))

        
        geo = face_geometry_features(imgp)

        
        dfe = deepface_emotions(imgp)

        
        rec = {
            "user_id": uid,
            "gse_label": label,
            
            "liwc_fpp": lw["fpp"],
            "liwc_spp": lw["spp"],
            "liwc_tpp": lw["tpp"],
            "liwc_social": lw["social"],
            "liwc_posemo": lw["posemo"],
            "liwc_negemo": lw["negemo"],
           
            **nrc,
          
            **geo,
           
            **dfe
        }

      
        for j in range(bert_vec.shape[0]):
            rec[f"bert_{j:03d}"] = float(bert_vec[j])

        rows.append(rec)

    feats = pd.DataFrame(rows)
    return feats


from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def prepare_xy(feats):
    feats = feats.copy()
    
    y = feats["gse_label"].astype(str).fillna("Unknown")
   
    drop_cols = ["user_id","gse_label"]
    X = feats.drop(columns=[c for c in drop_cols if c in feats.columns], errors="ignore")
    
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X.values)
    return X, Xs, y, scaler

def cv_accuracy(Xs, y, folds=CV_FOLDS):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_SEED)
    accs = []
    for tr, va in skf.split(Xs, y):
        clf = LogisticRegression(max_iter=1000, n_jobs=1)
        clf.fit(Xs[tr], y.iloc[tr])
        p = clf.predict(Xs[va])
        accs.append(accuracy_score(y.iloc[va], p))
    return float(np.mean(accs))

def pso_feature_selection(Xs, y, max_iters=PSO_ITERS, swarm_size=PSO_SWARM_SIZE):
    n_features = Xs.shape[1]
    
    def fitness(mask):
        if mask.sum() == 0:
            return 0.0
        Xsub = Xs[:, mask]
        return cv_accuracy(Xsub, y)

   
    pos = np.random.rand(swarm_size, n_features) < 0.5  # boolean mask
    vel = np.zeros((swarm_size, n_features))

    pbest_pos = pos.copy()
    pbest_val = np.array([fitness(m) for m in pbest_pos])

    gbest_idx = int(np.argmax(pbest_val))
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    w, c1, c2 = 0.7, 1.5, 1.5

    for it in range(max_iters):
        for i in range(swarm_size):
            r1 = np.random.rand(n_features)
            r2 = np.random.rand(n_features)
            vel[i] = w*vel[i] + c1*r1*(pbest_pos[i].astype(float) - pos[i].astype(float)) + c2*r2*(gbest_pos.astype(float) - pos[i].astype(float))
            
            prob = 1/(1+np.exp(-vel[i]))
            pos[i] = np.random.rand(n_features) < prob

            
            val = fitness(pos[i])
            if val > pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = pos[i].copy()
                if val > gbest_val:
                    gbest_val = val
                    gbest_pos = pos[i].copy()

        print(f"PSO iter {it+1}/{max_iters}: best CV acc = {gbest_val:.4f}, selected = {gbest_pos.sum()}")

    return gbest_pos, gbest_val

def main():
    if not os.path.isfile(INPUT_CSV):
        raise FileNotFoundError("Cannot find Module-1 output CSV at: " + INPUT_CSV)

    base = pd.read_csv(INPUT_CSV, encoding="utf-8")
    base.columns = [c.strip().lower() for c in base.columns]

    need_cols = ["user_id","text_clean","gse_label","image_processed_path"]
    for c in need_cols:
        if c not in base.columns:
            base[c] = "" if c!="gse_label" else "Medium"

    
    feats = build_features(base)

    
    try:
        feats.to_parquet(RAW_FEATS, index=False)
    except Exception as e:
        feats.to_csv(RAW_FEATS.replace(".parquet",".csv"), index=False, encoding="utf-8")
    print("Saved raw features to:", RAW_FEATS)

    
    X, Xs, y, scaler = prepare_xy(feats)
    base_acc = cv_accuracy(Xs, y)
    print(f"\nBaseline (all features) CV accuracy: {base_acc:.4f}  |  n_features={Xs.shape[1]}")

    
    best_mask, best_acc = pso_feature_selection(Xs, y, PSO_ITERS, PSO_SWARM_SIZE)
    print(f"\nPSO best CV accuracy: {best_acc:.4f}  |  selected={int(best_mask.sum())}/{Xs.shape[1]}")

    
    sel_cols = [col for col, keep in zip(X.columns.tolist(), best_mask) if keep]
    with open(SEL_NAMES, "w", encoding="utf-8") as f:
        for c in sel_cols:
            f.write(c + "\n")
    print("Saved selected feature names to:", SEL_NAMES)

    feats_sel = pd.concat([feats[["user_id","gse_label"]], feats[sel_cols]], axis=1)
    try:
        feats_sel.to_parquet(SEL_FEATS, index=False)
    except Exception as e:
        feats_sel.to_csv(SEL_FEATS.replace(".parquet",".csv"), index=False, encoding="utf-8")
    print("Saved selected feature table to:", SEL_FEATS)

if __name__ == "__main__":
    main()
