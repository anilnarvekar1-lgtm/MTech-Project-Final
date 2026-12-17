import os, re, sys, json, glob, math, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import regex as regex_lib
import emoji
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

import cv2
from PIL import Image, ImageFilter

import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter




INPUT_CSV       = r"fb_data\facebook_dataset.csv"
OUTPUT_DIR      = r"outputs"
PROC_IMG_DIR    = os.path.join(OUTPUT_DIR, "images_processed")
TEXT_OUT_CSV    = os.path.join(OUTPUT_DIR, "text_clean.csv")
UNIFIED_PARQUET = os.path.join(OUTPUT_DIR, "data.parquet")

REQUIRE_LANGUAGE = "en"        
STOPWORDS_LANG   = "english"   

TARGET_IMG_SIZE  = (224, 224)  
FACE_CASCADE_PATH= os.path.join(cv2.data.haarcascades,
                                "haarcascade_frontalface_default.xml")


LOW_MAX = 26
MED_MAX = 31


URL_RE         = regex_lib.compile(r"https?://\S+|www\.\S+")
MENTION_HASH_RE= regex_lib.compile(r"[@#]\w+")
MULTISPACE_RE  = regex_lib.compile(r"\s+")
NON_PRINTABLE  = regex_lib.compile(r"[^\x09\x0A\x0D\x20-\x7E]")

EMOTICONS = {
    ":)": "smile", ":-)": "smile", ":D": "laugh", ":-D": "laugh",
    ":(": "sad", ":-(": "sad", ";)": "wink", ";-)": "wink",
    ":/": "skeptical", ":-/": "skeptical", ":P": "playful", ":-P": "playful",
    ":'(": "cry", "T_T": "cry", "xD": "laugh", "XD": "laugh"
}

EMOJI_SENTI = {
    "😀": 1, "😁": 1, "😂": 1, "🤣": 1, "😊": 1, "😍": 1, "😎": 1, "🤗": 1, "😇": 1, "😅": 0.5,
    "🙂": 0.4, "🙃": 0, "😔": -0.6, "😢": -0.9, "😡": -1, "🙏": 0.6, "🔥": 0.7, "✨": 0.6,
    "💯": 0.8, "👍": 0.5, "👎": -0.5, "❤️": 0.9, "💔": -0.8, "🎉": 0.7, "😴": -0.2, "🤞": 0.3,
    "👌": 0.5, "🙌": 0.7, "👏": 0.6
}



STICKER_INTENT = {
    "thumbs_up": ("approval", 0.6),
    "heart": ("affection", 0.9),
    "laugh": ("humor", 0.7),
    "sad": ("sadness", -0.7),
    "angry": ("anger", -0.9),
    "wow": ("surprise", 0.2),
    "party": ("celebration", 0.7),
    "clap": ("praise", 0.6),
    "pray": ("gratitude", 0.5),
    "star": ("appreciation", 0.5)
}



def demojize_to_words(s):
    if not isinstance(s, str) or s.strip() == "":
        return ""
    d = emoji.demojize(s, language="en")
    d = d.replace(":", " ")
    d = d.replace("_", " ")
    for emo, tok in EMOTICONS.items():
        d = d.replace(emo, " " + tok + " ")
    return d


def basic_clean(s):
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = URL_RE.sub(" ", s)
    s = MENTION_HASH_RE.sub(" ", s)
    s = NON_PRINTABLE.sub(" ", s)
    s = s.lower()
    s = MULTISPACE_RE.sub(" ", s)
    return s


def filter_language_en(s):
    
    if not isinstance(s, str):
        return False
    s = s.strip()
    if s == "":
        return False

    
    if len(s.split()) < 3:
        return True

    try:
        lang = detect(s)
        return lang.startswith(REQUIRE_LANGUAGE)
    except:
        
        return True


def tokenize_remove_stop(s, stop_set):
    try:
        toks = word_tokenize(s)
    except LookupError:
        nltk.download('punkt')
        toks = word_tokenize(s)
    toks = [t for t in toks if t.isalpha() and t not in stop_set]
    return " ".join(toks), len(toks)


def simple_polarity_proxy(s):
    pos = {
        "good","great","happy","love","confident","success","excellent",
        "positive","joy","like","grateful","proud","awesome","well","best","productive"
    }
    neg = {
        "bad","sad","angry","hate","anxious","depressed","fail","negative",
        "fear","dislike","tough","low","disappointed","pressure"
    }
    if not s:
        return 0.0
    toks = s.split()
    if len(toks) == 0:
        return 0.0
    p = sum(1 for t in toks if t in pos)
    n = sum(1 for t in toks if t in neg)
    return (p - n) / float(len(toks))


def emoji_sentiment_score(raw_text, emoji_text):
    score = 0.0
    cnt = 0
    for field in [raw_text, emoji_text]:
        if not isinstance(field, str):
            continue
        for ch in field:
            if ch in EMOJI_SENTI:
                score += EMOJI_SENTI[ch]
                cnt += 1
    return score / cnt if cnt > 0 else 0.0


def sticker_intent_features(label):
    
    if pd.isna(label) or label == "":
        return ("no_sticker", 0)

    intent_map = {
        "thumbs_up": ("positive", 1),
        "heart": ("positive", 2),
        "laugh": ("positive", 1),
        "wow": ("positive", 1),
        "clap": ("positive", 1),
        "party": ("positive", 1),
        "pray": ("neutral", 0),
        "star": ("positive", 1),
        "sad": ("negative", -1),
        "angry": ("negative", -2)
    }

    return intent_map.get(label, ("unknown", 0))


def gse_to_label(score):
    try:
        s = float(score)
    except:
        return np.nan
    if s <= LOW_MAX:
        return "Low"
    elif s <= MED_MAX:
        return "Medium"
    else:
        return "High"



def read_image(path):
    try:
        img = cv2.imread(path)
        if img is None:
            return None
        return img
    except:
        return None


def detect_face_crop(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(60,60)
    )
    if len(faces) == 0:
        return None
    x, y, w, h = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)[0]
    pad = int(0.15 * max(w, h))
    x0 = max(0, x - pad); y0 = max(0, y - pad)
    x1 = min(img_bgr.shape[1], x + w + pad); y1 = min(img_bgr.shape[0], y + h + pad)
    return img_bgr[y0:y1, x0:x1]


def center_crop(img_bgr, size=224):
    h, w = img_bgr.shape[:2]
    m = min(h, w)
    cy, cx = h//2, w//2
    half = m//2
    crop = img_bgr[cy-half:cy-half+m, cx-half:cx-half+m]
    return crop


def enhance_and_resize(img_bgr, out_wh=(224,224)):
   
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    enh = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    
    pil = Image.fromarray(cv2.cvtColor(enh, cv2.COLOR_BGR2RGB))
    pil = pil.filter(ImageFilter.UnsharpMask(radius=1.5, percent=150, threshold=3))
    pil = pil.resize(out_wh, Image.BILINEAR)
    out_bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return out_bgr


def preprocess_image_one(path_in, path_out):
    ok = False
    face_detected = False
    brightness = np.nan
    contrast = np.nan
    img = read_image(path_in)
    if img is None:
        return ok, face_detected, brightness, contrast

    face = detect_face_crop(img)
    if face is None:
        face = center_crop(img)
    else:
        face_detected = True

    proc = enhance_and_resize(face, TARGET_IMG_SIZE)

    hsv = cv2.cvtColor(proc, cv2.COLOR_BGR2HSV)
    brightness = float(np.mean(hsv[:,:,2]))
    contrast = float(proc.std())

    os.makedirs(os.path.dirname(path_out), exist_ok=True)
    cv2.imwrite(path_out, proc)
    ok = True
    return ok, face_detected, brightness, contrast



def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PROC_IMG_DIR, exist_ok=True)

    
    try:
        stop_set = set(stopwords.words(STOPWORDS_LANG))
    except LookupError:
        nltk.download('stopwords')
        stop_set = set(stopwords.words(STOPWORDS_LANG))

    
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    df.columns = [c.strip().lower() for c in df.columns]

    print(">>> Rows read from CSV:", len(df))
    print(">>> Columns:", df.columns.tolist())

   
    required_cols = [
        "user_id","text","comments_text",
        "emoji_text","sticker_label","gse_score",
        "profile_image_path"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print("WARNING: Missing columns from input CSV:", missing)
        
        for c in missing:
            df[c] = np.nan

    
    df[["text","comments_text"]] = df[["text","comments_text"]].fillna("")
    df["raw_text"] = df["text"] + " " + df["comments_text"]

    
    df["text_demojized"] = df["raw_text"].apply(demojize_to_words)
    df["text_basic"]     = df["text_demojized"].apply(basic_clean)

    print(">>> Sample text_basic:", df["text_basic"].head().tolist())

    
    if REQUIRE_LANGUAGE:
        df["is_en"] = df["text_basic"].apply(filter_language_en)
        print(">>> is_en value_counts:", df["is_en"].value_counts(dropna=False))
        df = df[df["is_en"] == True].copy()
        df.drop(columns=["is_en"], inplace=True)
        print(">>> Rows after language filter:", len(df))

    
    if df.empty:
        print(">>> After language filtering, no rows remain. Check column names and language filter.")
        out = df
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out.to_csv(TEXT_OUT_CSV, index=False, encoding="utf-8")
        print("Saved EMPTY:", TEXT_OUT_CSV)
        return

   
    cleaned_tokens = df["text_basic"].apply(lambda s: tokenize_remove_stop(s, stop_set))
    df["text_clean"]   = [t[0] for t in cleaned_tokens]
    df["token_count"]  = [t[1] for t in cleaned_tokens]
    df["word_count"]   = df["text_clean"].apply(lambda s: len(s.split()))
    df["char_len"]     = df["text_clean"].apply(len)

    
    df["polarity_proxy"] = df["text_clean"].apply(simple_polarity_proxy)
    df["emoji_sentiment"] = df.apply(
        lambda r: emoji_sentiment_score(r.get("raw_text", ""), r.get("emoji_text", "")),
        axis=1
    )

    
    if "sticker_label" in df.columns and not df.empty:
        intents_vals = df["sticker_label"].apply(sticker_intent_features)
        df["sticker_intent"], df["sticker_val"] = zip(*intents_vals)
    else:
        df["sticker_intent"] = ""
        df["sticker_val"] = 0.0

   
    df["tone_score"] = df["polarity_proxy"] + 0.5*df["emoji_sentiment"] + 0.5*df["sticker_val"]
    df["tone_score"] = df["tone_score"].clip(-1.5, 1.5)

   
    if "gse_label" in df.columns:
        mask_missing = df["gse_label"].isna() | (df["gse_label"].astype(str).str.strip() == "")
        df.loc[mask_missing, "gse_label"] = df.loc[mask_missing, "gse_score"].apply(gse_to_label)
    else:
        df["gse_label"] = df["gse_score"].apply(gse_to_label)

    
    out_paths = []
    faces = []
    br_list = []
    ct_list = []
    for i, row in df.iterrows():
        in_path = str(row.get("profile_image_path","")).strip()
        if not in_path or not os.path.isfile(in_path):
            out_paths.append("")
            faces.append(False)
            br_list.append(np.nan)
            ct_list.append(np.nan)
            continue
        uid = str(row.get("user_id","user"))
        out_path = os.path.join(PROC_IMG_DIR, f"{uid}.jpg")
        ok, face_detected, bright, contr = preprocess_image_one(in_path, out_path)
        out_paths.append(out_path if ok else "")
        faces.append(face_detected if ok else False)
        br_list.append(bright)
        ct_list.append(contr)

    df["image_processed_path"] = out_paths
    df["face_detected"]        = faces
    df["img_brightness"]       = br_list
    df["img_contrast"]         = ct_list

    
    final_cols = [
        "user_id","text_clean","word_count","token_count","char_len",
        "polarity_proxy","emoji_sentiment","sticker_intent","sticker_val","tone_score",
        "gse_score","gse_label",
        "emoji_text",
        "image_processed_path","face_detected","img_brightness","img_contrast"
    ]
    keep = [c for c in final_cols if c in df.columns]
    out = df[keep].reset_index(drop=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out.to_csv(TEXT_OUT_CSV, index=False, encoding="utf-8")
    try:
        out.to_parquet(UNIFIED_PARQUET, index=False)
    except Exception as e:
        print("Parquet write skipped:", e)

    print("Saved:", TEXT_OUT_CSV)
    print("Rows:", len(out))
    if "gse_label" in out.columns:
        print("Label counts:\n", out["gse_label"].value_counts(dropna=False))



def length_category(wcount):
    if wcount < 10:
        return "Short"
    elif wcount <= 30:
        return "Medium"
    else:
        return "Long"


def generate_graphs():
    
    INPUT_CLEAN_CSV = TEXT_OUT_CSV
    FIG_DIR = os.path.join(OUTPUT_DIR, "graphs")
    os.makedirs(FIG_DIR, exist_ok=True)
    sns.set(style="whitegrid")

    if not os.path.isfile(INPUT_CLEAN_CSV):
        print(f"Graph generation skipped: {INPUT_CLEAN_CSV} not found.")
        return

    df = pd.read_csv(INPUT_CLEAN_CSV, encoding="utf-8")

    if df.empty:
        print("Graph generation skipped: cleaned CSV is empty.")
        return

    
    if "gse_label" in df.columns:
        plt.figure(figsize=(6,4))
        sns.countplot(
            x="gse_label",
            data=df,
            order=["Low","Medium","High"],
            palette="Set2"
        )
        plt.title("GSE Label Distribution")
        plt.xlabel("GSE Label")
        plt.ylabel("Number of Users")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "1_gse_label_distribution.png"))
        plt.close()
    else:
        print("Skipping GSE distribution plot: 'gse_label' column missing.")

    
    if "emoji_text" in df.columns:
        emoji_counts = Counter()
        for txt in df["emoji_text"].dropna():
            for ch in str(txt):
                if ch in emoji.EMOJI_DATA:
                    emoji_counts[ch] += 1

        top_emojis = emoji_counts.most_common(10)
        if top_emojis:
            labels, values = zip(*top_emojis)
            plt.figure(figsize=(8,4))
            sns.barplot(x=list(labels), y=list(values), palette="flare")
            plt.title("Top 10 Emojis Used")
            plt.xlabel("Emoji")
            plt.ylabel("Count")
            plt.tight_layout()
            plt.savefig(os.path.join(FIG_DIR, "2_top_emojis.png"))
            plt.close()
        else:
            print("No emojis found to plot.")
    else:
        print("Skipping emoji plot: 'emoji_text' column missing.")

    
    if "sticker_intent" in df.columns:
        sticker_counts = df["sticker_intent"].dropna().value_counts().head(10)
        if not sticker_counts.empty:
            plt.figure(figsize=(8,4))
            sns.barplot(
                x=sticker_counts.index,
                y=sticker_counts.values,
                palette="crest"
            )
            plt.title("Top Stickers / Intents Used")
            plt.xlabel("Sticker Intent")
            plt.ylabel("Count")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(os.path.join(FIG_DIR, "3_top_stickers.png"))
            plt.close()
        else:
            print("No sticker_intent data to plot.")
    else:
        print("Skipping sticker plot: 'sticker_intent' column missing.")

    
    if "gse_label" in df.columns and "tone_score" in df.columns:
        plt.figure(figsize=(6,4))
        sns.barplot(
            x="gse_label",
            y="tone_score",
            data=df,
            order=["Low","Medium","High"],
            palette="pastel",
            ci="sd"
        )
        plt.title("Average Tone Score by GSE Label")
        plt.xlabel("GSE Label")
        plt.ylabel("Mean Tone Score")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "4_tone_by_label.png"))
        plt.close()
    else:
        print("Skipping tone score plot: 'gse_label' or 'tone_score' missing.")

    
    if "word_count" in df.columns and "gse_label" in df.columns:
        df["text_length_cat"] = df["word_count"].apply(length_category)
        plt.figure(figsize=(7,4))
        sns.countplot(
            x="text_length_cat",
            hue="gse_label",
            data=df,
            order=["Short","Medium","Long"],
            palette="Set3"
        )
        plt.title("Text Length Categories vs GSE Label")
        plt.xlabel("Text Length Category")
        plt.ylabel("Number of Users")
        plt.legend(title="GSE Label")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "5_text_length_vs_label.png"))
        plt.close()
    else:
        print("Skipping text length vs label plot: 'word_count' or 'gse_label' missing.")

    print(f"Saved graphs to: {os.path.abspath(FIG_DIR)}")


if __name__ == "__main__":
    
    main()
   
    generate_graphs()
