

import os, random, datetime
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

OUT_DIR = "fb_data"
IMG_DIR = os.path.join(OUT_DIR, "images")
CSV_PATH = os.path.join(OUT_DIR, "facebook_dataset.csv")

N_USERS = 2000                   
IMG_SIZE = (128, 128)            
SEED = 42                        


LOW_MAX = 26
MED_MAX = 31



random.seed(SEED)
np.random.seed(SEED)
os.makedirs(IMG_DIR, exist_ok=True)

first_names = [
    "Aarav","Aarya","Aarohi","Aayush","Abhay","Abhinav","Abhiram","Aditya","Advait","Aishwarya",
    "Akanksha","Akash","Alok","Aman","Ameya","Amrita","Ananya","Aniket","Anisha","Anita",
    "Anjali","Ankit","Ankita","Anmol","Ansh","Anuj","Anushka","Arjun","Arnav","Arpita",
    "Aryan","Ashish","Ashwini","Avantika","Avinash","Ayushi","Bhakti","Bhavana","Bhuvan","Chaitanya",
    "Daksha","Daksh","Darshan","Deepa","Deepak","Dev","Devika","Dhruv","Diksha","Divya",
    "Dnyanesh","Farhan","Gauri","Gayatri","Girish","Harsh","Harsha","Hemant","Isha","Ishita",
    "Janhvi","Jay","Jeet","Jhanvi","Jignesh","Juhi","Kabir","Kajol","Kalpana","Kanika",
    "Karan","Karthik","Kavita","Kavya","Keerthi","Khushi","Kirti","Komal","Krishna","Krish",
    "Lakshmi","Lalit","Lata","Mahesh","Maitreyi","Mansi","Mayur","Meera","Megha","Mehul",
    "Mihir","Mohit","Mrunal","Mukesh","Naman","Namrata","Nandini","Neeraj","Neha","Nikhil",
    "Nikita","Nilesh","Niraj","Nisha","Nitin","Omkar","Pallavi","Pankaj","Parth","Payal",
    "Pooja","Pradeep","Prajakta","Pranav","Prasad","Prateek","Pratik","Pravin","Preeti","Priya",
    "Priyanka","Rachana","Radhika","Rahul","Raj","Rajan","Rajesh","Rajiv","Rakesh","Ramesh",
    "Rashmi","Rhea","Riddhi","Rishi","Rohit","Ruchita","Rudra","Sagar","Sakshi","Saloni",
    "Sameer","Sana","Sandeep","Sanjay","Sanket","Santosh","Sarika","Sarthak","Savita","Sejal",
    "Shantanu","Shaurya","Shilpa","Shiv","Shivani","Shreya","Shrikant","Shruti","Shubham","Simran",
    "Soham","Sonali","Soumya","Sourabh","Suhas","Sujata","Sumeet","Sunil","Suresh","Sushant",
    "Swapnil","Tanisha","Tanmay","Tanya","Tejas","Trupti","Uday","Vaibhav","Vaishnavi","Varun",
    "Vedant","Veena","Vidya","Vikas","Vikram","Vinay","Vinita","Viraj","Vishal","Yash"
]

last_names = [
    "Agarwal","Babu","Bhandari","Bharadwaj","Bhargava","Bhat","Bhatia","Bhatt","Chandra","Chatterjee",
    "Chaudhary","Desai","Deshmukh","Dev","Dixit","Dubey","Gandhi","Ghosh","Gupta","Iyer",
    "Jain","Joshi","Kapoor","Khan","Khatri","Kohli","Kulkarni","Kumar","Malhotra","Mehta",
    "Mishra","Mukherjee","Naidu","Nair","Nayak","Pal","Pandey","Patel","Patil","Pillai",
    "Rai","Rao","Reddy","Saha","Saini","Saxena","Sen","Shah","Sharma","Shinde",
    "Singh","Sinha","Srivastava","Subramanian","Tiwari","Trivedi","Verma","Wagh","Yadav","Zaveri"
]

emoji_pool = ["😀","😁","😂","🤣","😊","😍","😎","🤗","😇","😅","🙂","🙃","😔","😢","😡","🙏","🔥","✨","💯","👍","👎","❤️","💔","🎉","😴","🤞","👌","🙌","👏"]
sticker_labels = ["thumbs_up","heart","laugh","sad","angry","wow","party","clap","pray","star"]

fragments_pos = [
    "Feeling very happy today","Life is beautiful","Great vibes at work","Proud of my team",
    "Had a wonderful chai break","Family time is the best","Grateful for everything","Big thanks to everyone",
    "Workout done","Productive day"
]
fragments_neu = [
    "Just another day","Busy but okay","Long day ahead","Traveling to office",
    "Meeting went fine","Weather is normal","No big updates","Routine work ongoing",
    "Stuck in traffic","At the market"
]
fragments_neg = [
    "Feeling low today","Tough week","Not my best day","Missing home",
    "Work pressure is high","Need some rest","Feeling anxious","Disappointed with results",
    "Health not great","Plans got cancelled"
]
comments_pool = [
    "Great work!","All the best!","Congratulations!","Stay strong","Call me later",
    "Miss you","Awesome!","Well done","Keep going","Take care"
]

def unique_names(n):
    seen = set()
    out = []
    while len(out) < n:
        full = random.choice(first_names) + " " + random.choice(last_names)
        if full not in seen:
            seen.add(full)
            out.append(full)
    return out

def compose_text():
    mood = np.random.choice(["pos","neu","neg"], p=[0.45, 0.35, 0.20])
    if mood == "pos":
        base = random.choice(fragments_pos)
        emjs = " ".join(np.random.choice(emoji_pool, size=np.random.randint(1,3), replace=False))
    elif mood == "neg":
        base = random.choice(fragments_neg)
        emjs = " ".join(np.random.choice(emoji_pool, size=np.random.randint(1,3), replace=False))
    else:
        base = random.choice(fragments_neu)
        emjs = " ".join(np.random.choice(emoji_pool, size=np.random.randint(0,2), replace=False)) if random.random()<0.7 else ""
    
    tail = ""
    if random.random() < 0.25:
        tail += " #dailyupdate"
    if random.random() < 0.15:
        tail += " @friend"
    if random.random() < 0.07:
        tail += " visit http://example.com"
    text = (base + (" " + emjs if emjs else "") + tail).strip()
    return text, emjs

def compose_comment():
    n = np.random.randint(0, 3)  
    if n == 0:
        return ""
    return " ".join(random.choice(comments_pool) for _ in range(n))

def generate_gse_score():
    
    bucket = np.random.choice(["low","med","high"], p=[0.30, 0.35, 0.35])
    if bucket == "low":
        score = int(np.clip(np.random.normal(23, 2.5), 10, LOW_MAX))
    elif bucket == "med":
        score = int(np.clip(np.random.normal(29, 1.5), LOW_MAX+1, MED_MAX))
    else:
        score = int(np.clip(np.random.normal(35, 2.0), MED_MAX+1, 40))
    return score

def label_from_gse(s):
    if s <= LOW_MAX:
        return "Low"
    elif s <= MED_MAX:
        return "Medium"
    else:
        return "High"

def initials(name):
    parts = name.split()
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()

def make_avatar(path, name):
    w, h = IMG_SIZE
    bg = (random.randint(120,220), random.randint(120,220), random.randint(120,220))
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    text = initials(name)
    
    text_w = draw.textlength(text)
    text_h = 56
    draw.text(((w - text_w) // 2, (h - text_h) // 2), text, fill=(30, 30, 30))
    img.save(path, "JPEG", quality=92)

def main():
    names = unique_names(N_USERS)
    rows = []
    start_date = datetime.date(2023, 1, 1)

    for i in range(N_USERS):
        user_id = f"user_{i+1:04d}"
        name = names[i]
        text, emojis = compose_text()
        comments_text = compose_comment()
        sticker = random.choice(sticker_labels) if random.random() < 0.8 else ""
        gse_score = generate_gse_score()
        gse_label = label_from_gse(gse_score)
        created_at = start_date + datetime.timedelta(days=int(np.random.randint(0, 640)))

        img_path = os.path.join(IMG_DIR, f"{user_id}.jpg")
        make_avatar(img_path, name)

        rows.append({
            "user_id": user_id,
            "name": name,
            "text": text,
            "comments_text": comments_text,
            "emoji_text": emojis,
            "sticker_label": sticker,
            "gse_score": gse_score,
            "gse_label": gse_label,
            "profile_image_path": img_path.replace("\\", "/"),
            "created_at": created_at.isoformat()
        })

    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8")

    print("Saved:", CSV_PATH)
    print("Rows:", len(df))
    print(df["gse_label"].value_counts())

if __name__ == "__main__":
    main()
