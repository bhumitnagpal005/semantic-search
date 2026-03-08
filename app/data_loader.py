import os
import re

def clean_text(text):
    text = re.sub(r'^>.*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_and_clean(data_dir=r"C:\Users\nagpa\semantic-search\data\20_newsgroups"):
    docs = []
    labels = []
    label_names = []

    categories = sorted(os.listdir(data_dir))
    print(f"Found {len(categories)} categories")

    total_files = 0
    for category in categories:
        category_path = os.path.join(data_dir, category)
        if os.path.isdir(category_path):
            total_files += len(os.listdir(category_path))

    print(f"Total files to process: {total_files}\n")

    processed = 0
    for label_idx, category in enumerate(categories):
        category_path = os.path.join(data_dir, category)
        if not os.path.isdir(category_path):
            continue

        for filename in os.listdir(category_path):
            filepath = os.path.join(category_path, filename)
            try:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    raw_text = f.read()
                cleaned = clean_text(raw_text)
                if len(cleaned.split()) >= 50:
                    docs.append(cleaned)
                    labels.append(label_idx)
                    label_names.append(category)
            except Exception:
                pass

            processed += 1
            if processed % 1000 == 0:
                print(f"  Processed {processed}/{total_files} files...")

    print(f"\nDone! Total docs after cleaning: {len(docs)}")
    print(f"\nSample doc:\n{docs[0][:300]}")
    print(f"\nCategory: {label_names[0]}")
    return docs, labels, label_names

if __name__ == "__main__":
    docs, labels, label_names = load_and_clean()