import os
import json
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from collections import defaultdict

class AOLDataProcessor:
    @staticmethod
    def process_and_save(raw_data_dir, output_dir, train_ratio=0.8):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Loading raw CSVs from {raw_data_dir}...")
        data_df = pd.read_csv(os.path.join(raw_data_dir, 'data.csv'), sep='\t')
        query_df = pd.read_csv(os.path.join(raw_data_dir, 'query.csv'), sep='\t')
        doc_df = pd.read_csv(os.path.join(raw_data_dir, 'doc.csv'), sep='\t')
        query_mapping = dict(zip(query_df['QueryIndex'], query_df['Query']))
        doc_mapping = dict(zip(doc_df['DocIndex'], doc_df['Title']))
        data_df['QueryTime'] = pd.to_datetime(data_df['QueryTime'])
        data_df = data_df.sort_values(['AnonID', 'QueryTime'])
        user_histories = defaultdict(list)
        all_samples = []

        for _, row in tqdm(data_df.iterrows(), total=len(data_df), desc="Processing Samples"):
            q_text = query_mapping.get(row['QueryIndex'], '')
            t_title = doc_mapping.get(row['DocIndex'], '')
            
            if q_text and t_title:
                uid = row['AnonID']
                if user_histories[uid]:
                    history_titles = [item['target_title'] for item in user_histories[uid][-10:]]
                    all_samples.append({
                        "query_text": q_text,
                        "history_titles": history_titles,
                        "target_item_title": t_title,
                        "query_time": row['QueryTime']
                    })
                user_histories[uid].append({'target_title': t_title})
        all_samples.sort(key=lambda x: x['query_time'])
        for s in all_samples: del s['query_time']
        
        split_idx = int(len(all_samples) * train_ratio)
        train_data = all_samples[:split_idx]
        test_data = all_samples[split_idx:]
        for name, data in [("train", train_data), ("test", test_data)]:
            path = os.path.join(output_dir, f"AOL-{name}-clean.jsonl")
            with open(path, 'w', encoding='utf-8') as f:
                for item in data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f"Saved {name} set to {path}")

class GRDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_target_len=64, max_query_len=128):
        self.tokenizer = tokenizer
        self.max_target_len = max_target_len
        self.max_query_len = max_query_len
        self.data = []
        
        print(f"Loading dataset from {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        target_text = item["target_item_title"]
        t_enc = self.tokenizer(
            target_text, 
            padding='max_length', 
            truncation=True, 
            max_length=self.max_target_len, 
            return_tensors='pt'
        )
        history_str = " ".join(item.get("history_titles", [])[:5])
        source_text = f"Query: {item['query_text']} History: {history_str}"
        q_enc = self.tokenizer(
            source_text, 
            padding='max_length', 
            truncation=True, 
            max_length=self.max_query_len, 
            return_tensors='pt'
        )
        
        return {
            "target_ids": t_enc['input_ids'].squeeze(0),
            "target_mask": t_enc['attention_mask'].squeeze(0),
            "query_ids": q_enc['input_ids'].squeeze(0),
            "query_mask": q_enc['attention_mask'].squeeze(0),
            "target_text": target_text
        }