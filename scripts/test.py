import argparse
import sys
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import T5Tokenizer
from tqdm import tqdm
import json
import math
import time

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from dgi_gr.models.retriever import DGIModel
from dgi_gr.data.dataset import GRDataset

def run_evaluation(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-large")
    
    model = DGIModel().to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    
    unique_items = set()
    for path in [args.data_path, args.train_data_path]:
        if path and os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        unique_items.add(json.loads(line)["target_item_title"])
    
    sorted_items = sorted(list(unique_items))
    print(f"Total unique items to index: {len(sorted_items)}")
    from torch.utils.data import Dataset
    class ItemDataset(Dataset):
        def __init__(self, texts, tokenizer):
            self.texts = texts
            self.tokenizer = tokenizer
        def __len__(self): return len(self.texts)
        def __getitem__(self, idx):
            enc = self.tokenizer(self.texts[idx], padding='max_length', truncation=True, max_length=64, return_tensors='pt')
            return {"ids": enc.input_ids.squeeze(0), "mask": enc.attention_mask.squeeze(0), "idx": idx}

    item_loader = DataLoader(ItemDataset(sorted_items, tokenizer), batch_size=args.batch_size * 2, num_workers=4)
    
    sid_to_item_ids = {} 
    all_item_embeddings = torch.zeros(len(sorted_items), model.hidden_size)
    
    with torch.no_grad():
        for batch in tqdm(item_loader, desc="Encoding Items"):
            ids, mask = batch['ids'].to(device), batch['mask'].to(device)
            z_base = model.get_z_base(ids, mask)
            _, codes = model.rq_vae(z_base)
            
            sids = torch.stack(codes, dim=1).cpu().numpy()
            for i, global_idx in enumerate(batch['idx']):
                sid_tuple = tuple(sids[i])
                if sid_tuple not in sid_to_item_ids: sid_to_item_ids[sid_tuple] = []
                sid_to_item_ids[sid_tuple].append(global_idx.item())
                all_item_embeddings[global_idx.item()] = z_base[i].cpu()
    eval_dataset = GRDataset(args.data_path, tokenizer)
    dataloader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)
    
    hits, ndcgs = {20: 0}, {20: 0.0}
    total_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            q_ids, q_mask = batch['query_ids'].to(device), batch['query_mask'].to(device)
            target_texts = batch['target_text']
            q_emb = model.get_z_base(q_ids, q_mask).cpu()
            for i in range(q_ids.size(0)):
                gt_text = target_texts[i]
                if gt_text not in sorted_items: continue
                
                gt_idx = sorted_items.index(gt_text)
                total_samples += 1
    print(f"\nEvaluation Complete. Total Queries: {total_samples}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--train_data_path", type=str)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--beam_size", type=int, default=20)
    args = parser.parse_args()
    run_evaluation(args)