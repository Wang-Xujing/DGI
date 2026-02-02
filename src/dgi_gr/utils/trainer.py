import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans
import numpy as np
from .distributed import is_main_process

class DGITrainer:
    def __init__(self, model, optimizer, scheduler, device):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device

    def initialize_codebook(self, dataloader, collect_size=50000):
        if not is_main_process():
            return
            
        self.model.eval()
        raw_model = self.model.module if hasattr(self.model, "module") else self.model
        all_z_base = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Collecting Z_base"):
                t_ids = batch['target_ids'].to(self.device)
                t_mask = batch['target_mask'].to(self.device)
                z_base = raw_model.get_z_base(t_ids, t_mask)
                all_z_base.append(z_base.cpu())
                if len(all_z_base) * dataloader.batch_size >= collect_size:
                    break
                    
        data_residual = torch.cat(all_z_base, dim=0)[:collect_size].numpy()
        layers = raw_model.rq_vae.layers
        for i, layer in enumerate(layers):
            kmeans = MiniBatchKMeans(
                n_clusters=layer.codebook_size, 
                batch_size=512, 
                random_state=42, 
                n_init="auto"
            )
            kmeans.fit(data_residual)
            centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32)
            with torch.no_grad():
                layer.embedding.data.copy_(centers.to(self.device))
            data_tensor = torch.tensor(data_residual, device=self.device)
            new_residuals = []
            with torch.no_grad():
                for j in range(0, len(data_tensor), 1024):
                    batch_x = data_tensor[j:j+1024]
                    e = layer.embedding.data
                    dist = torch.cdist(batch_x, e)
                    code_idx = torch.argmin(dist, dim=-1)
                    quantized = F.embedding(code_idx, e)
                    new_residuals.append((batch_x - quantized).cpu())
            
            data_residual = torch.cat(new_residuals, dim=0).numpy()

    def train_epoch(self, dataloader, epoch):
        self.model.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}", disable=not is_main_process())
        
        for batch in pbar:
            t_ids = batch['target_ids'].to(self.device)
            t_mask = batch['target_mask'].to(self.device)
            q_ids = batch['query_ids'].to(self.device)
            q_mask = batch['query_mask'].to(self.device)
            self.optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = self.model(t_ids, t_mask, q_ids, q_mask)
                loss = (outputs['ntp_loss'] + 
                        outputs['recon_loss'] + 
                        outputs['rq_loss'] + 
                        outputs['contrastive_loss'] + 
                        0.001 * outputs['div_loss'])
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            if is_main_process():
                pbar.set_postfix({
                    "Loss": f"{loss.item():.3f}",
                    "NTP": f"{outputs['ntp_loss'].item():.3f}",
                    "RQ": f"{outputs['rq_loss'].item():.3f}",
                    "Div": f"{outputs['div_loss'].item():.3f}"
                })