import argparse
import sys
import os
import torch
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import T5Tokenizer, get_linear_schedule_with_warmup

# 将 src 目录加入路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from dgi_gr.models.retriever import DGIModel
from dgi_gr.data.dataset import GRDataset
from dgi_gr.utils.trainer import DGITrainer
from dgi_gr.utils.distributed import setup_ddp, cleanup_ddp, is_main_process, barrier

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, default="./checkpoints/dgi_model.pth")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    rank, local_rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")

    if is_main_process():
        print(f">>> DGI training | LR: {args.lr} | Batch Size: {args.batch_size * world_size}")

    tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-large")
    dataset = GRDataset(args.data_path, tokenizer)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=4)

    model = DGIModel(model_name="google/flan-t5-large").to(device)
    trainer = DGITrainer(model, None, None, device)
    if not args.checkpoint:
        init_loader = DataLoader(dataset, batch_size=32, shuffle=True)
        trainer.initialize_codebook(init_loader)
    else:
        state_dict = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state_dict, strict=False)

    barrier()
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    t5_params = [p for n, p in model.named_parameters() if "rq_vae" not in n and "bos_embedding" not in n]
    rqvae_params = [p for n, p in model.named_parameters() if "rq_vae" in n or "bos_embedding" in n]
    
    optimizer = torch.optim.AdamW([
        {'params': t5_params, 'lr': args.lr},
        {'params': rqvae_params, 'lr': args.lr * 10}
    ])

    total_steps = len(dataloader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    trainer.optimizer = optimizer
    trainer.scheduler = scheduler

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        trainer.train_epoch(dataloader, epoch)
        
        if is_main_process():
            os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
            torch.save(model.module.state_dict(), args.save_path)
            print(f"Epoch {epoch} finished.")

    cleanup_ddp()

if __name__ == "__main__":
    main()