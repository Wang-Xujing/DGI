import os
import datetime
import torch
import torch.distributed as dist

def setup_ddp():
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl", 
            timeout=datetime.timedelta(minutes=60)
        )
        return rank, local_rank, world_size
    else:
        return 0, 0, 1

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()

def is_main_process():
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0

def barrier():
    if dist.is_initialized():
        dist.barrier()