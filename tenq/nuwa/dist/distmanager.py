import os
from typing import List

import torch
from torch.distributed import rpc
import torch.distributed as dist
from torch.distributed.rpc import TensorPipeRpcBackendOptions

class DistManager:

    def __init__(self, tasks: List = None, cycle="roulette"):
        assert torch.cuda.is_available(), "CUDA is not available"

        if self.is_torchrun():
            self.world_size = int(os.environ["WORLD_SIZE"])
            self.rank = int(os.environ["RANK"])
            self.local_rank = int(os.environ["LOCAL_RANK"])

            torch.cuda.set_device(self.local_rank)
            dist.init_process_group(backend='nccl')

        elif self.is_srun():
            self.world_size = int(os.environ["SLURM_STEP_NUM_TASKS"])
            self.rank = int(os.environ["SLURM_PROCID"])
            self.local_rank = int(os.environ["SLURM_LOCALID"])

            torch.cuda.set_device(self.local_rank)
            dist.init_process_group(backend='nccl',
                                    init_method='env://',
                                    world_size=self.world_size,
                                    rank=self.rank
                                    )
        else:
            raise EnvironmentError("Must run with torchrun or srun")


        self.gpus_per_node = torch.cuda.device_count()

        self.avail_workers = [f"worker{i}" for i in range(self.world_size)]
        self.avail_devices = [i % self.gpus_per_node for i in range(self.world_size)]


        torch.cuda.set_device(self.local_rank)
        self.device = torch.cuda.current_device()
        self.worker = f"worker{self.rank}"

        self.tasks = tasks
        self.cycle = cycle

    def is_srun(self):
        return "SLURM_PROCID" in os.environ

    def is_torchrun(self):
        return "RANK" in os.environ and "LOCAL_RANK" in os.environ

    def get_rank(self):
        return self.rank

    def get_local_rank(self):
        return self.local_rank

    def get_worker(self):
        return self.worker

    def get_workers(self):
        return self.avail_workers

    def get_device(self):
        return self.device

    def get_devices(self):
        return self.avail_devices

    def get_world_size(self):
        return self.world_size

    def get_gpus_per_node(self):
        return self.gpus_per_node

    def device_roulette(self, task_id):
        worker = self.get_workers()[task_id % len(self.get_workers())]
        return worker

    @staticmethod
    def build_device_maps(workers, gpus_per_node):
        device_maps = {}
        for src_rank, src_name in enumerate(workers):
            local_map = {}
            for dst_rank, dst_name in enumerate(workers):
                # if src_name == dst_name:
                #     continue
                remote_device = dst_rank % gpus_per_node
                local_map[dst_name] = remote_device
            device_maps[src_name] = local_map
        return device_maps


    def rpc_init(self):
        rank = self.get_rank()
        local_device = self.get_device()
        worker = self.get_worker()
        rpc_backend_options = TensorPipeRpcBackendOptions(_transports=["uv"])

        device_map = self.build_device_maps(self.get_workers(), self.gpus_per_node)
        for remote_worker, remote_device in device_map[worker].items():
            rpc_backend_options.set_device_map(to=remote_worker, device_map={local_device: remote_device})

        rpc.init_rpc(
            name=worker,
            rank=rank,
            world_size=self.world_size,
            rpc_backend_options=rpc_backend_options)

    def rpc_shutdown(self):
        rpc.shutdown()

