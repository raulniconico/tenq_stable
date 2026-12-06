#!/bin/bash

#SBATCH --job-name=12D
#SBATCH --output=%x.o%j
#SBATCH --time=24:00:00
#SBATCH --nodes=1

#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --partition=gpu
#SBATCH --mem=100G

# Setup conda env - ensure your .conda dir is located on your workir, and move it if not
#[ -L ~/.conda ] && unlink ~/.conda
#[ -d ~/.conda ] && mv -v ~/.conda $WORKDIR
#[ ! -d $WORKDIR/.conda ] && mkdir $WORKDIR/.conda
#ln -s $WORKDIR/.conda ~/.conda

##################### Load necessary modules
module purge
module load anaconda3/2022.10/gcc-11.2.0
module load cuda/11.8.0/gcc-11.2.0

#conda env create -f environment_HTD.yml --force
source activate pytorch_dist

##################### Run python script


export MASTER_HOSTNAME=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR=$(getent hosts "$MASTER_HOSTNAME" | awk '{ print $1 }')
echo "MASTER_ADDR = $MASTER_ADDR"


NODE_RANK=$SLURM_NODEID
PORT_FILE=$HOME/ddp_port_$SLURM_JOB_ID

# Master node selects a free port and shares it
if [ "$NODE_RANK" -eq 0 ]; then
    export MASTER_PORT=$(python -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()")
    echo "Selected MASTER_PORT=$MASTER_PORT"
    echo $MASTER_PORT > $PORT_FILE
else
    # Wait until master writes the port
    while [ ! -f $PORT_FILE ]; do sleep 1; done
    MASTER_PORT=$(cat $PORT_FILE)
fi



export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=^lo,docker
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2
export NCCL_TOPO_FILE=/path/to/topo.xml
export NCCL_IB_DISABLE=1


srun  python test/12D.py
#         --nproc_per_node=4 \
#         --nnodes=2 \
#         --master_addr="$MASTER_ADDR" \
#         --master_port="$MASTER_PORT" \
#         --rdzv_id=100\
#         --rdzv_backend="c10d"\
#         --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT"\

#torchrun --nproc_per_node=4 \
#          --nnodes=2 \
#          --master_addr="$MASTER_ADDR" \
#          --master_port="$MASTER_PORT" \
#          --rdzv_backend="c10d" \
#          --rdzv_id=100 \
#          --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
#          test/12D_DDP.py

#torchrun --nproc_per_node=4 test/12D_RPC.py

#torchrun test/12D.py