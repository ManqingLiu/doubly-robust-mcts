#!/bin/bash
#SBATCH --job-name=myjob
#SBATCH --output=experiments/results/output_%j.txt
#SBATCH --error=experiments/results/error_%j.txt
#SBATCH -c 10
#SBATCH -t 2:00:00
#SBATCH -p gpu_beam
#SBATCH --gres=gpu:1
#SBATCH --mem=10G
# You can change hostname to any command you would like to run
hostname

# Add your directory to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:/n/data2/hms/dbmi/beamlab/manqing/LLM-MCTS"
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.3,max_split_size_mb:512
# Add this line to set your Hugging Face token
export HUGGING_FACE_HUB_TOKEN=your_huggingface_token_here


#python3 -m venv llm-mcts
source llm-mcts/bin/activate
module load gcc/14.2.0
module load python/3.13.1
#pip3 install -r requirement.txt
# install sklearn
#pip3 install tiktoken
Xvfb :2 &
export DISPLAY=:2
python3 mcts/virtualhome/mcts_agent.py \
    --file_name 'vh/vh_sim/simulation/unity_simulator/linux_exec/linux_exec.v2.3.0.x86_64' \
    --base_port 8002 \
    --model "gpt-4o-mini" \
    --policy_model "gpt-4o-mini" \
    --estimator "dr_var" \
    --x_display "2" \
    --beta_base 0.75 \
    --use_llm_reward_shaping \
    --simulation_num 10 \
    --steps 5 \
    --file_path 'vh/vh_sim/dataset/env_task_set_50_simple_unseen_item.pik' > experiments/logs/mcts_vh_dr_var.log 2>&1



