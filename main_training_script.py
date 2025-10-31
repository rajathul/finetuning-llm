import os
import torch
import warnings

warnings.filterwarnings('ignore')

from lora_finetune_trainer import LoraFineTuner
from utils import get_bioasq_dataset, get_finqa_dataset, get_aus_legal_qa_dataset

def main():
    if os.environ.get('LOCAL_RANK', '0') == '0':
        print("Starting the training script...")
        print("Loading Dataset...")
        
    config_path = "bioasq_new_config.yaml"
    training_dataset = get_bioasq_dataset()
    finetuner = LoraFineTuner.from_yaml(config_path=config_path)

    if os.environ.get('LOCAL_RANK', '0') == '0':
        print("Starting the training...")
        
    finetuner.train(dataset=training_dataset)

    if os.environ.get('LOCAL_RANK', '0') == '0':
        print("Training script finished running!")
    
if __name__=="__main__":
    main()

    