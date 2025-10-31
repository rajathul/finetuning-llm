import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling, TrainerCallback
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import yaml
from typing import Dict, Any, Union
import os
import random

class LoraFineTuner:
    """
    Can be intialised with a config.yaml file(using from_yaml method), containing 'model_config', 'data_config', 'lora_config', 'training_args'
    or with a config dict with the same values
    """
    DEFAULT_SYSTEM_MESSAGE = "You are a helpful assistant. Answer the user's question using the provided contexts accurately."
    
    def __init__(self, config):
        self.config = config
        self.model_config = config['model_config']
        self.data_config = config['data_config']
        self.lora_config = config['lora_config']
        self.training_args_dict = config['training_args']
        self.system_message = config.get('system_message', LoraFineTuner.DEFAULT_SYSTEM_MESSAGE)

        if os.environ.get('LOCAL_RANK', '0') == '0':
            print(f"Using System Message: \"{self.system_message[:100]}...\"")
        #print(f"Using System Message: \"{self.system_message[:100]}...\"")
        
        self.model = None
        self.tokenizer = None
        self.trainer = None
        self.tokenized_datasets = {}

    @classmethod
    def from_yaml(cls, config_path: str):
        if os.environ.get('LOCAL_RANK', '0') == '0':
            print(f"Loading configuration from {config_path}...")
        try:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            return cls(config)
        except FileNotFoundError:
            if os.environ.get('LOCAL_RANK', '0') == '0':
                print(f"Error: Configuration file not found at {config_path}")
            raise
        except Exception as e:
            if os.environ.get('LOCAL_RANK', '0') == '0':
                print(f"Error loading or parsing the YAML file: {e}")
            raise

    def _setup_model_and_tokenizer(self):
        if os.environ.get('LOCAL_RANK', '0') == '0':
            print("Setting up model and tokenizer...")

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_config['name'],
            device_map=None,
            torch_dtype=getattr(torch, self.model_config['torch_dtype']),
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_config['name'])

        # if self.tokenizer.pad_token is None:
        #     self.tokenizer.pad_token = self.tokenizer.eos_token
        #     self.model.config.pad_token_id = self.model.config.eos_token_id
        self.tokenizer.add_special_tokens({"pad_token": "<|reserved_special_token_0|>"})
        self.model.resize_token_embeddings(len(self.tokenizer))
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        
        self.tokenizer.padding_side = "right"

        if os.environ.get('LOCAL_RANK', '0') == '0':
            print("Model and tokenizer loaded.")

        if hasattr(self.model, 'hf_device_map'):
            print("Model device map:", self.model.hf_device_map)
        
    def _to_chat_format(self, context, question, answer):
        """Convert data to chat format"""
        user_content = f"Context:\n{context}\n\nQuestion:\n{question}"
        clean_answer = answer.strip()
        chat = [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": clean_answer}
        ]
        return chat

    def _tokenize_function(self, examples):
        all_full_texts = []
        all_prompt_texts = []
        
        for i in range(len(examples['context'])):
            chat_messages = self._to_chat_format(
                examples['context'][i],
                examples['question'][i],
                examples['answer'][i]
            )
    
            full_text = self.tokenizer.apply_chat_template(
                chat_messages,
                tokenize=False,
                add_generation_prompt=False
            ).strip()
            # full_text = full_text.strip()
            # if not full_text.endswith(self.tokenizer.eos_token):
            #     full_text += self.tokenizer.eos_token
            all_full_texts.append(full_text)
    
            prompt_messages = chat_messages[:-1]  # Remove assistant message
            prompt_text = self.tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True  # Add generation prompt for assistant
            )
            all_prompt_texts.append(prompt_text)
    
        # Tokenize all full texts (EOS should now be included)
        tokenized_full = self.tokenizer(
            all_full_texts,
            truncation=True,
            max_length=self.data_config['max_len'],
            padding="max_length",
            return_tensors=None,
            add_special_tokens=False
        )

        eos_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        eos_missing_count = 0
        for i, input_ids in enumerate(tokenized_full['input_ids']):
            actual_length = sum(tokenized_full['attention_mask'][i])  # Non-padded sequence length
            if eos_id not in input_ids[:actual_length]:
                print(f"Warning: Example {i} missing EOT after tokenization (length: {actual_length})")
                eos_missing_count += 1
        if eos_missing_count > 0:
            print(f"{eos_missing_count}/{len(tokenized_full['input_ids'])} examples missing EOT! Consider reviewing filtering.")
        
        # Tokenize prompts to get lengths for masking
        tokenized_prompts = self.tokenizer(
            all_prompt_texts,
            add_special_tokens=False,
            truncation=True,
            max_length=self.data_config['max_len'],
        )
        prompt_lengths = [len(ids) for ids in tokenized_prompts['input_ids']]
    
        # Process labels - check if EOS tokens are preserved after tokenization
        labels = []
        input_ids_batch = tokenized_full['input_ids']
        attention_mask_batch = tokenized_full['attention_mask']
        eos_missing_count = 0
        truncated_eos_count = 0
    
        for i in range(len(input_ids_batch)):
            input_ids = input_ids_batch[i]
            prompt_length = prompt_lengths[i]
            attention_mask = attention_mask_batch[i]
    
            # Create labels: mask prompt tokens and pad tokens
            example_labels = list(input_ids)
            actual_sequence_length = sum(attention_mask)
            for j in range(len(example_labels)):
                if j < prompt_length or j>=actual_sequence_length:
                    example_labels[j] = -100
    
            labels.append(example_labels)
    
        tokenized_full['labels'] = labels
        # for i, label in enumerate(labels):
        #     answer_labels = [token for token in label if token != -100]
        #     if self.tokenizer.eos_token_id not in answer_labels:
        #         print(f"Warning: EOS token missing in example {i+1}")
            
        # print(tokenized_full['labels'][0])
        return tokenized_full

    def _prepare_dataset(self, dataset):
        if os.environ.get('LOCAL_RANK', '0') == '0':
            print("Preparing and tokenizing dataset...")

        self.tokenized_datasets['train'] = dataset['train'].map(
            self._tokenize_function,
            batched=True,
            remove_columns=dataset['train'].column_names,
            desc="Tokenizing train dataset"
        )
        self.tokenized_datasets['validation'] = dataset['validation'].map(
            self._tokenize_function, 
            batched=True,
            remove_columns=dataset['validation'].column_names,
            desc="Tokenizing validation dataset"
        )

    def _apply_peft(self):
        if os.environ.get('LOCAL_RANK', '0') == '0':
            print("Applying PEFT LoRA configuration...")

        #self.model = prepare_model_for_kbit_training(self.model)
            
        lora_config = LoraConfig(**self.lora_config)
        self.model = get_peft_model(self.model, lora_config)
        self.model.enable_input_require_grads()

        if os.environ.get('LOCAL_RANK', '0') == '0':
            self.model.print_trainable_parameters()

    def _initialize_trainer(self):

        if os.environ.get('LOCAL_RANK', '0') == '0':
            print("Initializing Trainer...")
            
        training_args = TrainingArguments(**self.training_args_dict)

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
            pad_to_multiple_of=8
        )

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.tokenized_datasets['train'],
            eval_dataset=self.tokenized_datasets['validation'],
            data_collator=data_collator,
        )

        if self.trainer.is_world_process_zero():
            print("Trainer initialized with DataCollatorForLanguageModeling.")

    def train(self, dataset):
        """
        Args:
            dataset (DatasetDict): The dataset dictionary with 'train' and 'validation' splits.
                                  Expected columns: 'context', 'question', 'answer'
        """

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        validation_data = dataset['validation']
        self.validation_examples = list(zip(validation_data['context'], validation_data['question']))
            
        self._setup_model_and_tokenizer()
        self._prepare_dataset(dataset)
        self._apply_peft()
        self._initialize_trainer()

        if self.trainer.is_world_process_zero():
            print("\nStarting training...")
            
        self.trainer.train()

        if self.trainer.is_world_process_zero():
            print("Training finished successfully.")
            final_output_dir = self.training_args_dict['output_dir']
            print(f"Saving final adapter model to {final_output_dir}")
            self.trainer.save_model(final_output_dir)