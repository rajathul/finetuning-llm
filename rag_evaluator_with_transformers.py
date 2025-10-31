import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import pandas as pd
from typing import List, Dict, Any, Optional, Union
from datasets import Dataset, DatasetDict
from transformers import StoppingCriteria, StoppingCriteriaList
from alpaca_eval import evaluate
from alpaca_eval.annotators import PairwiseAnnotator

class CustomStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, stop_strings):
        self.tokenizer = tokenizer
        self.stop_strings = stop_strings
    
    def __call__(self, input_ids, scores, **kwargs):
        # Decode the last few tokens to check for stop strings
        for i in range(input_ids.shape[0]):
            last_tokens = input_ids[i][-20:]  # Check last 20 tokens
            decoded = self.tokenizer.decode(last_tokens, skip_special_tokens=True)
            for stop_string in self.stop_strings:
                if stop_string in decoded:
                    return True
        return False

        
class RAGEvaluator:
    """
    A class that takes a model to be evaluated, set of metrics, system message(optional) and run evaluation over a dataset.
    Default model for evaluation is Llama 3.1 8B Instruct
    """
    DEFAULT_SYSTEM_MESSAGE = "You are a helpful assistant. Answer the user's question using the provided contexts accurately."
    
    def __init__(self, metrics: List[Any],
                 model_name_or_path: Optional[str] = None,
                 tokenizer_name_or_path: Optional[str] = None,
                 peft_adapter_path: Optional[str] = None,
                 system_message: Optional[str] = None,
                 model_kwargs: Optional[Dict] = None,
                 tokenizer_kwargs: Optional[Dict] = None,
                 batch_size: int = 8,
                 question_col: str = 'question',
                 context_col: str = 'context',
                 answer_col: str = 'answer'):
        
        if model_name_or_path is None:
            print("No model specified! Using the default model: meta-llama/Meta-Llama-3.1-8B-Instruct")
            model_name_or_path = "meta-llama/Meta-Llama-3.1-8B-Instruct"

        print(f"Initialising RAGEvaluator with model: {model_name_or_path}")
        model_kwargs = model_kwargs or {}
        tokenizer_kwargs = tokenizer_kwargs or {}

        if "device_map" not in model_kwargs:
            model_kwargs["device_map"] = "auto"
        if "torch_dtype" not in model_kwargs:
            model_kwargs["torch_dtype"] = torch.bfloat16
        if tokenizer_name_or_path is None:
            tokenizer_name_or_path = model_name_or_path

        print("Loading tokenizer...", end="")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, **tokenizer_kwargs)
        self.tokenizer.padding_side = 'left'
        print("Done!")
        
        print("Loading base model...", end="")
        base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
        #base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch.bfloat16).to(torch.device("cuda:2"))
        print("Done!")

        if peft_adapter_path:
            print(f"Loading and applying PEFT adapter from: {peft_adapter_path}...", end="")
            self.model = PeftModel.from_pretrained(base_model, peft_adapter_path)
            self.model = self.model.merge_and_unload()
            print("Done!")
        else:
            print("No PEFT adapter specified. Using the base model.")
            self.model = base_model
            
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            print("Tokenizer's pad_token has been set to eos_token.")
            
        if system_message is None:
            self.system_message = RAGEvaluator.DEFAULT_SYSTEM_MESSAGE
            print(f"Using Default System Message: \"{self.system_message[:100]}...\"")
        else:
            self.system_message = system_message
            print(f"Using System Message: \"{self.system_message[:100]}...\"")
            
        self.default_gen_args = {
            'max_new_tokens': 512,
            #'repetition_penalty': 1.15,
            'do_sample': True,
            'temperature': 0.2,
            'top_p': 0.9,
            'pad_token_id': self.tokenizer.pad_token_id,
            'eos_token_id': self.tokenizer.eos_token_id,
        }
        self.metrics = metrics

        self.batch_size = batch_size
        self.results_df = pd.DataFrame()

        self.question_col = question_col
        self.context_col = context_col
        self.answer_col = answer_col
        print("RAGEvaluator initialized successfully.")

    def _validate_dataset(self, dataset: Union[List[Dict], Dataset]):
        """Validate that dataset has required fields"""
        required_fields = ['context', 'question']
        if not dataset:
            raise ValueError("Dataset is empty")
        
        sample = dataset[0]
        missing_fields = [field for field in required_fields if field not in sample]
        if missing_fields:
            raise ValueError(f"Dataset missing required fields: {missing_fields}")

    def _prepare_prompts(self, batch_data: Union[List[Dict], Dataset]) -> List[str]:
        prompts = []
        for item in batch_data:
            user_content = f"Context:\n{item['context']}\n\nQuestion:\n{item['question']}"
            chat_messages = [
                {"role": "system", "content": self.system_message},
                {"role": "user", "content": user_content},
            ]
            prompt = self.tokenizer.apply_chat_template(
                chat_messages,
                tokenize=False,
                add_generation_prompt=True
            )
            prompts.append(prompt)

        return prompts

    def _generate_batch(self, prompts: List[str], generation_args: Dict) -> List[str]:
        
        if 'eos_token_id' not in generation_args:
            generation_args['eos_token_id'] = self.tokenizer.eos_token_id

        inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                #stopping_criteria=stopping_criteria,
                **generation_args
            )

        input_lengths = inputs["input_ids"].shape[1]
        generated_ids = outputs[:, input_lengths:]
        generated_answers = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

        return generated_answers

    def _evaluate_batch(self, batch_data: Union[List[Dict], Dataset], generated_answers: List[str]) -> List[Dict]:
        batch_results = []
        for item, generated_answer in zip(batch_data, generated_answers):
            row_data = {
                'context': item['context'],
                'question': item['question'],
                'generated_answer': generated_answer,
                'ground_truth': item.get('answer', None)
            }

            for m in self.metrics:
                if m.name == "AlpacaEval2":
                    continue
                try:
                    if m.name in ["AlpacaEval", "PrometheusFaithfulness", "PrometheusCoherence"]:
                        score = m.evaluate(answer=generated_answer, correct_answer=item['answer'], question=item['question'], context=item['context'])
                    elif m.name in ["LocalContextSensitivity", "ChunkingContextSensitivity", "TonicAnswerConsistency"]:
                        score = m.evaluate(answer=generated_answer, question=item['question'], context=item['context'])
                    elif m.name in ["ExactMatch", "F1Score"]:
                        score = m.evaluate(answer=[generated_answer], correct_answer=[item['answer']])
                    else:
                        score = m.evaluate(answer=generated_answer, correct_answer=item['answer'])
            
                    row_data[m.name] = score['score'] if isinstance(score, dict) else score
                except Exception as e:
                    print(f"Could not evaluate metric {m.name}. Error: {e}")
                    row_data[m.name] = None
            batch_results.append(row_data)

        return batch_results
            
    def run(self, dataset, generation_args: Optional[Dict] = None, limit: Optional[int] = None):
        """
        Pass the test dataset for evaluation.
        Optional parameter limit specifies the number of answers to evaluate, if the whole dataset need not be evaluated
        """
        dataset_to_process = dataset
        if isinstance(dataset, DatasetDict):
            raise TypeError("A DatasetDict was passed. Please select a split to evaluate, e.g., `dataset['test']`.")

        if limit and limit < len(dataset):
            if isinstance(dataset, Dataset):
                dataset_to_process = dataset.select(range(limit))
            else:
                dataset_to_process = dataset[:limit]

        self._validate_dataset(dataset_to_process)

        total_items = len(dataset_to_process)
        print(f"Starting evaluation for {total_items} items with batch size {self.batch_size}...")

        gen_args = self.default_gen_args #{**self.default_gen_args, **(generation_args or {})}
        all_results = []

        total_batches = (total_items + self.batch_size - 1) // self.batch_size

        for i in range(0, total_items, self.batch_size):
            current_batch_num = (i // self.batch_size) + 1
            batch_end = min(i + self.batch_size, total_items)

            print(f"--> Processing batch {current_batch_num}/{total_batches} (items {i+1}-{batch_end})...")

            if isinstance(dataset_to_process, Dataset):
                batch_data = dataset_to_process.select(range(i, batch_end))
            else:
                batch_data = dataset_to_process[i:batch_end]
                
            prompts = self._prepare_prompts(batch_data)
            generated_answers = self._generate_batch(prompts, gen_args)
            batch_results = self._evaluate_batch(batch_data, generated_answers)
            all_results.extend(batch_results)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        print("Evaluation Complete!")
        self.results_df = pd.DataFrame(all_results)
        return self.results_df

    def save_results(self, filepath: str = "evaluation_results.csv"):
        if self.results_df.empty:
            print("No results to save. Please run the evaluation first.")
            return
        self.results_df.to_csv(filepath, index=False)
        print(f"Results saved to {filepath}")
