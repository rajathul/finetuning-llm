from iris_llm.models.huggingface import HuggingFaceLLM, LLMMessage, MessageRole
from iris_llm.config.template_loader import TemplateLoader, Templates

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from tqdm.auto import tqdm

class RAGEvaluator:
    """
    A class that takes a model, set of metrics, prompt template and run an evaluation over a dataset.
    Default model for evaluation is Llama 3.1 8B Instruct
    """
    DEFAULT_SYSTEM_MESSAGE = "You are a helpful assistant. Answer the user's question using the provided contexts accurately."
    
    def __init__(self, metrics: List[Any], model: Optional[HuggingFaceLLM] = None, system_message: Optional[str] = None):
        if model is None:
            print("Evaluating the default model: meta-llama/Meta-Llama-3.1-8B-Instruct")
            self.model = HuggingFaceLLM(model_name_or_path="meta-llama/Meta-Llama-3.1-8B-Instruct")
        else:
            print("Evaluating the given model")
            self.model = model

        if system_message is None:
            self.system_message = RAGEvaluator.DEFAULT_SYSTEM_MESSAGE
            print(f"Using Default System Message: \"{self.system_message[:100]}...\"")
        else:
            self.system_message = system_message
            print(f"Using System Message: \"{self.system_message[:100]}...\"")
            
        self.metrics = metrics
        self.results_df = pd.DataFrame()

    
    def _create_messages(self, context: str, question: str) -> List[LLMMessage]:
        """
        Create LLM Message from the dataset
        """
        user_prompt = f"Context:\n{context}\n\nQuestion:\n{question}"
        
        messages = [
            LLMMessage(role=MessageRole.SYSTEM, content=self.system_message),
            LLMMessage(role=MessageRole.USER, content=user_prompt)
        ]
        
        return messages

        
    def run(self, dataset, generation_args: Optional[Dict] = None, limit: Optional[int] = None):
        """
        Pass the test dataset for evaluation.
        Optional parameter limit specifies the number of answers to evaluate, if the whole dataset need not be evaluated
        """
        results_list = []
        num_items = len(dataset)
        if limit and limit < num_items:
            num_items = limit

        for i in range(num_items):
            test_data = dataset[i]
            print(f"Evaluating Answer {i+1}/{num_items}...", end="")
            
            messages = self._create_messages(test_data['context'], test_data['question'])
            chat_result = self.model.chat(messages=messages, generation_args=generation_args)
            generated_answer = chat_result.get("text")
            row_data = {
                'context': test_data['context'],
                'question': test_data['question'],
                'generated_answer': generated_answer,
                'ground_truth': test_data['answer']
            }
        
            for m in self.metrics:
                try:
                    if m.name in ["AlpacaEval"]:
                        score = m.evaluate(answer=generated_answer, correct_answer=test_data['answer'], question=test_data['question'], context=test_data['context'])
                    elif m.name in ["LocalContextSensitivity", "ChunkingContextSensitivity", "TonicAnswerConsistency"]:
                        score = m.evaluate(answer=generated_answer, question=test_data['question'], context=test_data['context'])
                    else:
                        score = m.evaluate(answer=generated_answer, correct_answer=test_data['answer'])
            
                    row_data[m.name] = score['score'] if isinstance(score, dict) else score
                except Exception as e:
                    print(f"Could not evaluate metric {m.name}. Error: {e}")
                    row_data[m.name] = None
        
            results_list.append(row_data)
            print("Done!")

        self.results_df = pd.DataFrame(results_list)
        return self.results_df

    def save_results(self, filepath: str = "evaluation_results.csv"):
        if self.results_df.empty:
            print("No results to save. Please run the evaluation first.")
            return
        self.results_df.to_csv(filepath, index=False)
        print(f"Results saved to {filepath}")