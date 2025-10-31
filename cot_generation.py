from datasets import load_dataset, DatasetDict, Dataset
from openai import OpenAI
import time
import random
from tqdm import tqdm

client = OpenAI()

def create_instruction(example):
    question = example['question']
    contexts = example['contexts']
    answer = example['answer']

    if not isinstance(contexts, list):
        print("Contexts is not a list, converting to list.")
        contexts = [contexts]

    formatted_contexts = "\n".join(f"- {ctx}" for ctx in contexts)

    # Create the instruction string
    instruction = (
        f"Question: {question}\n\n"
        f"Contexts:\n{formatted_contexts}\n\n"
        f"Answer: {answer}\n\n"
        "Instruction: Given the question, list of contexts and answer above, provide a logical reasoning for that answer from the list of contexts. Also note that some of the contexts may not provide the reasoning for the answer. Please use the format of: ##Reason: {reason}"
    )
    
    return {"instruction": instruction}


def generate_cot_reason(instruction, model="gpt-4.1-mini", max_retries=3):
    """Generate Chain-of-Thought reasoning using OpenAI API"""
    for attempt in range(max_retries):
        try:
            response = client.responses.create(
                model=model,
                input=instruction,
            )
            return response.output_text.strip()
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return "##Reason: Failed to generate reasoning due to API error."
    
def process_dataset_with_openai(dataset, original_dataset):
    """Process dataset samples through OpenAI API"""
    results = []
    
    for i, example in enumerate(tqdm(dataset, desc="Generating CoT")):
        instruction = example['instruction']
        reason = generate_cot_reason(instruction)

        original_example = original_dataset[i]
        
        results.append({
            'question': original_example['question'],
            'contexts': original_example['contexts'],
            'answer': original_example['answer'],
            'reason': reason
        })

        time.sleep(0.1)
    
    return Dataset.from_list(results)

def sample_dataset_splits(full_dataset, train_size=2000, val_size=200, test_size=200):
    """Sample dataset into train/val/test splits"""
    total_size = len(full_dataset)
    sample_size = train_size + val_size + test_size
    
    if sample_size > total_size:
        print(f"Warning: Requested {sample_size} samples but only {total_size} available")
        sample_size = total_size
    
    # Create random indices
    indices = list(range(total_size))
    random.seed(42)
    random.shuffle(indices)
    
    # Sample indices
    sampled_indices = indices[:sample_size]
    train_indices = sampled_indices[:train_size]
    val_indices = sampled_indices[train_size:train_size + val_size]
    test_indices = sampled_indices[train_size + val_size:train_size + val_size + test_size]
    
    # Create splits
    train_dataset = full_dataset.select(train_indices)
    val_dataset = full_dataset.select(val_indices)
    test_dataset = full_dataset.select(test_indices)
    
    return {
        'train': train_dataset,
        'validation': val_dataset,
        'test': test_dataset
    }

if __name__ == "__main__":

    try:
        bioasq_with_distractors = load_dataset("athulrajthesis/bioasq_qustion_answer_context_with_distractors")
    except Exception as e:
        raise(f"Error loading dataset: {e}")
    
    sampled_splits = sample_dataset_splits(bioasq_with_distractors['train'], train_size=5, val_size=1, test_size=1)

    processed_splits = {}
    
    for split_name, dataset in sampled_splits.items():
        print(f"\nProcessing {split_name} split ({len(dataset)} samples)...")
        
        # Create instructions
        instruction_dataset = dataset.map(create_instruction)
        
        # Generate CoT reasoning
        processed_dataset = process_dataset_with_openai(instruction_dataset, dataset)
        
        processed_splits[split_name] = processed_dataset
        
        # Save intermediate results
        processed_dataset.save_to_disk(f"bioasq_cot_{split_name}")
        print(f"Saved {split_name} split to bioasq_cot_{split_name}")
    
    # Create final dataset dict
    final_dataset = DatasetDict(processed_splits)
    
    # Save final dataset
    final_dataset.save_to_disk("bioasq_cot_final_dataset")