import json
import numpy as np
from datasets import load_dataset, Dataset, DatasetDict, Features, Value
from transformers import AutoTokenizer
from typing import Union, Dict, Any, Optional, List
import os

def get_bioasq_dataset(
    file_path: str = "bioasq_dataset/training13b.json", 
    train_size: int = 2000, 
    val_size: int = 200, 
    test_size: int = 200,
    tokenizer_name: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
    std_dev_threshold: float = 2.5
):
    """
    Load dataset and filter by token count (with standard deviation threshold) before splitting.
    
    Args:
        file_path: Path to the JSON file
        train_size: Number of training samples
        val_size: Number of validation samples  
        test_size: Number of test samples
        tokenizer_name: Name of tokenizer to use for counting tokens
        std_dev_threshold: Number of standard deviations from mean to use as threshold
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    dataset_features = Features({
        'question': Value('string'),
        'context': Value('string'),
        'answer': Value('string'),
        'total_tokens': Value('int32')
    })

    raw_bioasq_dataset = Dataset.from_generator(
        generator=yield_processed_example_with_tokens, 
        features=dataset_features, 
        gen_kwargs={"filepath": file_path, "tokenizer": tokenizer}
    )

    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Original dataset size: {len(raw_bioasq_dataset)}")

    token_counts = raw_bioasq_dataset['total_tokens']
    mean_tokens = np.mean(token_counts)
    std_tokens = np.std(token_counts)

    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Token count statistics:")
        print(f"  Mean: {mean_tokens:.2f}")
        print(f"  Standard deviation: {std_tokens:.2f}")
        print(f"  Min: {min(token_counts)}")
        print(f"  Max: {max(token_counts)}")

    lower_bound = mean_tokens - (std_dev_threshold * std_tokens)
    upper_bound = mean_tokens + (std_dev_threshold * std_tokens)

    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Filtering bounds ({std_dev_threshold} std devs):")
        print(f"  Lower bound: {lower_bound:.2f}")
        print(f"  Upper bound: {upper_bound:.2f}")

    def is_within_bounds(example):
        return lower_bound <= example['total_tokens'] <= upper_bound
    
    filtered_dataset = raw_bioasq_dataset.filter(is_within_bounds)
    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Filtered dataset size: {len(filtered_dataset)}")
        print(f"Removed {len(raw_bioasq_dataset) - len(filtered_dataset)} samples")

    total_needed = train_size + val_size + test_size
    if len(filtered_dataset) < total_needed:
        if os.environ.get('LOCAL_RANK', '0') == '0':
            print(f"Warning: Only {len(filtered_dataset)} samples available after filtering, but {total_needed} requested.")
            print("Consider reducing sample sizes or adjusting the std_dev_threshold.")
    

    total_rows = len(filtered_dataset)
    seed = 42
    np.random.seed(seed)
    shuffled_indices = np.random.permutation(total_rows)

    actual_train_size = min(train_size, len(shuffled_indices))
    actual_val_size = min(val_size, len(shuffled_indices) - actual_train_size)
    actual_test_size = min(test_size, len(shuffled_indices) - actual_train_size - actual_val_size)
    
    train_indices = shuffled_indices[:actual_train_size]
    val_indices = shuffled_indices[actual_train_size:actual_train_size + actual_val_size]
    test_indices = shuffled_indices[actual_train_size + actual_val_size:actual_train_size + actual_val_size + actual_test_size]
    
    train_dataset = filtered_dataset.select(train_indices)
    val_dataset = filtered_dataset.select(val_indices)
    test_dataset = filtered_dataset.select(test_indices)

    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Final split sizes:")
        print(f"  Train: {len(train_dataset)}")
        print(f"  Validation: {len(val_dataset)}")
        print(f"  Test: {len(test_dataset)}")

    train_dataset = train_dataset.remove_columns(['total_tokens'])
    val_dataset = val_dataset.remove_columns(['total_tokens'])
    test_dataset = test_dataset.remove_columns(['total_tokens'])
    
    final_bioasq_dataset = DatasetDict({
        'train': train_dataset,
        'validation': val_dataset,
        'test': test_dataset
    })
    
    return final_bioasq_dataset


def yield_processed_example_with_tokens(filepath, tokenizer):
    """
    Generator that yields processed examples with token counts.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
        for question_item in data.get("questions", []):
            question = question_item.get('body', "")
        
            context_texts = []
            for snippet in question_item.get('snippets', []):
                if snippet and 'text' in snippet:
                    context_texts.append(snippet['text'])
            context = " ".join(context_texts).strip()
            ideal_answer_list = question_item.get('ideal_answer', [])
            answer = " ".join(ideal_answer_list).strip()
        
            if question and answer and context:
                full_text = f"Question: {question}\nContext: {context}\nAnswer: {answer}"
                tokens = tokenizer.encode(full_text, add_special_tokens=True)
                total_tokens = len(tokens)
                
                yield {
                    "question": question,
                    "context": context,
                    "answer": answer,
                    "total_tokens": total_tokens
                }
            else:
                print(f"Skipping item due to missing data: ID {question_item.get('id')}")

def serialize_table_to_markdown(table: List[List[str]]) -> str:
    """
    Converts a table from a list of lists format into a Markdown string.
    
    Args:
        table: A list of lists representing the table rows.
    
    Returns:
        A string with the table formatted in Markdown.
    """
    if not table:
        return ""
        
    header = table[0]
    header_line = "| " + " | ".join(map(str, header)) + " |"
    
    separator_line = "| " + " | ".join(["---"] * len(header)) + " |"
    
    rows_lines = []
    for row in table[1:]:
        rows_lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
        
    return "\n".join([header_line, separator_line] + rows_lines)

def process_finqa_item(item: Dict[str, Any]) -> Dict[str, str]:
    """
    Processes a single entry from the FinQA dataset into a 
    (context, question, answer) dictionary.
    
    Args:
        item: A dictionary representing one FinQA data point.
        
    Returns:
        A dictionary with 'context', 'question', and 'answer' keys.
    """
    pre_text = "\n".join(item.get("pre_text", []))
    post_text = "\n".join(item.get("post_text", []))
    
    table_md = serialize_table_to_markdown(item.get("table", []))
    
    # Combine all parts into a single context string
    context = f"{pre_text}\n\n{table_md}\n\n{post_text}".strip()
    
    question = item["qa"]["question"]
    answer = str(item["qa"]["answer"])
    
    return {
        "context": context,
        "question": question,
        "answer": answer
    }

def yield_processed_finqa_example_with_tokens(filepath, tokenizer):
    """
    Generator that loads, processes, and yields FinQA examples with token counts.
    
    This is designed to be used with `datasets.Dataset.from_generator`.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        finqa_data = json.load(f)
        for item in finqa_data:
            # Use the existing processing function to get clean data
            processed_data = process_finqa_item(item)
            question = processed_data["question"]
            context = processed_data["context"]
            answer = processed_data["answer"]
    
            # Ensure we have all necessary components before yielding
            if question and answer and context:
                full_text = f"Question: {question}\nContext: {context}\nAnswer: {answer}"
                tokens = tokenizer.encode(full_text, add_special_tokens=True)
                total_tokens = len(tokens)
                
                yield {
                    "question": question,
                    "context": context,
                    "answer": answer,
                    "total_tokens": total_tokens
                }
            else:
                # Optional: log if an item is skipped due to missing data
                print(f"Skipping FinQA item due to missing data: ID {item.get('id')}")

def get_finqa_dataset(
    file_path: str = "FinQA_dataset/train.json", 
    train_size: int = 2000, 
    val_size: int = 200, 
    test_size: int = 200,
    tokenizer_name: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
    std_dev_threshold: float = 2.5
):
    """
    Load FinQA dataset, filter by token count (with standard deviation threshold) before splitting.
    
    Args:
        file_path: Path to the FinQA JSON file
        train_size: Number of training samples
        val_size: Number of validation samples  
        test_size: Number of test samples
        tokenizer_name: Name of tokenizer to use for counting tokens
        std_dev_threshold: Number of standard deviations from mean to use as threshold
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset_features = Features({
        'question': Value('string'),
        'context': Value('string'),
        'answer': Value('string'),
        'total_tokens': Value('int32')
    })

    raw_finqa_dataset = Dataset.from_generator(
        generator=yield_processed_finqa_example_with_tokens, 
        features=dataset_features, 
        gen_kwargs={"filepath": file_path, "tokenizer": tokenizer}
    )

    if os.environ.get('LOCAL_RANK', '0') == '0':
        print("--- Processing FinQA Dataset ---")
        print(f"Original dataset size: {len(raw_finqa_dataset)}")

    token_counts = raw_finqa_dataset['total_tokens']
    mean_tokens = np.mean(token_counts)
    std_tokens = np.std(token_counts)

    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Token count statistics:")
        print(f"  Mean: {mean_tokens:.2f}")
        print(f"  Standard deviation: {std_tokens:.2f}")
        print(f"  Min: {min(token_counts)}")
        print(f"  Max: {max(token_counts)}")

    lower_bound = mean_tokens - (std_dev_threshold * std_tokens)
    upper_bound = mean_tokens + (std_dev_threshold * std_tokens)

    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Filtering bounds ({std_dev_threshold} std devs):")
        print(f"  Lower bound: {max(0, lower_bound):.2f}")
        print(f"  Upper bound: {upper_bound:.2f}")

    def is_within_bounds(example):
        return lower_bound <= example['total_tokens'] <= upper_bound
    
    filtered_dataset = raw_finqa_dataset.filter(is_within_bounds, num_proc=4)
    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Filtered dataset size: {len(filtered_dataset)}")
        print(f"Removed {len(raw_finqa_dataset) - len(filtered_dataset)} samples as outliers.")

    total_needed = train_size + val_size + test_size
    if len(filtered_dataset) < total_needed:
        if os.environ.get('LOCAL_RANK', '0') == '0':
            print(f"Warning: Only {len(filtered_dataset)} samples available after filtering, but {total_needed} requested.")
            print("Consider reducing sample sizes or adjusting the std_dev_threshold.")

    shuffled_dataset = filtered_dataset.shuffle(seed=42)
    
    # Select train, validation, and test splits
    train_dataset = shuffled_dataset.select(range(min(train_size, len(shuffled_dataset))))
    
    val_start_index = len(train_dataset)
    remaining_dataset = shuffled_dataset.select(range(val_start_index, len(shuffled_dataset)))
    val_dataset = remaining_dataset.select(range(min(val_size, len(remaining_dataset))))

    test_start_index = len(val_dataset)
    remaining_for_test = remaining_dataset.select(range(test_start_index, len(remaining_dataset)))
    test_dataset = remaining_for_test.select(range(min(test_size, len(remaining_for_test))))


    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Final split sizes:")
        print(f"  Train: {len(train_dataset)}")
        print(f"  Validation: {len(val_dataset)}")
        print(f"  Test: {len(test_dataset)}")

    train_dataset = train_dataset.remove_columns(['total_tokens'])
    val_dataset = val_dataset.remove_columns(['total_tokens'])
    test_dataset = test_dataset.remove_columns(['total_tokens'])
    
    final_finqa_dataset = DatasetDict({
        'train': train_dataset,
        'validation': val_dataset,
        'test': test_dataset
    })
    
    return final_finqa_dataset

def get_aus_legal_qa_dataset(
    train_size: int = 1800,
    val_size: int = 120,
    test_size: int = 200,
    tokenizer_name: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
    std_dev_threshold: float = 2.5,
):
    """
    Process a Hugging Face DatasetDict by restructuring, tokenizing, filtering, and splitting.
    
    Args:
        dataset_dict: The input DatasetDict from load_dataset.
        train_size: Desired number of training samples.
        val_size: Desired number of validation samples.
        test_size: Desired number of test samples.
        tokenizer_name: Name of the tokenizer for counting tokens.
        std_dev_threshold: Standard deviation threshold for filtering.
        split_to_process: The name of the split to process from the input dict (e.g., 'train').
    """
    raw_dataset = load_dataset("isaacus/open-australian-legal-qa")
    dataset = raw_dataset['train']
    
    # 2. Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # 3. Restructure and add 'total_tokens' column using .map()
    # This replaces your `yield_processed_example_with_tokens` generator
    def restructure_and_tokenize(example):
        # The core logic: create 'context' from 'source'['text']
        context = example['source']['text']
        question = example['question']
        answer = example['answer']
        
        # Combine for token counting, same as your original function
        full_text = f"Question: {question}\nContext: {context}\nAnswer: {answer}"
        total_tokens = len(tokenizer.encode(full_text, add_special_tokens=True))
        
        # Return a dictionary with the new/modified columns
        return {
            'context': context,
            'total_tokens': total_tokens
        }

    # Use map to apply the function to every example in the dataset
    # This is much faster than iterating manually.
    # We keep the original columns for now and will remove them later.
    processed_dataset = dataset.map(restructure_and_tokenize)
    
    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Original dataset size: {len(processed_dataset)}")

    # 4. Calculate statistics and filter (same logic as before)
    token_counts = processed_dataset['total_tokens']
    mean_tokens = np.mean(token_counts)
    std_tokens = np.std(token_counts)

    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Token count statistics:")
        print(f"  Mean: {mean_tokens:.2f}")
        print(f"  Standard deviation: {std_tokens:.2f}")
        print(f"  Min: {min(token_counts)}")
        print(f"  Max: {max(token_counts)}")

    lower_bound = mean_tokens - (std_dev_threshold * std_tokens)
    upper_bound = mean_tokens + (std_dev_threshold * std_tokens)

    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Filtering bounds ({std_dev_threshold} std devs):")
        print(f"  Lower bound: {lower_bound:.2f}")
        print(f"  Upper bound: {upper_bound:.2f}")
        
    # Use .filter() to efficiently remove outliers
    filtered_dataset = processed_dataset.filter(
        lambda example: lower_bound <= example['total_tokens'] <= upper_bound
    )
    
    if os.environ.get('LOCAL_RANK', '0') == '0':
        print(f"Filtered dataset size: {len(filtered_dataset)}")
        print(f"Removed {len(processed_dataset) - len(filtered_dataset)} samples")

    # 5. Shuffle and split the data (same logic as before)
    total_needed = train_size + val_size + test_size
    if len(filtered_dataset) < total_needed:
        if os.environ.get('LOCAL_RANK', '0') == '0':
            print(f"Warning: Only {len(filtered_dataset)} samples available after filtering, but {total_needed} requested.")
    
    # We shuffle the entire filtered dataset before selecting indices
    filtered_dataset = filtered_dataset.shuffle(seed=42)

    # Select the subsets
    train_dataset = filtered_dataset.select(range(min(train_size, len(filtered_dataset))))
    
    val_start_index = len(train_dataset)
    val_end_index = val_start_index + val_size
    val_dataset = filtered_dataset.select(range(val_start_index, min(val_end_index, len(filtered_dataset))))
    
    test_start_index = val_end_index
    test_end_index = test_start_index + test_size
    test_dataset = filtered_dataset.select(range(test_start_index, min(test_end_index, len(filtered_dataset))))

    # 6. Final cleanup: remove unnecessary columns
    columns_to_keep = ['question', 'context', 'answer']
    
    train_dataset = train_dataset.remove_columns(
        [col for col in train_dataset.column_names if col not in columns_to_keep]
    )
    val_dataset = val_dataset.remove_columns(
        [col for col in val_dataset.column_names if col not in columns_to_keep]
    )
    test_dataset = test_dataset.remove_columns(
        [col for col in test_dataset.column_names if col not in columns_to_keep]
    )
    
    if os.environ.get('LOCAL_RANK', '0') == '0':
        print("\nFinal split sizes:")
        print(f"  Train: {len(train_dataset)}")
        print(f"  Validation: {len(val_dataset)}")
        print(f"  Test: {len(test_dataset)}")
        print(f"\nFinal features: {train_dataset.features}")


    final_dataset_dict = DatasetDict({
        'train': train_dataset,
        'validation': val_dataset,
        'test': test_dataset
    })
    
    return final_dataset_dict