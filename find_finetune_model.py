import os
import re
import mmap
import numpy as np
import safetensors.torch
import requests
from bs4 import BeautifulSoup
import time
import random
import requests
from bs4 import BeautifulSoup
import time
import random
import os
import yaml



def natural_sort_key(s):
    """
    Key function for natural sorting.
    Converts numeric parts of strings to integers for comparison.
    """
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', s)]

def read_and_save_tensors_to_bin_mmap(folder_path, output_bin=None):
    """
    Read all .safetensors files in the folder_path directory,
    sort them naturally, and generate a bin file using memory mapping.
    """
    if output_bin is None:
        output_bin = os.path.join(folder_path, "tensors_data.bin")
    
    all_tensors = {}
    total_size = 0
    
    # First pass: collect all tensors and calculate total size
    for file in os.listdir(folder_path):
        if file.endswith(".safetensors"):
            file_path = os.path.join(folder_path, file)
            
            # Read safetensors file
            tensors = safetensors.torch.load_file(file_path)
            
            # Store all tensors
            for key, tensor in tensors.items():
                all_tensors[key] = tensor
                # Accumulate size (bytes)
                total_size += tensor.numel() * tensor.element_size()
    
    if not all_tensors:
        print(f"No .safetensors files found in {folder_path}, skipping...")
        return None
    
    # Sort tensor names using natural sorting
    sorted_keys = sorted(all_tensors.keys(), key=natural_sort_key)
    
    # Use mmap to create memory-mapped file
    with open(output_bin, "wb") as f:
        # First create a file of sufficient size
        f.seek(total_size - 1)
        f.write(b'\0')
    
    # Use mmap to write data
    with open(output_bin, "r+b") as f:
        # Create memory mapping
        mm = mmap.mmap(f.fileno(), 0)
        
        offset = 0
        for key in sorted_keys:
            # Get tensor data
            tensor = all_tensors[key]
            data = tensor.numpy().tobytes()
            size = len(data)
            
            # Write data to mapped memory
            mm[offset:offset+size] = data
            offset += size
        
        # Flush mapped memory to disk
        mm.flush()
        mm.close()
    
    print(f"Tensor binary data saved to: {output_bin} (total size: {total_size} bytes)")
    return output_bin

def process_all_subfolders(main_folder):
    """
    Process all subfolders in the main_folder directory, and for each subfolder:
    - Read all safetensors files and generate a bin file
    """
    if not os.path.exists(main_folder):
        print(f"Main folder {main_folder} does not exist.")
        return
    
    for subfolder in os.listdir(main_folder):
        subfolder_path = os.path.join(main_folder, subfolder)
        
        if os.path.isdir(subfolder_path):  # Ensure it's a subdirectory
            print(f"Processing folder: {subfolder_path}")
            
            # Read safetensors and directly generate bin file
            read_and_save_tensors_to_bin_mmap(subfolder_path)
            
            # Optional: delete the original .safetensors files in the directory
            for file in os.listdir(subfolder_path):
                if file.endswith(".safetensors"):
                    os.remove(os.path.join(subfolder_path, file))
                    print(f"Removed: {os.path.join(subfolder_path, file)}")

def get_finetuned_models(base_model_id, max_page, start_page=0, save_to_file=None):
    """
    Crawl models fine-tuned from the specified base model ID within a specific page range
    
    Args:
        base_model_id (str): The base model ID (e.g., "meta-llama/Llama-3.1-8B")
        max_page (int): The maximum page number to crawl (inclusive)
        start_page (int, optional): The starting page number (default: 0)
        save_to_file (str, optional): Path to save the results. If None, results won't be saved.
        
    Returns:
        list: Contains all fine-tuned model names
    """
    base_url = "https://huggingface.co/models"
    params = {
        "other": f"base_model:finetune:{base_model_id}",
        "sort": "trending",
        "p": start_page  # Page number, starting from the specified start_page
    }
    
    all_models = []
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    }
    
    print(f"Starting to crawl models fine-tuned from {base_model_id}...")
    print(f"Will crawl from page {start_page} to page {max_page}")
    
    # Crawl all pages from start_page to max_page
    for current_page in range(start_page, max_page + 1):
        params["p"] = current_page
        print(f"Crawling page {current_page} of {max_page}...")
        
        # Add retry mechanism for robustness
        max_retries = 3
        for retry in range(max_retries):
            try:
                response = requests.get(base_url, params=params, headers=headers, timeout=30)
                response.raise_for_status()
                break
            except (requests.exceptions.RequestException, requests.exceptions.Timeout) as e:
                if retry < max_retries - 1:
                    wait_time = (retry + 1) * 5
                    print(f"Request failed, retrying in {wait_time} seconds: {e}")
                    time.sleep(wait_time)
                else:
                    print(f"Failed after {max_retries} retries: {e}")
                    raise
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Find model cards - try both selectors for robustness
        article_elements = soup.find_all('article', class_='overview-card-wrapper') 
        if not article_elements:
            article_elements = soup.find_all('article', {'data-test': 'model-card'})
        
        # Extract model names from each card
        page_models_count = 0
        for article in article_elements:
            # Try different ways to extract the model name
            header = article.find('header')
            if header:
                model_name = header.get_text(strip=True)
            else:
                # Alternative approach: look for the h4 element containing the model name
                name_element = article.find('h4')
                if name_element:
                    model_name = name_element.text.strip()
                else:
                    continue  # Skip if no name element found
                    
            if model_name and model_name not in all_models:
                all_models.append(model_name)
                page_models_count += 1
        
        print(f"Found {page_models_count} models on page {current_page}")
        
    
    print(f"Crawling completed, found {len(all_models)} models in total across {max_page - start_page + 1} pages.")
    
    # Save to file if specified
    if save_to_file is not None:
        # Create directory if it doesn't exist
        directory = os.path.dirname(save_to_file)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            
        with open(save_to_file, 'w', encoding='utf-8') as f:
            for model in all_models:
                f.write(f"{model}\n")
        print(f"Results saved to {save_to_file}")
    
    return all_models

def get_base_model_name(model_name, hf_token=None):
    """
    Extracts the base model name from a Hugging Face model's README.md file.
    
    Args:
        model_name (str): The name of the model (e.g., 'meta-llama/Llama-3.3-70B-Instruct')
        hf_token (str, optional): Hugging Face API token for accessing private or gated models
    
    Returns:
        str or None: The base model name if found, None otherwise.
    """
    # Construct the URL to the README.md file
    readme_url = f"https://huggingface.co/{model_name}/raw/main/README.md"
    
    try:
        # Prepare headers with auth token if provided
        headers = {}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
        
        # Fetch the README content
        response = requests.get(readme_url, headers=headers)
        response.raise_for_status()  # Raise an exception for HTTP errors
        readme_content = response.text
        
        # Try to parse as YAML front matter
        try:
            # Find YAML front matter between --- markers
            yaml_pattern = r"^---\s*(.*?)\s*---"
            yaml_match = re.search(yaml_pattern, readme_content, re.DOTALL)
            
            if yaml_match:
                yaml_content = yaml_match.group(1)
                metadata = yaml.safe_load(yaml_content)
                
                if 'base_model' in metadata:
                    base_model = metadata['base_model']
                    # Handle both list and string formats
                    if isinstance(base_model, list):
                        return base_model[0]
                    return base_model
        except Exception as e:
            print(f"YAML parsing error: {e}")
        
        # If YAML parsing fails or doesn't contain base_model, try regex patterns
        
        # Pattern for list format: base_model:\n- model_name
        list_pattern = r"base_model:\s*\n\s*-\s*([\w\-/\.]+)"
        list_match = re.search(list_pattern, readme_content)
        if list_match:
            return list_match.group(1)
        
        # Pattern for direct format: base_model: model_name
        direct_pattern = r"base_model:\s*([\w\-/\.]+)"
        direct_match = re.search(direct_pattern, readme_content)
        if direct_match:
            return direct_match.group(1)
        
        # If we reach here, no base model was found
        return None
        
    except requests.exceptions.RequestException as e:
        print(f"Error fetching README: {e}")
        return None

if __name__ == "__main__":
    base_model = "google/gemma-3-4b-it"
    max_page_to_crawl = 20               
    start_page_to_crawl = 0              
    output_file = "./gemma-3-4b-it_models.txt"
    
    models = get_finetuned_models(
        base_model_id=base_model,
        max_page=max_page_to_crawl,
        start_page=start_page_to_crawl,
        save_to_file=output_file
    )