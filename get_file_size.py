from tqdm import tqdm
import requests
import time
from urllib.parse import quote

def fetch_repo_files_with_sizes(repo_id, repo_type="model", revision="main", token=HF_TOKEN):
    BASE_URL = "https://huggingface.co"
    encoded_repo_id = quote(repo_id, safe="")
    encoded_revision = quote(revision, safe="")

    tree_url = f"{BASE_URL}/api/{repo_type}s/{encoded_repo_id}/tree/{encoded_revision}"
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    while True:
        try:
            response = requests.get(tree_url, params={"recursive": True, "expand": True}, headers=headers, timeout=30)
            if response.status_code == 200:
                files_data = response.json()
                return [{"path": file["path"], "size": file["size"]}
                        for file in files_data if file["type"] == "file"]
            elif response.status_code == 429:
                print("Rate limit reached. Sleeping for 10s...")
                time.sleep(10)
            else:
                print(f"Failed to fetch files for {repo_id}. Status code: {response.status_code}")
                return []
        except Exception as e:
            print(f"Error fetching files for {repo_id}: {e}")
            return []