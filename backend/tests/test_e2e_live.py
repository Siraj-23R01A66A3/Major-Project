import urllib.request
import json
import sys

base_url = 'http://127.0.0.1:8000/api'

def run():
    print("--- 1. Testing Health ---")
    req = urllib.request.urlopen(f'{base_url}/health')
    health = json.loads(req.read().decode('utf-8'))
    print("Health:", health)
    assert health["status"] == "healthy"

    print("\n--- 2. Testing Datasets Listing ---")
    req = urllib.request.urlopen(f'{base_url}/datasets')
    datasets = json.loads(req.read().decode('utf-8'))
    print(f"Found {len(datasets)} datasets registered in DB:")
    for d in datasets:
        print(f" - {d['name']}: {d['row_count']:,} rows, columns: {d['columns']}")
    train_ds = next(d for d in datasets if "train" in d["filename"])
    ds_id = train_ds["id"]

    print("\n--- 3. Testing Visualizations ---")
    req = urllib.request.urlopen(f'{base_url}/datasets/{ds_id}/visualizations')
    viz = json.loads(req.read().decode('utf-8'))
    print(f"Computed class distributions: {viz['class_distribution']}")
    print(f"Computed length bins: {len(viz['length_histogram'])} bins")
    print(f"Computed top terms: {[t['term'] for t in viz['top_terms'][:6]]}")

    print("\n--- 4. Testing 8-Step Cleaning Pipeline (Reference Image 1) ---")
    clean_payload = json.dumps({
        'handle_missing': True,
        'missing_strategy': 'drop',
        'handle_duplicates': True,
        'duplicate_subset': 'text_only',
        'handle_outliers': True,
        'min_char_length': 5,
        'max_char_length': 4000,
        'remove_outliers': False,
        'normalize_whitespace': True,
        'remove_html': True,
        'lowercase': False,
        'remove_urls': True,
        'preserve_punctuation': True,
        'encode_labels': True,
        'text_column': 'Description',
        'target_column': 'Class Index'
    }).encode('utf-8')

    req = urllib.request.Request(
        f'{base_url}/datasets/{ds_id}/clean',
        data=clean_payload,
        headers={'Content-Type': 'application/json'}
    )
    res = urllib.request.urlopen(req)
    clean_result = json.loads(res.read().decode('utf-8'))
    print(f"Cleaned dataset created: ID={clean_result['cleaned_dataset_id']}")
    print(f"Original rows: {clean_result['original_row_count']:,} -> Cleaned rows: {clean_result['cleaned_row_count']:,}")
    print(f"Duplicates removed: {clean_result['duplicates_removed']:,}")
    print(f"Label mapping generated: {clean_result['label_mapping']}")

    print("\n--- 5. Testing Stratified Splitting (Reference Image 2) ---")
    clean_id = clean_result['cleaned_dataset_id']
    split_payload = json.dumps({
        'train_ratio': 0.70,
        'val_ratio': 0.15,
        'test_ratio': 0.15,
        'random_seed': 42,
        'stratified': True,
        'small_data_subset_size': 50 # 50 examples for rapid minimal data verification
    }).encode('utf-8')

    req = urllib.request.Request(
        f'{base_url}/datasets/{clean_id}/split',
        data=split_payload,
        headers={'Content-Type': 'application/json'}
    )
    res = urllib.request.urlopen(req)
    split_result = json.loads(res.read().decode('utf-8'))
    print(f"Split created: ID={split_result['id']}")
    print(f"Train subset count: {split_result['train_count']}")
    print(f"Validation count: {split_result['val_count']}")
    print(f"Held-out Test count: {split_result['test_count']}")
    print(f"Class distribution across splits: {split_result['class_distribution']}")

    print("\n--- 6. Testing Hardware Telemetry ---")
    req = urllib.request.urlopen(f'{base_url}/models/hardware/info')
    hw = json.loads(req.read().decode('utf-8'))
    print("Compute Hardware:", hw)

    print("\n==========================================")
    print("ALL LIVE ENDPOINTS PASSED WITH 100% SUCCESS")
    print("==========================================")

if __name__ == '__main__':
    run()
