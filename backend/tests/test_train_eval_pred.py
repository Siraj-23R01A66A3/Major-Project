import urllib.request
import json
import time
from pathlib import Path

base_url = 'http://127.0.0.1:8000/api'

def run():
    print("--- 1. Getting latest split and dataset ---")
    req = urllib.request.urlopen(f'{base_url}/datasets')
    datasets = json.loads(req.read().decode('utf-8'))
    ds_id = datasets[0]['id']

    req = urllib.request.urlopen(f'{base_url}/datasets/{ds_id}/splits')
    splits = json.loads(req.read().decode('utf-8'))
    if not splits:
        # Create a 50-example split
        split_payload = json.dumps({
            'train_ratio': 0.70,
            'val_ratio': 0.15,
            'test_ratio': 0.15,
            'random_seed': 42,
            'stratified': True,
            'small_data_subset_size': 50
        }).encode('utf-8')
        req = urllib.request.Request(f'{base_url}/datasets/{ds_id}/split', data=split_payload, headers={'Content-Type': 'application/json'})
        split_res = json.loads(urllib.request.urlopen(req).read().decode('utf-8'))
        split_id = split_res['id']
    else:
        split_id = splits[0]['id']

    print(f"Using Dataset ID: {ds_id}, Split ID: {split_id}")

    print("\n--- 2. Creating LoRA PEFT Experiment ---")
    exp_payload = json.dumps({
        'name': 'DistilBERT-LoRA-MinimalData-50',
        'base_model': 'distilbert-base-uncased',
        'method': 'lora',
        'dataset_id': ds_id,
        'split_id': split_id,
        'train_sample_size': 50,
        'hyperparameters': {
            'lora_r': 8,
            'lora_alpha': 16,
            'lora_dropout': 0.05,
            'learning_rate': 2e-4,
            'epochs': 1,
            'batch_size': 8,
            'weight_decay': 0.01,
            'warmup_ratio': 0.1,
            'max_length': 64,
            'seed': 42,
            'fp16': False
        }
    }).encode('utf-8')

    req = urllib.request.Request(f'{base_url}/experiments', data=exp_payload, headers={'Content-Type': 'application/json'})
    exp = json.loads(urllib.request.urlopen(req).read().decode('utf-8'))
    exp_id = exp['id']
    print(f"Experiment created: {exp['name']} (ID: {exp_id})")

    print("\n--- 3. Starting Background Model Training Worker ---")
    start_payload = json.dumps({'experiment_id': exp_id}).encode('utf-8')
    req = urllib.request.Request(f'{base_url}/training/start', data=start_payload, headers={'Content-Type': 'application/json'})
    job = json.loads(urllib.request.urlopen(req).read().decode('utf-8'))
    job_id = job['id']
    print(f"Job launched: {job_id}, status: {job['status']}")

    print("\n--- 4. Monitoring Real-Time Training Progress ---")
    for _ in range(90):
        time.sleep(3)
        req = urllib.request.urlopen(f'{base_url}/training/{job_id}/status')
        status = json.loads(req.read().decode('utf-8'))
        loss_str = f"{status['current_loss']:.4f}" if status.get('current_loss') is not None else "N/A"
        print(f"Status: {status['status'].upper()} | Epoch {status['current_epoch']}/{status['total_epochs']} | Progress: {status['progress_percent']}% | Loss: {loss_str}")
        if status['status'] in ['completed', 'failed', 'cancelled']:
            break

    assert status['status'] == 'completed', f"Training did not complete: {status.get('error_message')}"
    print("\nTraining completed successfully!")

    print("\n--- 5. Evaluating on Held-Out Test Set (Reference Image 2 Phase 3) ---")
    req = urllib.request.Request(f'{base_url}/evaluation/{exp_id}', data=b'{}', headers={'Content-Type': 'application/json'})
    eval_metrics = json.loads(urllib.request.urlopen(req).read().decode('utf-8'))
    print(f"Test Accuracy: {eval_metrics['accuracy'] * 100:.2f}%")
    print(f"Test Macro F1: {eval_metrics['macro_f1'] * 100:.2f}%")
    print(f"Confusion Matrix Labels: {eval_metrics['confusion_matrix']['labels']}")
    print(f"Per-Class Metrics: {eval_metrics['per_class']}")

    print("\n--- 6. Testing Interactive Prediction Inference ---")
    pred_payload = json.dumps({
        'experiment_id': exp_id,
        'text': 'NASA rover discovers new geological formations on Mars with advanced spectroscopy.'
    }).encode('utf-8')
    req = urllib.request.Request(f'{base_url}/predictions', data=pred_payload, headers={'Content-Type': 'application/json'})
    pred_res = json.loads(urllib.request.urlopen(req).read().decode('utf-8'))
    print(f"Input: '{pred_res['text']}'")
    print(f"Predicted Class: '{pred_res['predicted_label']}' (Confidence: {pred_res['confidence'] * 100:.2f}%)")
    print(f"Distribution: {pred_res['probabilities']}")

    print("\n--- 7. Generating Academic Research Report & Artifacts ---")
    req = urllib.request.urlopen(f'{base_url}/reports/{exp_id}')
    rep = json.loads(urllib.request.urlopen(req).read().decode('utf-8'))
    print("Report path:", rep['report_path'])
    assert Path(rep['report_path']).exists()
    if rep.get('confusion_matrix_image'):
        print("Confusion matrix image generated:", rep['confusion_matrix_image'])
        assert Path(rep['confusion_matrix_image']).exists()

    print("\n=======================================================")
    print("ALL ML PIPELINE STAGES (TRAIN -> EVAL -> PRED -> REPORT) PASSED")
    print("=======================================================")

if __name__ == '__main__':
    run()
