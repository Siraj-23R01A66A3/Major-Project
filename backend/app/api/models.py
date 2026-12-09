import os
import torch
from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any
from app.ml.model_registry import list_supported_models, get_model_info

router = APIRouter(prefix="/models", tags=["Models"])

@router.get("")
def get_supported_models():
    """List all supported foundation models with architecture details."""
    return list_supported_models()

@router.get("/{model_id}/status")
def get_model_status(model_id: str):
    """Check model metadata, sequence length, and cache status."""
    try:
        info = get_model_info(model_id)
        # Check Hugging Face cache
        hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
        cached = False
        if os.path.exists(hf_cache):
            for item in os.listdir(hf_cache):
                if model_id.replace("/", "--") in item:
                    cached = True
                    break
        info_copy = dict(info)
        info_copy["is_cached"] = cached
        return info_copy
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/hardware/info")
def get_hardware_info():
    """Detect available compute resources (NVIDIA GPU, CUDA version, VRAM)."""
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"
    total_mem_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 2) if cuda_avail else 0
    return {
        "cuda_available": cuda_avail,
        "device_name": device_name,
        "device_type": "cuda" if cuda_avail else "cpu",
        "total_memory_mb": total_mem_mb,
        "recommended_batch_size": 8 if (not cuda_avail or total_mem_mb < 6000) else 16,
        "recommended_fp16": cuda_avail
    }
