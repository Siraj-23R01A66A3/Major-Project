from typing import Dict, Any, List, Optional
from peft import LoraConfig, TaskType
from app.ml.model_registry import get_model_info

def create_lora_config(
    model_name: str,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None
) -> LoraConfig:
    """
    Constructs a Hugging Face PEFT LoraConfig configured for the target architecture.
    """
    model_info = get_model_info(model_name)
    modules = target_modules or model_info.get("lora_target_modules", ["q_lin", "v_lin"])
    
    return LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=modules,
        bias="none",
        inference_mode=False
    )
