"""Local backbone registration and CPU-only architecture preflight.

The historical Qwen engine is intentionally not modified. Other architectures
must pass an explicit GPU compatibility check before full collection.
"""
import json, re, shutil
from pathlib import Path
from .collection import atomic_json

SUPPORTED = {'qwen3', 'llama', 'mistral'}

def identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',value):
        raise ValueError('Unsafe model/run identifier')
    return value

def register(root, model, model_id, model_path, *, max_new_tokens=64, seed=42):
    root=Path(root); identifier(model)
    if model=='qwen3_8b': raise ValueError('Historical config is immutable')
    p=Path(model_path).expanduser().resolve(); c=json.loads((p/'config.json').read_text())
    if c.get('model_type') not in SUPPORTED: raise ValueError('Unsupported architecture; implement and validate an adapter first')
    if c.get('is_encoder_decoder') or not c.get('num_hidden_layers') or not c.get('hidden_size'): raise ValueError('Expected dense decoder-only architecture')
    if not (p/'tokenizer_config.json').is_file() or not (list(p.glob('*.safetensors')) or list(p.glob('pytorch_model*.bin'))): raise ValueError('Missing local tokenizer or weights')
    cfg=dict(model_id=model_id,model_path=str(p),max_new_tokens=max_new_tokens,seed=seed,expected_layers=int(c['num_hidden_layers']),expected_hidden_size=int(c['hidden_size']),model_type=c['model_type'])
    dest=root/'configs/models'/f'{model}.json'
    if dest.exists() and json.loads(dest.read_text())!=cfg: raise FileExistsError('Model config differs; choose a new identifier')
    if not dest.exists(): atomic_json(dest,cfg)
    return cfg

def inspect(root, model):
    root=Path(root); identifier(model)
    cfg=json.loads((root/'configs/models'/f'{model}.json').read_text()); p=Path(cfg['model_path']).expanduser().resolve(); c=json.loads((p/'config.json').read_text())
    if c.get('model_type') not in SUPPORTED: raise ValueError('Architecture not admitted')
    if (int(c['num_hidden_layers']),int(c['hidden_size']))!=(cfg['expected_layers'],cfg['expected_hidden_size']): raise ValueError('Model architecture mismatch')
    if cfg['max_new_tokens']!=64 or cfg['seed']!=42: raise ValueError('Frozen comparison requires 64 tokens and seed 42')
    weights=list(p.glob('*.safetensors')) or list(p.glob('pytorch_model*.bin'))
    if not weights or not (p/'tokenizer_config.json').is_file(): raise FileNotFoundError('Local model files incomplete')
    return dict(model=model,model_type=c['model_type'],layers=cfg['expected_layers'],hidden_size=cfg['expected_hidden_size'],weight_bytes=sum(x.stat().st_size for x in weights),disk_free_bytes=shutil.disk_usage(root).free,config=cfg,compatibility='CPU_CONFIG_ONLY')

def gpu_check(root,model):
    """One real prompt, no API, no persistent experiment results. Fail closed."""
    import torch
    from .generation import _create_model,_generate_one
    from .collection import read_questions, read_json, sha
    root=Path(root); info=inspect(root,model);cfg=info['config'];tok,net,layers=_create_model(cfg['model_path'])
    try:
        q=read_questions(root/'data/benchmarks/questions.jsonl',1)[0]
        system=read_json(root/'prompts/roles.json')['direct']['system_prompt']
        result=_generate_one(net,tok,layers,q,system,2)
        shape=(info['layers'],info['hidden_size'])
        if result['pre'].shape!=shape or result['g_first'].shape!=shape: raise ValueError('Hook shape mismatch')
        # Check that the template actually preserves system/user text, not merely renders.
        marker='RLADS_SYSTEM_CHECK_7d5e'; user='RLADS_USER_CHECK_5d7e'
        rendered=tok.apply_chat_template([{'role':'system','content':marker},{'role':'user','content':user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if marker not in rendered or user not in rendered: raise ValueError('Chat template drops a message')
        info.update(compatibility='GPU_SMOKE_PASS',torch=torch.__version__,config_sha=sha(root/'configs/models'/f'{model}.json'),model_config_sha=sha(Path(cfg['model_path'])/'config.json'),tokenizer_config_sha=sha(Path(cfg['model_path'])/'tokenizer_config.json'),capture_shape=list(shape))
        atomic_json(root/'runs'/model/'compatibility.json',info)
        return info
    finally:
        del net,layers;torch.cuda.empty_cache()
