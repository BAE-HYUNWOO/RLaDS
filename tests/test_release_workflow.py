import json
from pathlib import Path
import pytest
from rlads.modeling import identifier,register,inspect
from rlads.workflow import verify_source,historical_stage,detect
ROOT=Path(__file__).resolve().parents[1]

def test_source_preservation():
    assert verify_source(ROOT)>40

def test_fresh_stages_fail_closed():
    for stage in ('steering','intervention','baselines','analysis'):
        assert historical_stage(ROOT,'new_model',stage,execute=True)['status']=='BLOCKED_UNIMPLEMENTED'

def test_registration_and_shape(tmp_path):
    p=tmp_path/'weights';p.mkdir();(p/'config.json').write_text(json.dumps(dict(model_type='llama',num_hidden_layers=32,hidden_size=4096)));(p/'tokenizer_config.json').write_text('{}');(p/'model.safetensors').write_bytes(b'dummy')
    cfg=register(tmp_path,'llama_test','example/llama',p)
    assert cfg['expected_layers']==32 and inspect(tmp_path,'llama_test')['compatibility']=='CPU_CONFIG_ONLY'
    with pytest.raises(ValueError): register(tmp_path,'qwen3_8b','x',p)
    with pytest.raises(ValueError): identifier('../outside')
    with pytest.raises(FileExistsError): register(tmp_path,'llama_test','other',p)
