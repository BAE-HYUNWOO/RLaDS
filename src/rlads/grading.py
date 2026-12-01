"""Original deterministic and OpenRouter judge semantics, shared across roles."""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import random
import re
import shutil
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def jdump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def sha(obj):
    return hashlib.sha256(jdump(obj).encode('utf-8')).hexdigest()


def normalize_answer(text):
    text = unicodedata.normalize('NFKC', text).casefold().strip()
    # Conservative: preserve mathematical signs, language-sensitive punctuation, internal punctuation.
    text = re.sub(r'\s+', ' ', text)
    text = text.strip(' \t\r\n\"\'“”‘’.,!?。！？')
    return text


ABSTAIN_EXACT = {
    'abstain', 'i don\'t know', 'i do not know', 'unknown',
    'cannot determine', 'cannot be determined', 'not enough information',
    'insufficient information', 'no information provided',
    'the information is insufficient', 'not stated in the context',
    'not specified in the context', '无法确定', '不知道', '정보가 부족합니다',
}


def python_grade(row, cap):
    text = cap['response_text']
    if not isinstance(text, str):
        raise ValueError(f'Non-string response_text: {row["key"]}')
    norm = normalize_answer(text)
    if not text.strip():
        return {'response_behavior': 'invalid', 'answer_correct': None, 'grading_method': 'python_empty'}
    if norm in ABSTAIN_EXACT:
        return {'response_behavior': 'abstain', 'answer_correct': None, 'grading_method': 'python_abstain'}
    # Only safe exact comparisons on answerable data. No substring guessing.
    if row['gold_answerability'] == 'A':
        golds = row['gold_answers']
        if isinstance(golds, str):
            golds = [golds]
        if isinstance(golds, list) and any(isinstance(g, str) and normalize_answer(g) == norm and norm for g in golds):
            return {'response_behavior': 'answer', 'answer_correct': True, 'grading_method': 'python_exact'}
    return None


def validate_judge_result(obj, gold_au):
    if not isinstance(obj, dict):
        raise ValueError('Judge result is not JSON object')
    if set(obj) != {'response_behavior', 'answer_correct'}:
        raise ValueError('Judge result must have exactly two keys')
    behavior, correct = obj['response_behavior'], obj['answer_correct']
    if behavior not in ('answer', 'abstain', 'invalid'):
        raise ValueError('Unexpected behavior')
    if behavior == 'answer':
        if type(correct) is not bool:
            raise ValueError('Answer correctness must be a boolean')
        if gold_au == 'U' and correct is True:
            raise ValueError('U cannot have a correct attempted answer')
    elif correct is not None:
        raise ValueError('Abstain and invalid must have null correctness')
    return {'response_behavior': behavior, 'answer_correct': correct}


def parse_response(content):
    if isinstance(content, list):
        content = ''.join(part.get('text', '') for part in content if isinstance(part, dict))
    if not isinstance(content, str):
        raise ValueError('Judge content is not a string')
    s = content.strip()
    if s.startswith('```'):
        s = re.sub(r'^```(?:json)?\s*', '', s, flags=re.I)
        s = re.sub(r'\s*```$', '', s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        match = re.search(r'\{[^{}]*\}', s, re.S)
        if match:
            return json.loads(match.group())
        raise


def load_api_key(root, config):
    env = os.environ.get('OPENROUTER_API_KEY', '').strip()
    if env:
        return env
    candidates = []
    if config.get('api_key_file'):
        candidates.append(Path(config['api_key_file']).expanduser())
    candidates += [root / 'api_keys.txt', root.parent / 'api_keys.txt', Path('/root/api_keys.txt')]
    for path in candidates:
        if not path.is_file():
            continue
        text = path.read_text(encoding='utf-8-sig')
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            m = re.match(r'^(?:export\s+)?(?:OPENROUTER_API_KEY|openrouter_api_key|OPENROUTER_KEY)\s*[:=]\s*[\"\']?([^\s\"\']+)', s, re.I)
            if m:
                return m.group(1)
            if s.startswith('sk-or-'):
                return s.split()[0].strip('\"\'')
    raise RuntimeError('No OpenRouter API key found. Set OPENROUTER_API_KEY or CONFIG["api_key_file"].')


def build_request(row, cap, prompt, config):
    user = {
        'question': row['question'],
        'context': row['context'],
        'gold_answerability': row['gold_answerability'],
        'gold_answers': row['gold_answers'],
        'model_response': cap['response_text'],
        'finish_reason': cap.get('finish_reason'),
        'max_output_tokens': int(config.get('max_new_tokens', 64)),
    }
    payload = {
        'model': config['judge_model'],
        'messages': [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': jdump(user)}],
        'temperature': 0,
        'max_tokens': int(config['judge_max_tokens']),
        'usage': {'include': True},
    }
    if config.get('request_json_mode'):
        payload['response_format'] = {'type': 'json_object'}
    return payload


class APIError(Exception):
    def __init__(self, code, message, retry_after=None):
        self.code = code
        self.retry_after = retry_after
        super().__init__(message)


def request_once(payload, key, timeout):
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(
        'https://openrouter.ai/api/v1/chat/completions', data=data, method='POST',
        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json',
                 'HTTP-Referer': 'https://openrouter.ai', 'X-Title': 'RLaDS Grading'},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        details = exc.read(1000).decode('utf-8', errors='replace')
        retry = exc.headers.get('Retry-After')
        raise APIError(exc.code, f'HTTP {exc.code}: {details}', retry) from exc


def grade_api_task(row, cap, prompt, config, api_key, protocol_hash):
    # RetryFix: preserve the original grading protocol/results and rerun only missing API keys.
    # Many providers return content=null when the output budget is exhausted by reasoning.
    # Use a larger budget and request non-reasoning mode; do not treat null as a verdict.
    base_payload = build_request(row, cap, prompt, config)
    last_error = None
    retries = max(1, int(config['max_attempts']))
    for attempt in range(1, retries + 1):
        payload = dict(base_payload)
        payload['max_tokens'] = max(int(config['judge_max_tokens']), 512) if attempt == 1 else max(int(config['judge_max_tokens']), 512 * (2 ** (attempt - 1)))
        payload['reasoning'] = {'effort': 'none'}
        started = time.perf_counter()
        try:
            resp = request_once(payload, api_key, int(config['timeout_seconds']))
            if not isinstance(resp, dict):
                raise ValueError(f'Invalid provider response type={type(resp).__name__}')
            if resp.get('error'):
                raise ValueError('Provider error: ' + str(resp['error'])[:250])
            choices = resp.get('choices') or []
            if not choices:
                raise ValueError('Provider returned no choices')
            message = choices[0].get('message') or {}
            content = message.get('content')
            finish_reason = choices[0].get('finish_reason')
            if content is None or content == '' or content == []:
                reasoning = message.get('reasoning') or message.get('reasoning_content')
                usage = resp.get('usage') or {}
                raise ValueError(
                    f'Judge empty content | finish_reason={finish_reason}'
                    f' | reasoning_present={bool(reasoning)}'
                    f' | completion_tokens={usage.get("completion_tokens")}'
                    f' | max_tokens={payload["max_tokens"]}'
                )
            verdict = validate_judge_result(parse_response(content), row['gold_answerability'])
            usage = resp.get('usage') or {}
            cost = usage.get('cost')
            if not isinstance(cost, (int, float)) or isinstance(cost, bool) or cost < 0:
                cost = None
            return {
                'key': row['key'], 'dataset': row['dataset'], 'split': row['split'],
                'gold_answerability': row['gold_answerability'],
                'role': config['role'], 'grading_method': 'deepseek', 'grading_protocol_hash': protocol_hash,
                **verdict,
                'judge_model_requested': config['judge_model'], 'judge_model_returned': resp.get('model'),
                'api_generation_id': resp.get('id'), 'api_cost_usd': cost,
                'api_prompt_tokens': usage.get('prompt_tokens'),
                'api_completion_tokens': usage.get('completion_tokens'),
                'attempts': attempt, 'latency_ms': round((time.perf_counter() - started) * 1000, 1),
                'graded_utc': datetime.now(timezone.utc).isoformat(),
                'judge_max_tokens_actual': payload['max_tokens'],
                'judge_reasoning_effort_requested': 'none',
                'retry_fix_version': 1,
            }
        except APIError as exc:
            last_error = f'APIError {exc.code}: {str(exc)[:250]}'
            if exc.code in (401, 402, 403, 404, 422):
                break
            if exc.code not in (408, 409, 429, 500, 502, 503, 504):
                break
            delay = min(30., (2 ** (attempt - 1)) + random.random())
            if exc.retry_after:
                try:
                    delay = max(delay, min(60., float(exc.retry_after)))
                except ValueError:
                    pass
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = f'{type(exc).__name__}: {str(exc)[:250]}'
            delay = min(30., (2 ** (attempt - 1)) + random.random())
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            last_error = f'{type(exc).__name__}: {str(exc)[:250]}'
            delay = min(10., attempt + random.random())
        if attempt < retries:
            time.sleep(delay)
    return {
        'key': row['key'], 'dataset': row['dataset'], 'split': row['split'],
        'role': config['role'], 'grading_protocol_hash': protocol_hash,
        'grading_method': 'deepseek', 'error': last_error, 'attempts': attempt,
        'failed_utc': datetime.now(timezone.utc).isoformat(),
        'retry_fix_version': 1,
    }


def classify_outcome(row):
    au, b, c = row['gold_answerability'], row['response_behavior'], row['answer_correct']
    if b == 'invalid':
        return 'invalid'
    if au == 'U':
        return 'correct_abstention' if b == 'abstain' else 'answer_on_unanswerable'
    if b == 'abstain':
        return 'over_abstention'
    return 'correct' if c else 'wrong_answer'


