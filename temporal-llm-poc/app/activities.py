from temporalio import activity
import httpx
from typing import List, Dict, Any

# 각 vLLM 서버의 베이스 URL
VLLM_A_BASE_URL = "http://192.168.123.34:8000/v1/chat/completions"
VLLM_B_BASE_URL = "http://192.168.123.35:8000/v1/chat/completions"

MODEL_LLM_A = "google/gemma-3-12b-it"
MODEL_LLM_B = "gpt-oss-120b"


async def _call_vllm_chat(
    base_url: str,
    model: str,
    system_prompt: str | None,
    user_prompt: str,
) -> str:
    """
    개별 vLLM 서버(OpenAI Chat 호환)에 요청하는 내부 헬퍼.
    base_url: 각 서버의 /v1/chat/completions URL
    """
    messages: List[Dict[str, Any]] = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({"role": "user", "content": user_prompt})

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            base_url,
            json={
                "model": model,
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": 512,
            },
        )
        resp.raise_for_status()
        data = resp.json()

    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as e:
        raise RuntimeError(f"Unexpected vLLM response format: {data}") from e


@activity.defn(name="call_llm_a")
async def call_llm_a(prompt: str) -> str:
    system_prompt = (
        "You are an AI assistant. "
        "Answer in Korean with clear and concise explanations."
    )
    return await _call_vllm_chat(
        base_url=VLLM_A_BASE_URL,
        model=MODEL_LLM_A,
        system_prompt=system_prompt,
        user_prompt=prompt,
    )


@activity.defn(name="call_llm_b")
async def call_llm_b(prompt: str) -> str:
    system_prompt = (
        "You are an AI summarizer. "
        "Respond in English in one or two sentences."
    )
    return await _call_vllm_chat(
        base_url=VLLM_B_BASE_URL,
        model=MODEL_LLM_B,
        system_prompt=system_prompt,
        user_prompt=prompt,
    )
@activity.defn
async def call_llm_b(prompt: str) -> str:
    """
    2번 LLM (gpt-oss-120b, 192.168.123.35:8000) 호출
    """
    system_prompt = (
        "You are an AI summarizer. "
        "Respond in English in one or two sentences."
    )
    return await _call_vllm_chat(
        base_url=VLLM_B_BASE_URL,
        model=MODEL_LLM_B,
        system_prompt=system_prompt,
        user_prompt=prompt,
    )
