# app/client_test.py
import asyncio
import time
from datetime import datetime
from uuid import uuid4

from temporalio import client

from workflows import ChainedLLMWorkflow  # 기존 workflows.py 기준
TASK_QUEUE = "llm-chain-queue"            # worker.py에서 사용한 큐 이름과 동일해야 함


async def run_single_workflow(idx: int, user_prompt: str, temporal_client: client.Client):
    """
    하나의 Workflow를 시작하고 결과를 받아오는 헬퍼 함수.
    - 실행 시작/종료 시각
    - 총 소요 시간
    - 최종 응답 내용
    을 출력한다.
    """
    workflow_id = f"demo-llm-chain-{idx}-{uuid4().hex[:8]}"

    # 사람 눈으로 보기 좋은 시간 + 정밀 측정용 타이머
    start_dt = datetime.now()
    start_ts = time.perf_counter()

    print(f"\n[{idx}] ====== WORKFLOW START ======")
    print(f"[{idx}] Prompt       : {user_prompt}")
    print(f"[{idx}] Workflow ID  : {workflow_id}")
    print(f"[{idx}] Start time   : {start_dt.strftime('%Y-%m-%d %H:%M:%S.%f')}")

    # 워크플로우 시작
    handle = await temporal_client.start_workflow(
        ChainedLLMWorkflow.run,
        user_prompt,
        id=workflow_id,
        task_queue=TASK_QUEUE,
    )

    print(f"[{idx}] Started on Temporal (run_id={handle.run_id})")
    print(f"[{idx}] Waiting for result...")

    # 결과 기다리기 (여기서 실제 LLM A/B 체인 수행)
    result = await handle.result()

    end_ts = time.perf_counter()
    end_dt = datetime.now()
    elapsed = end_ts - start_ts

    print(f"\n[{idx}] ====== WORKFLOW COMPLETED ======")
    print(f"[{idx}] Workflow ID  : {handle.id}")
    print(f"[{idx}] Run ID       : {handle.run_id}")
    print(f"[{idx}] End time     : {end_dt.strftime('%Y-%m-%d %H:%M:%S.%f')}")
    print(f"[{idx}] Elapsed (s)  : {elapsed:.3f}")

    print(f"\n[{idx}] ----- FINAL RESPONSE (LLM_B output) -----")
    print(result)
    print(f"[{idx}] ----------------------------------------\n")

    return {
        "idx": idx,
        "workflow_id": handle.id,
        "run_id": handle.run_id,
        "start": start_dt,
        "end": end_dt,
        "elapsed": elapsed,
        "result": result,
    }


async def main():
    # Temporal 서버 연결
    temporal_client = await client.Client.connect("localhost:7233")

    # 8개 동시 테스트용 프롬프트
    base_prompt = "Temporal을 이용해서 여러 LLM을 오케스트레이션할 때의 장점을 설명해줘. 요청 번호: "
    prompts = [f"{base_prompt}{i}" for i in range(1, 9)]

    # 각 요청을 비동기로 실행
    tasks = [
        run_single_workflow(idx=i, user_prompt=prompt, temporal_client=temporal_client)
        for i, prompt in enumerate(prompts, start=1)
    ]

    print(f"\n=== {len(tasks)} concurrent workflows starting... ===\n")

    # 동시 실행
    results = await asyncio.gather(*tasks, return_exceptions=True)

    print("\n=== SUMMARY (per request) ===")
    for res in results:
        if isinstance(res, Exception):
            print(f"❌ Error: {repr(res)}")
        else:
            print(
                f"[{res['idx']}] "
                f"id={res['workflow_id']}, "
                f"elapsed={res['elapsed']:.3f}s, "
                f"len(result)={len(str(res['result']))}"
            )


if __name__ == "__main__":
    asyncio.run(main())
