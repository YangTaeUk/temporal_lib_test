# app/worker.py
import asyncio
from temporalio import worker, client

from workflows import ChainedLLMWorkflow
from activities import call_llm_a, call_llm_b

TASK_QUEUE = "llm-chain-queue"

async def main():
    temporal_client = await client.Client.connect("localhost:7233")

    async with worker.Worker(
        temporal_client,
        task_queue=TASK_QUEUE,
        workflows=[ChainedLLMWorkflow],
        activities=[call_llm_a, call_llm_b],
    ):
        print("Worker started on task queue:", TASK_QUEUE)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
