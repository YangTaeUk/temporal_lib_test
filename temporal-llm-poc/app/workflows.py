# app/workflows.py
from datetime import timedelta
from temporalio import workflow

@workflow.defn(name="ChainedLLMWorkflow")  # sandboxed=True (기본값 유지)
class ChainedLLMWorkflow:
    @workflow.run
    async def run(self, user_prompt: str) -> str:
        """
        1) LLM_A(user_prompt)
        2) 결과를 이용해 LLM_B 요약 호출
        """

        # 1단계: Activity 이름으로만 호출
        answer1 = await workflow.execute_activity(
            "call_llm_a",          # 👈 문자열 이름
            user_prompt,
            schedule_to_close_timeout=timedelta(seconds=60),
        )

        # 2단계: second prompt 구성
        second_prompt = (
            "다음 내용을 간단히 요약해줘.\n\n"
            f"{answer1}"
        )

        answer2 = await workflow.execute_activity(
            "call_llm_b",          # 👈 문자열 이름
            second_prompt,
            schedule_to_close_timeout=timedelta(seconds=60),
        )

        return answer2
