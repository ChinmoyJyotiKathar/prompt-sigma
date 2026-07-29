import time
from typing import Dict, Any
from prompt_sigma.core.interfaces import (
    JudgeLLMProtocol, 
    StorageProtocol, 
    TelemetryProtocol, 
    EvaluatorProtocol,
    EvalRun,
    EvalScore
)

class EvaluationPipeline:
    """Orchestrates the evaluation of a prompt output using heuristics and LLMs."""
    
    def __init__(
        self, 
        judge_provider: JudgeLLMProtocol, 
        heuristic_evaluator: EvaluatorProtocol,
        storage_provider: StorageProtocol,
        telemetry_provider: TelemetryProtocol
    ):
        self.judge = judge_provider
        self.heuristic = heuristic_evaluator
        self.storage = storage_provider
        self.telemetry = telemetry_provider
        
    async def evaluate_output(
        self, 
        version_id: str, 
        prompt_hash: str, 
        model: str, 
        temperature: float, 
        context: str, 
        output: str, 
        expected_schema: Any = None
    ) -> EvalRun:
        """Runs the tiered evaluation logic."""
        start_time = time.time()
        scores: Dict[str, EvalScore] = {}
        
        # 1. Deterministic / Heuristic Evaluation
        heuristic_score = await self.heuristic.evaluate(output, expected_schema)
        scores["format_validity"] = heuristic_score
        
        # 2. LLM-as-Judge Evaluation (only if it passed basic heuristics or if we want it anyway)
        # Assuming we check faithfulness
        criteria = "The answer addresses the question, uses context, and does not hallucinate."
        judge_score = await self.judge.score_output(context, output, criteria)
        scores["faithfulness"] = judge_score
        
        duration_ms = (time.time() - start_time) * 1000
        
        # Log Trace
        await self.telemetry.log_trace(
            trace_name=f"eval_{version_id}",
            input_data={"context": context},
            output_data={"scores": scores},
            duration_ms=duration_ms
        )
        
        # Construct and Save Run
        run = EvalRun(
            version_id=version_id,
            prompt_hash=prompt_hash,
            model=model,
            temperature=temperature,
            eval_scores=scores
        )
        
        await self.storage.save_eval_run(run)
        return run
