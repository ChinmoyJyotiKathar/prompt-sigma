from fastapi import FastAPI, Depends, HTTPException
from typing import List, Optional, Any, Dict
from pydantic import BaseModel
import asyncio
from prompt_sigma.pipelines.evaluation import EvaluationPipeline
from prompt_sigma.pipelines.regression import RegressionPipeline
from prompt_sigma.providers.factory import (
    get_judge_provider,
    get_storage_provider,
    get_telemetry_provider
)
from prompt_sigma.providers.heuristics import PydanticHeuristicProvider
from prompt_sigma.core.interfaces import EvalRun

app = FastAPI(title="Prompt Sigma Evaluation API")

# --- Schemas ---
class EvaluateRequest(BaseModel):
    version_id: str
    prompt_hash: str
    model: str
    temperature: float
    context: str
    output: str
    expected_schema: Optional[Any] = None

class BatchEvaluateRequest(BaseModel):
    items: List[EvaluateRequest]

class CompareRequest(BaseModel):
    base_version_id: str
    target_version_id: str

# --- Dependency Injection ---
def get_evaluation_pipeline() -> EvaluationPipeline:
    return EvaluationPipeline(
        judge_provider=get_judge_provider(),
        heuristic_evaluator=PydanticHeuristicProvider(),
        storage_provider=get_storage_provider(),
        telemetry_provider=get_telemetry_provider()
    )

def get_regression_pipeline() -> RegressionPipeline:
    return RegressionPipeline(
        storage_provider=get_storage_provider()
    )

# --- Endpoints ---
@app.post("/evaluate", response_model=EvalRun)
async def evaluate_single(request: EvaluateRequest, pipeline: EvaluationPipeline = Depends(get_evaluation_pipeline)):
    """Evaluate a single output using heuristics and LLM judge."""
    try:
        result = await pipeline.evaluate_output(
            version_id=request.version_id,
            prompt_hash=request.prompt_hash,
            model=request.model,
            temperature=request.temperature,
            context=request.context,
            output=request.output,
            expected_schema=request.expected_schema
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch-evaluate", response_model=List[EvalRun])
async def evaluate_batch(request: BatchEvaluateRequest, pipeline: EvaluationPipeline = Depends(get_evaluation_pipeline)):
    """Evaluate a batch of outputs concurrently."""
    async def _safe_eval(item: EvaluateRequest):
        try:
            return await pipeline.evaluate_output(
                version_id=item.version_id,
                prompt_hash=item.prompt_hash,
                model=item.model,
                temperature=item.temperature,
                context=item.context,
                output=item.output,
                expected_schema=item.expected_schema
            )
        except Exception as e:
            # In a real app we'd want to return an error object or log it properly
            return None
            
    # Run all evaluations concurrently for speed
    tasks = [_safe_eval(item) for item in request.items]
    results = await asyncio.gather(*tasks)
    
    # Filter out failed evals
    return [res for res in results if res is not None]

@app.get("/history", response_model=List[EvalRun])
async def get_history(limit: int = 10, storage = Depends(get_storage_provider)):
    """Retrieve historical evaluation runs."""
    return await storage.get_version_history(limit=limit)

@app.post("/compare")
async def compare_versions(request: CompareRequest, pipeline: RegressionPipeline = Depends(get_regression_pipeline)):
    """Compare two versions to determine score deltas and regressions."""
    try:
        deltas = await pipeline.compare_versions(request.base_version_id, request.target_version_id)
        return {"deltas": deltas}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
