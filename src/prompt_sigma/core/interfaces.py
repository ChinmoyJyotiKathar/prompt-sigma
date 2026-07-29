from typing import Protocol, Any, Dict, List, Optional
from pydantic import BaseModel, Field

class EvalScore(BaseModel):
    score: float = Field(..., description="The numeric score of the evaluation.")
    reasoning: Optional[str] = Field(None, description="Chain of thought reasoning for the score.")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata about the evaluation.")

class EvalRun(BaseModel):
    version_id: str
    prompt_hash: str
    model: str
    temperature: float
    eval_scores: Dict[str, EvalScore]
    # Other metadata as needed

class JudgeLLMProtocol(Protocol):
    """Protocol for LLM-as-Judge implementations."""
    
    async def score_output(self, context: str, output: str, criteria: str, scoring_scale: int = 5) -> EvalScore:
        """
        Evaluate the output based on criteria and context.
        """
        ...

class EvaluatorProtocol(Protocol):
    """Protocol for heuristic or deterministic evaluators."""
    
    async def evaluate(self, output: str, expected_schema: Optional[Any] = None) -> EvalScore:
        """
        Evaluate the output based on heuristics like schema validation or regex.
        """
        ...

class StorageProtocol(Protocol):
    """Protocol for storage backends."""
    
    async def save_eval_run(self, run: EvalRun) -> None:
        """Save a complete evaluation run."""
        ...
        
    async def get_version_history(self, limit: int = 10) -> List[EvalRun]:
        """Fetch past evaluation runs."""
        ...

class TelemetryProtocol(Protocol):
    """Protocol for observability and tracing sinks."""
    
    async def log_trace(self, trace_name: str, input_data: Any, output_data: Any, duration_ms: float, cost: float = 0.0) -> None:
        """Log a single evaluation trace."""
        ...
