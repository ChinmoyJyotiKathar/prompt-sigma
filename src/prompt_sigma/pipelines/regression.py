from typing import List, Dict, Tuple
from prompt_sigma.core.interfaces import StorageProtocol, EvalRun
from prompt_sigma.config.settings import settings

class RegressionPipeline:
    """Orchestrates comparing prompt versions and gating deployments."""
    
    def __init__(self, storage_provider: StorageProtocol):
        self.storage = storage_provider
        self.thresholds = settings.eval_thresholds
        
    async def compare_versions(self, base_version_id: str, target_version_id: str) -> Dict[str, float]:
        """Compares scores between two versions and returns score deltas."""
        # In a real system, you'd fetch the specific runs from storage
        # Here we mock it slightly for the pipeline structure
        runs = await self.storage.get_version_history(limit=100)
        base_run = next((r for r in runs if r.version_id == base_version_id), None)
        target_run = next((r for r in runs if r.version_id == target_version_id), None)
        
        if not base_run or not target_run:
            raise ValueError("Version not found in history.")
            
        deltas = {}
        for metric, target_score in target_run.eval_scores.items():
            base_score = base_run.eval_scores.get(metric)
            if base_score:
                deltas[metric] = target_score.score - base_score.score
                
        return deltas

    async def is_deployment_safe(self, eval_run: EvalRun) -> Tuple[bool, str]:
        """Checks if the evaluation scores meet the minimum thresholds."""
        
        faithfulness = eval_run.eval_scores.get("faithfulness")
        if faithfulness and faithfulness.score < self.thresholds.min_faithfulness:
            return False, f"Faithfulness ({faithfulness.score}) below threshold ({self.thresholds.min_faithfulness})"
            
        format_validity = eval_run.eval_scores.get("format_validity")
        if format_validity and format_validity.score < self.thresholds.min_format_validity:
            return False, f"Format validity ({format_validity.score}) below threshold ({self.thresholds.min_format_validity})"
            
        return True, "All thresholds met."
