"""
src/graph/nodes.py
------------------
LangGraph node functions — all phases wired.

Phase 2: validate, profile, memory_retrieval         [WIRED]
Phase 3: eda, feature_engineering                    [WIRED]
Phase 4: leakage_detection, approval_gate_leakage    [WIRED]
Phase 5: experimentation, evaluation, approval_gate2 [WIRED]
Phase 6: reviewer, architect, rca, approval_gate3    [WIRED]
Phase 7: learning, self_eval, report_gen             [WIRED]
"""

from __future__ import annotations
import uuid
from typing import Any
from src.graph.state import WorkflowState
from src.core.config import get_settings
from src.a2a.bus import get_bus
from src.core.logging import get_logger

log = get_logger("nodes")

def _tid(state): 
    raw = state.get("trace_id")
    if raw:
        try: return uuid.UUID(str(raw))
        except ValueError: pass
    return uuid.uuid4()

def _mcp(settings):
    from src.mcp.registry import MCPRegistry
    return MCPRegistry.build_default(settings)

def _aid(state): return state.get("analysis_id", str(uuid.uuid4()))

# Phase 2
async def run_validation(state: WorkflowState) -> dict:
    from src.agents.data_validation import DataValidationAgent
    s = get_settings(); a = DataValidationAgent(settings=s, bus=get_bus(), mcp=_mcp(s), trace_id=_tid(state))
    r = await a.run({"dataset_path":state["dataset_path"],"target_column":state["target_column"],
                     "analysis_id":_aid(state),"trace_id":state.get("trace_id",""),
                     "agent_outputs":state.get("agent_outputs",{}),"warnings":state.get("warnings",[]),"errors":state.get("errors",[])})
    return {**r,"completed_steps":state.get("completed_steps",[])+["validate"]}

async def run_profiling(state: WorkflowState) -> dict:
    from src.agents.dataset_profiling import DatasetProfilingAgent
    s = get_settings(); a = DatasetProfilingAgent(settings=s, bus=get_bus(), mcp=_mcp(s), trace_id=_tid(state))
    r = await a.run({"dataset_path":state["dataset_path"],"target_column":state["target_column"],
                     "task_type":state.get("task_type","unknown"),"analysis_id":_aid(state),
                     "trace_id":state.get("trace_id",""),"agent_outputs":state.get("agent_outputs",{}),"warnings":state.get("warnings",[])})
    return {**r,"completed_steps":state.get("completed_steps",[])+["profile"]}

async def run_memory_retrieval(state: WorkflowState) -> dict:
    from src.memory.retriever import MemoryRetriever
    from src.core.types import DatasetFingerprint
    s=get_settings(); mcp=_mcp(s); p=state.get("dataset_profile",{}); fp=p.get("fingerprint",{})
    fingerprint=DatasetFingerprint(sha256=fp.get("sha256",""),n_rows=fp.get("n_rows",0),n_cols=fp.get("n_cols",0),
        task_type=fp.get("task_type",state.get("task_type","unknown")),target_dtype=fp.get("target_dtype",""),
        class_imbalance=fp.get("class_imbalance",0.0),numeric_ratio=fp.get("numeric_ratio",0.0),
        categorical_ratio=fp.get("categorical_ratio",0.0),missing_ratio=fp.get("missing_ratio",0.0),
        feature_summary=p.get("feature_summary",""))
    ms=await MemoryRetriever(mcp,s).retrieve(fingerprint=fingerprint,user_question=state.get("user_question",""),task_type=state.get("task_type","unknown"))
    return {"memory_context":[{"document":m.document,"metadata":m.metadata,"combined_score":m.combined_score,"fp_match":m.fp_match,"experience_score":m.experience_score} for m in ms],
            "completed_steps":state.get("completed_steps",[])+["memory_retrieval"]}

# Phase 3
async def run_eda(state: WorkflowState) -> dict:
    from src.agents.eda import EDAAgent
    s=get_settings(); a=EDAAgent(settings=s,bus=get_bus(),mcp=_mcp(s),trace_id=_tid(state))
    r=await a.run({"dataset_path":state["dataset_path"],"target_column":state["target_column"],
                   "task_type":state.get("task_type","classification"),"dataset_profile":state.get("dataset_profile",{}),
                   "analysis_id":_aid(state),"agent_outputs":state.get("agent_outputs",{})})
    return {**r,"completed_steps":state.get("completed_steps",[])+["eda"]}

async def run_feature_engineering(state: WorkflowState) -> dict:
    from src.agents.feature_engineering import FeatureEngineeringAgent
    s=get_settings(); a=FeatureEngineeringAgent(settings=s,bus=get_bus(),mcp=_mcp(s),trace_id=_tid(state))
    r=await a.run({"dataset_path":state["dataset_path"],"target_column":state["target_column"],
                   "task_type":state.get("task_type","classification"),"dataset_profile":state.get("dataset_profile",{}),
                   "analysis_id":_aid(state),"memory_context":state.get("memory_context",[]),"agent_outputs":state.get("agent_outputs",{})})
    return {**r,"completed_steps":state.get("completed_steps",[])+["feature_eng"]}

# Phase 4
async def run_leakage_detection(state: WorkflowState) -> dict:
    from src.agents.leakage_detection import LeakageDetectionAgent
    s=get_settings(); a=LeakageDetectionAgent(settings=s,bus=get_bus(),mcp=_mcp(s),trace_id=_tid(state))
    r=await a.run({"dataset_path":state["dataset_path"],"target_column":state["target_column"],
                   "task_type":state.get("task_type","classification"),"dataset_profile":state.get("dataset_profile",{}),
                   "safe_features":state.get("safe_features",[]),"analysis_id":_aid(state),
                   "user_question":state.get("user_question",""),"agent_outputs":state.get("agent_outputs",{})})
    return {**r,"completed_steps":state.get("completed_steps",[])+["leakage"]}

async def approval_gate_post_leakage(state: WorkflowState) -> dict:
    from src.agents.approval_gate import ApprovalGate
    s=get_settings(); g=ApprovalGate(s)
    ld=state.get("agent_outputs",{}).get("leakage_detection",{})
    summary,details=ApprovalGate.build_leakage_summary(ld)
    r=await g.evaluate("post_leakage",summary,details,state)
    return {**r,"approval_gates":{**state.get("approval_gates",{}),**r.get("approval_gates",{})}}

# Phase 5
async def run_experimentation(state: WorkflowState) -> dict:
    from src.agents.experimentation import ExperimentationAgent
    s=get_settings(); a=ExperimentationAgent(settings=s,bus=get_bus(),mcp=_mcp(s),trace_id=_tid(state))
    r=await a.run({"dataset_path":state["dataset_path"],"target_column":state["target_column"],
                   "task_type":state.get("task_type","classification"),"preprocessing_artifact":state.get("preprocessing_artifact",{}),
                   "safe_features":state.get("safe_features",[]),"analysis_id":_aid(state),
                   "memory_context":state.get("memory_context",[]),"agent_outputs":state.get("agent_outputs",{})})
    return {**r,"completed_steps":state.get("completed_steps",[])+["experimentation"]}

async def run_evaluation(state: WorkflowState) -> dict:
    from src.agents.evaluation import EvaluationAgent
    s=get_settings(); a=EvaluationAgent(settings=s,bus=get_bus(),mcp=_mcp(s),trace_id=_tid(state))
    r=await a.run({"experiment_results":state.get("experiment_results",[]),"task_type":state.get("task_type","classification"),
                   "analysis_id":_aid(state),"target_column":state["target_column"],"agent_outputs":state.get("agent_outputs",{})})
    return {**r,"completed_steps":state.get("completed_steps",[])+["evaluation"]}

async def approval_gate_post_evaluation(state: WorkflowState) -> dict:
    from src.agents.approval_gate import ApprovalGate
    s=get_settings(); g=ApprovalGate(s)
    ev=state.get("agent_outputs",{}).get("evaluation",{})
    summary,details=ApprovalGate.build_evaluation_summary(ev)
    r=await g.evaluate("post_evaluation",summary,details,state)
    return {**r,"approval_gates":{**state.get("approval_gates",{}),**r.get("approval_gates",{})}}

# Phase 6
async def run_reviewer(state: WorkflowState) -> dict:
    from src.agents.reviewer import ReviewerAgent
    s=get_settings(); a=ReviewerAgent(settings=s,bus=get_bus(),mcp=_mcp(s),trace_id=_tid(state))
    r=await a.run({"task_type":state.get("task_type","classification"),"user_question":state.get("user_question",""),
                   "agent_outputs":state.get("agent_outputs",{}),"leakage_report":state.get("leakage_report",{}),
                   "evaluation_summary":state.get("evaluation_summary",{}),"dataset_profile":state.get("dataset_profile",{}),"analysis_id":_aid(state)})
    return {**r,"completed_steps":state.get("completed_steps",[])+["reviewer"]}

async def run_architect(state: WorkflowState) -> dict:
    from src.agents.ml_architect import MLArchitectAgent
    s=get_settings(); a=MLArchitectAgent(settings=s,bus=get_bus(),mcp=_mcp(s),trace_id=_tid(state))
    r=await a.run({"task_type":state.get("task_type","classification"),"user_question":state.get("user_question",""),
                   "evaluation_summary":state.get("evaluation_summary",{}),"dataset_profile":state.get("dataset_profile",{}),
                   "preprocessing_artifact":state.get("preprocessing_artifact",{}),"leakage_report":state.get("leakage_report",{}),
                   "safe_features":state.get("safe_features",[]),"agent_outputs":state.get("agent_outputs",{}),"analysis_id":_aid(state)})
    return {**r,"completed_steps":state.get("completed_steps",[])+["architect"]}

async def run_rca(state: WorkflowState) -> dict:
    from src.agents.rca import RCAAgent
    s=get_settings(); a=RCAAgent(settings=s,bus=get_bus(),mcp=_mcp(s),trace_id=_tid(state))
    r=await a.run({"task_type":state.get("task_type","classification"),"agent_outputs":state.get("agent_outputs",{}),
                   "evaluation_summary":state.get("evaluation_summary",{}),"leakage_report":state.get("leakage_report",{}),
                   "dataset_profile":state.get("dataset_profile",{}),"analysis_id":_aid(state)})
    return {**r,"completed_steps":state.get("completed_steps",[])+["rca"]}

async def approval_gate_post_review(state: WorkflowState) -> dict:
    from src.agents.approval_gate import ApprovalGate
    s=get_settings(); g=ApprovalGate(s)
    rv=state.get("agent_outputs",{}).get("reviewer",{})
    summary,details=ApprovalGate.build_review_summary(rv)
    r=await g.evaluate("post_review",summary,details,state)
    return {**r,"approval_gates":{**state.get("approval_gates",{}),**r.get("approval_gates",{})}}

# Phase 7
async def run_learning(state: WorkflowState) -> dict:
    from src.agents.learning_agent import LearningAgent
    s=get_settings(); a=LearningAgent(settings=s,bus=get_bus(),mcp=_mcp(s),trace_id=_tid(state))
    r=await a.run({**state,"agent_outputs":state.get("agent_outputs",{})})
    return {**r,"completed_steps":state.get("completed_steps",[])+["learning"]}

async def run_self_evaluation(state: WorkflowState) -> dict:
    from src.agents.self_evaluation import SelfEvaluationAgent
    s=get_settings(); a=SelfEvaluationAgent(settings=s,bus=get_bus(),mcp=_mcp(s),trace_id=_tid(state))
    r=await a.run({"analysis_id":_aid(state),"agent_outputs":state.get("agent_outputs",{})})
    return {**r,"completed_steps":state.get("completed_steps",[])+["self_eval"]}

async def run_report_generation(state: WorkflowState) -> dict:
    from src.reports.generator import ReportGeneratorAgent
    s=get_settings(); a=ReportGeneratorAgent(settings=s,bus=get_bus(),mcp=_mcp(s),trace_id=_tid(state))
    r=await a.run({**state,"agent_outputs":state.get("agent_outputs",{})})
    return {**r,"completed_steps":state.get("completed_steps",[])+["report_gen"]}
