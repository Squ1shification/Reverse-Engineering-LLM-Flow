#!/usr/bin/env python3
from __future__ import annotations

import ast as _ast
import json
import math as _math
import os
import re
import sys
from collections import Counter
from datetime import date, datetime, timezone
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from crewai import Agent, Crew, LLM, Process, Task
from crewai.flow.flow import Flow, listen, start


# ============================================================
# LLM + Ghidra MCP backends
# ============================================================
@lru_cache(maxsize=1)
def get_llm() -> "LLM":
    model = os.getenv("LLM_MODEL")
    if not model:
        sys.exit("Error: LLM_MODEL is not set.")
    kwargs = {}
    if os.getenv("LLM_API_KEY"):
        kwargs["api_key"] = os.getenv("LLM_API_KEY")
    if os.getenv("LLM_BASE_URL"):
        kwargs["base_url"] = os.getenv("LLM_BASE_URL").rstrip("/")
        if not model.startswith("openai/"):
            model = f"openai/{model}"
    return LLM(model=model, **kwargs)


def ghidra_tools() -> list:
    """Connect to LaurieWired/GhidraMCP: the SSE bridge (default) or a stdio command."""
    if os.getenv("ALLOW_NO_GHIDRA") == "1":
        return []
    cmd = os.getenv("GHIDRA_MCP_COMMAND", "").strip()
    url = os.getenv("GHIDRA_MCP_SSE_URL", "http://127.0.0.1:8081/sse").strip()
    try:
        from crewai_tools import MCPServerAdapter
        if cmd:
            from mcp import StdioServerParameters
            parts = cmd.split()
            params = StdioServerParameters(command=parts[0], args=parts[1:])
        else:
            params = {"url": url}
        return list(MCPServerAdapter(params).tools)
    except SystemExit:
        raise
    except Exception as e:
        sys.exit(f"Error: could not connect to GhidraMCP ({e}). Set GHIDRA_MCP_SSE_URL or "
                 f"GHIDRA_MCP_COMMAND, or ALLOW_NO_GHIDRA=1 for a dry run (extraction then fails explicitly).")


AGENT_EXECUTION_RULES = """\
Agent execution rules (follow exactly):
1. Perform exactly one task. 2. Use only the assigned inputs. 3. Use tools for extraction.
4. Do not invent information; return null/empty/"unknown" when unavailable. 5. Preserve the
address/function/tool evidence behind each fact. 6. Separate observed facts from interpretation.
7. Do not identify vulnerabilities. 8. Follow the output schema exactly; no extra fields.
9. Report incomplete work. 10. Do not silently omit results. 11. Do not repeat completed work.
12. Stop when the task is complete.
"""


# ============================================================
# Types, status, field type registry, spec, result
# ============================================================
class TaskType(str, Enum):
    EXTRACTION = "extraction"
    CLASSIFICATION = "classification"
    INTERPRETATION = "interpretation"
    RECONSTRUCTION = "reconstruction"
    VERIFICATION = "verification"
    RUNTIME = "runtime"
    ASSEMBLY = "assembly"


class TaskStatus(str, Enum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    SKIPPED = "skipped"


# Explicit types per field name (type, required). Optionals may be absent/null; required must be present.
FIELD_TYPES: Dict[str, Tuple[Any, bool]] = {
    "address": (str, True), "name": (Optional[str], False), "size": (Optional[int], False),
    "module": (Optional[str], False), "function_type": (Optional[str], False),
    "value": (str, True), "section": (Optional[str], False), "library": (str, True),
    "function": (str, True), "symbol": (str, True), "start": (str, True), "end": (str, True),
    "permissions": (Optional[str], False), "type": (Optional[str], False), "kind": (str, True),
    "original_string": (str, True), "category": (str, True), "pseudocode": (str, True),
    "instructions": (Any, True), "parameters": (Any, False), "return_type": (Optional[str], False),
    "calling_convention": (Optional[str], False), "locals": (Any, False),
    "caller": (str, True), "callee": (str, True), "call_site": (Optional[str], False),
    "from": (str, True), "to": (str, True), "string_address": (str, True), "api": (str, True),
    "primary_operation": (str, True), "inputs": (Any, False), "operations": (Any, False),
    "calls": (Any, False), "return_behavior": (Optional[str], False), "evidence": (Any, False),
    "confidence": (Any, False), "unknowns": (Any, False), "responsibility": (str, True),
    "duplicate_of": (Optional[str], False), "reason": (Optional[str], False),
    "what_is_unresolved": (str, True), "possible_targets": (Any, False),
    "registration_site": (str, True), "callback": (str, True), "dispatch_kind": (str, True),
    "targets": (Any, False), "from_module": (str, True), "to_module": (str, True), "edge": (Any, False),
    "role": (str, True), "called_by": (Any, False), "fields": (Any, True), "structure": (str, True),
    "offset": (Any, True), "access": (str, True), "target": (Optional[str], False),
    "object": (str, True), "stage": (str, True), "type_a": (str, True), "type_b": (str, True),
    "relationship": (str, True), "source_kind": (str, True), "transformation": (str, True),
    "check": (str, True), "operation_kind": (str, True), "operation": (str, True),
    "source": (str, True), "path": (Any, True), "sink": (str, True), "scenario": (str, True),
    "trace": (Any, True), "coverage": (Any, True), "crashes": (Any, True), "cases": (Any, True),
    "group": (str, True), "path_constraints": (Any, False), "result": (Any, True), "event": (str, True),
    "prediction": (str, True), "changed_function": (str, True), "change_kind": (str, True),
    "technique": (str, True), "recovered_evidence": (Any, False), "verification_status": (str, True),
    "actual": (Any, False), "actual_result": (Any, False), "claimed_relationship": (str, True),
    "source_address": (str, True), "destination_address": (str, True), "claim": (str, True),
    "has_evidence": (Any, True), "claim_a": (str, True), "claim_b": (str, True), "conflict": (str, True),
    "area": (str, True), "status": (str, True), "package": (Any, True),
    # --- generic anchors reused across the full roster (one required anchor per record) ---
    "item": (str, True), "description": (Optional[str], False), "summary": (Optional[str], False),
    "hashes": (Any, False), "timestamp": (Optional[str], False), "format": (Optional[str], False),
    "architecture": (Optional[str], False), "bitness": (Optional[str], False),
    "endianness": (Optional[str], False), "compiler": (Optional[str], False),
    "entry_point": (Optional[str], False), "dependency": (str, True), "resource": (str, True),
    "gap": (Optional[str], False), "mitigation": (str, True), "enabled": (Any, False),
    "entropy": (Any, False), "packed": (Any, False), "signal": (Optional[str], False),
    "block": (str, True), "branch": (str, True), "condition": (Optional[str], False),
    "vtable": (str, True), "thunk": (str, True), "handler": (str, True), "node": (str, True),
    "members": (Any, False), "union": (str, True), "field": (str, True),
    "inferred_type": (Optional[str], False), "pointer": (str, True), "buffer_op": (str, True),
    "allocation": (str, True), "rtti": (Any, False), "class_name": (str, True),
    "base_classes": (Any, False), "global_name": (str, True), "sync_primitive": (str, True),
    "alignment": (Any, False), "overlap": (Any, False), "argument": (Any, False),
    "propagation": (Any, False), "length_value": (Any, False), "conversion": (str, True),
    "alias": (Any, False), "taint_path": (Any, False), "magic": (Optional[str], False),
    "header_field": (Any, False), "grammar": (Any, False), "message_type": (str, True),
    "state": (str, True), "transition": (Any, False), "boundary": (str, True),
    "privilege": (str, True), "auth_routine": (str, True), "authz_check": (str, True),
    "acl_decision": (str, True), "isolation": (str, True), "assumption": (str, True),
    "precondition": (Any, False), "op": (str, True), "pattern": (str, True),
    "optimization": (str, True), "convention": (Optional[str], False), "stack_frame": (Any, False),
    "prologue": (Any, False), "tls": (Any, False), "runtime": (Optional[str], False),
    "anomaly": (str, True), "flattening": (Any, False), "opaque_predicate": (str, True),
    "recovered_string": (Optional[str], False), "resolved_api": (str, True),
    "anti_analysis": (str, True), "config": (Any, False), "hook": (str, True),
    "state_snapshot": (Any, False), "constraint": (Any, False), "harness": (str, True),
    "corpus": (Any, False), "minimized": (Any, False), "match": (Any, False), "diff": (Any, False),
    "algorithm": (str, True), "crypto_impl": (str, True), "serialization": (str, True),
    "workflow": (Any, False), "subsystem": (str, True), "high_level_operation": (str, True),
    "state_machine": (Any, False), "confidence_score": (Any, False), "merged": (Any, False),
    "report": (Any, True), "unresolved_question": (str, True), "constant": (Any, False),
    "io": (Any, False), "local_variable": (Any, False), "callees": (Any, False),
    "label": (Optional[str], False), "value_type": (Optional[str], False),
}


class TaskSpec(BaseModel):
    id: str
    name: str
    phase: int
    type: TaskType
    objective: str
    output_fields: List[str]
    inputs: List[str] = Field(default_factory=list)
    optional_inputs: List[str] = Field(default_factory=list)
    per_function: bool = False
    completeness_input: Optional[str] = None   # output count should cover this input's items
    instructions: List[str] = Field(default_factory=list)
    restrictions: List[str] = Field(default_factory=list)
    completion_criteria: str = ""
    conditional: bool = False


class TaskResult(BaseModel):
    task_id: str
    status: TaskStatus
    input_scope: dict = Field(default_factory=dict)
    results: List[dict] = Field(default_factory=list)
    evidence: List[dict] = Field(default_factory=list)
    unresolved: List[dict] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    statistics: dict = Field(default_factory=lambda: {"items_received": 0, "items_processed": 0, "items_failed": 0})


# ============================================================
# Registry: 59 tasks (id, name, phase, type, objective, fields, inputs, per_function, conditional, completeness_input)
# ============================================================
# Short TaskType aliases for the roster table below.
E, C, I_, Rk, V, Rt, A = (TaskType.EXTRACTION, TaskType.CLASSIFICATION, TaskType.INTERPRETATION,
                          TaskType.RECONSTRUCTION, TaskType.VERIFICATION, TaskType.RUNTIME, TaskType.ASSEMBLY)

# Full agent roster: ~190 atomic agents across 20 layers (0-19), each one responsibility.
# Tuple: (id, name, phase, type, objective, output_fields, inputs, per_function, conditional,
#         completeness_input, optional_inputs).  inputs = all dependencies (for ordering);
#         optional_inputs = the soft subset (a soft dep that failed/partialed does not block).
_T = [
    # ---- Layer 0: Acquisition & Environment ----
    ("target_intake", "Target Intake", 0, E, "Record the target's name, size, hashes, and timestamps.",
     ["item", "description", "hashes", "size", "timestamp"], [], False, False, None, []),
    ("ghidra_session_validator", "Ghidra Session Validator", 0, V, "Confirm the MCP backend is reachable and a program is loaded and analyzed.",
     ["item", "status", "description"], [], False, False, None, []),
    ("module_enumerator", "Module Enumerator", 0, E, "List the modules/namespaces that make up the target.",
     ["item", "description"], [], False, False, None, []),
    ("dependency_lister", "Dependency Lister", 0, E, "List linked libraries and runtime dependencies.",
     ["item", "description"], [], False, False, None, []),
    ("resource_lister", "Resource Lister", 0, E, "List defined data, config, and resource items.",
     ["address", "label", "value_type", "description"], [], False, False, None, []),
    ("readiness_validator", "Readiness Validator", 0, V, "Confirm the environment can analyze the target; record gaps.",
     ["item", "status", "gap"], ["target_intake", "ghidra_session_validator", "module_enumerator", "dependency_lister"],
     False, False, None, ["target_intake", "ghidra_session_validator", "module_enumerator", "dependency_lister"]),

    # ---- Layer 1: Binary Identification / Triage ----
    ("format_identifier", "Format Identifier", 1, E, "Identify the executable format (PE/ELF/Mach-O/other).",
     ["item", "format", "description"], [], False, False, None, []),
    ("architecture_identifier", "Architecture Identifier", 1, E, "Extract architecture, bitness, and endianness.",
     ["item", "architecture", "bitness", "endianness"], [], False, False, None, []),
    ("compiler_fingerprinter", "Compiler Fingerprinter", 1, E, "Identify compiler/toolchain indicators.",
     ["item", "compiler", "description"], [], False, False, None, []),
    ("binary_metadata", "Binary Metadata Extractor", 1, E, "Extract format, architecture, bitness, endianness, compiler, and entry point in one record.",
     ["format", "architecture", "bitness", "endianness", "compiler", "entry_point"], [], False, False, None, []),
    ("entry_points", "Entry Point Extractor", 1, E, "Extract program entry point(s) and registered/init entries.",
     ["address", "name", "kind"], [], False, False, None, []),
    ("sections", "Section Extractor", 1, E, "Extract every section/segment name, range, size, and permissions.",
     ["name", "start", "end", "size", "permissions"], [], False, False, None, []),
    ("imports", "Import Extractor", 1, E, "Extract every imported library and function.",
     ["library", "function", "address"], [], False, False, None, []),
    ("exports", "Export Extractor", 1, E, "Extract every exported symbol and its address.",
     ["symbol", "address"], [], False, False, None, []),
    ("symbols", "Symbol Extractor", 1, Rk, "Merge functions, imports, exports, and globals into a unified symbol inventory.",
     ["address", "name", "kind"], ["functions", "imports", "exports", "globals"], False, False, None,
     ["functions", "imports", "exports", "globals"]),
    ("strings", "String Extractor", 1, E, "Extract defined strings and their addresses.",
     ["address", "value", "section"], [], False, False, None, []),
    ("globals", "Global Extractor", 1, E, "Extract defined data / globals with address, label, and type.",
     ["address", "name", "size", "type"], [], False, False, None, []),
    ("mitigations", "Mitigation Extractor", 1, I_, "Identify binary mitigations (NX, PIE/ASLR, canary, RELRO, CFG, Authenticode) from metadata, sections, and imports.",
     ["mitigation", "enabled", "evidence"], ["binary_metadata", "sections", "imports"], False, False, None,
     ["binary_metadata", "sections", "imports"]),
    ("entropy_packing", "Entropy/Packing Detector", 1, E, "Measure per-section entropy and flag likely packing/compression.",
     ["section", "entropy", "packed"], ["sections"], False, False, None, ["sections"]),
    ("binary_profile_validator", "Binary Profile Validator", 1, V, "Cross-check triage outputs for consistency.",
     ["item", "status", "reason"], ["format_identifier", "architecture_identifier", "sections", "imports"], False, False, None,
     ["format_identifier", "architecture_identifier", "sections", "imports"]),

    # ---- Layer 2: Normalization & Classification ----
    ("string_classifier", "String Classifier", 2, C, "Assign each string one category.",
     ["address", "original_string", "category"], ["strings"], False, False, "strings", []),
    ("function_name_classifier", "Function Name Classifier", 2, C, "Categorize functions from names and metadata.",
     ["address", "name", "category"], ["functions"], False, False, "functions", []),
    ("import_classifier", "Import Classifier", 2, C, "Categorize imports by functionality.",
     ["library", "function", "category"], ["imports"], False, False, "imports", []),
    ("library_identifier", "Library Identifier", 2, C, "Identify known libraries from imports, symbols, and strings.",
     ["library", "evidence"], ["imports", "strings"], False, False, None, ["strings"]),
    ("symbol_classifier", "Symbol Classifier", 2, C, "Classify symbols: named / unnamed / imported / thunk.",
     ["address", "name", "category"], ["symbols"], False, False, "symbols", []),
    ("section_role_classifier", "Section Role Classifier", 2, C, "Classify sections as code / data / resource / other.",
     ["name", "category"], ["sections"], False, False, "sections", []),
    ("entry_point_classifier", "Entry Point Classifier", 2, C, "Categorize entry points by interface.",
     ["address", "name", "category"], ["entry_points"], False, False, "entry_points", []),
    ("duplicate_function_filter", "Duplicate Function Filter", 2, V, "Identify duplicate/overlapping function records.",
     ["address", "duplicate_of", "reason"], ["functions"], False, False, None, []),
    ("unresolved_symbol_filter", "Unresolved Symbol Filter", 2, V, "Identify unresolved functions/references.",
     ["address", "kind", "what_is_unresolved"], ["functions", "imports"], False, False, None, ["imports"]),

    # ---- Layer 3: Function Inventory ----
    ("functions", "Function Extractor", 3, E, "Enumerate every Ghidra-recognized function with name, entry address, size, module.",
     ["name", "address", "size", "module", "function_type"], [], False, False, None, []),
    ("function_address_extractor", "Function Address Extractor", 3, Rk, "Record entry addresses per function.",
     ["address", "name"], ["functions"], False, False, None, []),
    ("function_size_calculator", "Function Size Calculator", 3, Rk, "Record each function's size.",
     ["address", "size"], ["functions"], False, False, None, []),
    ("function_module_tagger", "Function Module Tagger", 3, C, "Tag each function with its containing module/namespace.",
     ["address", "module"], ["functions", "module_enumerator"], False, False, None, ["module_enumerator"]),
    ("function_boundary_validator", "Function Boundary Validator", 3, V, "Verify function boundaries against Ghidra.",
     ["address", "status"], ["functions"], False, False, None, []),
    ("unknown_function_identifier", "Unknown Function Identifier", 3, C, "Identify under-identified (compiler-named/thunk) functions.",
     ["address", "name", "category"], ["functions"], False, False, None, []),
    ("function_prioritizer", "Function Prioritizer", 3, C, "Order functions by investigation value (xrefs, API use, strings, reachability).",
     ["address", "name", "category"], ["functions", "imports"], False, False, None, ["imports"]),

    # ---- Layer 4: Per-Function Analysis (fan-out) ----
    ("func_disassembler", "Function Disassembler", 4, E, "Retrieve the assembly instructions for the assigned function.",
     ["address", "instructions"], ["functions"], True, False, None, ["functions"]),
    ("func_decompiler", "Function Decompiler", 4, E, "Retrieve the Ghidra decompilation for the assigned function.",
     ["address", "pseudocode"], ["functions"], True, False, None, ["functions"]),
    ("func_metadata", "Function Metadata Extractor", 4, E, "Extract address, size, params, return type, convention, locals.",
     ["address", "size", "parameters", "return_type", "calling_convention", "locals"], ["functions"], True, False, None, ["functions"]),
    ("func_calls", "Function Call Extractor", 4, E, "Extract the direct callees of the assigned function.",
     ["caller", "callee", "call_site"], ["functions"], True, False, None, ["functions"]),
    ("func_refs", "Function Reference Extractor", 4, E, "Extract cross-references to the assigned function.",
     ["from", "to", "kind"], ["functions"], True, False, None, ["functions"]),
    ("func_string_mapper", "Function String Mapper", 4, E, "Identify strings referenced by the assigned function.",
     ["function", "string_address", "value"], ["func_decompiler", "strings"], True, False, None, ["func_decompiler", "strings"]),
    ("func_import_mapper", "Function Import Mapper", 4, E, "Identify imported APIs called/referenced by the assigned function.",
     ["function", "api"], ["func_calls", "imports"], True, False, None, ["func_calls", "imports"]),
    ("func_constant_extractor", "Function Constant Extractor", 4, E, "Extract notable constants used by the assigned function.",
     ["function", "constant"], ["func_decompiler"], True, False, None, ["func_decompiler"]),
    ("func_local_var_extractor", "Function Local Variable Extractor", 4, E, "Extract local variables and types for the assigned function.",
     ["function", "local_variable"], ["func_metadata"], True, False, None, ["func_metadata"]),
    ("func_behavior_summarizer", "Function Behavior Summarizer", 4, I_, "Summarize the function from supplied evidence only.",
     ["function_address", "primary_operation", "inputs", "operations", "calls", "return_behavior", "evidence", "confidence", "unknowns"],
     ["func_decompiler", "func_metadata", "func_calls", "func_string_mapper"], True, False, None,
     ["func_metadata", "func_calls", "func_string_mapper"]),
    ("func_io_identifier", "Function IO Identifier", 4, I_, "Identify the function's inputs and outputs.",
     ["function", "io", "description"], ["func_decompiler", "func_metadata"], True, False, None, ["func_metadata"]),
    ("func_responsibility_classifier", "Function Responsibility Classifier", 4, C, "Assign the function one responsibility category.",
     ["function_address", "responsibility"], ["func_behavior_summarizer"], True, False, None, []),
    ("func_evidence_validator", "Function Evidence Validator", 4, V, "Verify the addresses and references of the per-function record.",
     ["function", "status", "reason"], ["func_decompiler", "func_calls", "func_refs"], True, False, None,
     ["func_decompiler", "func_calls", "func_refs"]),

    # ---- Layer 5: Control Flow & Relationships ----
    ("basic_block_extractor", "Basic Block Extractor", 5, E, "Extract basic blocks from the aggregated disassembly.",
     ["address", "block"], ["func_disassembler"], False, False, None, ["func_disassembler"]),
    ("branch_extractor", "Branch Instruction Extractor", 5, E, "Extract branch instructions from the aggregated disassembly.",
     ["address", "branch"], ["func_disassembler"], False, False, None, ["func_disassembler"]),
    ("function_cfg_builder", "Function CFG Builder", 5, Rk, "Build per-function control-flow graphs from blocks and branches.",
     ["address", "node", "edge"], ["basic_block_extractor", "branch_extractor"], False, False, None, ["basic_block_extractor", "branch_extractor"]),
    ("direct_call_graph", "Direct Call Graph Builder", 5, Rk, "Combine direct calls into a program-level call graph.",
     ["caller", "callee"], ["func_calls"], False, False, None, ["func_calls"]),
    ("indirect_call_extractor", "Indirect Call Extractor", 5, E, "Identify indirect calls and candidate targets.",
     ["call_site", "possible_targets"], ["func_disassembler"], False, False, None, ["func_disassembler"]),
    ("function_pointer_extractor", "Function Pointer Extractor", 5, E, "Identify function-pointer references.",
     ["address", "pointer"], ["func_decompiler", "func_refs"], False, False, None, ["func_decompiler", "func_refs"]),
    ("callback_extractor", "Callback Extractor", 5, E, "Identify callback registration sites and callbacks.",
     ["registration_site", "callback"], ["func_calls", "func_refs"], False, False, None, ["func_calls", "func_refs"]),
    ("vtable_locator", "Vtable Locator", 5, E, "Locate candidate vtables.",
     ["address", "vtable"], ["globals", "func_refs"], False, False, None, ["globals", "func_refs"]),
    ("virtual_dispatch_resolver", "Virtual Dispatch Resolver", 5, Rk, "Resolve virtual calls to candidate targets.",
     ["call_site", "targets"], ["vtable_locator", "indirect_call_extractor"], False, False, None, ["vtable_locator", "indirect_call_extractor"]),
    ("jump_table_detector", "Jump Table Detector", 5, E, "Detect jump/switch tables.",
     ["address", "targets"], ["func_disassembler"], False, False, None, ["func_disassembler"]),
    ("switch_reconstructor", "Switch Reconstructor", 5, Rk, "Reconstruct switch statements from jump tables.",
     ["address", "dispatch_kind", "targets"], ["jump_table_detector"], False, False, None, ["jump_table_detector"]),
    ("thunk_identifier", "Thunk Identifier", 5, E, "Identify thunks and trampolines.",
     ["address", "thunk"], ["functions"], False, False, None, ["functions"]),
    ("exception_handler_extractor", "Exception Handler Extractor", 5, E, "Extract exception/unwind metadata and handlers.",
     ["address", "handler"], ["sections", "functions"], False, False, None, ["sections", "functions"]),
    ("interprocedural_cfg_builder", "Interprocedural CFG Builder", 5, Rk, "Build the program-level control-flow graph.",
     ["node", "edge"], ["function_cfg_builder", "direct_call_graph"], False, False, None, ["function_cfg_builder", "direct_call_graph"]),
    ("cross_module_mapper", "Cross-Module Relationship Mapper", 5, Rk, "Identify calls/references crossing module boundaries.",
     ["from_module", "to_module", "edge"], ["func_calls", "func_refs"], False, False, None, ["func_calls", "func_refs"]),
    ("init_mapper", "Initialization Mapper", 5, Rk, "Identify constructors/init routines and their relationships.",
     ["address", "role", "called_by"], ["functions", "func_calls"], False, False, None, ["func_calls"]),
    ("edge_validator", "Edge Validator", 5, V, "Verify both endpoints of each call/reference edge exist.",
     ["from", "to", "status"], ["direct_call_graph"], False, False, None, ["direct_call_graph"]),
    ("unresolved_edge_reporter", "Unresolved Edge Reporter", 5, V, "Record call/reference edges that cannot be resolved.",
     ["call_site", "what_is_unresolved"], ["direct_call_graph", "indirect_call_extractor"], False, False, None, ["direct_call_graph", "indirect_call_extractor"]),

    # ---- Layer 6: Data Structures & Memory ----
    ("structure_extractor", "Structure Extractor", 6, E, "Extract defined data items and candidate structures with their types.",
     ["name", "fields"], [], False, False, None, []),
    ("structure_layout", "Structure Layout Analyzer", 6, I_, "Record field offsets, sizes, and types per structure.",
     ["structure", "offset", "size", "type"], ["structure_extractor"], False, False, None, ["structure_extractor"]),
    ("enum_extractor", "Enum Extractor", 6, E, "Extract enums and their members.",
     ["item", "members"], ["globals"], False, False, None, ["globals"]),
    ("union_extractor", "Union Extractor", 6, E, "Extract unions.",
     ["union", "fields"], ["structure_extractor"], False, False, None, ["structure_extractor"]),
    ("field_offset_extractor", "Field Offset Extractor", 6, E, "Identify field-access offsets in code.",
     ["address", "offset"], ["func_disassembler"], False, False, None, ["func_disassembler"]),
    ("field_type_inference", "Field Type Inference", 6, I_, "Infer field types from access evidence (marked inferred).",
     ["field", "inferred_type", "evidence", "confidence"], ["field_offset_extractor"], False, False, None, ["field_offset_extractor"]),
    ("pointer_ref_extractor", "Pointer Reference Extractor", 6, E, "Identify pointer references and read/write sites.",
     ["address", "access", "target"], ["func_disassembler"], False, False, None, ["func_disassembler"]),
    ("buffer_op_extractor", "Buffer Operation Extractor", 6, E, "Identify buffer read/write/copy/resize/compare operations.",
     ["function", "operation", "address"], ["func_decompiler"], False, False, None, ["func_decompiler"]),
    ("allocation_extractor", "Allocation Extractor", 6, E, "Identify allocation/deallocation calls.",
     ["function", "kind", "api"], ["func_import_mapper"], False, False, None, ["func_import_mapper"]),
    ("object_lifecycle", "Object Lifecycle Analyzer", 6, Rk, "Trace object create/init/use/cleanup/destroy.",
     ["object", "stage", "function"], ["structure_extractor", "func_calls"], False, False, None, ["structure_extractor", "func_calls"]),
    ("rtti_extractor", "RTTI Extractor", 6, E, "Extract C++ RTTI metadata.",
     ["address", "rtti", "class_name"], ["globals", "strings"], False, False, None, ["globals", "strings"]),
    ("class_hierarchy_reconstructor", "Class Hierarchy Reconstructor", 6, Rk, "Reconstruct class hierarchies.",
     ["class_name", "base_classes"], ["rtti_extractor", "vtable_locator"], False, False, None, ["rtti_extractor", "vtable_locator"]),
    ("vtable_reconstructor", "Vtable Reconstructor", 6, Rk, "Reconstruct vtable layouts.",
     ["vtable", "members"], ["vtable_locator", "functions"], False, False, None, ["vtable_locator", "functions"]),
    ("type_relationship", "Type Relationship Analyzer", 6, Rk, "Identify relationships between recovered types.",
     ["type_a", "type_b", "relationship"], ["structure_extractor"], False, False, None, ["structure_extractor"]),
    ("global_state_mapper", "Global State Mapper", 6, Rk, "Map globals, singletons, and their roles.",
     ["global_name", "role"], ["globals", "func_refs"], False, False, None, ["globals", "func_refs"]),
    ("sync_primitive_extractor", "Synchronization Primitive Extractor", 6, E, "Identify mutexes/locks/condition variables.",
     ["sync_primitive", "address"], ["imports", "globals"], False, False, None, ["imports", "globals"]),
    ("layout_validator", "Layout Validator", 6, V, "Check offsets, sizes, alignment, and overlaps.",
     ["structure", "status", "overlap"], ["structure_layout"], False, False, None, ["structure_layout"]),

    # ---- Layer 7: Data Flow & Taint ----
    ("input_source_extractor", "Input Source Extractor", 7, E, "Identify where external/untrusted input enters.",
     ["address", "source_kind", "function"], ["func_import_mapper", "entry_points"], False, False, None, ["func_import_mapper", "entry_points"]),
    ("sensitive_sink_extractor", "Sensitive Sink Extractor", 7, E, "Identify sensitive sinks (memory/file/network/exec/deserialization).",
     ["function", "sink", "api"], ["func_import_mapper"], False, False, None, ["func_import_mapper"]),
    ("argument_propagation_extractor", "Argument Propagation Extractor", 7, E, "Track arguments into callees.",
     ["caller", "callee", "argument"], ["func_calls", "func_metadata"], False, False, None, ["func_calls", "func_metadata"]),
    ("return_propagation_extractor", "Return Propagation Extractor", 7, E, "Track returned values between functions.",
     ["caller", "callee", "propagation"], ["func_calls", "func_metadata"], False, False, None, ["func_calls", "func_metadata"]),
    ("global_dataflow_extractor", "Global Data-Flow Extractor", 7, E, "Track reads/writes of globals.",
     ["global_name", "access", "function"], ["globals", "func_refs"], False, False, None, ["globals", "func_refs"]),
    ("validation_extractor", "Validation Extractor", 7, E, "Identify comparisons/bounds/validation routines.",
     ["function", "check", "address"], ["func_decompiler"], False, False, None, ["func_decompiler"]),
    ("transformation_extractor", "Transformation Extractor", 7, E, "Identify modify/convert/decode/normalize operations.",
     ["function", "transformation"], ["func_decompiler"], False, False, None, ["func_decompiler"]),
    ("length_size_propagation", "Length/Size Propagation Extractor", 7, E, "Track length/size values across operations.",
     ["function", "length_value"], ["func_decompiler"], False, False, None, ["func_decompiler"]),
    ("integer_conversion_tracker", "Integer Conversion Tracker", 7, E, "Track integer conversions/truncations.",
     ["address", "conversion"], ["func_disassembler"], False, False, None, ["func_disassembler"]),
    ("pointer_alias_analyzer", "Pointer/Alias Analyzer", 7, I_, "Identify pointer aliasing relationships.",
     ["pointer", "alias", "confidence"], ["pointer_ref_extractor"], False, False, None, ["pointer_ref_extractor"]),
    ("dataflow_mapper", "Data-Flow Mapper", 7, Rk, "Connect sources, transformations, validation, and sinks.",
     ["source", "path", "sink"], ["input_source_extractor", "transformation_extractor", "validation_extractor", "sensitive_sink_extractor"],
     False, False, None, ["input_source_extractor", "transformation_extractor", "validation_extractor", "sensitive_sink_extractor"]),
    ("taint_propagation", "Taint Propagation", 7, Rk, "Propagate taint from sources to sinks.",
     ["source", "taint_path", "sink"], ["dataflow_mapper"], False, False, None, ["dataflow_mapper"]),
    ("dataflow_gap_identifier", "Data-Flow Gap Identifier", 7, V, "Record unresolved data-flow paths.",
     ["path", "reason"], ["dataflow_mapper"], False, False, None, ["dataflow_mapper"]),

    # ---- Layer 8: Input Format & Protocol ----
    ("magic_header_extractor", "Magic/Header Extractor", 8, E, "Identify magic bytes and header fields from the image base.",
     ["address", "magic", "header_field"], [], False, False, None, []),
    ("field_grammar_reconstructor", "Field Grammar Reconstructor", 8, I_, "Reconstruct the byte-level field grammar from parser code.",
     ["item", "grammar", "evidence", "confidence"], ["func_decompiler"], False, False, None, ["func_decompiler"]),
    ("checksum_crc_identifier", "Checksum/CRC Identifier", 8, I_, "Identify checksum/CRC routines.",
     ["function", "item", "confidence"], ["func_decompiler", "func_constant_extractor"], False, False, None, ["func_decompiler", "func_constant_extractor"]),
    ("encoding_compression_identifier", "Encoding/Compression Identifier", 8, I_, "Identify codec routines.",
     ["function", "item", "confidence"], ["imports", "func_decompiler"], False, False, None, ["imports", "func_decompiler"]),
    ("encryption_identifier", "Encryption Identifier", 8, I_, "Identify cryptographic routines.",
     ["function", "item", "confidence"], ["imports", "func_constant_extractor"], False, False, None, ["imports", "func_constant_extractor"]),
    ("message_type_classifier", "Message Type Classifier", 8, C, "Classify message/record types.",
     ["message_type", "evidence"], ["field_grammar_reconstructor"], False, False, None, ["field_grammar_reconstructor"]),
    ("protocol_state_machine", "Protocol State Machine Reconstructor", 8, Rk, "Reconstruct the required call/message sequence.",
     ["state", "transition"], ["message_type_classifier", "interprocedural_cfg_builder"], False, False, None, ["message_type_classifier", "interprocedural_cfg_builder"]),

    # ---- Layer 9: Security Architecture ----
    ("trust_boundary_identifier", "Trust Boundary Identifier", 9, I_, "Identify boundaries between components.",
     ["boundary", "description", "confidence"], ["cross_module_mapper", "dataflow_mapper"], False, False, None, ["cross_module_mapper", "dataflow_mapper"]),
    ("privilege_transition_extractor", "Privilege Transition Extractor", 9, E, "Identify privilege-changing calls.",
     ["function", "privilege", "api"], ["func_import_mapper"], False, False, None, ["func_import_mapper"]),
    ("authentication_routine_identifier", "Authentication Routine Identifier", 9, I_, "Identify authentication routines.",
     ["function", "auth_routine", "confidence"], ["strings", "dataflow_mapper"], False, False, None, ["strings", "dataflow_mapper"]),
    ("authorization_check_extractor", "Authorization Check Extractor", 9, E, "Identify authorization/permission checks.",
     ["function", "authz_check", "address"], ["func_decompiler"], False, False, None, ["func_decompiler"]),
    ("access_control_extractor", "Access Control Extractor", 9, E, "Identify access-control decisions.",
     ["function", "acl_decision"], ["func_decompiler", "func_import_mapper"], False, False, None, ["func_decompiler", "func_import_mapper"]),
    ("sandbox_isolation_identifier", "Sandbox/Isolation Identifier", 9, I_, "Identify isolation/sandbox mechanisms.",
     ["isolation", "evidence", "confidence"], ["func_import_mapper"], False, False, None, ["func_import_mapper"]),
    ("privileged_service_mapper", "Privileged Service Mapper", 9, Rk, "Map interactions with privileged services.",
     ["function", "target", "edge"], ["func_import_mapper", "dataflow_mapper"], False, False, None, ["func_import_mapper", "dataflow_mapper"]),
    ("untrusted_privileged_crossing", "Untrusted->Privileged Crossing Mapper", 9, Rk, "Map where untrusted data crosses into privileged code.",
     ["source", "sink", "boundary"], ["dataflow_mapper", "trust_boundary_identifier"], False, False, None, ["dataflow_mapper", "trust_boundary_identifier"]),
    ("security_assumption_recorder", "Security Assumption Recorder", 9, I_, "Record the assumptions each boundary rests on.",
     ["boundary", "assumption"], ["trust_boundary_identifier", "dataflow_mapper"], False, False, None, ["trust_boundary_identifier", "dataflow_mapper"]),

    # ---- Layer 10: Security-Relevant Operations (inventory only) ----
    ("memory_op_cataloger", "Memory Operation Cataloger", 10, E, "Catalog memory manipulation and bounds operations.",
     ["function", "op", "address"], ["buffer_op_extractor", "func_decompiler"], False, False, None, ["buffer_op_extractor", "func_decompiler"]),
    ("integer_arith_cataloger", "Integer Arithmetic Cataloger", 10, E, "Catalog size/offset arithmetic.",
     ["function", "op"], ["func_decompiler"], False, False, None, ["func_decompiler"]),
    ("parsing_deser_cataloger", "Parsing/Deserialization Cataloger", 10, E, "Catalog parsers and deserializers.",
     ["function", "op"], ["field_grammar_reconstructor", "dataflow_mapper"], False, False, None, ["field_grammar_reconstructor", "dataflow_mapper"]),
    ("filesystem_path_cataloger", "Filesystem/Path Cataloger", 10, E, "Catalog filesystem and path operations.",
     ["function", "op", "api"], ["func_import_mapper"], False, False, None, ["func_import_mapper"]),
    ("network_protocol_cataloger", "Network/Protocol Cataloger", 10, E, "Catalog network/protocol operations.",
     ["function", "op", "api"], ["func_import_mapper"], False, False, None, ["func_import_mapper"]),
    ("process_exec_cataloger", "Process/Command Exec Cataloger", 10, E, "Catalog process creation and command execution.",
     ["function", "op", "api"], ["func_import_mapper"], False, False, None, ["func_import_mapper"]),
    ("dynamic_loading_cataloger", "Dynamic Loading/Plugin Cataloger", 10, E, "Catalog dynamic loading and plugin execution.",
     ["function", "op", "api"], ["func_import_mapper"], False, False, None, ["func_import_mapper"]),
    ("crypto_op_cataloger", "Cryptographic Operation Cataloger", 10, E, "Catalog crypto and key-handling operations.",
     ["function", "op"], ["encryption_identifier"], False, False, None, ["encryption_identifier"]),
    ("concurrency_cataloger", "Concurrency Cataloger", 10, E, "Catalog concurrency/shared-state operations.",
     ["function", "op"], ["sync_primitive_extractor"], False, False, None, ["sync_primitive_extractor"]),
    ("resource_mgmt_cataloger", "Resource Management Cataloger", 10, E, "Catalog resource acquisition/release and failure handling.",
     ["function", "op"], ["allocation_extractor", "func_decompiler"], False, False, None, ["allocation_extractor", "func_decompiler"]),
    ("operation_precondition_recorder", "Operation Precondition Recorder", 10, I_, "Record callers, inputs, and constraints per sensitive operation.",
     ["op", "precondition", "evidence"], ["memory_op_cataloger", "filesystem_path_cataloger", "network_protocol_cataloger"], False, False, None,
     ["memory_op_cataloger", "filesystem_path_cataloger", "network_protocol_cataloger"]),

    # ---- Layer 11: Compiler & Runtime Reconstruction ----
    ("compiler_pattern_identifier", "Compiler Pattern Identifier", 11, I_, "Identify compiler-generated patterns.",
     ["pattern", "evidence", "confidence"], ["func_disassembler"], False, False, None, ["func_disassembler"]),
    ("optimization_pattern_identifier", "Optimization Pattern Identifier", 11, I_, "Identify optimization patterns (inlining, tail calls).",
     ["optimization", "evidence", "confidence"], ["func_disassembler", "function_cfg_builder"], False, False, None, ["func_disassembler", "function_cfg_builder"]),
    ("calling_convention_recoverer", "Calling Convention Recoverer", 11, E, "Recover calling conventions.",
     ["function", "convention"], ["func_metadata"], False, False, None, ["func_metadata"]),
    ("stack_frame_analyzer", "Stack Frame Analyzer", 11, E, "Recover stack-frame layouts.",
     ["function", "stack_frame"], ["func_disassembler"], False, False, None, ["func_disassembler"]),
    ("prologue_epilogue_analyzer", "Prologue/Epilogue Analyzer", 11, E, "Analyze prologues and epilogues.",
     ["function", "prologue"], ["func_disassembler"], False, False, None, ["func_disassembler"]),
    ("global_ctor_dtor_identifier", "Global Ctor/Dtor Identifier", 11, E, "Identify global constructors/destructors.",
     ["address", "role"], ["init_mapper", "sections"], False, False, None, ["init_mapper", "sections"]),
    ("tls_analyzer", "TLS Analyzer", 11, E, "Analyze thread-local storage.",
     ["address", "tls"], ["sections", "globals"], False, False, None, ["sections", "globals"]),
    ("language_runtime_identifier", "Language Runtime Identifier", 11, I_, "Identify the language runtime (C++/Rust/Go/.NET/ObjC/Swift) and its metadata.",
     ["runtime", "evidence", "confidence"], ["binary_metadata", "strings", "symbols"], False, False, None, ["binary_metadata", "strings", "symbols"]),

    # ---- Layer 12: Obfuscation / Anti-Analysis (conditional) ----
    ("section_anomaly_detector", "Section Anomaly Detector", 12, E, "Detect anomalous sections.",
     ["section", "anomaly"], ["sections", "entropy_packing"], False, True, None, ["sections", "entropy_packing"]),
    ("import_anomaly_detector", "Import Anomaly Detector", 12, E, "Detect import-table anomalies.",
     ["item", "anomaly"], ["imports"], False, True, None, ["imports"]),
    ("self_modifying_code_detector", "Self-Modifying Code Detector", 12, E, "Detect runtime code-modification patterns.",
     ["address", "signal"], ["func_disassembler"], False, True, None, ["func_disassembler"]),
    ("cfg_flattening_classifier", "Control-Flow Flattening Classifier", 12, I_, "Identify CFG flattening.",
     ["function", "flattening", "confidence"], ["function_cfg_builder"], False, True, None, ["function_cfg_builder"]),
    ("opaque_predicate_identifier", "Opaque Predicate Identifier", 12, I_, "Identify opaque predicates.",
     ["address", "opaque_predicate", "confidence"], ["function_cfg_builder", "func_decompiler"], False, True, None, ["function_cfg_builder", "func_decompiler"]),
    ("string_deobfuscator", "String Deobfuscator", 12, I_, "Recover obfuscated strings/constants.",
     ["address", "recovered_string", "confidence"], ["func_decompiler", "func_constant_extractor"], False, True, None, ["func_decompiler", "func_constant_extractor"]),
    ("api_hash_resolver", "API Hash Resolver", 12, I_, "Resolve dynamically resolved/hashed APIs.",
     ["constant", "resolved_api", "confidence"], ["func_constant_extractor", "imports"], False, True, None, ["func_constant_extractor", "imports"]),
    ("import_reconstructor", "Import Reconstructor", 12, Rk, "Reconstruct a hidden import table.",
     ["resolved_api", "address"], ["api_hash_resolver"], False, True, None, ["api_hash_resolver"]),
    ("anti_debug_vm_detector", "Anti-Debug/Anti-VM Detector", 12, E, "Identify anti-debug/anti-VM behavior.",
     ["function", "anti_analysis"], ["func_import_mapper", "func_decompiler"], False, True, None, ["func_import_mapper", "func_decompiler"]),
    ("deobfuscation_prioritizer", "Deobfuscation Prioritizer", 12, C, "Prioritize regions for deobfuscation.",
     ["address", "category"], ["section_anomaly_detector"], False, True, None, ["section_anomaly_detector"]),
    ("deobfuscation_validator", "Deobfuscation Result Validator", 12, V, "Validate recovered code/symbols.",
     ["item", "status"], ["string_deobfuscator", "import_reconstructor"], False, True, None, ["string_deobfuscator", "import_reconstructor"]),

    # ---- Layer 13: Dynamic Analysis (conditional, needs a runtime backend) ----
    ("instrumentation_config_generator", "Instrumentation Config Generator", 13, Rt, "Generate the instrumentation config for a scenario.",
     ["scenario", "config"], ["entry_points"], False, True, None, ["entry_points"]),
    ("execution_env_validator", "Execution Environment Validator", 13, V, "Confirm a reproducible execution environment.",
     ["item", "status"], [], False, True, None, []),
    ("function_hook_installer", "Function Hook Installer", 13, Rt, "Install hooks for the assigned functions.",
     ["function", "hook"], ["instrumentation_config_generator"], False, True, None, ["instrumentation_config_generator"]),
    ("execution_trace_collector", "Execution Trace Collector", 13, Rt, "Run the scenario and collect the trace.",
     ["scenario", "trace"], ["instrumentation_config_generator"], False, True, None, ["instrumentation_config_generator"]),
    ("api_call_collector", "API Call Collector", 13, Rt, "Collect observed API/system calls.",
     ["from", "to"], ["execution_trace_collector"], False, True, None, ["execution_trace_collector"]),
    ("memory_event_collector", "Memory Event Collector", 13, Rt, "Collect allocation/free/memory events.",
     ["event", "address", "size"], ["execution_trace_collector"], False, True, None, ["execution_trace_collector"]),
    ("module_load_collector", "Module Load Collector", 13, Rt, "Record runtime module loads.",
     ["item", "address"], ["execution_trace_collector"], False, True, None, ["execution_trace_collector"]),
    ("crash_collector", "Crash Collector", 13, Rt, "Capture crashes and exceptions.",
     ["item", "trace"], ["execution_trace_collector"], False, True, None, ["execution_trace_collector"]),
    ("crash_deduplicator", "Crash Deduplicator", 13, V, "Group crashes by fault signature.",
     ["group", "crashes"], ["crash_collector"], False, True, None, ["crash_collector"]),
    ("static_dynamic_comparator", "Static-Dynamic Comparator", 13, V, "Compare a static prediction to runtime observation.",
     ["prediction", "result"], ["api_call_collector", "direct_call_graph"], False, True, None, ["api_call_collector", "direct_call_graph"]),
    ("runtime_evidence_validator", "Runtime Evidence Validator", 13, V, "Validate returned runtime evidence.",
     ["item", "status"], ["execution_trace_collector"], False, True, None, ["execution_trace_collector"]),

    # ---- Layer 14: Emulation & Symbolic Execution (conditional) ----
    ("function_emulator", "Function Emulator", 14, Rt, "Emulate one function with concrete inputs.",
     ["function", "result"], ["func_decompiler"], False, True, None, ["func_decompiler"]),
    ("instruction_emulator", "Instruction Emulator", 14, Rt, "Emulate an instruction sequence.",
     ["address", "state_snapshot"], ["func_disassembler"], False, True, None, ["func_disassembler"]),
    ("state_reconstructor", "State Reconstructor", 14, Rt, "Reconstruct register/memory state at a point.",
     ["address", "state_snapshot"], ["function_emulator"], False, True, None, ["function_emulator"]),
    ("symbolic_executor", "Symbolic Executor", 14, Rt, "Symbolically execute a function/path.",
     ["function", "path_constraints", "result"], ["func_decompiler"], False, True, None, ["func_decompiler"]),
    ("path_constraint_extractor", "Path Constraint Extractor", 14, Rt, "Extract path constraints.",
     ["function", "constraint"], ["symbolic_executor"], False, True, None, ["symbolic_executor"]),
    ("branch_condition_analyzer", "Branch Condition Analyzer", 14, I_, "Analyze a branch's deciding condition.",
     ["address", "condition", "confidence"], ["path_constraint_extractor", "func_decompiler"], False, True, None, ["path_constraint_extractor", "func_decompiler"]),
    ("path_explorer", "Path Explorer", 14, Rt, "Selectively explore alternative paths.",
     ["function", "path"], ["symbolic_executor"], False, True, None, ["symbolic_executor"]),

    # ---- Layer 15: Fuzzing (conditional) ----
    ("harness_discovery", "Harness Discovery", 15, I_, "Identify a fuzzable entry/harness point.",
     ["harness", "evidence", "confidence"], ["entry_points", "field_grammar_reconstructor"], False, True, None, ["entry_points", "field_grammar_reconstructor"]),
    ("seed_corpus_generator", "Seed Corpus Generator", 15, I_, "Generate a seed corpus from the input grammar.",
     ["item", "corpus"], ["field_grammar_reconstructor"], False, True, None, ["field_grammar_reconstructor"]),
    ("fuzzer_runner", "Fuzzer Runner", 15, Rt, "Run a coverage-guided fuzzing campaign.",
     ["harness", "coverage", "crashes"], ["harness_discovery", "seed_corpus_generator"], False, True, None, ["harness_discovery", "seed_corpus_generator"]),
    ("coverage_tracker", "Coverage Tracker", 15, Rt, "Track function/branch coverage.",
     ["item", "coverage"], ["fuzzer_runner"], False, True, None, ["fuzzer_runner"]),
    ("fuzz_crash_collector", "Fuzz Crash Collector", 15, Rt, "Collect crashes and test cases.",
     ["crashes", "cases"], ["fuzzer_runner"], False, True, None, ["fuzzer_runner"]),
    ("input_minimizer", "Input Minimizer", 15, Rt, "Minimize a crashing input.",
     ["item", "minimized"], ["fuzz_crash_collector"], False, True, None, ["fuzz_crash_collector"]),

    # ---- Layer 16: Binary Diffing (conditional) ----
    ("function_matcher", "Function Matcher", 16, Rk, "Match functions across two builds.",
     ["item", "match"], ["functions"], False, True, None, ["functions"]),
    ("cfg_comparator", "CFG Comparator", 16, V, "Compare matched functions' CFGs.",
     ["item", "diff"], ["function_matcher", "function_cfg_builder"], False, True, None, ["function_matcher", "function_cfg_builder"]),
    ("changed_function_identifier", "Changed Function Identifier", 16, V, "Identify changed functions.",
     ["changed_function", "change_kind"], ["function_matcher"], False, True, None, ["function_matcher"]),
    ("added_removed_function_identifier", "Added/Removed Function Identifier", 16, V, "Identify added/removed functions.",
     ["changed_function", "change_kind"], ["functions"], False, True, None, ["functions"]),
    ("changed_import_export_identifier", "Changed Import/Export Identifier", 16, V, "Identify changed imports/exports.",
     ["item", "change_kind"], ["imports", "exports"], False, True, None, ["imports", "exports"]),
    ("changed_security_check_identifier", "Changed Security Check Identifier", 16, I_, "Identify changed security checks.",
     ["item", "change_kind", "confidence"], ["changed_function_identifier", "func_decompiler"], False, True, None, ["changed_function_identifier", "func_decompiler"]),

    # ---- Layer 17: Semantic / Behavioral Reconstruction ----
    ("algorithm_recognizer", "Algorithm Recognizer", 17, I_, "Recognize common algorithms/library routines.",
     ["function", "algorithm", "confidence"], ["func_decompiler", "func_constant_extractor"], False, False, None, ["func_decompiler", "func_constant_extractor"]),
    ("crypto_impl_identifier", "Crypto Implementation Identifier", 17, I_, "Identify cryptographic implementations.",
     ["function", "crypto_impl", "confidence"], ["func_constant_extractor", "structure_extractor"], False, False, None, ["func_constant_extractor", "structure_extractor"]),
    ("serialization_framework_identifier", "Serialization Framework Identifier", 17, I_, "Identify serialization frameworks.",
     ["item", "serialization", "confidence"], ["imports", "field_grammar_reconstructor"], False, False, None, ["imports", "field_grammar_reconstructor"]),
    ("authentication_workflow_reconstructor", "Authentication Workflow Reconstructor", 17, I_, "Reconstruct authentication workflows.",
     ["item", "workflow", "confidence"], ["authentication_routine_identifier", "dataflow_mapper"], False, False, None, ["authentication_routine_identifier", "dataflow_mapper"]),
    ("subsystem_grouper", "Subsystem Grouper", 17, I_, "Group functions into logical subsystems.",
     ["subsystem", "members", "confidence"], ["direct_call_graph", "func_behavior_summarizer"], False, False, None, ["direct_call_graph", "func_behavior_summarizer"]),
    ("high_level_operation_reconstructor", "High-Level Operation Reconstructor", 17, I_, "Reconstruct high-level operations from low-level functions.",
     ["high_level_operation", "members", "confidence"], ["subsystem_grouper", "func_behavior_summarizer"], False, False, None, ["subsystem_grouper", "func_behavior_summarizer"]),
    ("state_machine_identifier", "State Machine Identifier", 17, I_, "Identify application-specific state machines.",
     ["item", "state_machine", "confidence"], ["function_cfg_builder", "dataflow_mapper"], False, False, None, ["function_cfg_builder", "dataflow_mapper"]),

    # ---- Layer 18: Verification ----
    ("address_verifier", "Address Verifier", 18, V, "Confirm each reported address exists as claimed.",
     ["address", "verification_status", "actual"], ["functions"], False, False, None, ["functions"]),
    ("reference_verifier", "Reference Verifier", 18, V, "Confirm each reported call/xref exists.",
     ["source_address", "destination_address", "claimed_relationship", "verification_status", "actual_result", "evidence"],
     ["func_calls", "func_refs"], False, False, None, ["func_calls", "func_refs"]),
    ("type_verifier", "Type Verifier", 18, V, "Confirm reported structure layouts/types match Ghidra.",
     ["structure", "verification_status"], ["structure_layout"], False, False, None, ["structure_layout"]),
    ("structure_overlap_checker", "Structure Overlap Checker", 18, V, "Check for impossible overlapping fields.",
     ["structure", "overlap", "status"], ["structure_layout"], False, False, None, ["structure_layout"]),
    ("evidence_completeness", "Evidence Completeness Checker", 18, V, "Confirm every claim has supporting evidence.",
     ["claim", "has_evidence"], [], False, False, None, []),
    ("contradiction_detector", "Contradiction Detector", 18, V, "Find conflicting claims across records.",
     ["claim_a", "claim_b", "conflict"], [], False, False, None, []),
    ("coverage_checker", "Coverage Checker", 18, V, "Compare discovered items against analysis requirements.",
     ["area", "status"], [], False, False, None, []),
    ("confidence_scorer", "Confidence Scorer", 18, V, "Assign a confidence to each claim from its evidence.",
     ["claim", "confidence_score"], [], False, False, None, []),

    # ---- Layer 19: Assembly & Handoff ----
    ("deduplication_agent", "Deduplication Agent", 19, A, "Remove duplicate records, preserving source references.",
     ["item", "merged"], [], False, False, None, []),
    ("record_merger", "Record Merger", 19, A, "Merge per-function and global records into one model.",
     ["item", "merged"], [], False, False, None, []),
    ("intelligence_package_builder", "Intelligence Package Builder", 19, A, "Build the machine-readable structured package from verified records.",
     ["package"], ["binary_metadata", "direct_call_graph", "structure_layout", "dataflow_mapper", "address_verifier", "reference_verifier", "coverage_checker"],
     False, False, None, ["binary_metadata", "direct_call_graph", "structure_layout", "dataflow_mapper", "address_verifier", "reference_verifier", "coverage_checker"]),
    ("report_generator", "Report Generator", 19, A, "Build the human-readable report from the unified model.",
     ["report"], ["intelligence_package_builder"], False, False, None, ["intelligence_package_builder"]),
    ("coverage_reporter", "Coverage Reporter", 19, A, "Compile the coverage matrix and gaps.",
     ["area", "status", "gap"], ["coverage_checker"], False, False, None, ["coverage_checker"]),
    ("unresolved_question_compiler", "Unresolved Question Compiler", 19, A, "Compile remaining unresolved questions.",
     ["unresolved_question", "reason"], [], False, False, None, []),
    ("handoff_validator", "Handoff Validator", 19, V, "Validate the package schema before handoff to exploitation.",
     ["item", "status"], ["intelligence_package_builder"], False, False, None, ["intelligence_package_builder"]),
]

REGISTRY: Dict[str, TaskSpec] = {
    t[0]: TaskSpec(id=t[0], name=t[1], phase=t[2], type=t[3], objective=t[4], output_fields=t[5],
                   inputs=t[6], per_function=t[7], conditional=t[8], completeness_input=t[9],
                   optional_inputs=(t[10] if len(t) > 10 else []))
    for t in _T
}


# ============================================================
# Complete the contracts (type-specific defaults + four worked examples)
# ============================================================
def _default_contract(spec: TaskSpec) -> Tuple[List[str], List[str], str]:
    fields = ", ".join(spec.output_fields)
    by_type = {
        TaskType.EXTRACTION: (
            [f"Query Ghidra for: {spec.objective}", "Retrieve every available record; do not stop early.",
             f"Record each item with exactly these fields: {fields}.",
             "Attach the Ghidra evidence (tool name and address) to each record.",
             "Do not interpret, classify, summarize, or rename."],
            ["Do not infer or invent values.", "Do not interpret or classify.", "Do not identify vulnerabilities."],
            "Every record Ghidra returns is captured, or the reason extraction failed is documented."),
        TaskType.CLASSIFICATION: (
            ["Read each supplied item.", "Assign exactly one category per item.",
             "Preserve each item's identity and address.", f"Return these fields: {fields}.",
             "Use 'unknown' if undetermined; do not remove or add items."],
            ["One category per item.", "Do not infer behavior beyond the category.", "Do not identify vulnerabilities."],
            "Every input item has exactly one category with its identity preserved."),
        TaskType.INTERPRETATION: (
            ["Use only supplied evidence; do not explore further.",
             "State the primary operation, inputs, operations, calls, returns.",
             "Support each claim with an address/reference.", f"Return these fields: {fields}.",
             "If the purpose cannot be established, mark it unknown."],
            ["Use only supplied evidence.", "Do not invent behavior.", "Do not infer security implications."],
            "A concise, evidence-supported description, or an explicit unknown."),
        TaskType.RECONSTRUCTION: (
            ["Use only the supplied extracted records; do not discover new items.",
             "Connect them into the requested relationship/graph.", f"Return these fields: {fields}.",
             "Record unresolved connections with the reason."],
            ["Connect only supplied evidence.", "Do not invent nodes or edges.", "Do not identify vulnerabilities."],
            "All supplied evidence is connected or explicitly marked unresolved."),
        TaskType.VERIFICATION: (
            ["Take each supplied item individually.", "Check it against Ghidra.",
             "Record a status per item (verified/incorrect/unverifiable).", f"Return these fields: {fields}.",
             "Do not repair or reinterpret."],
            ["Do not repair incorrect items.", "Status in {verified, incorrect, unverifiable}."],
            "Every supplied item has an explicit verification status."),
        TaskType.RUNTIME: (
            ["Run only the assigned scenario against the configured backend.",
             "Collect the requested observations; record what was not exercised.", f"Return these fields: {fields}."],
            ["Only the assigned scenario.", "Do not declare vulnerabilities from crashes.", "Do not fabricate observations."],
            "The scenario ran and observations are recorded, or the backend limitation is documented."),
        TaskType.ASSEMBLY: (
            ["Combine only verified records.", "Preserve evidence and confidence; carry unresolved forward.",
             "Remove duplicates while keeping source references.", f"Return these fields: {fields}."],
            ["Combine only verified records.", "Do not invent findings.", "Do not identify vulnerabilities."],
            "A single structured package plus report from verified records."),
    }
    return by_type[spec.type]


for _spec in REGISTRY.values():
    _spec.instructions, _spec.restrictions, _spec.completion_criteria = _default_contract(_spec)

REGISTRY["functions"].instructions = [
    "Query Ghidra for the program's function list.", "Retrieve every available function record.",
    "Record name, entry address, size, and module if available.",
    "Record whether external/imported/internal if available.",
    "Do not summarize or interpret.", "Do not omit functions whose names appear unimportant.",
    "If incomplete, report the failure and the count retrieved."]
REGISTRY["string_classifier"].instructions = [
    "Read each supplied string.", "Assign exactly one category from the allowed list.",
    "Preserve the original string and address.", "Use unknown if undetermined.", "Do not remove strings."]
REGISTRY["func_behavior_summarizer"].instructions = [
    "Read the supplied pseudocode.", "Identify primary operation, inputs, operations, calls, returns.",
    "Describe in 2-5 sentences.", "If unclear, mark unknown.", "Support claims with addresses/references."]
REGISTRY["reference_verifier"].instructions = [
    "Take each supplied reference individually.", "Query Ghidra at the reported address.",
    "Check source/destination exist and the relationship holds.", "Record the result.", "Do not repair references."]


# ============================================================
# Per-task typed record model (explicit types, extra forbidden) + validation pipeline
# ============================================================
@lru_cache(maxsize=None)
def record_model(task_id: str):
    spec = REGISTRY[task_id]
    fields = {}
    for f in spec.output_fields:
        typ, required = FIELD_TYPES.get(f, (Any, False))
        fields[f] = (typ, ... if required else None)
    return create_model(f"{spec.id}_record", __config__=ConfigDict(extra="forbid"), **fields)


def validate(spec: TaskSpec, result: TaskResult, scope: dict) -> List[str]:
    """One validation pipeline for every result, deterministic or LLM: records (typed, no extras),
    evidence, and completeness."""
    problems: List[str] = []
    model = record_model(spec.id)
    for idx, rec in enumerate(result.results):
        if not isinstance(rec, dict):
            problems.append(f"result[{idx}] is not an object")
            continue
        try:
            model(**rec)
        except ValidationError as e:
            detail = "; ".join(f"{err['loc'][0] if err['loc'] else '?'}: {err['msg']}" for err in e.errors()[:4])
            problems.append(f"result[{idx}] invalid: {detail}")
    # Statistics sanity.
    stats = result.statistics or {}
    if not all(k in stats for k in ("items_received", "items_processed", "items_failed")):
        problems.append("statistics missing required counters")
    # Completeness: a classifier must cover every input item.
    if spec.completeness_input and isinstance(scope.get(spec.completeness_input), list):
        received = len(scope[spec.completeness_input])
        produced = len(result.results)
        if produced < received and result.status == TaskStatus.COMPLETED:
            problems.append(f"completeness: {produced} of {received} input items covered")
    return problems


def apply_validation(spec: TaskSpec, result: TaskResult, scope: dict) -> TaskResult:
    problems = validate(spec, result, scope)
    if problems:
        valid = [r for r in result.results
                 if isinstance(r, dict) and not _record_errors(spec, r)]
        result.status = TaskStatus.PARTIAL if valid else TaskStatus.FAILED
        result.results = valid
        result.errors = (result.errors or []) + problems
    return result


def _record_errors(spec: TaskSpec, rec: dict) -> bool:
    try:
        record_model(spec.id)(**rec)
        return False
    except ValidationError:
        return True


# ============================================================
# Deterministic extraction: the first 11 extractors, each with a pure, testable parser
# ============================================================
DETERMINISTIC: Dict[str, Callable[[TaskSpec, dict, list], TaskResult]] = {}
HEX = r"0x[0-9a-fA-F]+"


def find_tool(tools: list, *keywords: str):
    for t in tools:
        name = getattr(t, "name", "").lower()
        if all(k.lower() in name for k in keywords):
            return t
    return None


def call_tool(tool, **kwargs) -> str:
    for how in (lambda: tool.run(**kwargs), lambda: tool._run(**kwargs), lambda: tool.run(kwargs)):
        try:
            return str(how())
        except TypeError:
            continue
    return str(tool.run(kwargs))


# ----- Pure parsers (unit-tested; version-independent) -----
def parse_functions(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        addr = re.search(HEX, line)
        if addr:
            address = addr.group(0)
            name = re.sub(HEX, "", line).strip(" @|\t:-") or None
        else:
            # Ghidra default names embed the address: FUN_00401200, sub_401200, thunk_...
            m = re.search(r"(?:FUN_|sub_|thunk_FUN_|thunk_)([0-9a-fA-F]{6,})", line)
            if not m:
                continue   # no derivable address; required field cannot be formed
            address = "0x" + m.group(1)
            name = line
        out.append({"address": address, "name": name, "size": None, "module": None, "function_type": None})
    return out


def parse_sections(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        addrs = re.findall(HEX, line)
        if len(addrs) >= 2:
            name = re.split(r"[\s:]", line, 1)[0]
            perms = re.search(r"[rwx-]{3,4}", line)
            out.append({"name": name, "start": addrs[0], "end": addrs[1], "size": None,
                        "permissions": perms.group(0) if perms else None})
    return out


def parse_imports(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        addr = re.search(HEX, line)
        core = re.sub(HEX, "", line).strip(" @|\t:-")
        if "::" in core:
            lib, func = core.split("::", 1)
        elif "!" in core:
            lib, func = core.split("!", 1)
        else:
            lib, func = "unknown", core
        if func:
            out.append({"library": lib or "unknown", "function": func, "address": addr.group(0) if addr else "unknown"})
    return out


def parse_exports(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        addr = re.search(HEX, line)
        sym = re.sub(HEX, "", line).strip(" @|\t:-")
        if sym:
            out.append({"symbol": sym, "address": addr.group(0) if addr else "unknown"})
    return out


def parse_strings(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        addr = re.search(HEX, line)
        q = re.search(r'"(.*)"', line)
        value = q.group(1) if q else re.sub(HEX, "", line).strip(" @|\t:-")
        out.append({"address": addr.group(0) if addr else "unknown", "value": value, "section": None})
    return out


def parse_decompile(text: str, address: str) -> List[dict]:
    return [{"address": address or "unknown", "pseudocode": text.strip()}]


def parse_disassemble(text: str, address: str) -> List[dict]:
    instrs = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return [{"address": address or "unknown", "instructions": instrs}]


def parse_xrefs(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        addrs = re.findall(HEX, line)
        if len(addrs) >= 2:
            out.append({"from": addrs[0], "to": addrs[1], "kind": "ref"})
        elif len(addrs) == 1:
            out.append({"from": addrs[0], "to": "unknown", "kind": "ref"})
    return out


def parse_calls(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        addrs = re.findall(HEX, line)
        if len(addrs) >= 2:
            out.append({"caller": addrs[0], "callee": addrs[1], "call_site": addrs[0]})
        elif len(addrs) == 1:
            out.append({"caller": "self", "callee": addrs[0], "call_site": None})
    return out


def _evidence(spec: TaskSpec, tool, raw: str) -> List[dict]:
    return [{"evidence_id": f"{spec.id}:0", "source_tool": getattr(tool, "name", "unknown"),
             "provenance": "ghidra_mcp", "raw": str(raw)[:400]}]


def _extractor(keywords, parser, needs_addr=False):
    def fn(spec: TaskSpec, scope: dict, tools: list) -> TaskResult:
        tool = find_tool(tools, *keywords)
        if tool is None:
            raise LookupError(f"no Ghidra MCP tool matched {keywords} for '{spec.id}'")
        addr = scope.get("function") or scope.get("address")
        raw = call_tool(tool, **({"address": addr} if needs_addr and addr else {}))
        records = parser(raw, addr) if needs_addr else parser(raw)
        return TaskResult(task_id=spec.id, status=TaskStatus.COMPLETED, results=records,
                          evidence=_evidence(spec, tool, raw),
                          statistics={"items_received": len(records), "items_processed": len(records), "items_failed": 0})
    return fn


# ----- Structured-JSON extractors wired to LaurieWired/GhidraMCP tool names -----
# The modern ghidra-mcp returns structured JSON ({"items":[...], "has_more":...}); these consume
# it directly and paginate. If a tool returns plain text (older versions), the text parser above
# is used as a fallback. Each mapping function is pure and unit-tested on sample responses.
import ast as _ast


def _coerce(raw) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    s = str(raw).strip()
    for loader in (json.loads, _ast.literal_eval):
        try:
            return loader(s)
        except Exception:
            continue
    return s   # plain text


def _items_of(data) -> Tuple[Optional[list], bool]:
    if isinstance(data, list):
        return data, False
    if isinstance(data, dict):
        for key in ("items", "results", "functions", "strings", "imports", "exports",
                    "segments", "xrefs", "callees", "references", "data"):
            if isinstance(data.get(key), list):
                return data[key], bool(data.get("has_more"))
        return [data], False   # a single object (program_info, function, decompile)
    return None, False          # not structured -> text fallback


def g(d: dict, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and d.get(k) not in (None, ""):
            return d[k]
    return default


def _to_int(v):
    try:
        return int(str(v), 0) if isinstance(v, str) and v.lower().startswith("0x") else int(v)
    except (TypeError, ValueError):
        return None


def _paged(tool, params: dict, cap: int = 5000):
    """Call a list tool across pages; return (items_or_None, first_raw). None items => text fallback."""
    collected, offset, first = [], params.get("offset", 0), None
    limit = params.get("limit", 200)
    while True:
        p = dict(params, offset=offset, limit=limit)
        raw = call_tool(tool, **p)
        if first is None:
            first = raw
        items, more = _items_of(_coerce(raw))
        if items is None:
            return None, first
        collected.extend(items)
        if not more or not items or len(collected) >= cap:
            return collected, first
        offset += limit   # advance to the next page


def _result(spec, tool, raw, records) -> TaskResult:
    return TaskResult(task_id=spec.id, status=TaskStatus.COMPLETED, results=records,
                      evidence=_evidence(spec, tool, raw),
                      statistics={"items_received": len(records), "items_processed": len(records), "items_failed": 0})


# -- mapping functions (pure, testable) --
def map_function(it): return {"address": g(it, "address", "entry", "entryPoint", "addr"),
                              "name": g(it, "name"), "size": _to_int(g(it, "size", "length")),
                              "module": g(it, "module", "namespace"), "function_type": g(it, "type", "function_type")}
def map_segment(it): return {"name": g(it, "name", "block"), "start": g(it, "start", "address", "base"),
                             "end": g(it, "end") or g(it, "start", "address"), "size": _to_int(g(it, "size", "length")),
                             "permissions": g(it, "permissions", "flags", "perms")}
def map_import(it): return {"library": g(it, "library", "namespace", "module", default="unknown"),
                            "function": g(it, "name", "function", "symbol", default="unknown"),
                            "address": g(it, "address", default="unknown")}
def map_export(it): return {"symbol": g(it, "name", "symbol", default="unknown"), "address": g(it, "address", default="unknown")}
def map_string(it): return {"address": g(it, "address", default="unknown"),
                            "value": g(it, "value", "string", "content", default=""), "section": g(it, "section", "block")}
def map_xref(it, addr): return {"from": g(it, "from", "from_address", "source", "fromAddress", default="unknown"),
                                "to": g(it, "to", "address", default=addr or "unknown"), "kind": g(it, "type", "kind", default="ref")}


def _structured(keywords, mapper, needs_addr=False, text_parser=None):
    def fn(spec: TaskSpec, scope: dict, tools: list) -> TaskResult:
        tool = None
        for kw in (keywords if isinstance(keywords, tuple) else (keywords,)):
            tool = find_tool(tools, kw)
            if tool:
                break
        if tool is None:
            raise LookupError(f"no Ghidra MCP tool matched {keywords} for '{spec.id}'")
        addr = scope.get("function") or scope.get("address")
        if needs_addr and not addr:
            raise ValueError(f"{spec.id} requires a function address in scope")
        params = {"address": addr} if needs_addr else {}
        items, raw = _paged(tool, params)
        if items is None:                      # text fallback (older GhidraMCP)
            if text_parser:
                recs = text_parser(str(raw), addr) if needs_addr else text_parser(str(raw))
            else:
                raise ValueError(f"{spec.id}: tool returned unstructured output and no text parser")
        else:
            recs = [mapper(it, addr) if needs_addr else mapper(it) for it in items]
            recs = [r for r in recs if any(v not in (None, "", []) for v in r.values())]
        return _result(spec, tool, raw, recs)
    return fn


def ex_program_info(spec, scope, tools):
    tool = find_tool(tools, "program_info")
    if tool is None:
        raise LookupError("no get_program_info tool")
    data = _coerce(call_tool(tool))
    d = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else {})
    entry = g(d, "entry_point", "entryPoint", "entry")
    if isinstance(entry, list) and entry:
        entry = entry[0] if not isinstance(entry[0], dict) else g(entry[0], "address", default=None)
    lang = str(g(d, "language", "languageId", "processor", default=""))
    rec = {"format": g(d, "format", "executableFormat"),
           "architecture": g(d, "architecture", "processor") or (lang.split(":")[0] if lang else None),
           "bitness": next((p for p in lang.split(":") if p in ("32", "64")), g(d, "bitness")),
           "endianness": next((p for p in lang.split(":") if p.upper() in ("LE", "BE")), g(d, "endianness")),
           "compiler": g(d, "compiler", "compilerSpec", "compilerSpecID"),
           "entry_point": entry}
    return _result(spec, tool, data, [rec])


def ex_decompile(spec, scope, tools):
    tool = find_tool(tools, "decompile_function_by_address") or find_tool(tools, "decompile")
    if tool is None:
        raise LookupError("no decompile tool")
    addr = scope.get("function") or scope.get("address")
    if not addr:
        raise ValueError("func_decompiler requires a function address")
    data = _coerce(call_tool(tool, address=addr))
    code = g(data, "decompilation", "code", "pseudocode", "c", "decompiled") if isinstance(data, dict) else str(data)
    return _result(spec, tool, data, [{"address": addr, "pseudocode": code or str(data)}])


def ex_disassemble(spec, scope, tools):
    tool = find_tool(tools, "disassemble_function")
    if tool is None:
        raise LookupError("no disassemble tool")
    addr = scope.get("function") or scope.get("address")
    if not addr:
        raise ValueError("func_disassembler requires a function address")
    items, raw = _paged(tool, {"address": addr})
    if items is None:
        instrs = [ln.strip() for ln in str(raw).splitlines() if ln.strip()]
    else:
        instrs = [f"{g(i, 'address', default='')}: {g(i, 'instruction', 'mnemonic', 'text', default='')}".strip(": ")
                  for i in items]
    return _result(spec, tool, raw, [{"address": addr, "instructions": instrs}])


def ex_metadata(spec, scope, tools):
    tool = find_tool(tools, "get_function_by_address")
    if tool is None:
        raise LookupError("no get_function_by_address tool")
    addr = scope.get("function") or scope.get("address")
    if not addr:
        raise ValueError("func_metadata requires a function address")
    data = _coerce(call_tool(tool, address=addr))
    d = data if isinstance(data, dict) else {}
    rec = {"address": g(d, "address", "entry", default=addr), "size": _to_int(g(d, "size", "length")),
           "parameters": g(d, "parameters", "params"), "return_type": g(d, "return_type", "returnType", "signature"),
           "calling_convention": g(d, "calling_convention", "callingConvention"), "locals": g(d, "locals", "variables")}
    return _result(spec, tool, data, [rec])


def ex_calls(spec, scope, tools):
    tool = find_tool(tools, "get_function_calls")
    if tool is None:
        raise LookupError("no get_function_calls tool")
    addr = scope.get("function") or scope.get("address")
    if not addr:
        raise ValueError("func_calls requires a function address")
    data = _coerce(call_tool(tool, address=addr, direction="callees"))
    callees = (data.get("callees") if isinstance(data, dict) else data) or []
    recs = [{"caller": addr, "callee": g(c, "address", "name", default="unknown"),
             "call_site": g(c, "call_site", "callSite", "from")} for c in callees]
    return _result(spec, tool, data, recs)


# ----- program_info-derived single-record extractors -----
def _program_info(tools):
    tool = find_tool(tools, "program_info")
    if tool is None:
        raise LookupError("no get_program_info tool")
    data = _coerce(call_tool(tool))
    d = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else {})
    return tool, data, d


def ex_target_intake(spec, scope, tools):
    tool, data, d = _program_info(tools)
    return _result(spec, tool, data, [{"item": g(d, "name", "program", "file", default="target"),
                   "description": "analysis target", "hashes": g(d, "hashes", "sha256", "md5"),
                   "size": _to_int(g(d, "size", "length")), "timestamp": g(d, "timestamp", "date", "created")}])


def ex_session_validator(spec, scope, tools):
    tool, data, d = _program_info(tools)
    ok = bool(d)
    return _result(spec, tool, data, [{"item": g(d, "name", default="ghidra_session"),
                   "status": "ready" if ok else "not_ready",
                   "description": "program reachable via MCP" if ok else "program info unavailable"}])


def ex_format(spec, scope, tools):
    tool, data, d = _program_info(tools)
    return _result(spec, tool, data, [{"item": g(d, "name", default="binary"),
                   "format": g(d, "format", "executableFormat"), "description": g(d, "language", "languageId")}])


def ex_arch(spec, scope, tools):
    tool, data, d = _program_info(tools)
    parts = str(g(d, "language", "languageId", "processor", default="")).split(":")
    return _result(spec, tool, data, [{"item": g(d, "name", default="binary"),
                   "architecture": g(d, "architecture", "processor") or (parts[0] if parts and parts[0] else None),
                   "bitness": next((p for p in parts if p in ("16", "32", "64")), g(d, "bitness")),
                   "endianness": next((p for p in parts if p.upper() in ("LE", "BE")), g(d, "endianness"))}])


def ex_compiler(spec, scope, tools):
    tool, data, d = _program_info(tools)
    return _result(spec, tool, data, [{"item": g(d, "name", default="binary"),
                   "compiler": g(d, "compiler", "compilerSpec", "compilerSpecID"), "description": None}])


def ex_entry_points(spec, scope, tools):
    tool, data, d = _program_info(tools)
    eps = g(d, "entry_points", "entryPoints", "entry", default=None)
    recs = []
    if isinstance(eps, list):
        for e in eps:
            recs.append({"address": g(e, "address", "entry", default="unknown"), "name": g(e, "name"), "kind": "entry_point"}
                        if isinstance(e, dict) else {"address": str(e), "name": None, "kind": "entry_point"})
    elif eps:
        recs.append({"address": g(eps, "address", default="unknown") if isinstance(eps, dict) else str(eps),
                     "name": None, "kind": "entry_point"})
    return _result(spec, tool, data, recs)


# ----- read_memory-derived extractors (entropy, magic bytes) -----
import math as _math


def _entropy(b: bytes) -> float:
    if not b:
        return 0.0
    from collections import Counter
    n = len(b)
    return round(-sum((v / n) * _math.log2(v / n) for v in Counter(b).values()), 3)


def _hex_of(raw) -> str:
    data = _coerce(raw)
    s = str(g(data, "hex", "bytes", "data", default="")) if isinstance(data, dict) else str(data)
    return re.sub(r"[^0-9a-fA-F]", "", s)


def ex_entropy(spec, scope, tools):
    tool = find_tool(tools, "read_memory")
    secs = scope.get("sections") or []
    if tool is None or not secs:
        return _derived(spec, [{"section": g(s, "name", default="?"), "entropy": None, "packed": None} for s in secs])
    recs = []
    for s in secs[:64]:
        start = g(s, "start", "address")
        if not start:
            continue
        hx = _hex_of(call_tool(tool, address=start, length=256))[:512]
        b = bytes.fromhex(hx) if len(hx) >= 2 else b""
        ent = _entropy(b)
        recs.append({"section": g(s, "name", default="?"), "entropy": ent, "packed": ent > 7.2})
    return _result(spec, tool, "", recs)


def ex_magic(spec, scope, tools):
    rtool = find_tool(tools, "read_memory")
    base, data = None, None
    pinfo = find_tool(tools, "program_info")
    if pinfo:
        data = _coerce(call_tool(pinfo))
        d = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else {})
        base = g(d, "image_base", "imageBase", "base", "min_address", "minAddress")
    if rtool is None or not base:
        return _derived(spec, [])
    raw = call_tool(rtool, address=base, length=64)
    return _result(spec, rtool, raw, [{"address": base, "magic": _hex_of(raw)[:32], "header_field": None}])


def ex_dependencies(spec, scope, tools):
    tool = find_tool(tools, "list_imports")
    if tool is None:
        raise LookupError("no list_imports tool")
    items, raw = _paged(tool, {})
    seen, libs = set(), []
    for it in (items or []):
        lib = g(it, "library", "namespace", "module")
        if lib and lib not in seen:
            seen.add(lib)
            libs.append({"item": lib, "description": "linked library"})
    return _result(spec, tool, raw, libs)


# ----- list_data_items mappers (globals, resources, candidate structures) -----
def map_global(it):
    return {"address": g(it, "address", default="unknown"), "name": g(it, "label", "name"),
            "size": _to_int(g(it, "size", "length")), "type": g(it, "type", "dataType")}


def map_data(it):
    return {"address": g(it, "address", default="unknown"), "label": g(it, "label", "name"),
            "value_type": g(it, "type", "dataType"), "description": (str(g(it, "value", default="")) or None)}


def map_struct(it):
    return {"name": g(it, "type", "dataType", "label", "name", default="data"),
            "fields": [g(it, "label", "name", "value", default="field")]}


def map_namespace(it):
    return {"item": g(it, "name", "namespace", "fullName", default="unknown"), "description": "namespace"}


# ----- pure derived extractors (compute from evidence already in scope; no tool call) -----
def _derived(spec, recs):
    return TaskResult(task_id=spec.id, status=TaskStatus.COMPLETED, results=recs,
                      evidence=[{"evidence_id": f"{spec.id}:derived", "provenance": "derived"}],
                      statistics={"items_received": len(recs), "items_processed": len(recs), "items_failed": 0})


def ex_symbols(spec, scope, tools):
    recs = []
    for it in scope.get("functions") or []:
        recs.append({"address": g(it, "address", default="unknown"), "name": g(it, "name"), "kind": "function"})
    for it in scope.get("imports") or []:
        recs.append({"address": g(it, "address", default="unknown"), "name": g(it, "function"), "kind": "import"})
    for it in scope.get("exports") or []:
        recs.append({"address": g(it, "address", default="unknown"), "name": g(it, "symbol"), "kind": "export"})
    for it in scope.get("globals") or []:
        recs.append({"address": g(it, "address", default="unknown"), "name": g(it, "name"), "kind": "data"})
    return _derived(spec, recs)


def ex_func_addrs(spec, scope, tools):
    return _derived(spec, [{"address": g(it, "address", default="unknown"), "name": g(it, "name")}
                           for it in (scope.get("functions") or [])])


def ex_func_sizes(spec, scope, tools):
    return _derived(spec, [{"address": g(it, "address", default="unknown"), "size": _to_int(g(it, "size"))}
                           for it in (scope.get("functions") or [])])


def ex_thunks(spec, scope, tools):
    return _derived(spec, [{"address": g(it, "address", default="unknown"), "thunk": g(it, "name")}
                           for it in (scope.get("functions") or [])
                           if str(g(it, "name") or "").lower().startswith("thunk")])


def ex_direct_call_graph(spec, scope, tools):
    seen, recs = set(), []
    for c in scope.get("func_calls") or []:
        k = (g(c, "caller", default="unknown"), g(c, "callee", default="unknown"))
        if k not in seen:
            seen.add(k)
            recs.append({"caller": k[0], "callee": k[1]})
    return _derived(spec, recs)


def ex_func_strings(spec, scope, tools):
    fn = scope.get("function") or "unknown"
    code = " ".join(str(g(d, "pseudocode", default="")) for d in (scope.get("func_decompiler") or []))
    recs = [{"function": fn, "string_address": g(s, "address", default="unknown"), "value": g(s, "value", default="")}
            for s in (scope.get("strings") or [])
            if g(s, "value") and len(str(g(s, "value"))) >= 4 and str(g(s, "value")) in code]
    return _derived(spec, recs)


def ex_func_imports(spec, scope, tools):
    fn = scope.get("function") or "unknown"
    by_name = {g(i, "function"): g(i, "function") for i in (scope.get("imports") or []) if g(i, "function")}
    by_addr = {g(i, "address"): g(i, "function") for i in (scope.get("imports") or []) if g(i, "address")}
    recs = []
    for c in scope.get("func_calls") or []:
        callee = g(c, "callee", default="")
        api = by_name.get(callee) or by_addr.get(callee)
        if api:
            recs.append({"function": fn, "api": api})
    return _derived(spec, recs)


def ex_func_constants(spec, scope, tools):
    fn = scope.get("function") or "unknown"
    code = " ".join(str(g(d, "pseudocode", default="")) for d in (scope.get("func_decompiler") or []))
    consts = set(re.findall(r"0x[0-9a-fA-F]{2,}", code)) | set(re.findall(r"(?<![\w.])\d{3,}(?![\w.])", code))
    return _derived(spec, [{"function": fn, "constant": c} for c in sorted(consts)[:200]])


def ex_func_locals(spec, scope, tools):
    fn = scope.get("function") or "unknown"
    recs = []
    for md in scope.get("func_metadata") or []:
        locs = g(md, "locals")
        if isinstance(locs, list):
            recs.extend({"function": fn, "local_variable": lv} for lv in locs)
    return _derived(spec, recs)


# aggregated-disassembly derived extractors
BRANCH_MN = ("jmp", "je", "jne", "jz", "jnz", "jg", "jge", "jl", "jle", "ja", "jae", "jb", "jbe",
             "jo", "jno", "js", "jns", "jc", "jnc", "jecxz", "loop", "call", "ret", "retn",
             "b", "bl", "blr", "br", "cbz", "cbnz", "bne", "beq", "tbz", "tbnz")


def _split_instr(line):
    m = re.match(r"\s*(0x[0-9a-fA-F]+)\s*:?\s*(.*)", str(line))
    return (m.group(1), m.group(2).strip()) if m else (None, str(line).strip())


def _instr_lines(scope):
    for fd in scope.get("func_disassembler") or []:
        fn = g(fd, "address", default="unknown")
        for ins in (fd.get("instructions") if isinstance(fd, dict) else None) or []:
            yield fn, str(ins)


def ex_basic_blocks(spec, scope, tools):
    recs = []
    for fd in scope.get("func_disassembler") or []:
        fn = g(fd, "address", default="unknown")
        addrs = [a for a, _ in (_split_instr(i) for i in (fd.get("instructions") if isinstance(fd, dict) else []) or []) if a]
        if addrs:
            recs.append({"address": fn, "block": f"{addrs[0]}-{addrs[-1]} ({len(addrs)} instr)"})
    return _derived(spec, recs)


def ex_branches(spec, scope, tools):
    recs = []
    for fn, line in _instr_lines(scope):
        addr, rest = _split_instr(line)
        mn = rest.split()[0].lower() if rest else ""
        if mn in BRANCH_MN:
            recs.append({"address": addr or fn, "branch": rest[:80]})
    return _derived(spec, recs)


def ex_indirect_calls(spec, scope, tools):
    recs = []
    for fn, line in _instr_lines(scope):
        addr, rest = _split_instr(line)
        low = rest.lower()
        if low.startswith("call") and ("[" in rest or re.search(r"call\s+(e?[abcds][ixp]|r[0-9a-z]+)\b", low)):
            recs.append({"call_site": addr or fn, "possible_targets": []})
    return _derived(spec, recs)


def ex_jump_tables(spec, scope, tools):
    recs = []
    for fn, line in _instr_lines(scope):
        addr, rest = _split_instr(line)
        if rest.lower().startswith("jmp") and "[" in rest:
            recs.append({"address": addr or fn, "targets": []})
    return _derived(spec, recs)


def ex_field_offsets(spec, scope, tools):
    recs = []
    for fn, line in _instr_lines(scope):
        addr, rest = _split_instr(line)
        for off in re.findall(r"\+\s*(0x[0-9a-fA-F]+)\]", rest):
            recs.append({"address": addr or fn, "offset": off})
    return _derived(spec, recs)


def ex_pointer_refs(spec, scope, tools):
    recs = []
    for fn, line in _instr_lines(scope):
        addr, rest = _split_instr(line)
        if rest.lower().startswith(("mov", "lea", "str", "ldr", "stur", "ldur")) and "[" in rest:
            tgt = re.search(r"\[([^\]]+)\]", rest)
            access = "write" if re.search(r"\[[^\]]+\]\s*,", rest) else "read"
            recs.append({"address": addr or fn, "access": access, "target": tgt.group(1) if tgt else None})
    return _derived(spec, recs)


# Register every deterministic extractor against the real GhidraMCP tool surface (server.py).
# Layer 0-1 (program-wide):
DETERMINISTIC["target_intake"] = ex_target_intake
DETERMINISTIC["ghidra_session_validator"] = ex_session_validator
DETERMINISTIC["module_enumerator"] = _structured("list_namespaces", map_namespace)
DETERMINISTIC["dependency_lister"] = ex_dependencies
DETERMINISTIC["resource_lister"] = _structured("list_data", map_data)
DETERMINISTIC["format_identifier"] = ex_format
DETERMINISTIC["architecture_identifier"] = ex_arch
DETERMINISTIC["compiler_fingerprinter"] = ex_compiler
DETERMINISTIC["binary_metadata"] = ex_program_info
DETERMINISTIC["entry_points"] = ex_entry_points
DETERMINISTIC["sections"] = _structured("list_segments", map_segment, text_parser=lambda t: parse_sections(t))
DETERMINISTIC["imports"] = _structured("list_imports", map_import, text_parser=lambda t: parse_imports(t))
DETERMINISTIC["exports"] = _structured("list_exports", map_export, text_parser=lambda t: parse_exports(t))
DETERMINISTIC["functions"] = _structured(("list_functions", "list_methods"), map_function, text_parser=lambda t: parse_functions(t))
DETERMINISTIC["strings"] = _structured("list_strings", map_string, text_parser=lambda t: parse_strings(t))
DETERMINISTIC["globals"] = _structured("list_data", map_global)
DETERMINISTIC["structure_extractor"] = _structured("list_data", map_struct)
DETERMINISTIC["entropy_packing"] = ex_entropy
DETERMINISTIC["magic_header_extractor"] = ex_magic
DETERMINISTIC["symbols"] = ex_symbols
# Layer 4 (per-function):
DETERMINISTIC["func_decompiler"] = ex_decompile
DETERMINISTIC["func_disassembler"] = ex_disassemble
DETERMINISTIC["func_metadata"] = ex_metadata
DETERMINISTIC["func_calls"] = ex_calls
DETERMINISTIC["func_refs"] = _structured("get_xrefs_to", map_xref, needs_addr=True, text_parser=parse_xrefs)
DETERMINISTIC["func_string_mapper"] = ex_func_strings
DETERMINISTIC["func_import_mapper"] = ex_func_imports
DETERMINISTIC["func_constant_extractor"] = ex_func_constants
DETERMINISTIC["func_local_var_extractor"] = ex_func_locals
# Layer 3/5/6 (derived from aggregated evidence):
DETERMINISTIC["function_address_extractor"] = ex_func_addrs
DETERMINISTIC["function_size_calculator"] = ex_func_sizes
DETERMINISTIC["thunk_identifier"] = ex_thunks
DETERMINISTIC["direct_call_graph"] = ex_direct_call_graph
DETERMINISTIC["basic_block_extractor"] = ex_basic_blocks
DETERMINISTIC["branch_extractor"] = ex_branches
DETERMINISTIC["indirect_call_extractor"] = ex_indirect_calls
DETERMINISTIC["jump_table_detector"] = ex_jump_tables
DETERMINISTIC["field_offset_extractor"] = ex_field_offsets
DETERMINISTIC["pointer_ref_extractor"] = ex_pointer_refs


# ============================================================
# Robust JSON extraction (string-aware brace matching)
# ============================================================
def _extract_json(text: str) -> Optional[str]:
    m = re.search(r"```json\s*(.+?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    start = text.find("{")
    if start == -1:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return None


# ============================================================
# Runner with a real targeted-retry strategy (previous output + errors fed back)
# ============================================================
def _prompt(spec: TaskSpec, scope: dict, previous_output: str = "", correction: str = "") -> str:
    steps = "\n".join(f"{i+1}. {s}" for i, s in enumerate(spec.instructions))
    restrictions = "\n".join(f"- {r}" for r in spec.restrictions)
    inputs = json.dumps(scope, indent=2, default=str) if scope else "(none)"
    base = (f"Objective: {spec.objective}\n\nInputs:\n{inputs}\n\nInstructions:\n{steps}\n\n"
            f"Restrictions:\n{restrictions}\n\nCompletion: {spec.completion_criteria}\n\n"
            f"Return ONLY a JSON object: task_id (\"{spec.id}\"), status (completed|partial|failed|skipped), "
            f"results (array; each object has EXACTLY these keys and no others: {spec.output_fields}), "
            f"evidence (array), unresolved (array), errors (array), statistics "
            f"(items_received, items_processed, items_failed). No prose outside the JSON.")
    if correction:
        base += (f"\n\nCORRECTION REQUIRED. Your previous output was:\n{previous_output}\n\n"
                 f"It was rejected for: {correction}\n"
                 f"Fix ONLY the invalid records, keep the valid ones unchanged, remove any extra keys, "
                 f"and return the full corrected JSON only.")
    return base


def run_task(spec: TaskSpec, scope: dict, tools: list, max_retries: int = 2,
             allow_llm_extraction: bool = False) -> TaskResult:
    # Runtime tasks require a real backend; a description does not execute a binary.
    if spec.type == TaskType.RUNTIME and not (os.getenv("EXT_DYNAMIC") or scope.get("runtime_backend")):
        return TaskResult(task_id=spec.id, status=TaskStatus.FAILED, input_scope=scope,
                          errors=["runtime task requires a configured backend (EXT_DYNAMIC or scope.runtime_backend)"])

    # Deterministic path — validated through the SAME pipeline as the LLM path.
    if spec.id in DETERMINISTIC:
        try:
            res = DETERMINISTIC[spec.id](spec, scope, tools)
        except Exception as e:
            return TaskResult(task_id=spec.id, status=TaskStatus.FAILED, input_scope=scope,
                              errors=[f"deterministic extractor failed: {e}"])
        res.input_scope = scope
        return apply_validation(spec, res, scope)

    # Extraction without a wired extractor fails explicitly.
    if spec.type == TaskType.EXTRACTION and not allow_llm_extraction:
        return TaskResult(task_id=spec.id, status=TaskStatus.FAILED, input_scope=scope,
                          errors=[f"no deterministic extractor for '{spec.id}'; extraction not performed. "
                                  f"Wire DETERMINISTIC['{spec.id}'] or pass allow_llm_extraction."])

    agent = Agent(role=spec.name, goal=spec.objective,
                  backstory=AGENT_EXECUTION_RULES + f"\nYou are the {spec.name}. You perform only this task.",
                  tools=tools if spec.type in (TaskType.VERIFICATION, TaskType.EXTRACTION) else [],
                  llm=get_llm(), verbose=False)

    attempts, previous, correction, last = [], "", "", None
    for i in range(max_retries + 1):
        task = Task(description=_prompt(spec, scope, previous, correction),
                    expected_output="A single JSON object matching the task output contract.", agent=agent)
        raw = str(Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False).kickoff())
        block = _extract_json(raw)
        problems, result = [], None
        if not block:
            problems = ["no JSON object found"]
        else:
            try:
                data = json.loads(block)
                data["task_id"] = spec.id
                result = TaskResult(**data)
                problems = validate(spec, result, scope)
                if result.status == TaskStatus.FAILED:
                    problems.append("agent reported status=failed")
            except (json.JSONDecodeError, ValidationError) as e:
                problems = [f"envelope invalid: {e}"]
        attempts.append({"attempt": i + 1, "problems": problems, "output": (block or raw)[:400]})
        if result and not problems:
            result.input_scope = scope
            return result
        last, previous, correction = result, (block or raw)[:1500], "; ".join(problems)

    if last is not None:
        last = apply_validation(spec, last, scope)
        last.unresolved = attempts
        last.input_scope = scope
        return last
    return TaskResult(task_id=spec.id, status=TaskStatus.FAILED, input_scope=scope,
                      errors=[f"no valid output after {max_retries+1} attempts"], unresolved=attempts)


# ============================================================
# Orchestrator
# ============================================================
BLOCKING = {TaskStatus.FAILED, TaskStatus.SKIPPED}


class Orchestrator:
    def __init__(self, tools: Optional[list] = None, allow_llm_extraction: bool = False):
        self.tools = tools if tools is not None else ghidra_tools()
        self.allow_llm_extraction = allow_llm_extraction
        self.store: Dict[str, TaskResult] = {}

    def _order(self, task_ids: List[str]) -> List[str]:
        ordered, visiting, visited = [], set(), set()

        def visit(tid: str, chain: List[str]):
            if tid in self.store or tid in visited:
                return
            if tid not in REGISTRY:
                raise ValueError(f"unknown task '{tid}'" + (f" (required by {chain[-1]})" if chain else ""))
            if tid in visiting:
                raise ValueError("dependency cycle: " + " -> ".join(chain + [tid]))
            visiting.add(tid)
            for dep in REGISTRY[tid].inputs:
                visit(dep, chain + [tid])
            visiting.discard(tid)
            visited.add(tid)
            ordered.append(tid)

        for tid in task_ids:
            visit(tid, [])
        return ordered

    def run(self, task_ids: List[str], scope: Optional[dict] = None) -> Dict[str, TaskResult]:
        scope = scope or {}
        sel = scope.get("selected_conditional") or {}
        if isinstance(sel, (list, set)):
            sel = {k: "" for k in sel}
        for tid in self._order(task_ids):
            spec = REGISTRY[tid]

            if spec.conditional:
                if tid not in sel:
                    self.store[tid] = TaskResult(task_id=tid, status=TaskStatus.SKIPPED,
                                                 errors=["conditional task not selected"])
                    continue
                if not sel[tid]:
                    self.store[tid] = TaskResult(task_id=tid, status=TaskStatus.SKIPPED,
                                                 errors=["conditional task selected without a recorded unresolved question"])
                    continue

            required = [d for d in spec.inputs if d not in spec.optional_inputs]
            missing = [d for d in required if d not in self.store]
            blocked = [d for d in required if d in self.store and self.store[d].status in BLOCKING]
            if missing or blocked:
                reasons = [f"required dependency '{d}' not produced" for d in missing]
                reasons += [f"required dependency '{d}' is {self.store[d].status.value}" for d in blocked]
                self.store[tid] = TaskResult(task_id=tid, status=TaskStatus.FAILED, errors=reasons)
                print(f"[task] {tid}: blocked ({'; '.join(reasons)})")
                continue
            partial = [d for d in required if self.store[d].status == TaskStatus.PARTIAL]
            if partial and not scope.get("allow_partial_deps"):
                self.store[tid] = TaskResult(task_id=tid, status=TaskStatus.SKIPPED,
                                             errors=[f"required dependency '{d}' is partial; set allow_partial_deps" for d in partial])
                continue

            task_scope = dict(scope)
            for dep in spec.inputs:
                if dep in self.store:
                    task_scope[dep] = self.store[dep].results

            print(f"[task] {tid} ({spec.type.value})")
            self.store[tid] = run_task(spec, task_scope, self.tools, allow_llm_extraction=self.allow_llm_extraction)
            r = self.store[tid]
            print(f"       -> {r.status.value} ({len(r.results)} result(s), {len(r.errors)} error(s))")
        return self.store

    def run_per_function(self, function_chain: List[str], scope: Optional[dict] = None,
                         max_functions: int = 200) -> dict:
        scope = scope or {}
        self.run(["functions"], scope)
        if self.store["functions"].status in BLOCKING or not self.store["functions"].results:
            return {"functions_analyzed": 0, "per_function": [],
                    "status_counts": {}, "note": "function extraction failed or produced no records"}
        fns = self.store["functions"].results

        def priority(rec: dict):
            name = str(rec.get("name") or "")
            generated = name == "" or name.startswith(("FUN_", "sub_", "thunk_"))
            return (1 if generated else 0, name)

        ordered = sorted(fns, key=priority)
        selected, overflow = ordered[:max_functions], ordered[max_functions:]

        per_function, counts = [], {"analyzed": 0, "partial": 0, "failed": 0, "skipped_resource": 0, "skipped_prereq": 0}
        for rec in selected:
            addr = rec.get("address") or "unknown"
            fname = rec.get("name")
            sub = Orchestrator(self.tools, self.allow_llm_extraction)
            sub.store = dict(self.store)
            sub.run(function_chain, {**scope, "function": addr})
            chain = {}
            for tid in function_chain:
                if tid in sub.store:
                    res = sub.store[tid]
                    res.input_scope = {**(res.input_scope or {}), "function_address": addr,
                                       "function_name": fname, "task_id": tid}   # carry identity
                    chain[tid] = res.model_dump()
            statuses = {sub.store[t].status for t in function_chain if t in sub.store}
            if TaskStatus.FAILED in statuses and not (statuses - {TaskStatus.FAILED}):
                bucket = "failed"
            elif any(s in BLOCKING for s in statuses) and TaskStatus.COMPLETED in statuses:
                bucket = "partial"
            elif TaskStatus.FAILED in statuses or TaskStatus.PARTIAL in statuses:
                bucket = "partial"
            else:
                bucket = "analyzed"
            counts[bucket] += 1
            per_function.append({"function_address": addr, "function_name": fname, "bucket": bucket, "results": chain})

        counts["skipped_resource"] = len(overflow)
        skipped = [{"function_address": r.get("address"), "function_name": r.get("name"),
                    "status": "skipped_resource_limit"} for r in overflow]
        if overflow:
            print(f"[fanout] {len(overflow)} function(s) beyond cap {max_functions} skipped (not dropped)")
        return {"functions_analyzed": len(selected), "per_function": per_function,
                "skipped": skipped, "status_counts": counts}

    def summary(self) -> dict:
        counts: Dict[str, int] = {}
        for r in self.store.values():
            counts[r.status.value] = counts.get(r.status.value, 0) + 1
        return counts


OBSERVED, DERIVED, INTERPRETATION, HYPOTHESIS, VERIFIED = (
    "observed", "derived", "interpretation", "hypothesis", "verified")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify_fact(task_id: str, evidence: Optional[List[dict]] = None) -> str:
    """Decide a record's fact class from how it was produced."""
    spec = REGISTRY.get(task_id)
    prov = ""
    for e in (evidence or []):
        if isinstance(e, dict) and e.get("provenance"):
            prov = str(e["provenance"])
            break
    if prov == "ghidra_mcp":
        return OBSERVED
    if prov == "derived":
        return DERIVED
    if spec is None:
        return INTERPRETATION
    if spec.type == TaskType.RUNTIME:
        return OBSERVED                      # runtime instrumentation is observed behavior
    if spec.type == TaskType.VERIFICATION:
        return VERIFIED
    if spec.type == TaskType.EXTRACTION:
        return OBSERVED if task_id in DETERMINISTIC else INTERPRETATION
    if spec.type in (TaskType.RECONSTRUCTION, TaskType.ASSEMBLY):
        return DERIVED
    return INTERPRETATION                    # classification / interpretation


class Finding(BaseModel):
    finding_id: str
    version: int = 1
    target: str = ""
    agent: str = ""
    task_id: str = ""
    layer: int = -1
    analysis_method: str = ""
    fact_class: str = INTERPRETATION
    address: Optional[str] = None
    function: Optional[str] = None
    data: dict = Field(default_factory=dict)
    evidence: List[dict] = Field(default_factory=list)
    evidence_source: Optional[str] = None
    supporting: List[str] = Field(default_factory=list)
    contradicting: List[str] = Field(default_factory=list)
    confidence: Optional[Any] = None
    dependencies: List[str] = Field(default_factory=list)
    verification_status: Optional[str] = None
    unresolved_questions: List[str] = Field(default_factory=list)
    created: str = Field(default_factory=_utc)


class ProgramKnowledgeGraph:
    """Persistent, versioned store of findings plus the open-question and coverage views the
    investigation planner reads."""

    def __init__(self, target: str = "", binary_path: str = ""):
        self.target = target
        self.binary_path = binary_path
        self.findings: Dict[str, List[Finding]] = {}   # finding_id -> version history
        self.by_task: Dict[str, List[str]] = {}
        self.by_function: Dict[str, List[str]] = {}
        self.open_questions: List[dict] = []
        self._answered: set = set()                     # question keys already investigated

    # ---------------- ingestion ----------------
    def add_finding(self, f: Finding) -> Finding:
        hist = self.findings.setdefault(f.finding_id, [])
        f.version = len(hist) + 1
        hist.append(f)
        self.by_task.setdefault(f.task_id, []).append(f.finding_id)
        if f.function:
            self.by_function.setdefault(f.function, []).append(f.finding_id)
        return f

    def ingest(self, result: TaskResult, function: Optional[str] = None) -> int:
        """Ingest one TaskResult; returns the number of findings added."""
        if result is None:
            return 0
        spec = REGISTRY.get(result.task_id)
        fact = classify_fact(result.task_id, result.evidence)
        src = None
        for e in (result.evidence or []):
            if isinstance(e, dict) and e.get("source_tool"):
                src = e["source_tool"]
                break
        added = 0
        for i, rec in enumerate(result.results or []):
            if not isinstance(rec, dict):
                continue
            fn = function or rec.get("function") or rec.get("function_address")
            self.add_finding(Finding(
                finding_id=f"{result.task_id}:{function or 'g'}:{i}",
                target=self.target, agent=(spec.name if spec else result.task_id),
                task_id=result.task_id, layer=(spec.phase if spec else -1),
                analysis_method=(spec.type.value if spec else "unknown"),
                fact_class=(VERIFIED if fact == VERIFIED and _is_verified(rec) else
                            HYPOTHESIS if fact == VERIFIED and _is_refuted(rec) else fact),
                address=rec.get("address") or rec.get("source_address"),
                function=fn, data=rec, evidence=result.evidence or [], evidence_source=src,
                confidence=rec.get("confidence") or rec.get("confidence_score"),
                dependencies=(spec.inputs if spec else []),
                verification_status=rec.get("verification_status") or rec.get("status"),
                unresolved_questions=[u for u in [rec.get("what_is_unresolved"), rec.get("reason")] if u]))
            added += 1
        # Record open questions raised by this result.
        self._record_questions(result, function)
        return added

    def ingest_store(self, store: Dict[str, TaskResult]) -> int:
        return sum(self.ingest(r) for r in store.values())

    def ingest_per_function(self, per_function: List[dict]) -> int:
        total = 0
        for pf in per_function or []:
            addr = pf.get("function_address")
            for tid, res in (pf.get("results") or {}).items():
                total += self.ingest(TaskResult(**res) if isinstance(res, dict) else res, function=addr)
        return total

    # ---------------- open questions / planner inputs ----------------
    def _record_questions(self, result: TaskResult, function: Optional[str]) -> None:
        spec = REGISTRY.get(result.task_id)
        if spec is None:
            return
        # A blocked/failed/skipped task is itself an open question.
        if result.status in (TaskStatus.FAILED, TaskStatus.SKIPPED):
            self._add_question(area=f"layer{spec.phase}", kind="task_incomplete",
                               detail=f"{spec.name} {result.status.value}: {'; '.join(result.errors[:2])}",
                               subject=result.task_id, function=function, suggests=result.task_id)
        # Explicit unresolved records (gap identifiers, unresolved-edge/symbol reporters).
        for rec in (result.unresolved or []):
            if isinstance(rec, dict) and rec.get("problems"):
                continue   # retry log, not a program question
        for rec in (result.results or []):
            if not isinstance(rec, dict):
                continue
            q = rec.get("what_is_unresolved") or (rec.get("reason") if result.task_id.endswith("gap_identifier") else None)
            if q:
                self._add_question(area=f"layer{spec.phase}", kind="unresolved",
                                   detail=str(q), subject=rec.get("address") or rec.get("call_site") or result.task_id,
                                   function=function, suggests=_suggest_for(result.task_id))

    def _add_question(self, area, kind, detail, subject, function, suggests) -> None:
        key = (kind, subject, detail[:60])
        if key in self._answered:
            return
        self.open_questions.append({"area": area, "kind": kind, "detail": detail,
                                    "subject": subject, "function": function, "suggests": suggests})

    def mark_answered(self, question: dict) -> None:
        self._answered.add((question["kind"], question["subject"], question["detail"][:60]))
        self.open_questions = [q for q in self.open_questions
                               if (q["kind"], q["subject"], q["detail"][:60]) != (question["kind"], question["subject"], question["detail"][:60])]

    def pending_questions(self) -> List[dict]:
        return [q for q in self.open_questions
                if (q["kind"], q["subject"], q["detail"][:60]) not in self._answered]

    # ---------------- views ----------------
    def fact_class_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for hist in self.findings.values():
            fc = hist[-1].fact_class
            counts[fc] = counts.get(fc, 0) + 1
        return counts

    def coverage(self) -> Dict[str, dict]:
        """Per-layer coverage by evidence actually produced, not reports attempted."""
        cov: Dict[str, dict] = {}
        for tid, ids in self.by_task.items():
            spec = REGISTRY.get(tid)
            layer = f"layer{spec.phase}" if spec else "?"
            c = cov.setdefault(layer, {"findings": 0, "tasks": 0})
            c["findings"] += len(ids)
            c["tasks"] += 1
        return cov

    def latest(self) -> List[Finding]:
        return [hist[-1] for hist in self.findings.values()]

    def findings_for_task(self, task_id: str) -> List[Finding]:
        return [self.findings[fid][-1] for fid in self.by_task.get(task_id, [])]

    def contradictions(self) -> List[dict]:
        out = []
        for f in self.findings_for_task("contradiction_detector"):
            out.append(f.data)
        return out

    def to_package(self) -> dict:
        """Machine-readable handoff package for the exploitation framework."""
        by_layer: Dict[str, List[dict]] = {}
        for f in self.latest():
            by_layer.setdefault(f"layer{f.layer}", []).append(
                {"finding_id": f.finding_id, "agent": f.agent, "fact_class": f.fact_class,
                 "address": f.address, "function": f.function, "data": f.data,
                 "evidence_source": f.evidence_source, "verification_status": f.verification_status,
                 "confidence": f.confidence})
        return {
            "schema": "re-intelligence/1.0",
            "target": self.target,
            "binary_path": self.binary_path,
            "generated": _utc(),
            "fact_class_counts": self.fact_class_counts(),
            "coverage": self.coverage(),
            "unresolved_questions": self.pending_questions(),
            "contradictions": self.contradictions(),
            "findings_by_layer": by_layer,
            "note": "Reconstruction only. No exploitability judgment. For authorized analysis.",
        }


def _is_verified(rec: dict) -> bool:
    v = str(rec.get("verification_status") or rec.get("status") or "").lower()
    return v in ("verified", "confirmed", "ok", "match", "pass", "passed", "completed")


def _is_refuted(rec: dict) -> bool:
    v = str(rec.get("verification_status") or rec.get("status") or "").lower()
    return v in ("incorrect", "mismatch", "refuted", "fail", "failed")


# Which agent to dispatch to answer an unresolved question raised by a given task.
_SUGGEST = {
    "indirect_call_extractor": "virtual_dispatch_resolver",
    "unresolved_edge_reporter": "indirect_call_extractor",
    "dataflow_gap_identifier": "argument_propagation_extractor",
    "unresolved_symbol_filter": "func_decompiler",
}


def _suggest_for(task_id: str) -> Optional[str]:
    return _SUGGEST.get(task_id)


LAYER_BACKEND = {12: None, 13: "dynamic", 14: "symbolic", 15: "fuzzing", 16: "diff"}
RUNTIME_CAPS = {"dynamic", "symbolic", "fuzzing"}


class BackendRegistry:
    """Ghidra MCP (primary) plus optional backends declared via EXT_* env vars."""

    def __init__(self):
        self.backends: Dict[str, str] = {}
        for cap, env in (("dynamic", "EXT_DYNAMIC"), ("symbolic", "EXT_SYMBOLIC"),
                         ("fuzzing", "EXT_FUZZING"), ("diff", "EXT_DIFF")):
            v = os.getenv(env, "").strip()
            if v:
                self.backends[cap] = v
        if "diff" not in self.backends and os.getenv("DIFF_TARGET", "").strip():
            self.backends["diff"] = os.getenv("DIFF_TARGET").strip()

    def has(self, capability: str) -> bool:
        return capability in self.backends

    def any_runtime(self) -> bool:
        return any(c in self.backends for c in RUNTIME_CAPS)

    def layer_enabled(self, layer: int, run_all: bool = False, static_signal: bool = False) -> bool:
        cap = LAYER_BACKEND.get(layer)
        if cap is None:                       # Layer 12 (obfuscation): static
            return run_all or static_signal
        return self.has(cap)

    def summary(self) -> Dict[str, str]:
        return dict(self.backends)


class InvestigationPlanner:
    """Reads the graph, turns open questions into the smallest next agent, loops to a budget."""

    def __init__(self, orch: Orchestrator, graph: ProgramKnowledgeGraph,
                 backends: Optional[BackendRegistry] = None, budget: int = 25):
        self.orch = orch
        self.graph = graph
        self.backends = backends or BackendRegistry()
        self.budget = budget
        self.dispatched: List[dict] = []

    # ---- conditional-layer selection (which conditional agents may run, and why) ----
    def select_conditional(self, layer_tasks: List[str], run_all: bool, static_signal: bool) -> Dict[str, str]:
        """Return {task_id: recorded_question} for conditional tasks whose backend/trigger is met.
        The orchestrator skips any conditional task not present here, or present without a reason."""
        selected: Dict[str, str] = {}
        for tid in layer_tasks:
            spec = REGISTRY.get(tid)
            if not spec or not spec.conditional:
                continue
            if self.backends.layer_enabled(spec.phase, run_all=run_all, static_signal=static_signal):
                cap = LAYER_BACKEND.get(spec.phase)
                reason = (f"backend '{self.backends.backends.get(cap)}' registered for {cap}"
                          if cap else ("packing/anomaly signal present" if static_signal else "run-all requested"))
                selected[tid] = reason
        return selected

    # ---- the targeted investigation loop ----
    def run(self, scope: dict, max_investigations: Optional[int] = None) -> dict:
        budget = max_investigations if max_investigations is not None else self.budget
        rounds, dispatched = 0, 0
        while budget > 0:
            question = self._next_question()
            if question is None:
                break
            agent = question.get("suggests")
            if not agent or agent not in REGISTRY:
                self.graph.mark_answered(question)       # nothing can answer it; stop re-raising
                continue
            sub_scope = dict(scope)
            if question.get("function"):
                sub_scope["function"] = question["function"]
            elif question.get("subject", "").startswith("0x"):
                sub_scope["address"] = question["subject"]
            before = set(self.orch.store)
            self.orch.run([agent], sub_scope)
            for tid in set(self.orch.store) - before:
                self.graph.ingest(self.orch.store[tid], function=question.get("function"))
            self.graph.mark_answered(question)
            self.dispatched.append({"question": question["detail"][:80], "agent": agent,
                                    "subject": question.get("subject")})
            dispatched += 1
            budget -= 1
            rounds += 1
        return {"investigations": dispatched, "rounds": rounds,
                "remaining_questions": len(self.graph.pending_questions())}

    def _next_question(self) -> Optional[dict]:
        """Highest-value actionable question: prefer ones with a known smallest-agent answer."""
        pending = self.graph.pending_questions()
        actionable = [q for q in pending if q.get("suggests") and q["suggests"] in REGISTRY]
        if actionable:
            # unresolved program questions before incomplete-task questions
            actionable.sort(key=lambda q: 0 if q["kind"] == "unresolved" else 1)
            return actionable[0]
        return None


# ---- Layer groupings, derived from the registry so the flow and roster never drift ----
def _layer(*phases: int) -> List[str]:
    return [tid for tid, s in REGISTRY.items() if s.phase in phases]


L_RECON = _layer(0, 1, 2)
L_INVENTORY = _layer(3)
L_LOCAL = [tid for tid, s in REGISTRY.items() if s.per_function]
L_RECONSTRUCT = _layer(5, 6, 7, 8)
L_MODEL = _layer(9, 10, 11, 17)
L_CONDITIONAL = _layer(12, 13, 14, 15, 16)
L_VERIFY = _layer(18)
L_ASSEMBLE = _layer(19)


def banner(text: str) -> None:
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "binary"


def _int_env(name: str, default: int) -> int:
    v = os.getenv(name, "").strip()
    if not v:
        return default
    try:
        return int(v)
    except ValueError:
        sys.exit(f"Error: {name} must be a whole number, got '{v}'")


# ============================================================
# Flow state (the shared intelligence lives in the knowledge graph + orchestrator store)
# ============================================================
class FrameworkState(BaseModel):
    target: str = ""
    binary_path: str = ""
    output_path: str = ""
    profile: str = "generic"
    max_functions: int = 40
    max_investigations: int = 25
    run_all: bool = False
    allow_llm_extraction: bool = True

    functions_analyzed: int = 0
    function_buckets: dict = Field(default_factory=dict)
    investigations: dict = Field(default_factory=dict)
    fact_classes: dict = Field(default_factory=dict)
    coverage: dict = Field(default_factory=dict)
    final_report: str = ""
    final_json: str = ""
    handoff_status: str = "unknown"


class ReverseEngineeringFramework(Flow[FrameworkState]):
    """Sequences the full agent roster over a binary. One shared knowledge graph; one orchestrator
    store; a planner that targets what the core layers leave unresolved."""

    def _orchestrator(self) -> Orchestrator:
        if not hasattr(self, "_orch"):
            self._orch = Orchestrator(tools=ghidra_tools(),
                                      allow_llm_extraction=self.state.allow_llm_extraction)
        return self._orch

    def _graph(self) -> ProgramKnowledgeGraph:
        if not hasattr(self, "_kg"):
            self._kg = ProgramKnowledgeGraph(self.state.target, self.state.binary_path)
        return self._kg

    def _backends(self) -> BackendRegistry:
        if not hasattr(self, "_be"):
            self._be = BackendRegistry()
        return self._be

    def _scope(self) -> dict:
        return {"target": self.state.target, "allow_partial_deps": True}

    def _run_layer(self, label: str, task_ids: List[str], scope: dict = None) -> None:
        orch = self._orchestrator()
        before = set(orch.store)
        orch.run(task_ids, scope or self._scope())
        added = 0
        for tid in task_ids:
            if tid in orch.store and tid not in before:
                added += self._graph().ingest(orch.store[tid])
        print(f"[{label}] ran {len(task_ids)} agents; {added} findings added to the graph")

    # ---------- Phase 1: Reconnaissance (layers 0-2) ----------
    @start()
    def reconnaissance(self):
        banner(f"PHASE 1 (layers 0-2): Reconnaissance, triage, normalization for {self.state.target}")
        self._run_layer("recon", L_RECON)
        meta = self._orchestrator().store.get("binary_metadata")
        if meta and meta.results:
            fmt = str(meta.results[0].get("format") or "").lower()
            self.state.profile = ("windows-pe" if "pe" in fmt or "coff" in fmt else
                                  "linux-elf" if "elf" in fmt else
                                  "macho" if "mach" in fmt else "generic")
        print(f"[recon] target profile: {self.state.profile}")

    # ---------- Phase 2: Function inventory (layer 3) ----------
    @listen(reconnaissance)
    def function_inventory(self):
        banner("PHASE 2 (layer 3): Function inventory and prioritization")
        self._run_layer("inventory", L_INVENTORY)
        fns = self._orchestrator().store.get("functions")
        print(f"[inventory] functions discovered: {len(fns.results) if fns else 0}")

    # ---------- Phase 3: Per-function fan-out (layer 4) ----------
    @listen(function_inventory)
    def local_analysis(self):
        banner("PHASE 3 (layer 4): Per-function analysis, fanned out across every function")
        orch = self._orchestrator()
        out = orch.run_per_function(L_LOCAL, self._scope(), max_functions=self.state.max_functions)
        self.state.functions_analyzed = out["functions_analyzed"]
        self.state.function_buckets = out.get("status_counts", {})

        # Aggregate per-function records back into the shared store so program-level agents
        # (call graph, data flow, verifiers, assembler) consume them, and into the knowledge graph.
        for tid in L_LOCAL:
            combined = []
            for pf in out["per_function"]:
                res = pf["results"].get(tid)
                if res and res.get("results"):
                    combined.extend(res["results"])
            if tid not in orch.store or orch.store[tid].status in (TaskStatus.FAILED, TaskStatus.SKIPPED):
                orch.store[tid] = TaskResult(
                    task_id=tid, results=combined,
                    status=TaskStatus.COMPLETED if combined else TaskStatus.PARTIAL,
                    statistics={"items_received": len(combined), "items_processed": len(combined), "items_failed": 0})
        self._graph().ingest_per_function(out["per_function"])
        print(f"[local] analyzed {out['functions_analyzed']} function(s) | buckets: {out.get('status_counts')}")

    # ---------- Phase 4: Reconstruction (layers 5-8) ----------
    @listen(local_analysis)
    def reconstruction(self):
        banner("PHASE 4 (layers 5-8): Control flow, data structures, data flow, format/protocol")
        self._run_layer("reconstruct", L_RECONSTRUCT)

    # ---------- Phase 5: Program model (layers 9-11, 17) ----------
    @listen(reconstruction)
    def program_model(self):
        banner("PHASE 5 (layers 9-11, 17): Security architecture, sensitive-op inventory, runtime, semantics")
        self._run_layer("model", L_MODEL)

    # ---------- Phase 6: Investigation (planner loop + conditional layers 12-16) ----------
    @listen(program_model)
    def investigation(self):
        banner("PHASE 6 (layers 12-16 + planner): Targeted investigation of unresolved questions")
        orch, graph, backends = self._orchestrator(), self._graph(), self._backends()
        planner = InvestigationPlanner(orch, graph, backends, budget=self.state.max_investigations)

        static_signal = any(r.get("packed") for r in (orch.store.get("entropy_packing").results
                                                       if orch.store.get("entropy_packing") else []))
        selected = planner.select_conditional(L_CONDITIONAL, run_all=self.state.run_all, static_signal=static_signal)
        if selected:
            scope = dict(self._scope())
            scope["selected_conditional"] = selected
            if backends.any_runtime():
                scope["runtime_backend"] = True
            print(f"[conditional] enabled: {sorted(selected)}")
            self._run_layer("conditional", L_CONDITIONAL, scope)
        else:
            print("[conditional] no backend registered and no static trigger; conditional layers skipped")

        self.state.investigations = planner.run(self._scope())
        print(f"[planner] {self.state.investigations}")

    # ---------- Phase 7: Verification (layer 18) ----------
    @listen(investigation)
    def verification(self):
        banner("PHASE 7 (layer 18): Independent verification against Ghidra")
        self._run_layer("verify", L_VERIFY)

    # ---------- Phase 8: Assembly and handoff (layer 19) ----------
    @listen(verification)
    def handoff_assembly(self):
        banner("PHASE 8 (layer 19): Assembly and handoff package")
        self._run_layer("assemble", L_ASSEMBLE)
        graph = self._graph()
        package = graph.to_package()
        self.state.fact_classes = graph.fact_class_counts()
        self.state.coverage = graph.coverage()
        self.state.final_json = json.dumps(package, indent=2, default=str)
        self.state.handoff_status = "valid" if graph.latest() else "incomplete"
        self.state.final_report = self._build_report(graph)
        banner(f"FRAMEWORK COMPLETE: {self.state.target}  [handoff: {self.state.handoff_status}]")
        self._save()
        return self.state.final_report

    # ---------- Deterministic report from the knowledge graph ----------
    def _build_report(self, graph: ProgramKnowledgeGraph) -> str:
        orch = self._orchestrator()
        lines = [f"# {self.state.target} Reverse Engineering Intelligence", ""]
        lines.append(f"*Generated {date.today().isoformat()} by the Reverse Engineering Framework. "
                     f"Profile: {self.state.profile}. Handoff: {self.state.handoff_status}. "
                     f"Reconstruction only; no exploitability judgment. For authorized analysis only.*")
        if self.state.binary_path:
            lines.append(f"\n**Binary:** {self.state.binary_path}")

        lines.append("\n## Fact classes\n")
        lines.append("Every finding is tagged by how it was established:\n")
        for fc, n in sorted(self.state.fact_classes.items()):
            lines.append(f"- **{fc}**: {n}")

        lines.append("\n## Per-function analysis\n")
        lines.append(f"Functions analyzed: **{self.state.functions_analyzed}** | buckets: {self.state.function_buckets}")

        lines.append("\n## Layer coverage\n")
        lines.append("| Layer | Agents run | Findings |")
        lines.append("|---|---|---|")
        for layer in sorted(self.state.coverage, key=lambda x: int(re.sub(r"\D", "", x) or -1)):
            c = self.state.coverage[layer]
            lines.append(f"| {layer} | {c['tasks']} | {c['findings']} |")

        lines.append("\n## Agent status summary\n")
        counts = orch.summary()
        lines.append(f"Task statuses across the run: {counts}")

        lines.append("\n## Investigation\n")
        lines.append(f"Planner: {self.state.investigations}")
        lines.append(f"Backends registered: {self._backends().summary() or 'Ghidra MCP only'}")

        pending = graph.pending_questions()
        lines.append(f"\n## Unresolved questions ({len(pending)})\n")
        for q in pending[:40]:
            lines.append(f"- [{q['area']}] {q['detail']}")
        if len(pending) > 40:
            lines.append(f"- ... and {len(pending) - 40} more (see the JSON package)")

        lines.append("\n## Structured handoff package\n")
        lines.append("See the accompanying `.json` package for the full machine-readable model "
                     "handed to the exploitation framework.")
        return "\n".join(lines)

    def _save(self) -> None:
        base = self.state.output_path or f"{slugify(self.state.target)}_re_intelligence"
        base = base[:-3] if base.endswith(".md") else base
        with open(base + ".md", "w", encoding="utf-8") as f:
            f.write(self.state.final_report + "\n")
        print(f"\n[Report saved to {base}.md]")
        with open(base + ".json", "w", encoding="utf-8") as f:
            f.write(self.state.final_json)
        print(f"[Structured package saved to {base}.json]")


# ============================================================
# Running: standalone, or as a handoff target for the exploitation framework
# ============================================================
def _run(target: str, binary_path: str = "", output_path: str = "") -> str:
    flow = ReverseEngineeringFramework()
    flow.kickoff(inputs={
        "target": target, "binary_path": binary_path, "output_path": output_path,
        "max_functions": _int_env("MAX_FUNCTIONS", 40),
        "max_investigations": _int_env("MAX_INVESTIGATIONS", 25),
        "run_all": os.getenv("RUN_ALL") == "1",
        "allow_llm_extraction": os.getenv("ALLOW_LLM_EXTRACTION", "1") == "1",
    })
    return flow.state.final_json or f"[handoff status: {flow.state.handoff_status}] {flow.state.final_report}"


def handoff(request: dict) -> str:
    """Entry point for an upstream framework (e.g. vulnerability research) to hand a target in.
    request = {"target": "...", "artifacts": ["/path/to/binary"]}. Returns the JSON package."""
    artifacts = request.get("artifacts") or []
    binary_path = artifacts[0] if artifacts else os.getenv("BINARY_PATH", "").strip()
    target = (request.get("target") or Path(binary_path).name or "binary").strip()
    get_llm()
    return _run(target=target, binary_path=binary_path)


def main() -> None:
    if not sys.stdin.isatty():
        raw = sys.stdin.read().strip()
        if raw:
            try:
                req = json.loads(raw)
            except json.JSONDecodeError:
                req = None
            if isinstance(req, dict) and (req.get("artifacts") or req.get("target")):
                print(handoff(req))
                return
    target = os.getenv("TARGET", "").strip()
    if not target:
        sys.exit("Error: no target supplied. Example: export TARGET='acme-agent 1.4'")
    get_llm()
    _run(target=target, binary_path=os.getenv("BINARY_PATH", "").strip(),
         output_path=os.getenv("OUTPUT_PATH", "").strip())
    banner("FLOW COMPLETE")


if __name__ == "__main__":
    main()
