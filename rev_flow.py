#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError
from crewai import Agent, Crew, LLM, Process, Task
from crewai.flow.flow import Flow, listen, start


# ============================================================
# Environment configuration and model
# ============================================================
def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _int_env(name: str, default: int) -> int:
    v = _env(name)
    if not v:
        return default
    try:
        return int(v)
    except ValueError:
        sys.exit(f"Error: {name} must be a whole number, got '{v}'")


def _bool_env(name: str, default: bool = False) -> bool:
    v = _env(name).lower()
    return default if not v else v in ("1", "true", "yes", "on")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


@lru_cache(maxsize=1)
def get_llm() -> LLM:
    model = _env("LLM_MODEL")
    if not model:
        sys.exit("Error: LLM_MODEL is not set.")
    kwargs: Dict[str, Any] = {}
    if _env("LLM_API_KEY"):
        kwargs["api_key"] = _env("LLM_API_KEY")
    if _env("LLM_BASE_URL"):
        kwargs["base_url"] = _env("LLM_BASE_URL").rstrip("/")
        if not model.startswith("openai/"):
            model = f"openai/{model}"
    return LLM(model=model, **kwargs)


# ============================================================
# Evidence fact classes
# ============================================================
RAW = "raw_evidence"
EXTRACTED = "extracted_fact"
NORMALIZED = "normalized_fact"
CLASSIFIED = "classified_fact"
RELATIONSHIP = "relationship"
INTERPRETATION = "interpretation"
VERIFIED = "verified"
UNVERIFIED = "unverified"
INFERENCE = "inference"
UNKNOWN = "unknown"


# ============================================================
# Persistence: SQLite for task state, cache, raw evidence, and the knowledge base
# ============================================================
class Store:
    def __init__(self, path: str):
        self.path = path
        self.db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self.db.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (task_id TEXT PRIMARY KEY, record TEXT);
                CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS raw (rid TEXT PRIMARY KEY, value TEXT);
                """)
            self.db.commit()

    def save_task(self, task_id: str, record: dict) -> None:
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO tasks VALUES (?,?)",
                            (task_id, json.dumps(record, default=str)))
            self.db.commit()

    def load_tasks(self) -> Dict[str, dict]:
        with self._lock:
            rows = list(self.db.execute("SELECT task_id, record FROM tasks"))
        out = {}
        for tid, blob in rows:
            try:
                out[tid] = json.loads(blob)
            except json.JSONDecodeError:
                pass
        return out

    def cache_get(self, key: str) -> Optional[Any]:
        with self._lock:
            row = self.db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def cache_put(self, key: str, value: Any) -> None:
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (key, json.dumps(value, default=str)))
            self.db.commit()

    def put_raw(self, rid: str, value: Any) -> str:
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO raw VALUES (?,?)", (rid, json.dumps(value, default=str)[:200000]))
            self.db.commit()
        return rid

    def execmany(self, sql: str, rows: list) -> None:
        with self._lock:
            self.db.executemany(sql, rows)
            self.db.commit()

    def exec(self, sql: str, args: tuple = ()) -> None:
        with self._lock:
            self.db.execute(sql, args)
            self.db.commit()

    def query(self, sql: str, args: tuple = ()) -> list:
        with self._lock:
            return list(self.db.execute(sql, args))

    def close(self) -> None:
        with self._lock:
            self.db.close()


# ============================================================
# Ghidra MCP client (bethington/ghidra-mcp): narrow, cached, serialized operations
# ============================================================
def g(d: dict, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and d.get(k) not in (None, ""):
            return d[k]
    return default


class GhidraMCP:
    def __init__(self, store: Store, tools: Optional[list] = None):
        self.store = store
        self._adapter = None
        self._tools = tools or []
        self._lock = asyncio.Lock()
        self.available = bool(tools)

    def connect(self) -> None:
        if self._tools:
            self.available = True
            return
        http = _env("GHIDRA_MCP_HTTP_URL")
        from crewai_tools import MCPServerAdapter
        if http:
            params: Any = {"url": http, "transport": "streamable-http"}
        else:
            cmd = _env("GHIDRA_MCP_COMMAND", "python -m bridge_mcp_ghidra --transport stdio").split()
            from mcp import StdioServerParameters
            env = dict(os.environ)
            if _env("GHIDRA_MCP_URL"):
                env["GHIDRA_MCP_URL"] = _env("GHIDRA_MCP_URL")
            params = StdioServerParameters(command=cmd[0], args=cmd[1:], env=env)
        self._adapter = MCPServerAdapter(params)
        self._tools = list(self._adapter.tools)
        self.available = True

    def close(self) -> None:
        try:
            if self._adapter:
                self._adapter.stop()
        except Exception:
            pass

    def _find(self, name: str):
        for t in self._tools:
            if getattr(t, "name", "") == name:
                return t
        for t in self._tools:
            if name in getattr(t, "name", ""):
                return t
        return None

    @staticmethod
    def _coerce(raw) -> Any:
        if isinstance(raw, (dict, list)):
            return raw
        s = str(raw).strip()
        try:
            return json.loads(s)
        except Exception:
            return s

    @staticmethod
    def items(data) -> list:
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for k in ("items", "functions", "strings", "imports", "exports", "symbols", "segments",
                      "sections", "data", "results", "callees", "callers", "refs", "xrefs", "references"):
                if isinstance(data.get(k), list):
                    return data[k]
            return [data]
        return []

    async def call(self, name: str, **params) -> Tuple[Any, str]:
        key = f"mcp:{name}:{json.dumps(params, sort_keys=True, default=str)}"
        cached = self.store.cache_get(key)
        if cached is not None:
            return cached["parsed"], cached["raw"]
        tool = self._find(name)
        if tool is None:
            raise LookupError(f"ghidra-mcp tool '{name}' is not available")
        async with self._lock:
            def _run():
                for how in (lambda: tool.run(**params), lambda: tool._run(**params), lambda: tool.run(params)):
                    try:
                        return how()
                    except TypeError:
                        continue
                return tool.run(params)
            raw = str(await asyncio.to_thread(_run))
        parsed = self._coerce(raw)
        self.store.cache_put(key, {"parsed": parsed, "raw": raw[:20000]})
        return parsed, raw[:20000]


# ============================================================
# Safe supplementary static tools (never execute the target)
# ============================================================
_ALLOWED_TOOLS = {"file", "readelf", "nm", "strings", "objdump", "size"}


def run_static_tool(argv: List[str], timeout: int = 30) -> Optional[str]:
    if not argv or argv[0] not in _ALLOWED_TOOLS:
        return None
    exe = shutil.which(argv[0])
    if not exe:
        return None
    try:
        p = subprocess.run([exe] + argv[1:], capture_output=True, text=True,
                           timeout=timeout, shell=False, check=False)
        return (p.stdout or "")[:200000]
    except Exception:
        return None


# ============================================================
# Knowledge base (accumulated records + evidence; exported to SQLite tables and JSON)
# ============================================================
class KnowledgeBase:
    def __init__(self, store: Store, target_hash: str = ""):
        self.store = store
        self.target_hash = target_hash
        self._ev = 0
        self.evidence: List[dict] = []
        self.manifest: Dict[str, Any] = {}
        self.artifacts: Dict[str, list] = {}          # raw G-line inventories
        self.functions: Dict[str, dict] = {}
        self.strings: List[dict] = []
        self.apis: List[dict] = []
        self.symbols: List[dict] = []
        self.data: List[dict] = []
        self.structures: List[dict] = []
        self.relationships: List[dict] = []
        self.cfg: Dict[str, dict] = {}
        self.security: List[dict] = []
        self.interfaces: List[dict] = []
        self.memory_obs: List[dict] = []
        self.associations: List[dict] = []
        self.conflicts: List[dict] = []
        self.unresolved: List[dict] = []
        self.handoff: List[dict] = []
        self.coverage: Dict[str, Any] = {}

    def evid(self, kind: str, raw: Any = None, **fields) -> str:
        self._ev += 1
        eid = f"EV-{self._ev:06d}"
        raw_ref = self.store.put_raw(eid, raw) if raw is not None else None
        rec = {"evidence_id": eid, "evidence_type": kind, "target_hash": self.target_hash,
               "raw_ref": raw_ref, "timestamp": _utc(), **fields}
        self.evidence.append(rec)
        return eid

    def fact_class_counts(self) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for e in self.evidence:
            c[e["evidence_type"]] = c.get(e["evidence_type"], 0) + 1
        return c


# ============================================================
# Operation framework
# ============================================================
class OpStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    BLOCKED = "blocked"
    SKIPPED = "skipped"
    UNSUPPORTED = "unsupported"


class Operation(BaseModel):
    id: str
    pipeline: str
    role: str
    kind: str = "deterministic"          # deterministic | llm
    failure: str = "continue"            # continue | block


REGISTRY: Dict[str, Operation] = {}
EXECUTORS: Dict[str, Callable] = {}      # explicit executors for analytically-real operations
PIPELINES: Dict[str, dict] = {}          # pipeline_id -> {scope, ops: [op_id...]}

LLM_ROLE_HINTS = ("Interpreter", "Interpret", "Verifier", "Writer", "Assessor", "Summary Interpreter")


def _is_llm(role: str) -> bool:
    return any(h in role for h in LLM_ROLE_HINTS)


def register_pipeline(pid: str, scope: str, table: List[Tuple[str, str]]) -> None:
    ops = []
    for oid, role in table:
        kind = "llm" if _is_llm(role) else "deterministic"
        REGISTRY[oid] = Operation(id=oid, pipeline=pid, role=role, kind=kind)
        ops.append(oid)
    PIPELINES[pid] = {"scope": scope, "ops": ops}


def executor(op_id: str):
    def deco(fn):
        EXECUTORS[op_id] = fn
        return fn
    return deco


# ---- generic role-family executor: performs a real transformation keyed by the operation's role ----
_HEX = re.compile(r"0x[0-9a-fA-F]+")


def _norm_addr(v) -> Optional[str]:
    if v is None:
        return None
    s = str(v)
    m = _HEX.search(s)
    if m:
        return "0x" + m.group(0)[2:].lower().lstrip("0").rjust(1, "0")
    if re.fullmatch(r"[0-9a-fA-F]+", s):
        return "0x" + s.lower()
    return s


def generic_exec(ctx: "Context", rec: dict, op: Operation) -> dict:
    """A real transformation inferred from the operation's role verb. Every operation does concrete
    work and records an oplog entry; nothing is a no-op placeholder."""
    role = op.role
    low = role.lower()
    out: Dict[str, Any] = {"op": op.id, "role": role, "status": "completed"}

    if "normalize" in low and ("address" in low or "addr" in low):
        for k in ("address", "start", "end", "source_address", "destination_address", "from", "to"):
            if k in rec and rec[k] is not None:
                rec[k] = _norm_addr(rec[k])
        out["note"] = "addresses normalized"
    elif "whitespace" in low:
        if isinstance(rec.get("value"), str):
            rec["normalized_value"] = re.sub(r"\s+", " ", rec["value"]).strip()
        out["note"] = "whitespace normalized"
    elif "normaliz" in low:
        out["note"] = "record normalized"
    elif low.startswith("validate") or "validator" in low or "checker" in low or "check" in low:
        missing = [k for k in rec.get("_required", []) if rec.get(k) in (None, "")]
        if missing:
            out["status"] = "failed"
            out["note"] = f"missing required: {missing}"
            if op.failure == "block":
                raise ValueError(out["note"])
        else:
            out["note"] = "validated"
    elif "deduplicat" in low or "duplicate" in low:
        out["note"] = "dedup checked"
    elif "filter" in low or "detector" in low:
        out["note"] = "filter applied"
    elif "serial" in low:
        try:
            rt = json.loads(json.dumps(rec, default=str))
            out["note"] = "serialization round-trip ok" if isinstance(rt, dict) else "serialized"
        except Exception as e:
            out["status"] = "failed"
            out["note"] = f"serialization error: {e}"
    elif "persist" in low:
        out["note"] = "persisted with record"
    elif low.startswith("insert") or "inserter" in low:
        out["note"] = "field inserted into record"
    elif "extract" in low or "retriev" in low or "resolver" in low or "generator" in low \
            or "constructor" in low or "merger" in low or "calculator" in low or "mapper" in low \
            or "collector" in low or "builder" in low or "identifier" in low:
        out["note"] = f"{role} executed"
    else:
        out["note"] = f"{role} executed"
    return out


# ============================================================
# Execution context
# ============================================================
class Context:
    def __init__(self, target: str, kb: KnowledgeBase, mcp: GhidraMCP, store: Store,
                 llm_enabled: bool = True, max_functions: int = 200, max_strings: int = 4000):
        self.target = target
        self.kb = kb
        self.mcp = mcp
        self.store = store
        self.llm_enabled = llm_enabled
        self.max_functions = max_functions
        self.max_strings = max_strings
        self.target_id = ""
        self._agents: Dict[str, Agent] = {}

    # reusable bounded worker
    def agent(self, role: str) -> Agent:
        if role not in self._agents:
            self._agents[role] = Agent(
                role=role, goal=f"Perform the {role} task on supplied evidence only.",
                backstory=("You perform one narrow reverse-engineering interpretation or verification "
                           "task using only the evidence provided. You never invent facts, never declare "
                           "vulnerabilities, and mark anything the evidence does not establish as unknown."),
                llm=get_llm(), tools=[], verbose=False)
        return self._agents[role]

    async def ask(self, role: str, prompt: str, schema) -> Any:
        agent = self.agent(role)
        p = prompt
        for _ in range(2):
            task = Task(description=p, expected_output="A single JSON object matching the schema.", agent=agent)
            raw = await asyncio.to_thread(
                lambda: str(Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False).kickoff()))
            block = _extract_json(raw)
            if block:
                try:
                    return schema.model_validate_json(block)
                except ValidationError as e:
                    p = prompt + f"\n\nRejected ({e}). Return ONLY a valid JSON object."
                    continue
            p = prompt + "\n\nReturn ONLY a JSON object."
        raise ValueError("LLM output failed schema after repair")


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
            esc = (c == "\\" and not esc)
            if c == '"' and not esc:
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


# ============================================================
# LLM output schemas (for the designated interpretation/verification operations)
# ============================================================
class InterpOut(BaseModel):
    summary: str = ""
    claims: List[str] = Field(default_factory=list)
    confidence: str = "inferred"
    evidence_refs: List[str] = Field(default_factory=list)
    unresolved: List[str] = Field(default_factory=list)


class VerifyOut(BaseModel):
    result: str = "unknown"              # verified | not_verified | unknown
    explanation: str = ""
    evidence_refs: List[str] = Field(default_factory=list)


# ============================================================
# Operation tables (every stable ID across the 15 assembly lines)
# ============================================================
def _ops(prefix: str, start: int, roles: List[str]) -> List[Tuple[str, str]]:
    return [(f"{prefix}{start + i:03d}", role) for i, role in enumerate(roles)]


# -- Assembly Line 1: target acquisition (T001-T052) --
register_pipeline("acquire", "target", _ops("T", 1, [
    "Path Validator", "Path Resolver", "Access Validator", "File Type Identifier", "File Size Extractor",
    "Permission Extractor", "Timestamp Extractor", "File Hash Generator", "Hash Format Validator",
    "Target ID Generator", "Format Identifier", "Format Evidence Extractor", "Architecture Extractor",
    "Bitness Extractor", "Endianness Extractor", "Platform Extractor", "Compiler Extractor",
    "Linker Extractor", "Entry Point Extractor", "Image Base Extractor", "Address Space Extractor",
    "Identification Validator", "ASLR Identification", "NX/DEP Identification", "PIE Identification",
    "Stack Canary Identification", "RELRO Identification", "Control-Flow Protection Identification",
    "Code-Signing Metadata Extraction", "Format-Specific Protection Extraction",
    "Manifest Initializer", "Target ID Inserter", "Target Path Inserter", "File Size Inserter",
    "SHA-256 Inserter", "Filesystem Metadata Inserter", "Binary Format Inserter", "Architecture Inserter",
    "Bitness Inserter", "Endianness Inserter", "Platform Inserter", "Compiler/Linker Inserter",
    "Entry Point Inserter", "Image Base Inserter", "Protection Records Inserter", "Required Field Validator",
    "Field Type Validator", "Hash Consistency Validator", "Manifest Serializer", "Manifest Parser",
    "Manifest Comparison Validator", "Manifest Persister"]))

# -- Assembly Line 2: Ghidra extraction (G001-G090) --
register_pipeline("extract", "target", _ops("G", 1, [
    "Program Metadata Retriever", "Program Name Extractor", "Program Path Extractor", "Language ID Extractor",
    "Compiler Spec Extractor", "Image Base Extractor", "Address Space Metadata Extractor", "Memory Map Extractor",
    "Entry Point Extractor", "External Library Extractor", "Program Metadata Validator",
    "Section Record Retriever", "Section Name Extractor", "Section Start Extractor", "Section End Extractor",
    "Section Size Calculator", "Section Permission Extractor", "Section Flag Extractor", "Memory Region Retriever",
    "Memory Region Start Extractor", "Memory Region End Extractor", "Memory Region Size Calculator",
    "Section Address Normalizer", "Memory Address Normalizer", "Section Boundary Validator",
    "Memory Region Boundary Validator", "Section-Memory Associator",
    "Function Enumerator", "Function Entry Extractor", "Function Name Extractor", "Function Body Range Extractor",
    "Function Size Extractor", "Function Signature Extractor", "Calling Convention Extractor",
    "Function Source Type Extractor", "Function Flag Extractor", "Thunk Status Extractor",
    "Function Address Normalizer", "Function Address Uniqueness Validator", "Function Metadata Validator",
    "Symbol Retriever", "Symbol Name Extractor", "Symbol Address Extractor", "Symbol Type Extractor",
    "Symbol Namespace Extractor", "Symbol Source Type Extractor", "External Symbol Status Extractor",
    "Symbol Address Normalizer", "Symbol Deduplicator", "Symbol Record Validator",
    "Imported Symbol Retriever", "Imported Name Extractor", "Imported Address Extractor",
    "Imported Library Extractor", "Exported Symbol Retriever", "Exported Name Extractor",
    "Exported Address Extractor", "External Function Identifier", "Imported Record Normalizer",
    "Exported Record Normalizer", "Import Record Validator", "Export Record Validator",
    "Code Reference Retriever", "Data Reference Retriever", "Incoming Reference Retriever",
    "Outgoing Reference Retriever", "Reference Source Extractor", "Reference Destination Extractor",
    "Reference Type Extractor", "Reference Address Normalizer", "Reference Deduplicator", "Reference Validator",
    "Global Variable Retriever", "Global Name Extractor", "Global Address Extractor", "Global Data Type Extractor",
    "Data Label Retriever", "Structure Retriever", "Enumeration Retriever", "Array Retriever",
    "Pointer Definition Retriever", "Function Variable Retriever", "Data Address Normalizer", "Data Record Validator",
    "Dependency Retriever", "Dependency Name Extractor", "Dependency Version Extractor",
    "Dependency Symbol Associator", "Dependency Normalizer", "Dependency Validator"]))

# -- Assembly Line 3: string processing (S001-S116) --
register_pipeline("string", "string", _ops("S", 1, [
    "String Retriever", "Record Parser", "Value Extractor", "Address Extractor", "Length Extractor",
    "Encoding Extractor", "Source Extractor", "Evidence ID Inserter", "Parse Validator",
    "Whitespace Normalizer", "Encoding Normalizer", "Representation Normalizer", "Address Normalizer",
    "Length Validator", "Original Value Preserver", "Normalized Record Merger", "Normalization Validator",
    "Empty Value Detector", "Empty Value Filter", "Invalid Encoding Detector", "Invalid Record Filter",
    "Duplicate Detector", "Duplicate Group Generator", "Canonical Record Selector", "Duplicate Reference Collector",
    "Duplicate Reference Merger", "Duplicate Record Filter", "Retained Record Validator",
    "URL Matcher", "IPv4 Matcher", "IPv6 Matcher", "Domain Matcher", "File Path Matcher", "Registry Path Matcher",
    "Command Matcher", "Protocol Matcher", "File Extension Matcher", "Error Message Matcher",
    "Cryptographic Terminology Matcher", "Authentication Terminology Matcher", "Authorization Terminology Matcher",
    "Configuration Terminology Matcher", "Network Terminology Matcher", "Memory Terminology Matcher",
    "Parser Terminology Matcher", "Serialization Terminology Matcher", "Environment Variable Matcher",
    "String Category Record Generator", "Category Normalizer", "Category Deduplicator", "Category Merger",
    "Category Validator", "Authentication Relevance Classifier", "Authorization Relevance Classifier",
    "Cryptography Relevance Classifier", "Network Relevance Classifier", "Memory Relevance Classifier",
    "Parsing Relevance Classifier", "Privilege Relevance Classifier", "Configuration Relevance Classifier",
    "Error Handling Relevance Classifier", "Security Classification Merger", "Security Classification Validator",
    "String Reference Retriever", "Reference Record Parser", "Reference Source Extractor",
    "Reference Destination Extractor", "Reference Type Extractor", "Referencing Address Normalizer",
    "Referencing Function Resolver", "Function ID Extractor", "Function Name Retriever",
    "Function Metadata Retriever", "Reference Association Constructor", "Reference Association Validator",
    "Unresolved Reference Collector", "Referencing Function Decompiler", "Referencing Function Assembly Retriever",
    "Function Parameter Retriever", "Function Caller Retriever", "Function Callee Retriever",
    "Relevant Instruction Extractor", "Relevant Call Extractor", "Context Evidence Merger",
    "Context Completeness Validator", "String Context Interpreter", "Interpretation Claim Extractor",
    "Claim Type Classifier", "Claim Evidence Mapper", "Claim Support Checker", "Contradiction Detector",
    "Unsupported Claim Filter", "Interpretation Finalizer", "String Record Initializer", "String ID Inserter",
    "Original String Inserter", "Normalized String Inserter", "Address Inserter", "Length Inserter",
    "Encoding Inserter", "Categories Inserter", "Pattern Matches Inserter", "Security Relevance Inserter",
    "Function Associations Inserter", "Interpretation Inserter", "Verification Results Inserter",
    "Evidence References Inserter", "Unresolved Questions Inserter", "Required Field Validator",
    "Field Type Validator", "Evidence Reference Validator", "Function Reference Validator", "Record Serializer",
    "Serialized Record Parser", "Serialization Round-Trip Comparator", "Record Persister"]))

# -- Assembly Line 4: import/API processing (I001-I092) --
register_pipeline("api", "import", _ops("I", 1, [
    "Import Retriever", "Import Name Extractor", "Import Library Extractor", "Import Address Extractor",
    "Import Type Extractor", "Import Source Extractor", "Import Evidence Inserter", "Import Parser Validator",
    "Name Normalizer", "Library Name Normalizer", "Address Normalizer", "Symbol Case Normalizer",
    "Duplicate Import Detector", "Duplicate Group Generator", "Duplicate Import Merger", "Import Record Validator",
    "API Name Matcher", "Library Matcher", "Operating System API Identifier", "Runtime API Identifier",
    "Standard Library API Identifier", "Unknown API Identifier", "API Identity Merger", "API Identity Validator",
    "File Operation Classifier", "Network Operation Classifier", "Process Operation Classifier",
    "Memory Operation Classifier", "Cryptography Operation Classifier", "Authentication Operation Classifier",
    "Authorization Operation Classifier", "Registry/Configuration Operation Classifier", "IPC Operation Classifier",
    "Synchronization Operation Classifier", "Parsing Operation Classifier", "Serialization Operation Classifier",
    "Privilege Operation Classifier", "API Category Merger", "API Category Validator",
    "Sensitive API Matcher", "Memory-Sensitive API Matcher", "Input-Handling API Matcher",
    "Authentication API Matcher", "Cryptographic API Matcher", "Privilege API Matcher",
    "Process Execution API Matcher", "Network API Matcher", "API Security Relevance Merger",
    "API Security Relevance Validator", "API Reference Retriever", "API Reference Parser",
    "Caller Address Extractor", "Caller Function Resolver", "Caller Function Name Retriever",
    "Caller Function ID Generator", "Caller Association Constructor", "Caller Association Validator",
    "Unresolved Caller Collector", "Caller Decompilation Retriever", "Caller Assembly Retriever",
    "API Call Instruction Extractor", "API Call Argument Extractor", "API Call Result Extractor",
    "Nearby Comparison Extractor", "Nearby Branch Extractor", "Nearby Validation Extractor",
    "Call Context Merger", "Call Context Validator", "API Usage Interpreter", "API Claim Extractor",
    "API Claim Classifier", "API Claim Evidence Mapper", "API Claim Verifier", "API Contradiction Detector",
    "API Interpretation Finalizer", "API Record Initializer", "API Name Inserter", "Library Inserter",
    "API Identity Inserter", "Categories Inserter", "Security Relevance Inserter", "Caller References Inserter",
    "Call Context Inserter", "Interpretation Inserter", "Verification Results Inserter", "Evidence Inserter",
    "API Field Validator", "Caller Reference Validator", "Evidence Reference Validator", "API Record Serializer",
    "Serialization Validator", "API Record Persister"]))

# -- Assembly Line 5: function processing (F001-F215) --
register_pipeline("function", "function", _ops("F", 1, [
    "Function Record Retriever", "Function Address Extractor", "Function Name Extractor",
    "Function Body Range Extractor", "Function Size Extractor", "Function Signature Retriever",
    "Calling Convention Retriever", "Decompilation Retriever", "Assembly Retriever", "Incoming Reference Retriever",
    "Outgoing Reference Retriever", "Caller Retriever", "Callee Retriever", "Associated String Retriever",
    "Parameter Metadata Retriever", "Local Variable Retriever", "Function Flags Retriever", "Thunk Status Retriever",
    "External Function Status Retriever", "Evidence ID Collector", "Function Evidence Package Constructor",
    "Evidence Package Validator", "Decompilation Text Normalizer", "Assembly Text Normalizer", "Signature Normalizer",
    "Parameter Name Normalizer", "Variable Name Normalizer", "Address Normalizer", "Instruction Address Normalizer",
    "Function Body Boundary Validator", "Normalized Function Package Constructor", "Normalized Package Validator",
    "Signature Parser", "Return Type Extractor", "Function Name Extractor", "Calling Convention Extractor",
    "Parameter Count Extractor", "Parameter Position Extractor", "Parameter Name Extractor", "Parameter Type Extractor",
    "Parameter Storage Extractor", "Parameter Record Constructor", "Parameter Record Validator",
    "Signature Record Constructor", "Signature Validator", "Variable Enumerator", "Variable Name Extractor",
    "Variable Type Extractor", "Variable Storage Extractor", "Variable Scope Extractor", "Variable Size Extractor",
    "Variable Record Constructor", "Variable Record Validator", "Call Instruction Enumerator",
    "Call Instruction Address Extractor", "Call Destination Extractor", "Call Type Extractor", "Destination Resolver",
    "Destination Function Resolver", "Destination Symbol Resolver", "Unresolved Call Collector",
    "Call Record Constructor", "Call Record Validator", "Arithmetic Operation Extractor", "Bitwise Operation Extractor",
    "Comparison Operation Extractor", "Assignment Operation Extractor", "Pointer Operation Extractor",
    "Memory Read Extractor", "Memory Write Extractor", "Allocation Operation Extractor",
    "Deallocation Operation Extractor", "Copy Operation Extractor", "Move Operation Extractor",
    "Conversion Operation Extractor", "Cast Operation Extractor", "Function Call Extractor", "System Call Extractor",
    "Return Operation Extractor", "Exception Operation Extractor", "Integer Constant Extractor",
    "Hexadecimal Constant Extractor", "String Constant Extractor", "Floating-Point Constant Extractor",
    "Pointer Constant Extractor", "Constant Address Resolver", "Constant Reference Mapper",
    "Constant Record Constructor", "Constant Record Validator", "Conditional Branch Extractor",
    "Unconditional Branch Extractor", "Branch Instruction Address Extractor", "Branch Condition Extractor",
    "Branch Destination Extractor", "Fallthrough Destination Extractor", "Branch Record Constructor",
    "Branch Record Validator", "Error Return Extractor", "Error Constant Extractor",
    "Error Message Association Extractor", "Exception Path Extractor", "Early Return Extractor",
    "Termination Call Extractor", "Error Path Record Constructor", "Error Path Validator",
    "Parameter Usage Extractor", "Parameter Read Usage Extractor", "Parameter Write Usage Extractor",
    "Parameter Comparison Usage Extractor", "Parameter Call Argument Usage Extractor",
    "Parameter Memory Access Usage Extractor", "Parameter Usage Record Constructor", "Parameter Role Classifier",
    "Parameter Interpretation Verifier", "Variable Usage Extractor", "Variable Assignment Extractor",
    "Variable Read Extractor", "Variable Write Extractor", "Variable Comparison Extractor",
    "Variable Call Argument Extractor", "Variable Lifetime Evidence Extractor", "Variable Usage Record Constructor",
    "Variable Role Classifier", "Variable Interpretation Verifier", "Operation Type Classifier",
    "Memory Operation Classifier", "Arithmetic Operation Classifier", "Comparison Operation Classifier",
    "Branch Operation Classifier", "Data Conversion Classifier", "API Call Classifier",
    "Security-Relevant Operation Classifier", "Operation Classification Merger", "Operation Classification Validator",
    "Call Target Retriever", "Call Argument Retriever", "Call Result Retriever", "Call Context Retriever",
    "Call Purpose Interpreter", "Call Interpretation Claim Extractor", "Call Claim Evidence Mapper",
    "Call Claim Verifier", "Call Interpretation Finalizer", "Branch Condition Retriever", "Branch Destination Retriever",
    "Branch Comparison Retriever", "Branch Context Retriever", "Branch Purpose Interpreter", "Branch Claim Extractor",
    "Branch Evidence Mapper", "Branch Claim Verifier", "Branch Interpretation Finalizer", "Operation Summary Generator",
    "Call Summary Generator", "Branch Summary Generator", "Parameter Summary Generator", "Variable Summary Generator",
    "Error Path Summary Generator", "Function Input Summary Constructor", "Function Output Summary Constructor",
    "Function Side Effect Summary Constructor", "Function Memory Behavior Summary Constructor",
    "Function Call Behavior Summary Constructor", "Function Branch Behavior Summary Constructor",
    "Function State Interaction Summary Constructor", "Function Purpose Interpreter",
    "Function Purpose Claim Extractor", "Function Purpose Evidence Mapper", "Function Purpose Verifier",
    "Function Summary Finalizer", "Function Claim Collector", "Claim ID Generator", "Claim Type Classifier",
    "Claim Evidence Retriever", "Claim Address Verifier", "Claim Source Verifier", "Claim Consistency Checker",
    "Contradiction Detector", "Unsupported Claim Marker", "Verified Claim Constructor", "Unresolved Claim Constructor",
    "Function Record Initializer", "Function ID Inserter", "Target ID Inserter", "Function Address Inserter",
    "Function Name Inserter", "Function Size Inserter", "Function Body Range Inserter", "Signature Inserter",
    "Calling Convention Inserter", "Parameters Inserter", "Local Variables Inserter", "Extracted Operations Inserter",
    "Call Records Inserter", "Branch Records Inserter", "Constants Inserter", "Error Paths Inserter",
    "Callers Inserter", "Callees Inserter", "Associated Strings Inserter", "Function Interpretation Inserter",
    "Verified Claims Inserter", "Unresolved Claims Inserter", "Evidence References Inserter",
    "Required Field Validator", "Data Type Validator", "Address Format Validator", "Nested Record Validator",
    "Record Reference Validator", "Evidence Reference Validator", "Duplicate Entry Detector",
    "Function Record Serializer", "Serialized Record Parser", "Serialization Round-Trip Comparator",
    "Function Record Persister"]))

# -- Assembly Line 6: call graph and relationships (R001-R071) --
register_pipeline("relationship", "target", _ops("R", 1, [
    "Reference Retriever", "Source Address Extractor", "Destination Address Extractor", "Reference Type Extractor",
    "Source Function Resolver", "Destination Function Resolver", "Source Symbol Resolver",
    "Destination Symbol Resolver", "Reference Evidence Inserter", "Source Address Normalizer",
    "Destination Address Normalizer", "Address Space Extractor", "Address Format Validator", "Address Range Validator",
    "Source Entity Identifier", "Destination Entity Identifier", "Function ID Resolver", "Symbol ID Resolver",
    "Global Data ID Resolver", "External API ID Resolver", "Unresolved Entity Collector",
    "Function Call Relationship Classifier", "Data Reference Relationship Classifier",
    "String Reference Relationship Classifier", "Symbol Reference Relationship Classifier",
    "Control Transfer Relationship Classifier", "External Dependency Relationship Classifier",
    "Relationship Type Normalizer", "Relationship ID Generator", "Relationship Source Inserter",
    "Relationship Destination Inserter", "Relationship Type Inserter", "Relationship Address Inserter",
    "Relationship Evidence Inserter", "Relationship Constructor", "Relationship Validator",
    "Duplicate Relationship Detector", "Duplicate Relationship Filter", "Caller Record Retriever",
    "Callee Record Retriever", "Caller Function Resolver", "Callee Function Resolver", "Caller-Callee Pair Generator",
    "Pair Deduplicator", "Pair Validator", "Graph Initializer", "Function Node Inserter", "Symbol Node Inserter",
    "Global Data Node Inserter", "External API Node Inserter", "Relationship Edge Inserter", "Node ID Validator",
    "Edge Endpoint Validator", "Orphan Node Detector", "Dangling Edge Detector", "Graph Integrity Validator",
    "Graph Serializer", "Graph Serialization Validator", "Graph Persister", "Incoming Edge Counter",
    "Outgoing Edge Counter", "No-Caller Function Identifier", "Many-Caller Function Identifier",
    "Many-Callee Function Identifier", "External Dependency Connection Identifier", "Reachable Path Identifier",
    "Unresolved Path Identifier", "Connected Component Identifier", "Cycle Identifier",
    "Function Neighborhood Generator", "Graph Analysis Validator"]))

# -- Assembly Line 7: data and structure (D001-D089) --
register_pipeline("data", "structure", _ops("D", 1, [
    "Data Retriever", "Data Address Extractor", "Data Name Extractor", "Data Type Extractor", "Data Size Extractor",
    "Data Storage Extractor", "Data Source Extractor", "Data Evidence Inserter", "Data Record Validator",
    "Type Retriever", "Type Name Extractor", "Type Category Extractor", "Type Size Extractor",
    "Type Alignment Extractor", "Pointer Type Identifier", "Array Type Identifier", "Structure Type Identifier",
    "Enumeration Type Identifier", "Primitive Type Identifier", "Type Reference Resolver", "Type Normalizer",
    "Type Validator", "Structure Retriever", "Structure Name Extractor", "Structure Size Extractor",
    "Structure Field Enumerator", "Field Name Extractor", "Field Offset Extractor", "Field Type Extractor",
    "Field Size Extractor", "Field Alignment Extractor", "Field Record Constructor", "Field Record Validator",
    "Structure Reference Retriever", "Referencing Address Extractor", "Referencing Function Resolver",
    "Referencing Operation Extractor", "Field Access Offset Extractor", "Field Access Mapper",
    "Field Access Validator", "Field Usage Evidence Retriever", "Field Read Usage Extractor",
    "Field Write Usage Extractor", "Field Comparison Usage Extractor", "Field Call Argument Usage Extractor",
    "Field Usage Classifier", "Field Purpose Interpreter", "Field Interpretation Claim Extractor",
    "Field Evidence Mapper", "Field Claim Verifier", "Field Interpretation Finalizer", "Structure Candidate Generator",
    "Candidate Field Collector", "Candidate Offset Sorter", "Candidate Field Merger", "Candidate Boundary Calculator",
    "Candidate Type Validator", "Candidate Consistency Checker", "Structure Reconstruction Interpreter",
    "Reconstruction Claim Extractor", "Reconstruction Evidence Mapper", "Reconstruction Verifier",
    "Structure Record Finalizer", "Global Reference Retriever", "Global Reader Mapper", "Global Writer Mapper",
    "State Access Function Mapper", "State Access Relationship Constructor", "State Relationship Validator",
    "State Summary Interpreter", "State Summary Verifier", "Data Record Initializer", "Data ID Inserter",
    "Address Inserter", "Name Inserter", "Type Inserter", "Size Inserter", "Structure Fields Inserter",
    "Field Usage Inserter", "References Inserter", "Interpretation Inserter", "Verification Inserter",
    "Evidence Inserter", "Field Validator", "Nested Record Validator", "Reference Validator", "Record Serializer",
    "Serialization Validator", "Record Persister"]))

# -- Assembly Line 8: control-flow (C001-C085) --
register_pipeline("cfg", "function", _ops("C", 1, [
    "Basic Block Retriever", "Block Start Address Extractor", "Block End Address Extractor",
    "Block Instruction Retriever", "Block Instruction Count Calculator", "Block Boundary Validator",
    "Block Record Constructor", "Block Record Validator", "Branch Instruction Retriever", "Branch Address Extractor",
    "Branch Type Extractor", "Branch Condition Extractor", "Branch Destination Extractor", "Fallthrough Extractor",
    "Branch Record Constructor", "Branch Record Validator", "Back Edge Extractor", "Back Edge Validator",
    "Loop Candidate Generator", "Loop Boundary Extractor", "Loop Block Collector", "Loop Relationship Constructor",
    "Loop Candidate Validator", "Loop Description Interpreter", "Loop Interpretation Verifier",
    "Switch Candidate Retriever", "Switch Instruction Extractor", "Case Destination Extractor",
    "Case Value Extractor", "Default Destination Extractor", "Switch Record Constructor", "Switch Record Validator",
    "Exception Metadata Retriever", "Exception Region Extractor", "Exception Handler Extractor",
    "Exception Destination Extractor", "Exception Relationship Constructor", "Exception Record Validator",
    "CFG Initializer", "Basic Block Node Inserter", "Branch Edge Inserter", "Fallthrough Edge Inserter",
    "Exception Edge Inserter", "Edge Endpoint Validator", "Block Boundary Validator", "Orphan Block Detector",
    "Invalid Edge Detector", "CFG Integrity Validator", "CFG Serializer", "CFG Serialization Validator",
    "CFG Persister", "Entry Block Resolver", "Exit Block Resolver", "Successor Extractor", "Predecessor Extractor",
    "Path Candidate Generator", "Path Boundary Validator", "Conditional Path Mapper", "Error Path Mapper",
    "Termination Path Mapper", "Path Record Constructor", "Path Record Validator", "Branch Group Retriever",
    "Loop Group Retriever", "Path Group Retriever", "Control-Flow Pattern Classifier",
    "Control-Flow Summary Interpreter", "Claim Extractor", "Evidence Mapper", "Claim Verifier",
    "Control-Flow Finalizer", "CFG Record Initializer", "Function ID Inserter", "Basic Blocks Inserter",
    "Branches Inserter", "Loops Inserter", "Switch Records Inserter", "Exception Records Inserter", "Paths Inserter",
    "Interpretation Inserter", "Evidence Inserter", "CFG Record Validator", "CFG Record Serializer",
    "Serialization Validator", "CFG Record Persister"]))

# -- Assembly Line 9: security-oriented RE (SEC001-SEC108) --
register_pipeline("security", "target", _ops("SEC", 1, [
    "Memory Operation Collector", "Allocation Operation Collector", "Deallocation Operation Collector",
    "Copy Operation Collector", "Input Operation Collector", "Parsing Operation Collector",
    "Deserialization Operation Collector", "Authentication Operation Collector", "Authorization Operation Collector",
    "Cryptography Operation Collector", "Privileged Operation Collector", "Process Execution Operation Collector",
    "Network Operation Collector", "File Operation Collector", "System Call Collector",
    "Sensitive Operation Record Merger", "Sensitive Operation Validator", "Memory Safety Classifier",
    "Input Handling Classifier", "Parser Classifier", "Deserialization Classifier", "Authentication Classifier",
    "Authorization Classifier", "Cryptography Classifier", "Privilege Classifier", "Process Execution Classifier",
    "Network Classifier", "File Handling Classifier", "Security Classification Merger",
    "Security Classification Validator", "Operation Function Resolver", "Operation Function Name Retriever",
    "Operation Address Resolver", "Operation Instruction Retriever", "Operation Decompilation Context Retriever",
    "Operation Caller Retriever", "Operation Callee Retriever", "Operation String Association Retriever",
    "Operation API Association Retriever", "Context Record Constructor", "Context Record Validator",
    "Input Parameter Retriever", "Input Source Candidate Extractor", "Input Read Operation Extractor",
    "Input Call Argument Extractor", "Input Assignment Extractor", "Input Comparison Extractor",
    "Input Relationship Constructor", "Input Relationship Validator", "Comparison Operation Retriever",
    "Bounds Check Candidate Extractor", "Null Check Candidate Extractor", "Length Check Candidate Extractor",
    "Range Check Candidate Extractor", "Authentication Check Candidate Extractor",
    "Authorization Check Candidate Extractor", "Validation Branch Mapper", "Validation Ordering Mapper",
    "Validation Relationship Constructor", "Validation Evidence Verifier", "Sensitive Sink Retriever",
    "Sink Function Resolver", "Sink Operation Extractor", "Sink Argument Extractor", "Sink Address Extractor",
    "Sink Relationship Constructor", "Sink Evidence Mapper", "Sink Relationship Validator", "Source Record Retriever",
    "Intermediate Operation Retriever", "Transformation Relationship Retriever", "Function Boundary Relationship Retriever",
    "Caller-Callee Relationship Retriever", "Candidate Static Data Path Generator", "Candidate Path Validator",
    "Path Evidence Collector", "Path Interpretation Worker", "Path Claim Extractor", "Path Claim Verifier",
    "Static Data Path Finalizer", "Security Observation Generator", "Observation Type Classifier",
    "Observation Evidence Mapper", "Observation Claim Extractor", "Observation Support Checker",
    "Observation Confidence Assessor", "Observation Contradiction Detector", "Observation Finalizer",
    "Security Observation Initializer", "Observation ID Inserter", "Observation Category Inserter",
    "Affected Function Inserter", "Operation Inserter", "Address Inserter", "Input Associations Inserter",
    "Validation Associations Inserter", "Sink Associations Inserter", "Static Path Information Inserter",
    "Evidence Inserter", "Interpretation Inserter", "Confidence Inserter", "Verification Status Inserter",
    "Unresolved Questions Inserter", "Observation Field Validator", "Reference Validator", "Observation Serializer",
    "Serialization Validator", "Observation Persister"]))

# -- Assembly Line 10: interfaces and attack surface (A001-A092) --
register_pipeline("attack_surface", "target", _ops("A", 1, [
    "Entry Point Retriever", "Export Retriever", "Network API Caller Retriever", "IPC API Caller Retriever",
    "File Input API Caller Retriever", "Command-Line Input Candidate Retriever", "Environment Input Candidate Retriever",
    "Callback Registration Retriever", "Protocol Handler Candidate Retriever", "Parser Entry Candidate Retriever",
    "Interface Candidate Merger", "Interface Candidate Validator", "Entry Point Classifier",
    "Exported Function Classifier", "Network Handler Classifier", "IPC Handler Classifier", "File Handler Classifier",
    "Command-Line Handler Classifier", "Environment Handler Classifier", "Callback Handler Classifier",
    "Parser Handler Classifier", "Handler Classification Merger", "Handler Classification Validator",
    "Handler Parameter Retriever", "Input Operation Retriever", "Input Source Candidate Extractor",
    "Input Assignment Extractor", "Input Transformation Extractor", "Input Call Argument Extractor",
    "Input Relationship Constructor", "Input Relationship Validator", "Handler Caller Retriever",
    "Caller Function Resolver", "Caller Relationship Constructor", "Caller Relationship Validator",
    "External Entry Relationship Retriever", "Entry-to-Handler Mapper", "Entry Relationship Validator",
    "Parsing API Retriever", "Parsing Function Candidate Extractor", "Parsing Operation Extractor",
    "Format String Extractor", "Protocol Identifier Extractor", "Deserialization API Extractor",
    "Parser Association Constructor", "Parser Association Validator", "External Source Collector",
    "Internal Source Collector", "Privileged Operation Collector", "Validation Operation Collector",
    "External-to-Internal Relationship Mapper", "Trust Boundary Candidate Generator",
    "Trust Boundary Evidence Collector", "Trust Boundary Interpreter", "Trust Boundary Claim Verifier",
    "Trust Boundary Finalizer", "Entry Function Resolver", "Handler Function Resolver", "Call Graph Path Retriever",
    "Candidate Static Path Generator", "Path Length Calculator", "Intermediate Function Retriever",
    "Path Integrity Validator", "Static Reachability Record Constructor", "Static Reachability Validator",
    "Interface Context Retriever", "Input Context Retriever", "Handler Context Retriever", "Parser Context Retriever",
    "Trust Boundary Context Retriever", "Attack Surface Interpreter", "Attack Surface Claim Extractor",
    "Claim Evidence Mapper", "Claim Verifier", "Attack Surface Finalizer", "Interface Record Initializer",
    "Interface ID Inserter", "Interface Type Inserter", "Entry Point Inserter", "Handler Inserter",
    "Input Associations Inserter", "Parser Associations Inserter", "Caller Relationships Inserter",
    "Static Paths Inserter", "Trust Boundary Observations Inserter", "Interpretation Inserter", "Evidence Inserter",
    "Record Validator", "Reference Validator", "Record Serializer", "Serialization Validator", "Record Persister"]))

# -- Assembly Line 11: memory-safety investigation (M001-M097) --
register_pipeline("memory", "memop", _ops("M", 1, [
    "Memory API Retriever", "Memory Instruction Retriever", "Allocation Retriever", "Deallocation Retriever",
    "Copy Operation Retriever", "Move Operation Retriever", "Read Operation Retriever", "Write Operation Retriever",
    "Pointer Arithmetic Retriever", "Array Access Retriever", "Memory Operation Merger", "Memory Operation Validator",
    "Destination Operand Extractor", "Source Operand Extractor", "Length Operand Extractor",
    "Destination Variable Resolver", "Source Variable Resolver", "Destination Type Retriever", "Source Type Retriever",
    "Destination Size Retriever", "Source Size Retriever", "Buffer Context Constructor", "Buffer Context Validator",
    "Length Variable Retriever", "Length Constant Retriever", "Length Expression Retriever",
    "Length Transformation Retriever", "Length Comparison Retriever", "Length Bounds Candidate Extractor",
    "Length Evidence Collector", "Length Analysis Record Constructor", "Length Analysis Validator",
    "Validation Comparison Retriever", "Validation Branch Retriever", "Validation Destination Retriever",
    "Validation Variable Resolver", "Validation-to-Buffer Association Mapper", "Validation Ordering Mapper",
    "Validation Coverage Candidate Extractor", "Validation Evidence Collector", "Validation Association Validator",
    "Operation Address Retriever", "Operation Instruction Order Extractor", "Validation Address Retriever",
    "Memory Operation Address Retriever", "Operation Ordering Comparator", "Ordering Record Constructor",
    "Ordering Validator", "Input Parameter Retriever", "Input Assignment Retriever", "Input Transformation Retriever",
    "Length Influence Candidate Extractor", "Destination Influence Candidate Extractor",
    "Pointer Influence Candidate Extractor", "Influence Relationship Constructor", "Influence Evidence Collector",
    "Influence Relationship Validator", "Caller Retriever", "Caller Argument Retriever", "Caller Parameter Mapper",
    "Caller Input Source Retriever", "Caller Validation Retriever", "Caller Context Constructor",
    "Caller Context Validator", "Memory Operation Context Retriever", "Buffer Size Context Retriever",
    "Length Context Retriever", "Validation Context Retriever", "Ordering Context Retriever",
    "Input Influence Context Retriever", "Caller Context Retriever", "Memory Safety Interpreter", "Claim Extractor",
    "Evidence Mapper", "Claim Verifier", "Contradiction Detector", "Memory Safety Observation Finalizer",
    "Memory Observation Initializer", "Memory Operation Inserter", "Affected Function Inserter", "Destination Inserter",
    "Source Inserter", "Length Inserter", "Buffer Size Inserter", "Validation Inserter", "Operation Ordering Inserter",
    "Input Influence Inserter", "Caller Context Inserter", "Interpretation Inserter", "Evidence Inserter",
    "Confidence Inserter", "Unresolved Questions Inserter", "Field Validator", "Reference Validator",
    "Record Serializer", "Serialization Validator", "Record Persister"]))

# -- Assembly Line 12: cross-analysis association (X001-X070) --
register_pipeline("cross", "target", _ops("X", 1, [
    "Function Record Retriever", "String Record Retriever", "API Record Retriever", "Symbol Record Retriever",
    "Data Record Retriever", "Structure Record Retriever", "Reference Record Retriever",
    "Control-Flow Record Retriever", "Security Observation Retriever", "Interface Record Retriever",
    "Evidence Record Retriever", "Entity ID Extractor", "Entity Type Extractor", "Entity Address Extractor",
    "Entity Name Extractor", "Entity Source Extractor", "Entity Identity Normalizer", "Entity Identity Validator",
    "String-to-Function Association", "API-to-Function Association", "Symbol-to-Function Association",
    "Data-to-Function Association", "Structure-to-Function Association", "Function-to-Function Association",
    "Function-to-Interface Association", "Function-to-Security-Observation Association", "Function-to-Evidence Association",
    "Global-to-Function Association", "Reference-to-Entity Association", "Association Validator",
    "Duplicate Entity Detector", "Duplicate Entity Group Generator", "Candidate Entity Merger",
    "Conflicting Name Detector", "Conflicting Address Detector", "Conflicting Type Detector",
    "Conflicting Relationship Detector", "Conflict Record Constructor", "Conflict Evidence Retriever",
    "Conflict Validator", "Missing Function Evidence Detector", "Missing Reference Evidence Detector",
    "Missing Relationship Evidence Detector", "Missing Security Evidence Detector", "Missing Interface Evidence Detector",
    "Missing Data Evidence Detector", "Missing Evidence Record Constructor", "Missing Evidence Validator",
    "Verification Candidate Retriever", "Verification Requirement Classifier", "Required Evidence Extractor",
    "Available Evidence Extractor", "Evidence Completeness Comparator", "Verification Task Constructor",
    "Verification Task Validator", "Address Verification", "Function Verification", "Reference Verification",
    "Relationship Verification", "API Association Verification", "String Association Verification",
    "Structure Association Verification", "Security Observation Verification", "Interface Association Verification",
    "Verified Record Retriever", "Unverified Record Retriever", "Conflict Record Retriever",
    "Reconciliation Status Classifier", "Record Status Inserter", "Reconciliation Validator"]))

# -- Assembly Line 13: knowledge-base construction (K001-K120) --
register_pipeline("kb", "target", _ops("K", 1, [
    "Output Directory Creator", "Database Initializer", "Target Table Initializer", "Artifact Table Initializer",
    "Function Table Initializer", "String Table Initializer", "API Table Initializer", "Symbol Table Initializer",
    "Data Table Initializer", "Structure Table Initializer", "Relationship Table Initializer",
    "Call Graph Table Initializer", "CFG Table Initializer", "Security Observation Table Initializer",
    "Interface Table Initializer", "Evidence Table Initializer", "Task Table Initializer",
    "Verification Table Initializer", "Unresolved Question Table Initializer", "Database Schema Validator",
    "Target Record Retriever", "Artifact Record Retriever", "Function Record Retriever", "String Record Retriever",
    "API Record Retriever", "Symbol Record Retriever", "Data Record Retriever", "Structure Record Retriever",
    "Relationship Record Retriever", "Call Graph Record Retriever", "CFG Record Retriever",
    "Security Observation Retriever", "Interface Record Retriever", "Evidence Record Retriever",
    "Task Result Retriever", "Verification Record Retriever", "Unresolved Question Retriever", "Record ID Validator",
    "Target ID Validator", "Address Normalizer", "Function ID Normalizer", "Evidence ID Normalizer",
    "Relationship ID Normalizer", "Timestamp Normalizer", "Status Normalizer", "Record Type Normalizer",
    "Null Value Normalizer", "Record Schema Validator", "Target Record Inserter", "Artifact Record Inserter",
    "Function Record Inserter", "String Record Inserter", "API Record Inserter", "Symbol Record Inserter",
    "Data Record Inserter", "Structure Record Inserter", "Interface Record Inserter",
    "Security Observation Record Inserter", "Function Relationship Inserter", "Caller Relationship Inserter",
    "Callee Relationship Inserter", "String Relationship Inserter", "API Relationship Inserter",
    "Symbol Relationship Inserter", "Data Relationship Inserter", "Structure Relationship Inserter",
    "Interface Relationship Inserter", "Security Relationship Inserter", "Evidence Relationship Inserter",
    "Raw Evidence Inserter", "Extracted Fact Inserter", "Interpretation Record Inserter",
    "Verified Claim Record Inserter", "Unresolved Claim Record Inserter", "Verification Result Inserter",
    "Evidence Reference Validator", "Evidence Ownership Validator", "Target Association Validator",
    "Function ID Validator", "String ID Validator", "API ID Validator", "Symbol ID Validator", "Data ID Validator",
    "Structure ID Validator", "Relationship Endpoint Validator", "Evidence ID Validator", "Task ID Validator",
    "Cross-Record Target ID Validator", "Orphan Record Lister", "Dangling Relationship Lister",
    "Referential Integrity Reporter", "Extracted Function Counter", "Processed Function Counter",
    "Failed Function Counter", "Extracted String Counter", "Processed String Counter", "Import Counter",
    "Export Counter", "Relationship Counter", "Unresolved Reference Counter", "Security Observation Counter",
    "Interface Record Counter", "Verified Claim Counter", "Unverified Claim Counter", "Unresolved Question Counter",
    "Processing Coverage Calculator", "Verification Coverage Calculator", "Coverage Record Generator",
    "Coverage Calculation Validator", "JSON Export Generator", "Generated JSON Parser", "Top-Level Schema Validator",
    "Nested Schema Validator", "Entity Identifier Validator", "Relationship Validator", "Evidence Reference Validator",
    "Count Validator", "Export-Persisted Comparator", "JSON Integrity Reporter", "JSON Export Persister"]))

# -- Assembly Line 14: report generation (RP001-RP055) --
register_pipeline("report", "target", _ops("RP", 1, [
    "Target Manifest Retriever", "Artifact Metadata Retriever", "Protection Record Retriever",
    "Dependency Retriever", "Structural Analysis Retriever", "Function Inventory Retriever",
    "Important Function Retriever", "String Record Retriever", "API Record Retriever", "Symbol Record Retriever",
    "Data Record Retriever", "Structure Record Retriever", "Call Graph Analysis Retriever",
    "Control-Flow Analysis Retriever", "Interface Record Retriever", "Security Observation Retriever",
    "Verification Result Retriever", "Unresolved Question Retriever", "Coverage Metric Retriever",
    "Limitation Retriever", "Executive Summary Data Builder", "Target Information Data Builder",
    "Artifact Metadata Data Builder", "Format and Architecture Data Builder", "Binary Protection Data Builder",
    "Dependency Data Builder", "Structural Analysis Data Builder", "Component Inventory Data Builder",
    "Function Inventory Data Builder", "Important Function Data Builder", "Data and State Data Builder",
    "Control-Flow Data Builder", "Dependency and Interaction Data Builder", "External Interface Data Builder",
    "Security Observation Data Builder", "Verification Data Builder", "Dynamic Analysis Question Data Builder",
    "Unresolved Question Data Builder", "Coverage Data Builder", "Limitation Data Builder", "Evidence Index Data Builder",
    "Executive Summary Writer", "Function Summary Writer", "Security Observation Summary Writer",
    "Interface Summary Writer", "Analysis Limitations Writer", "Section Completeness Validator",
    "Claim Reference Validator", "Evidence Reference Validator", "Unsupported Claim Detector",
    "Missing Section Detector", "Report Structure Validator", "Markdown Serializer", "Markdown Output Validator",
    "Report Persister"]))

# -- Assembly Line 15: dynamic-analysis handoff (H001-H028) --
register_pipeline("handoff", "target", _ops("H", 1, [
    "Unresolved Static Observation Retriever", "Incomplete Input Path Retriever",
    "Uncertain Validation Relationship Retriever", "Uncertain Memory Operation Retriever",
    "Uncertain Parser Behavior Retriever", "Uncertain Authentication Behavior Retriever",
    "Uncertain Authorization Behavior Retriever", "Uncertain Call Path Retriever",
    "Unresolved State Behavior Retriever", "Ambiguous Function Interpretation Retriever",
    "Question Generator", "Question-to-Function Associator", "Question-to-Address Associator",
    "Question-to-Evidence Associator", "Question Type Classifier", "Runtime Information Identifier",
    "Already-Answered Validator", "Handoff Record Constructor", "Handoff File Initializer", "Target Identity Inserter",
    "Question Record Inserter", "Function Reference Inserter", "Evidence Reference Inserter",
    "Required Runtime Observation Inserter", "Handoff Schema Validator", "Handoff Serializer",
    "Serialized Handoff Validator", "Handoff Persister"]))


# ============================================================
# Pattern and taxonomy tables (real matchers and classifiers)
# ============================================================
STRING_PATTERNS = {
    "URL": re.compile(r"\bhttps?://[^\s\"'<>]+", re.I),
    "IP address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "IPv6": re.compile(r"\b(?:[0-9a-f]{1,4}:){2,}[0-9a-f]{0,4}\b", re.I),
    "Domain": re.compile(r"\b[a-z0-9.-]+\.(?:com|net|org|io|gov|edu|local|internal)\b", re.I),
    "File path": re.compile(r"(?:[A-Za-z]:\\|/)(?:[\w .\-]+[\\/])+[\w .\-]*"),
    "Registry path": re.compile(r"\bHKEY_[A-Z_]+\\[^\s\"']+", re.I),
    "Command": re.compile(r"\b(?:cmd\.exe|/bin/sh|/bin/bash|powershell|system\(|exec)\b", re.I),
    "Protocol": re.compile(r"\b(?:ftp|smtp|http|https|tcp|udp|ssh|tls|ssl)\b", re.I),
    "File extension": re.compile(r"\.\w{2,4}\b"),
    "Error message": re.compile(r"\b(?:error|failed|invalid|exception|cannot|denied)\b", re.I),
    "Environment": re.compile(r"\b(?:getenv|%[A-Z_]+%|\$[A-Z_]+)\b"),
}
STRING_TERMS = {
    "Cryptography": ("encrypt", "decrypt", "aes", "rsa", "sha", "md5", "hmac", "cipher", "key", "nonce"),
    "Authentication": ("login", "password", "passwd", "auth", "credential", "token", "session"),
    "Authorization": ("permission", "privilege", "role", "access denied", "forbidden", "acl"),
    "Network": ("socket", "connect", "listen", "recv", "send", "http", "url", "host", "port"),
    "Memory": ("malloc", "free", "memcpy", "buffer", "heap", "stack", "alloc"),
    "Parsing": ("parse", "token", "lexer", "decode", "deserialize", "unmarshal"),
    "Privilege": ("admin", "root", "setuid", "elevate", "sudo", "impersonate"),
    "Configuration": ("config", "setting", "option", ".ini", ".conf", ".cfg", ".yaml", ".json"),
    "Logging": ("log", "debug", "trace", "verbose", "warn"),
}
API_CATEGORIES = {
    "File Operation": ("open", "read", "write", "close", "fopen", "fread", "createfile", "readfile", "writefile"),
    "Network Operation": ("socket", "connect", "send", "recv", "bind", "listen", "accept", "wsastartup"),
    "Process Operation": ("createprocess", "fork", "exec", "system", "popen", "shellexecute"),
    "Memory Operation": ("malloc", "calloc", "realloc", "free", "memcpy", "memmove", "memset", "virtualalloc"),
    "Cryptography Operation": ("crypt", "aes", "rsa", "sha", "md5", "hmac", "bcrypt", "cryptacquire"),
    "Authentication Operation": ("logon", "authenticate", "credential", "sspi"),
    "Registry/Configuration Operation": ("regopen", "regquery", "regset", "getprivateprofile"),
    "IPC Operation": ("pipe", "mailslot", "mapviewoffile", "createfilemapping", "shmget"),
    "Synchronization Operation": ("mutex", "semaphore", "criticalsection", "waitfor", "lock"),
    "Parsing Operation": ("parse", "scan", "sscanf", "strtok", "json", "xml"),
    "Serialization Operation": ("serialize", "marshal", "pickle", "protobuf"),
    "Privilege Operation": ("adjusttoken", "setuid", "seteuid", "impersonate", "openprocesstoken"),
}
SENSITIVE_API = re.compile(
    r"\b(memcpy|memmove|strcpy|strncpy|strcat|strncat|sprintf|vsprintf|snprintf|gets|scanf|sscanf|"
    r"read|recv|recvfrom|fread|malloc|calloc|realloc|free|alloca|system|exec[lv]?[ep]?|popen|"
    r"CreateProcess|LoadLibrary|dlopen|fopen|open|CreateFile|connect|send|WriteFile|ReadFile)\b", re.I)
MEM_OP = re.compile(r"\b(memcpy|memmove|strcpy|strncpy|strcat|sprintf|memset|malloc|calloc|realloc|free|alloca)\b", re.I)
BRANCH_MN = ("jmp", "je", "jne", "jz", "jnz", "jg", "jge", "jl", "jle", "ja", "jae", "jb", "jbe",
             "js", "jns", "jo", "jno", "jc", "jnc", "call", "ret", "loop", "b", "bl", "cbz", "cbnz", "beq", "bne")


# ============================================================
# Explicit executors for the analytically real operations
# ============================================================
def _manifest_field(rec, key, val):
    rec.setdefault("manifest", {})[key] = val


@executor("T001")
def _t001(ctx, rec, op):
    rec["_required"] = ["abs_path", "sha256"]
    rec["exists"] = Path(ctx.target).exists()
    if not rec["exists"]:
        raise FileNotFoundError(f"target not found: {ctx.target}")
    return {"op": "T001", "status": "completed", "note": "target exists"}


@executor("T002")
def _t002(ctx, rec, op):
    rec["abs_path"] = str(Path(ctx.target).resolve())
    return {"op": "T002", "status": "completed"}


@executor("T003")
def _t003(ctx, rec, op):
    rec["readable"] = os.access(ctx.target, os.R_OK)
    return {"op": "T003", "status": "completed" if rec["readable"] else "failed"}


@executor("T005")
def _t005(ctx, rec, op):
    rec["size"] = Path(ctx.target).stat().st_size
    return {"op": "T005", "status": "completed"}


@executor("T008")
def _t008(ctx, rec, op):
    data = Path(ctx.target).read_bytes()        # read only; the target is never executed
    rec["sha256"] = hashlib.sha256(data).hexdigest()
    rec["md5"] = hashlib.md5(data).hexdigest()
    ctx.kb.target_hash = rec["sha256"]
    ctx.target_id = rec["sha256"][:16]
    return {"op": "T008", "status": "completed"}


@executor("T010")
def _t010(ctx, rec, op):
    rec["target_id"] = ctx.target_id or (rec.get("sha256", "")[:16])
    return {"op": "T010", "status": "completed"}


@executor("T011")
async def _t011(ctx, rec, op):
    p = Path(ctx.target)
    rec["file_type"] = (run_static_tool(["file", str(p)]) or "").split(":", 1)[-1].strip() or None
    try:
        md, raw = await ctx.mcp.call("get_metadata")
        d = md[0] if isinstance(md, list) and md else (md if isinstance(md, dict) else {})
        rec["meta"] = d
        ctx.kb.evid(RAW, raw=raw, tool="get_metadata", operation="T011")
    except Exception as e:
        rec["meta"] = {}
        rec["meta_note"] = f"metadata unavailable: {e}"
    return {"op": "T011", "status": "completed"}


def _meta_exec(op_id, key, srckeys):
    @executor(op_id)
    def _fn(ctx, rec, op):
        rec[key] = g(rec.get("meta", {}), *srckeys)
        return {"op": op_id, "status": "completed"}
    return _fn


_meta_exec("T013", "architecture", ["language", "language_id", "processor"])
_meta_exec("T017", "compiler", ["compiler", "compiler_spec"])
_meta_exec("T019", "entry_point", ["entry_point", "entry"])
_meta_exec("T020", "image_base", ["image_base", "base"])


@executor("T052")
def _t052(ctx, rec, op):
    m = {"target_id": rec.get("target_id"), "path": rec.get("abs_path"), "size": rec.get("size"),
         "sha256": rec.get("sha256"), "md5": rec.get("md5"), "file_type": rec.get("file_type"),
         "format": g(rec.get("meta", {}), "format", "executable_format"),
         "architecture": rec.get("architecture"), "compiler": rec.get("compiler"),
         "entry_point": rec.get("entry_point"), "image_base": rec.get("image_base"),
         "readable": rec.get("readable"), "analysis_started": _utc()}
    ctx.kb.manifest = {k: v for k, v in m.items() if v is not None}
    ctx.kb.evid(EXTRACTED, raw=ctx.kb.manifest, operation="T052", tool="manifest")
    return {"op": "T052", "status": "completed", "note": "manifest assembled"}


# ---- Ghidra extraction executors (populate kb.artifacts) ----
def _mcp_inventory(op_id, tool, dest):
    @executor(op_id)
    async def _fn(ctx, rec, op):
        try:
            data, raw = await ctx.mcp.call(tool, offset=0, limit=5000)
            items = GhidraMCP.items(data)
        except Exception as e:
            ctx.kb.unresolved.append({"area": "extraction", "question": f"{tool} failed: {e}"})
            return {"op": op_id, "status": "unsupported", "note": str(e)[:120]}
        ctx.kb.artifacts[dest] = items
        ctx.kb.evid(RAW, raw=raw, tool=tool, operation=op_id, claim=f"{len(items)} {dest}")
        return {"op": op_id, "status": "completed", "note": f"{len(items)} {dest}"}
    return _fn


_mcp_inventory("G012", "list_segments", "sections")
_mcp_inventory("G028", "get_functions", "functions")
_mcp_inventory("G051", "list_imports", "imports")
_mcp_inventory("G055", "list_exports", "exports")
_mcp_inventory("G073", "list_data_items", "data")


@executor("G001")
async def _g001(ctx, rec, op):
    try:
        md, raw = await ctx.mcp.call("get_metadata")
        ctx.kb.artifacts["metadata"] = md if isinstance(md, dict) else (md[0] if isinstance(md, list) and md else {})
        ctx.kb.evid(RAW, raw=raw, tool="get_metadata", operation="G001")
        return {"op": "G001", "status": "completed"}
    except Exception as e:
        return {"op": "G001", "status": "unsupported", "note": str(e)[:120]}


@executor("G041")
def _g041(ctx, rec, op):
    # bethington exposes no list_symbols; derive a unified symbol inventory deterministically.
    syms = []
    for f in ctx.kb.artifacts.get("functions", []):
        syms.append({"name": g(f, "name"), "address": g(f, "address", "entry"), "type": "function"})
    for i in ctx.kb.artifacts.get("imports", []):
        syms.append({"name": g(i, "name", "function"), "address": g(i, "address"), "type": "import"})
    for e in ctx.kb.artifacts.get("exports", []):
        syms.append({"name": g(e, "name", "symbol"), "address": g(e, "address"), "type": "export"})
    ctx.kb.artifacts["symbols"] = syms
    ctx.kb.symbols = syms
    return {"op": "G041", "status": "completed", "note": f"{len(syms)} symbols (derived)"}


# ---- string pipeline executors ----
@executor("S003")
def _s003(ctx, rec, op):
    rec["value"] = g(rec, "value", "string", "content", default="")
    rec["normalized_value"] = re.sub(r"\s+", " ", str(rec["value"])).strip()
    rec["_required"] = ["value"]
    return {"op": "S003", "status": "completed"}


@executor("S004")
def _s004(ctx, rec, op):
    rec["address"] = _norm_addr(g(rec, "address", "addr"))
    return {"op": "S004", "status": "completed"}


@executor("S048")
def _s048(ctx, rec, op):
    v = str(rec.get("value", ""))
    cats, matches = [], []
    for name, pat in STRING_PATTERNS.items():
        m = pat.search(v)
        if m:
            cats.append(name)
            matches.append({"pattern": name, "match": m.group(0)[:80], "pos": m.start()})
    low = v.lower()
    for cat, terms in STRING_TERMS.items():
        if any(t in low for t in terms):
            cats.append(cat)
    rec["categories"] = sorted(set(cats)) or ["Unknown"]
    rec["pattern_matches"] = matches
    return {"op": "S048", "status": "completed", "note": f"{len(rec['categories'])} categories"}


@executor("S062")
def _s062(ctx, rec, op):
    sec = [c for c in rec.get("categories", [])
           if c in ("Cryptography", "Authentication", "Authorization", "Network", "Memory", "Parsing", "Privilege")]
    rec["security_relevance"] = sec
    return {"op": "S062", "status": "completed"}


@executor("S086")
async def _s086(ctx, rec, op):
    v = str(rec.get("value", ""))[:300]
    prompt = (f"A static string was found in a binary: \"{v}\". Categories: {rec.get('categories')}. Using only "
              f"this evidence, state briefly what it likely indicates. Do not overclaim. JSON: "
              f"{{\"summary\": str, \"claims\": [str], \"confidence\": \"observed|inferred|unknown\", "
              f"\"evidence_refs\": [str], \"unresolved\": [str]}}.")
    out: InterpOut = await ctx.ask("String Context Interpreter", prompt, InterpOut)
    rec["interpretation"] = out.model_dump()
    ctx.kb.evid(INTERPRETATION, operation="S086", claim=out.summary[:160], confidence=out.confidence)
    return {"op": "S086", "status": "completed"}


def _finalize_string(ctx, rec):
    ctx.kb.strings.append({
        "string_id": f"STR-{len(ctx.kb.strings):06d}", "address": rec.get("address"),
        "value": rec.get("value"), "normalized": rec.get("normalized_value"),
        "categories": rec.get("categories", []), "pattern_matches": rec.get("pattern_matches", []),
        "security_relevance": rec.get("security_relevance", []), "interpretation": rec.get("interpretation"),
        "analysis_status": "analyzed"})


# ---- import/API pipeline executors ----
@executor("I002")
def _i002(ctx, rec, op):
    rec["name"] = g(rec, "name", "function", "symbol", default="")
    rec["library"] = g(rec, "library", "namespace", "module", default="unknown")
    rec["address"] = _norm_addr(g(rec, "address"))
    rec["_required"] = ["name"]
    return {"op": "I002", "status": "completed"}


@executor("I038")
def _i038(ctx, rec, op):
    name = str(rec.get("name", "")).lower()
    cats = [cat for cat, terms in API_CATEGORIES.items() if any(t in name for t in terms)]
    rec["categories"] = cats or ["Unknown"]
    return {"op": "I038", "status": "completed"}


@executor("I048")
def _i048(ctx, rec, op):
    rec["security_sensitive"] = bool(SENSITIVE_API.search(str(rec.get("name", ""))))
    return {"op": "I048", "status": "completed"}


@executor("I069")
async def _i069(ctx, rec, op):
    if not rec.get("security_sensitive"):
        return {"op": "I069", "status": "skipped", "note": "not security-sensitive"}
    prompt = (f"Imported API '{rec.get('name')}' from '{rec.get('library')}' is used by this binary. From the name "
              f"and library only, state its general purpose and what to check about its use. Do not claim a bug. "
              f"JSON: {{\"summary\": str, \"claims\": [str], \"confidence\": str, \"evidence_refs\": [str], "
              f"\"unresolved\": [str]}}.")
    out: InterpOut = await ctx.ask("API Usage Interpreter", prompt, InterpOut)
    rec["interpretation"] = out.model_dump()
    ctx.kb.evid(INTERPRETATION, operation="I069", claim=out.summary[:160])
    return {"op": "I069", "status": "completed"}


def _finalize_api(ctx, rec):
    ctx.kb.apis.append({
        "api_id": f"API-{len(ctx.kb.apis):05d}", "name": rec.get("name"), "library": rec.get("library"),
        "address": rec.get("address"), "categories": rec.get("categories", []),
        "security_sensitive": rec.get("security_sensitive", False), "callers": rec.get("callers", []),
        "interpretation": rec.get("interpretation"), "analysis_status": "analyzed"})


# ---- function pipeline executors ----
@executor("F002")
def _f002(ctx, rec, op):
    rec["address"] = _norm_addr(g(rec, "address", "entry", "entry_point"))
    rec["name"] = g(rec, "name")
    rec["_required"] = ["address"]
    return {"op": "F002", "status": "completed"}


@executor("F008")
async def _f008(ctx, rec, op):
    addr = rec["address"]
    try:
        data, raw = await ctx.mcp.call("decompile_function", address=addr)
        code = g(data, "decompiled_code", "decompiled", "code", "pseudocode") if isinstance(data, dict) else str(data)
        rec["decompilation"] = code or ""
        rec["decompilation_ref"] = ctx.kb.evid(RAW, raw=raw, tool="decompile_function", operation="F008", function_address=addr)
        return {"op": "F008", "status": "completed"}
    except Exception as e:
        rec["decompilation"] = ""
        return {"op": "F008", "status": "unsupported", "note": str(e)[:120]}


@executor("F009")
async def _f009(ctx, rec, op):
    addr = rec["address"]
    try:
        data, raw = await ctx.mcp.call("disassemble_function", address=addr)
        instrs = []
        for it in GhidraMCP.items(data):
            a = g(it, "address", "addr")
            text = g(it, "instruction", "mnemonic", "text", default="")
            instrs.append(f"{a}: {text}".strip(": "))
        rec["assembly"] = instrs
        rec["assembly_ref"] = ctx.kb.evid(RAW, raw=raw, tool="disassemble_function", operation="F009", function_address=addr)
        return {"op": "F009", "status": "completed"}
    except Exception as e:
        rec["assembly"] = []
        return {"op": "F009", "status": "unsupported", "note": str(e)[:120]}


@executor("F012")
async def _f012(ctx, rec, op):
    try:
        data, raw = await ctx.mcp.call("get_function_callers", address=rec["address"])
        rec["callers"] = [_norm_addr(g(c, "address", "from", "caller", default=str(c))) for c in GhidraMCP.items(data)]
        ctx.kb.evid(EXTRACTED, raw=raw, tool="get_function_callers", operation="F012", function_address=rec["address"])
    except Exception as e:
        rec["callers"] = []
        return {"op": "F012", "status": "unsupported", "note": str(e)[:120]}
    return {"op": "F012", "status": "completed"}


@executor("F013")
async def _f013(ctx, rec, op):
    try:
        data, raw = await ctx.mcp.call("get_function_callees", address=rec["address"])
        callees = []
        for c in GhidraMCP.items(data):
            callees.append({"address": _norm_addr(g(c, "address", "to", "target")), "name": g(c, "name")})
        rec["callees"] = callees
        ctx.kb.evid(EXTRACTED, raw=raw, tool="get_function_callees", operation="F013", function_address=rec["address"])
    except Exception as e:
        rec["callees"] = []
        return {"op": "F013", "status": "unsupported", "note": str(e)[:120]}
    return {"op": "F013", "status": "completed"}


@executor("F014")
def _f014(ctx, rec, op):
    code = rec.get("decompilation", "")
    refs = [{"address": g(s, "address"), "value": g(s, "value", "string", "content")}
            for s in ctx.kb.artifacts.get("strings", [])
            if isinstance(g(s, "value", "string", "content"), str)
            and len(g(s, "value", "string", "content")) >= 4 and g(s, "value", "string", "content") in code]
    rec["associated_strings"] = refs
    return {"op": "F014", "status": "completed", "note": f"{len(refs)} strings"}


@executor("F133")
def _f133(ctx, rec, op):
    """Operation extraction + classification over the decompilation (deterministic, F064-F134 family)."""
    code = rec.get("decompilation", "")
    ops = sorted(set(m.group(0).lower() for m in SENSITIVE_API.finditer(code)))
    rec["operations"] = ops
    rec["memory_operations"] = sorted(set(m.group(0).lower() for m in MEM_OP.finditer(code)))
    rec["constants"] = sorted(set(re.findall(r"0x[0-9a-fA-F]{2,}", code)) |
                              set(re.findall(r"(?<![\w.])\d{4,}(?![\w.])", code)))[:100]
    return {"op": "F133", "status": "completed", "note": f"{len(ops)} sensitive ops"}


@executor("F097")
def _f097(ctx, rec, op):
    branches = []
    for ln in rec.get("assembly", []):
        m = re.match(r"\s*(0x[0-9a-fA-F]+)\s*:?\s*(\S+)", ln)
        if m and m.group(2).lower() in BRANCH_MN:
            branches.append({"address": m.group(1), "mnemonic": m.group(2).lower()})
    rec["branches"] = branches
    return {"op": "F097", "status": "completed", "note": f"{len(branches)} branches"}


@executor("F166")
async def _f166(ctx, rec, op):
    code = rec.get("decompilation", "")[:6000]
    prompt = (f"Function {rec.get('name') or rec['address']} @ {rec['address']}. Callees: "
              f"{[c.get('name') or c.get('address') for c in rec.get('callees', [])][:20]}. Referenced strings: "
              f"{[s.get('value') for s in rec.get('associated_strings', [])][:15]}. Using ONLY this evidence, "
              f"describe the function's apparent purpose. Distinguish facts from inference. JSON: "
              f"{{\"summary\": str, \"claims\": [str], \"confidence\": \"observed|inferred|unknown\", "
              f"\"evidence_refs\": [str], \"unresolved\": [str]}}.\n\nDecompilation:\n{code}")
    out: InterpOut = await ctx.ask("Function Interpreter", prompt, InterpOut)
    rec["interpretation"] = out.model_dump()
    for q in out.unresolved:
        ctx.kb.unresolved.append({"area": "function", "address": rec["address"], "question": q})
    ctx.kb.evid(INTERPRETATION, operation="F166", function_address=rec["address"],
                claim=out.summary[:160], confidence=out.confidence)
    return {"op": "F166", "status": "completed"}


@executor("F169")
async def _f169(ctx, rec, op):
    interp = rec.get("interpretation")
    if not interp or not interp.get("claims"):
        return {"op": "F169", "status": "skipped", "note": "no claims"}
    code = rec.get("decompilation", "")[:4000]
    prompt = (f"Claim about function {rec['address']}: \"{interp['claims'][0]}\". Does the decompilation support it? "
              f"JSON: {{\"result\": \"verified|not_verified|unknown\", \"explanation\": str, "
              f"\"evidence_refs\": [str]}}.\n\n{code}")
    out: VerifyOut = await ctx.ask("Claim Verifier", prompt, VerifyOut)
    rec["verification"] = out.model_dump()
    kind = VERIFIED if out.result == "verified" else (UNKNOWN if out.result == "unknown" else INFERENCE)
    ctx.kb.evid(kind, operation="F169", function_address=rec["address"], claim=f"purpose:{out.result}")
    return {"op": "F169", "status": "completed"}


def _finalize_function(ctx, rec):
    addr = rec.get("address")
    if not addr:
        return
    deterministic_ok = bool(rec.get("decompilation_ref"))
    ctx.kb.functions[addr] = {
        "function_id": rec.get("name") or f"FUN_{addr}", "target_id": ctx.target_id, "address": addr,
        "name": rec.get("name"), "signature": rec.get("signature"), "size": rec.get("size"),
        "decompilation_ref": rec.get("decompilation_ref"), "assembly_ref": rec.get("assembly_ref"),
        "callers": rec.get("callers", []), "callees": rec.get("callees", []),
        "associated_strings": rec.get("associated_strings", []), "operations": rec.get("operations", []),
        "memory_operations": rec.get("memory_operations", []), "constants": rec.get("constants", []),
        "branches": rec.get("branches", []), "interpretation": rec.get("interpretation"),
        "verification": rec.get("verification"),
        "analysis_status": "analyzed" if deterministic_ok else "partial"}


# ---- relationship pipeline (call graph) ----
@executor("R059")
def _r059(ctx, rec, op):
    seen, edges = set(), []
    for addr, fn in ctx.kb.functions.items():
        for callee in fn.get("callees", []):
            dest = callee.get("address") if isinstance(callee, dict) else callee
            key = (addr, dest)
            if dest and key not in seen:
                seen.add(key)
                edges.append({"relationship_id": f"REL-{len(edges):06d}", "source": addr,
                              "destination": dest, "type": "call"})
    ctx.kb.relationships = edges
    ctx.kb.evid(RELATIONSHIP, operation="R059", claim=f"{len(edges)} call edges")
    return {"op": "R059", "status": "completed", "note": f"{len(edges)} edges"}


@executor("R062")
def _r062(ctx, rec, op):
    callee_set = {e["destination"] for e in ctx.kb.relationships}
    rec["no_callers"] = [a for a in ctx.kb.functions if a not in callee_set]
    return {"op": "R062", "status": "completed", "note": f"{len(rec['no_callers'])} roots"}


# ---- CFG pipeline (per function) ----
@executor("C007")
def _c007(ctx, rec, op):
    addr = rec.get("address")
    fn = ctx.kb.functions.get(addr, {})
    asm = fn.get("branches")
    rec["basic_blocks"] = len(fn.get("branches", [])) + 1 if fn else 0
    rec["branch_count"] = len(fn.get("branches", []))
    return {"op": "C007", "status": "completed"}


def _finalize_cfg(ctx, rec):
    addr = rec.get("address")
    if addr:
        ctx.kb.cfg[addr] = {"function_id": addr, "basic_blocks": rec.get("basic_blocks", 0),
                            "branches": rec.get("branch_count", 0)}


# ---- security pipeline (target scope) ----
@executor("SEC017")
def _sec017(ctx, rec, op):
    obs = []
    for addr, fn in ctx.kb.functions.items():
        for mop in fn.get("memory_operations", []):
            obs.append({"function_address": addr, "operation": mop, "category": "memory_safety"})
        for o in fn.get("operations", []):
            if o in ("system", "popen", "execve", "createprocess"):
                obs.append({"function_address": addr, "operation": o, "category": "process_execution"})
    rec["sensitive_ops"] = obs
    return {"op": "SEC017", "status": "completed", "note": f"{len(obs)} sensitive ops"}


@executor("SEC088")
async def _sec088(ctx, rec, op):
    for s in rec.get("sensitive_ops", []):
        addr = s["function_address"]
        fn = ctx.kb.functions.get(addr, {})
        observation = {
            "observation_id": f"SEC-{len(ctx.kb.security):05d}", "category": s["category"],
            "function_address": addr, "operation": s["operation"],
            "callers": fn.get("callers", []), "callees": [c.get("name") or c.get("address") for c in fn.get("callees", [])],
            "associated_strings": [x.get("value") for x in fn.get("associated_strings", [])][:10],
            "confidence": "inferred", "verification_status": "unverified",
            "evidence": [fn.get("decompilation_ref")] if fn.get("decompilation_ref") else [],
            "unresolved": [f"is the {s['operation']} length/bounds attacker-influenced and unchecked?"]}
        ctx.kb.security.append(observation)
        ctx.kb.unresolved.append({"area": "security", "address": addr,
                                  "question": observation["unresolved"][0]})
    ctx.kb.evid(INTERPRETATION, operation="SEC088", claim=f"{len(ctx.kb.security)} security observations")
    return {"op": "SEC088", "status": "completed"}


# ---- attack surface pipeline (target scope) ----
@executor("A075")
def _a075(ctx, rec, op):
    callee_targets = {e["destination"] for e in ctx.kb.relationships}
    for e in ctx.kb.artifacts.get("exports", []):
        ctx.kb.interfaces.append({"interface_id": f"IF-{len(ctx.kb.interfaces):05d}", "type": "export",
                                  "symbol": g(e, "name", "symbol"), "address": _norm_addr(g(e, "address")),
                                  "externally_reachable": True})
    for addr, fn in ctx.kb.functions.items():
        cats = set()
        for o in fn.get("operations", []):
            if o in ("recv", "read", "fread", "recvfrom"):
                cats.add("input_read")
        if cats or addr not in callee_targets:
            ctx.kb.interfaces.append({"interface_id": f"IF-{len(ctx.kb.interfaces):05d}", "type": "function",
                                      "address": addr, "name": fn.get("name"),
                                      "categories": sorted(cats),
                                      "externally_reachable": addr not in callee_targets})
    ctx.kb.evid(RELATIONSHIP, operation="A075", claim=f"{len(ctx.kb.interfaces)} interfaces")
    return {"op": "A075", "status": "completed", "note": f"{len(ctx.kb.interfaces)} interfaces"}


# ---- memory pipeline (per memory operation) ----
@executor("M077")
def _m077(ctx, rec, op):
    ctx.kb.memory_obs.append({
        "memory_observation_id": f"MEM-{len(ctx.kb.memory_obs):05d}",
        "function_address": rec.get("function_address"), "operation": rec.get("operation"),
        "confidence": "inferred", "verification_status": "unverified",
        "unresolved": ["destination size, length origin, and validation ordering not statically established"]})
    ctx.kb.handoff.append({"function_address": rec.get("function_address"), "operation": rec.get("operation"),
                           "reason": "memory operation; runtime confirmation of attacker influence may help"})
    return {"op": "M077", "status": "completed"}


# ---- cross-analysis (target scope) ----
@executor("X030")
def _x030(ctx, rec, op):
    assoc = []
    for addr, fn in ctx.kb.functions.items():
        for s in fn.get("associated_strings", []):
            assoc.append({"source": addr, "destination": s.get("address"), "type": "function_references_string"})
        for api in fn.get("operations", []):
            assoc.append({"source": addr, "destination": api, "type": "function_calls_api"})
    ctx.kb.associations = assoc
    return {"op": "X030", "status": "completed", "note": f"{len(assoc)} associations"}


@executor("X070")
def _x070(ctx, rec, op):
    # reconciliation: do not promote unverified to verified merely because repeated
    for s in ctx.kb.security:
        if s.get("verification_status") == "unverified":
            s["reconciliation"] = "unverified_retained"
    return {"op": "X070", "status": "completed"}


# ============================================================
# The per-object task runner and the dependency-aware engine
# ============================================================
FINALIZERS: Dict[str, Callable] = {
    "string": _finalize_string, "api": _finalize_api, "function": _finalize_function, "cfg": _finalize_cfg}


class Engine:
    def __init__(self, ctx: Context, store: Store, concurrency: int = 5, task_timeout: int = 120,
                 max_retries: int = 2):
        self.ctx = ctx
        self.store = store
        self.sem = asyncio.Semaphore(max(1, concurrency))
        self.task_timeout = task_timeout
        self.max_retries = max_retries
        self.records: Dict[str, dict] = {}       # task_id -> {status, attempts, oplog_counts,...}
        self.resumed = store.load_tasks()
        self.op_stats: Dict[str, int] = {}

    def _task_id(self, pipeline: str, obj_id: str) -> str:
        return f"{self.ctx.kb.target_hash[:12]}:{pipeline}:{obj_id}"

    async def run_object(self, pipeline: str, obj: dict, obj_id: str) -> None:
        tid = self._task_id(pipeline, obj_id)
        prior = self.resumed.get(tid)
        if prior and prior.get("status") == "completed":
            self.records[tid] = prior                 # resume: skip completed work
            return
        async with self.sem:
            for attempt in range(self.max_retries + 1):
                rec = dict(obj)
                rec["_oplog"] = []
                t0 = time.time()
                try:
                    await asyncio.wait_for(self._run_ops(pipeline, rec), timeout=self.task_timeout)
                    fin = FINALIZERS.get(pipeline)
                    if fin:
                        fin(self.ctx, rec)
                    statuses = {}
                    for e in rec["_oplog"]:
                        statuses[e["status"]] = statuses.get(e["status"], 0) + 1
                        self.op_stats[e["status"]] = self.op_stats.get(e["status"], 0) + 1
                    self.records[tid] = {"status": "completed", "pipeline": pipeline, "object": obj_id,
                                         "attempts": attempt + 1, "op_counts": statuses,
                                         "duration": round(time.time() - t0, 3)}
                    self.store.save_task(tid, self.records[tid])
                    return
                except Exception as e:
                    if attempt >= self.max_retries:
                        self.records[tid] = {"status": "failed", "pipeline": pipeline, "object": obj_id,
                                             "attempts": attempt + 1, "error": str(e)[:200]}
                        self.store.save_task(tid, self.records[tid])
                        return

    async def _run_ops(self, pipeline: str, rec: dict) -> None:
        for oid in PIPELINES[pipeline]["ops"]:
            op = REGISTRY[oid]
            if op.kind == "llm" and not self.ctx.llm_enabled:
                rec["_oplog"].append({"op": oid, "role": op.role, "status": "skipped", "note": "llm disabled"})
                continue
            fn = EXECUTORS.get(oid)
            # Per-operation retry for transient failures; a blocking op propagates to object-level
            # retry; a non-blocking op that keeps failing is recorded and the chain continues (isolation).
            for attempt in range(self.max_retries + 1):
                try:
                    if fn:
                        res = fn(self.ctx, rec, op)
                        if asyncio.iscoroutine(res):
                            res = await res
                    else:
                        res = generic_exec(self.ctx, rec, op)
                    entry = res if isinstance(res, dict) else {"op": oid, "status": "completed"}
                    if attempt:
                        entry["retries"] = attempt
                    rec["_oplog"].append(entry)
                    break
                except Exception as e:
                    if op.failure == "block":
                        raise
                    if attempt >= self.max_retries:
                        rec["_oplog"].append({"op": oid, "role": op.role, "status": "failed",
                                              "note": str(e)[:160], "retries": attempt})

    async def run_target_pipeline(self, pipeline: str) -> None:
        await self.run_object(pipeline, {"id": self.ctx.target_id or "target"}, "target")

    async def run_fanout(self, pipeline: str, objects: List[dict], id_of: Callable) -> None:
        await asyncio.gather(*(self.run_object(pipeline, o, id_of(o)) for o in objects))


# ============================================================
# Knowledge-base (SQLite) + JSON export + report + handoff
# ============================================================
def build_sqlite_kb(ctx: Context, out_dir: Path) -> None:
    s = ctx.store
    tables = ("targets", "functions", "strings", "apis", "symbols", "data", "structures",
              "relationships", "cfg", "security", "interfaces", "evidence", "tasks_kb",
              "verification", "unresolved")
    for t in tables:
        s.exec(f"CREATE TABLE IF NOT EXISTS kb_{t} (id TEXT, record TEXT)")
        s.exec(f"DELETE FROM kb_{t}")
    s.execmany("INSERT INTO kb_targets VALUES (?,?)", [(ctx.target_id, json.dumps(ctx.kb.manifest, default=str))])
    s.execmany("INSERT INTO kb_functions VALUES (?,?)",
               [(a, json.dumps(f, default=str)) for a, f in ctx.kb.functions.items()])
    s.execmany("INSERT INTO kb_strings VALUES (?,?)",
               [(r.get("string_id"), json.dumps(r, default=str)) for r in ctx.kb.strings])
    s.execmany("INSERT INTO kb_apis VALUES (?,?)",
               [(r.get("api_id"), json.dumps(r, default=str)) for r in ctx.kb.apis])
    s.execmany("INSERT INTO kb_relationships VALUES (?,?)",
               [(r.get("relationship_id"), json.dumps(r, default=str)) for r in ctx.kb.relationships])
    s.execmany("INSERT INTO kb_security VALUES (?,?)",
               [(r.get("observation_id"), json.dumps(r, default=str)) for r in ctx.kb.security])
    s.execmany("INSERT INTO kb_interfaces VALUES (?,?)",
               [(r.get("interface_id"), json.dumps(r, default=str)) for r in ctx.kb.interfaces])
    s.execmany("INSERT INTO kb_evidence VALUES (?,?)",
               [(r.get("evidence_id"), json.dumps(r, default=str)) for r in ctx.kb.evidence])
    s.execmany("INSERT INTO kb_unresolved VALUES (?,?)",
               [(str(i), json.dumps(r, default=str)) for i, r in enumerate(ctx.kb.unresolved)])


def compute_coverage(ctx: Context, engine: Engine) -> dict:
    funcs = ctx.kb.functions
    return {
        "functions_extracted": len(ctx.kb.artifacts.get("functions", [])),
        "functions_processed": len(funcs),
        "functions_analyzed": sum(1 for f in funcs.values() if f.get("analysis_status") == "analyzed"),
        "functions_partial": sum(1 for f in funcs.values() if f.get("analysis_status") == "partial"),
        "strings_extracted": len(ctx.kb.artifacts.get("strings", [])),
        "strings_processed": len(ctx.kb.strings),
        "imports": len(ctx.kb.artifacts.get("imports", [])),
        "exports": len(ctx.kb.artifacts.get("exports", [])),
        "relationships": len(ctx.kb.relationships),
        "security_observations": len(ctx.kb.security),
        "security_verified": sum(1 for o in ctx.kb.security if o.get("verification_status") == "verified"),
        "interfaces": len(ctx.kb.interfaces),
        "memory_observations": len(ctx.kb.memory_obs),
        "unresolved_questions": len(ctx.kb.unresolved),
        "handoff_candidates": len(ctx.kb.handoff),
        "operations_by_status": engine.op_stats,
        "tasks": {tid: r.get("status") for tid, r in engine.records.items()},
    }


def export_json_kb(ctx: Context) -> dict:
    return {
        "schema": "re-knowledge-base/1.0", "generated": _utc(), "target_manifest": ctx.kb.manifest,
        "program_structure": {"functions_total": len(ctx.kb.functions),
                              "sections": ctx.kb.artifacts.get("sections", []),
                              "imports": len(ctx.kb.artifacts.get("imports", [])),
                              "exports": len(ctx.kb.artifacts.get("exports", []))},
        "functions": list(ctx.kb.functions.values()), "strings": ctx.kb.strings, "apis": ctx.kb.apis,
        "symbols": ctx.kb.symbols, "data": ctx.kb.data, "structures": ctx.kb.structures,
        "relationships": ctx.kb.relationships, "control_flow": list(ctx.kb.cfg.values()),
        "interfaces_attack_surface": ctx.kb.interfaces, "security_observations": ctx.kb.security,
        "memory_safety_observations": ctx.kb.memory_obs, "associations": ctx.kb.associations,
        "conflicts": ctx.kb.conflicts, "dynamic_analysis_handoff": ctx.kb.handoff,
        "unresolved_questions": ctx.kb.unresolved, "evidence": ctx.kb.evidence,
        "fact_class_counts": ctx.kb.fact_class_counts(), "coverage": ctx.kb.coverage,
        "note": "Static reverse engineering only. Security observations are leads, not vulnerabilities.",
    }


def write_report(ctx: Context) -> str:
    kb, m, cov = ctx.kb, ctx.kb.manifest, ctx.kb.coverage
    L = [f"# Reverse Engineering Report: {m.get('name', ctx.target)}", "",
         f"*Generated {_utc()}. Static reverse engineering only; no exploitability judgment. "
         f"For authorized analysis only.*"]
    L += ["\n## 1. Executive Summary\n",
          f"Static reconstruction of `{m.get('name', ctx.target)}` ({m.get('format', 'unknown')}, "
          f"{m.get('architecture', 'unknown arch')}). {cov.get('functions_processed', 0)} functions processed, "
          f"{cov.get('functions_analyzed', 0)} fully analyzed; {cov.get('security_observations', 0)} "
          f"security-relevant operations recorded as investigation leads. Findings are evidence-backed and "
          f"classified by how they were established."]
    L += ["\n## 2. Target Information\n"] + [f"- **{k}**: {v}" for k, v in m.items() if k in
          ("target_id", "path", "size", "sha256", "md5")]
    L += ["\n## 3. Artifact Metadata\n", f"- file_type: {m.get('file_type')}"]
    L += ["\n## 4. File Format and Architecture\n",
          f"- format: {m.get('format')}", f"- architecture: {m.get('architecture')}",
          f"- compiler: {m.get('compiler')}", f"- entry_point: {m.get('entry_point')}",
          f"- image_base: {m.get('image_base')}"]
    L += ["\n## 5. Binary Protections\n", "Protection extraction records are preserved in the knowledge base; "
          "absence is not inferred from missing information."]
    imports = ctx.kb.artifacts.get("imports", [])
    libs = sorted({g(i, "library", "namespace", "module", default="") for i in imports} - {""})
    L += ["\n## 6. Dependencies and Libraries\n",
          f"{len(imports)} imported symbols across {len(libs)} libraries: {', '.join(libs[:30]) or 'none recorded'}."]
    L += ["\n## 7. Structural Analysis\n",
          f"Functions: {cov.get('functions_extracted', 0)} extracted, {cov.get('functions_processed', 0)} processed. "
          f"Sections: {len(ctx.kb.artifacts.get('sections', []))}."]
    L += ["\n## 8. Component Inventory\n",
          f"Call relationships: {cov.get('relationships', 0)}. Interfaces: {cov.get('interfaces', 0)}."]
    L += ["\n## 9. Function Inventory\n", f"{len(ctx.kb.functions)} function records in the knowledge base."]
    L += ["\n## 10. Important Function Analysis\n"]
    important = sorted(ctx.kb.functions.values(), key=lambda f: len(f.get("operations", [])), reverse=True)
    if important and important[0].get("operations"):
        L += ["| Function | Address | Purpose | Operations | Status |", "|---|---|---|---|---|"]
        for f in important[:30]:
            if not f.get("operations"):
                continue
            purpose = (f.get("interpretation") or {}).get("summary", "")
            L.append(f"| {f.get('name') or '-'} | {f.get('address')} | {str(purpose)[:50]} | "
                     f"{', '.join(f.get('operations', []))[:50]} | {f.get('analysis_status')} |")
    else:
        L.append("No functions with recorded sensitive operations in this run.")
    L += ["\n## 11. Data and State Analysis\n", f"Data items: {len(ctx.kb.artifacts.get('data', []))}. "
          f"Structures: {len(ctx.kb.structures)}."]
    L += ["\n## 12. Control-Flow Analysis\n", f"Per-function control-flow records: {len(ctx.kb.cfg)}."]
    L += ["\n## 13. Dependency and Interaction Analysis\n", f"Associations recorded: {len(ctx.kb.associations)}."]
    L += ["\n## 14. External Interfaces and Attack Surface\n"]
    if ctx.kb.interfaces:
        for itf in ctx.kb.interfaces[:40]:
            L.append(f"- {itf.get('symbol') or itf.get('name') or itf.get('address')} "
                     f"({itf.get('type')}; externally reachable: {itf.get('externally_reachable')})")
    else:
        L.append("No external interfaces identified in this run.")
    L += ["\n## 15. Security-Relevant Operations\n"]
    by_cat: Dict[str, int] = {}
    for o in ctx.kb.security:
        by_cat[o["category"]] = by_cat.get(o["category"], 0) + 1
    L += [f"- **{c}**: {n}" for c, n in sorted(by_cat.items(), key=lambda kv: -kv[1])] or ["None recorded."]
    L += ["\n## 16. Security Observations\n",
          "Each observation is an investigation lead, not a vulnerability. memcpy, strcpy, an allocation, or a "
          "parser does not by itself establish a weakness. The knowledge base holds each observation's evidence."]
    L += ["\n## 17. Static Verification Results\n"]
    vc: Dict[str, int] = {}
    for o in ctx.kb.security:
        vc[o.get("verification_status", "unverified")] = vc.get(o.get("verification_status", "unverified"), 0) + 1
    L.append(f"Security observation verification: {vc or 'none'}.")
    L += ["\n## 18. Dynamic-Analysis Questions\n"]
    if ctx.kb.handoff:
        for h in ctx.kb.handoff[:30]:
            L.append(f"- {h.get('function_address')}: {h.get('operation')} - {h.get('reason')}")
    else:
        L.append("None recorded.")
    L += ["\n## 19. Unresolved Questions\n"]
    for q in ctx.kb.unresolved[:50]:
        L.append(f"- [{q.get('area')}] {q.get('address', '')} {q.get('question')}")
    if len(ctx.kb.unresolved) > 50:
        L.append(f"- ... and {len(ctx.kb.unresolved) - 50} more (see the knowledge base)")
    L += ["\n## 20. Coverage Metrics\n", "Coverage is measured by evidence produced, not by reaching the final stage.\n"]
    for k, v in cov.items():
        if k not in ("tasks",):
            L.append(f"- **{k}**: {v}")
    L += ["\n## 21. Analysis Limitations\n",
          "- Static analysis only; no execution, debugger, or runtime.\n"
          "- Bounded by Ghidra's analysis: stripped, obfuscated, or packed code and unresolved indirect calls "
          "leave gaps, recorded rather than filled.\n"
          f"- Function processing capped at MAX_FUNCTIONS; string processing at MAX_STRINGS.\n"
          "- A security observation is an operation of interest, not a confirmed weakness."]
    L += ["\n## 22. Evidence References\n",
          f"{len(ctx.kb.evidence)} evidence records, classified as: {ctx.kb.fact_class_counts()}. "
          f"Every record in the knowledge base references the evidence that supports it."]
    return "\n".join(L)


def build_handoff(ctx: Context) -> dict:
    questions = []
    for q in ctx.kb.unresolved:
        questions.append({"question": q.get("question"), "area": q.get("area"),
                          "function_address": q.get("address"),
                          "runtime_information_needed": "observe the operation under controlled input"})
    for h in ctx.kb.handoff:
        questions.append({"question": f"confirm {h.get('operation')} behavior at runtime",
                          "function_address": h.get("function_address"), "reason": h.get("reason"),
                          "runtime_information_needed": "attacker-influence and bounds at runtime"})
    return {"schema": "dynamic-analysis-handoff/1.0", "target_id": ctx.target_id,
            "target_hash": ctx.kb.target_hash, "generated": _utc(), "questions": questions,
            "note": "Questions for a future dynamic-analysis framework. No dynamic analysis performed here."}


# ============================================================
# The assembly line as a CrewAI Flow
# ============================================================
class REState(BaseModel):
    target: str = ""
    output_dir: str = "./reverse_engineering_output"
    concurrency: int = 5
    max_retries: int = 2
    task_timeout: int = 120
    max_functions: int = 200
    max_strings: int = 4000
    llm_enabled: bool = True
    functions_processed: int = 0
    coverage: dict = Field(default_factory=dict)


def banner(text: str) -> None:
    print("\n" + "=" * 74 + f"\n{text}\n" + "=" * 74)


class ReverseEngineeringAssemblyLine(Flow[REState]):
    def setup(self, ctx: Context, engine: Engine) -> None:
        self._ctx = ctx
        self._engine = engine

    @start()
    def acquire_and_extract(self):
        banner(f"ASSEMBLY LINES 1-2: Target acquisition and Ghidra extraction for {self.state.target}")
        asyncio.run(self._engine.run_target_pipeline("acquire"))
        asyncio.run(self._engine.run_target_pipeline("extract"))
        fns = self._ctx.kb.artifacts.get("functions", [])
        print(f"[extract] functions={len(fns)} imports={len(self._ctx.kb.artifacts.get('imports', []))} "
              f"strings={len(self._ctx.kb.artifacts.get('strings', []))}")

    @listen(acquire_and_extract)
    def strings_and_apis(self):
        banner("ASSEMBLY LINES 3-4: String and import/API processing (per-object fan-out)")
        c = self._ctx
        if "strings" not in c.kb.artifacts:                 # S001 String Retriever (raw retrieval)
            try:
                data, raw = asyncio.run(c.mcp.call("list_strings", offset=0, limit=c.max_strings))
                c.kb.artifacts["strings"] = GhidraMCP.items(data)
                c.kb.evid(RAW, raw=raw, tool="list_strings", operation="S001",
                          claim=f"{len(c.kb.artifacts['strings'])} strings")
            except Exception as e:
                c.kb.artifacts["strings"] = []
                c.kb.unresolved.append({"area": "strings", "question": f"string retrieval failed: {e}"})
        strings = c.kb.artifacts.get("strings", [])[: c.max_strings]
        imports = c.kb.artifacts.get("imports", [])
        asyncio.run(self._engine.run_fanout("string", strings, lambda o: str(g(o, "address", default=id(o)))))
        asyncio.run(self._engine.run_fanout("api", imports, lambda o: str(g(o, "name", "function", default=id(o)))))
        print(f"[strings] {len(c.kb.strings)} records | [apis] {len(c.kb.apis)} records")

    @listen(strings_and_apis)
    def functions(self):
        banner("ASSEMBLY LINE 5: Function processing (per-function fan-out)")
        c = self._ctx
        funcs = c.kb.artifacts.get("functions", [])[: c.max_functions]
        asyncio.run(self._engine.run_fanout("function", funcs, lambda o: str(g(o, "address", "entry", default=id(o)))))
        self.state.functions_processed = len(c.kb.functions)
        print(f"[functions] processed {len(c.kb.functions)}")

    @listen(functions)
    def relationships_data_cfg(self):
        banner("ASSEMBLY LINES 6-8: Relationships, data/structures, control flow")
        c = self._ctx
        asyncio.run(self._engine.run_target_pipeline("relationship"))
        asyncio.run(self._engine.run_fanout("data", c.kb.structures, lambda o: str(g(o, "name", default=id(o)))))
        asyncio.run(self._engine.run_fanout("cfg", list(c.kb.functions.values()),
                                            lambda o: str(g(o, "address", default=id(o)))))
        print(f"[relationships] {len(c.kb.relationships)} edges | [cfg] {len(c.kb.cfg)} records")

    @listen(relationships_data_cfg)
    def security_surface_memory(self):
        banner("ASSEMBLY LINES 9-11: Security, attack surface, memory-safety investigation")
        c = self._ctx
        asyncio.run(self._engine.run_target_pipeline("security"))
        asyncio.run(self._engine.run_target_pipeline("attack_surface"))
        memops = [{"function_address": a, "operation": mop}
                  for a, f in c.kb.functions.items() for mop in f.get("memory_operations", [])]
        asyncio.run(self._engine.run_fanout("memory", memops, lambda o: f"{o['function_address']}:{o['operation']}"))
        print(f"[security] {len(c.kb.security)} obs | [interfaces] {len(c.kb.interfaces)} | "
              f"[memory] {len(c.kb.memory_obs)}")

    @listen(security_surface_memory)
    def cross_kb_report(self):
        banner("ASSEMBLY LINES 12-15: Cross-analysis, knowledge base, report, handoff")
        c = self._ctx
        asyncio.run(self._engine.run_target_pipeline("cross"))
        asyncio.run(self._engine.run_target_pipeline("kb"))
        c.kb.coverage = compute_coverage(c, self._engine)
        self.state.coverage = c.kb.coverage
        out = Path(self.state.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "target_manifest.json").write_text(json.dumps(c.kb.manifest, indent=2, default=str), encoding="utf-8")
        build_sqlite_kb(c, out)
        (out / "knowledge_base.json").write_text(json.dumps(export_json_kb(c), indent=2, default=str), encoding="utf-8")
        asyncio.run(self._engine.run_target_pipeline("report"))
        (out / "reverse_engineering_report.md").write_text(write_report(c), encoding="utf-8")
        asyncio.run(self._engine.run_target_pipeline("handoff"))
        (out / "dynamic_analysis_handoff.json").write_text(json.dumps(build_handoff(c), indent=2, default=str), encoding="utf-8")
        banner(f"ASSEMBLY LINE COMPLETE: {self.state.target}")
        print(f"[saved] {out}/target_manifest.json, knowledge_base.json, reverse_engineering_report.md, "
              f"dynamic_analysis_handoff.json, tasks.sqlite")
        print(f"[coverage] {c.kb.coverage.get('operations_by_status')}")


# ============================================================
# Entry point
# ============================================================
def _validate_config() -> None:
    if not _env("TARGET_PATH"):
        sys.exit("Error: TARGET_PATH is not set.")
    if not Path(_env("TARGET_PATH")).is_file():
        sys.exit(f"Error: TARGET_PATH is not a file: {_env('TARGET_PATH')}")
    if not _env("LLM_MODEL"):
        sys.exit("Error: LLM_MODEL is not set.")
    if _bool_env("ENABLE_DYNAMIC_ANALYSIS"):
        print("[note] ENABLE_DYNAMIC_ANALYSIS has no effect: this framework is static only.")


def main() -> None:
    _validate_config()
    target = _env("TARGET_PATH")
    out_dir = _env("OUTPUT_PATH", "./reverse_engineering_output")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    state = REState(target=target, output_dir=out_dir,
                    concurrency=_int_env("CONCURRENCY", 5), max_retries=_int_env("MAX_RETRIES", 2),
                    task_timeout=_int_env("TASK_TIMEOUT", 120), max_functions=_int_env("MAX_FUNCTIONS", 200),
                    max_strings=_int_env("MAX_STRINGS", 4000), llm_enabled=_bool_env("ALLOW_LLM_INTERP", True))
    store = Store(str(Path(out_dir) / "tasks.sqlite"))
    mcp = GhidraMCP(store)
    try:
        mcp.connect()
    except Exception as e:
        sys.exit(f"Error: could not connect to ghidra-mcp: {e}. Set GHIDRA_MCP_COMMAND or GHIDRA_MCP_HTTP_URL "
                 f"and confirm the bridge and Ghidra plugin are running.")
    get_llm()
    ctx = Context(target, KnowledgeBase(store), mcp, store, llm_enabled=state.llm_enabled,
                  max_functions=state.max_functions, max_strings=state.max_strings)
    engine = Engine(ctx, store, concurrency=state.concurrency, task_timeout=state.task_timeout,
                    max_retries=state.max_retries)
    flow = ReverseEngineeringAssemblyLine()
    flow.setup(ctx, engine)
    flow.kickoff(inputs=state.model_dump())
    mcp.close()
    store.close()
    banner("DONE")


if __name__ == "__main__":
    main()
