# Reverse Engineering LLM Flow

A static reverse-engineering pipeline for reconstructing how a binary works. It processes a target through 15 predefined assembly lines containing approximately 1,380 individual operations, covering binary characterization, Ghidra artifact extraction, function reconstruction, control-flow analysis, and security investigation. The resulting knowledge base provides a structured understanding of the target that can be passed to a separate vulnerability-research framework.

The assembly lines are predefined, with each operation responsible for a specific task. Python handles extraction, normalization, classification, and other deterministic operations, while LLM workers handle interpretation and verification. The framework does not rely on an LLM to decide what to analyze or how to break down the work.

The framework uses CrewAI and Ghidra MCP. Model providers, target paths, and execution settings are configured through environment variables.

**Static analysis only:** The framework does not execute the target or perform runtime analysis. Unresolved questions are recorded for a separate dynamic-analysis framework.

## `reverse_engineering_flow.py`

Processes a binary that has already been opened and analyzed in Ghidra 12.2. It retrieves program metadata, functions, strings, imports, exports, references, and other artifacts through [bethington/ghidra-mcp](https://github.com/bethington/ghidra-mcp).

The extracted information passes through 15 assembly lines, each responsible for a different part of the analysis. Function processing, for example, examines signatures, parameters, variables, operations, calls, branches, and error paths. Other assembly lines reconstruct the call graph, analyze data structures, identify security-relevant operations, and map the target's attack surface.

Each assembly line consists of small, ordered operations with predefined inputs and outputs. Operations are reused across objects rather than creating a separate agent for every function or string. Python handles deterministic processing, while LLM workers are reserved for interpretation and verification.

The framework produces a JSON knowledge base, a Markdown report, and a handoff file containing questions for future dynamic analysis.

### Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install crewai "crewai-tools[mcp]" mcp pydantic
```

Install [Ghidra 12.2](https://github.com/NationalSecurityAgency/ghidra) and configure [bethington/ghidra-mcp](https://github.com/bethington/ghidra-mcp) following its installation instructions. Open the target in Ghidra and allow automatic analysis to finish.

The Ghidra plugin runs an HTTP server, defaulting to `http://127.0.0.1:8089`. Verify the connection:

```bash
curl http://127.0.0.1:8089/check_connection
```

Configure the model:

```bash
# Model provider
export LLM_MODEL="openai/gpt-4o-mini"
export LLM_API_KEY="sk-..."

# Optional: OpenAI-compatible endpoint (LiteLLM, OpenRouter, vLLM, Ollama)
export LLM_BASE_URL="https://your-endpoint"
```

Alternatively, use a local Ollama model:

```bash
export LLM_MODEL="ollama/llama3.1"
export LLM_BASE_URL="http://localhost:11434"
```

### Usage

Point the framework to the binary already open in Ghidra:

```bash
export TARGET_PATH="/path/to/target"
```

By default, the framework launches the Ghidra MCP stdio bridge:

```bash
export GHIDRA_MCP_URL="http://127.0.0.1:8089"
export GHIDRA_MCP_COMMAND="bridge-mcp-ghidra --transport stdio"
```

Alternatively, connect to an existing HTTP bridge:

```bash
export GHIDRA_MCP_HTTP_URL="http://127.0.0.1:8081/mcp"
```

Optional configuration:

```bash
export OUTPUT_PATH="./reverse_engineering_output"  # Output directory
export CONCURRENCY=5                               # Concurrent tasks
export MAX_RETRIES=2                               # Maximum retries
export TASK_TIMEOUT=120                            # Operation timeout
export MAX_FUNCTIONS=200                            # Maximum functions
export MAX_STRINGS=4000                             # Maximum strings
export ALLOW_LLM_INTERP=1                           # Set to 0 to disable LLM interpretation
```

Run the framework:

```bash
python reverse_engineering_flow.py
```

### How it works

The framework runs 15 stations in dependency order. Each station contains an assembly line of small operations with stable IDs. Some operations run once for the entire target, while others are instantiated for each applicable object, such as a function, string, or import.

| #  | Assembly line                                | Operations    | Description                                                                                                                                                     |
| -- | -------------------------------------------- | ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1  | Target acquisition and characterization      | T001–T052     | Validates and hashes the binary, identifies its format, architecture, platform, compiler, entry point, and protections, and builds the target manifest.         |
| 2  | Ghidra program and artifact extraction       | G001–G090     | Retrieves program metadata, sections, memory regions, functions, symbols, imports, exports, references, data, globals, and dependencies.                        |
| 3  | String processing                            | S001–S116     | Extracts, normalizes, filters, categorizes, and maps strings to their references and surrounding context. Interprets and verifies relevant strings.             |
| 4  | Import and API processing                    | I001–I092     | Identifies imported APIs, classifies their functionality and security relevance, and maps their callers and call contexts.                                      |
| 5  | Function processing                          | F001–F215     | Analyzes function signatures, parameters, variables, operations, constants, calls, branches, and error paths. Interprets function behavior and verifies claims. |
| 6  | Call graph and relationship processing       | R001–R071     | Resolves program entities, maps caller and callee relationships, constructs the call graph, and analyzes connections between functions.                         |
| 7  | Data and structure reconstruction            | D001–D089     | Analyzes data types, structures, fields, references, and interactions with program state.                                                                       |
| 8  | Static control-flow reconstruction           | C001–C085     | Extracts basic blocks, branches, loops, switches, and exceptions, then constructs control-flow graphs and maps paths.                                           |
| 9  | Security-oriented static reverse engineering | SEC001–SEC108 | Identifies security-relevant operations, input sources, validation mechanisms, sensitive sinks, and relationships between them.                                 |
| 10 | External interfaces and attack surface       | A001–A092     | Identifies external interfaces, input sources, parsers, trust boundaries, callers, and statically reachable functionality.                                      |
| 11 | Memory-safety investigation                  | M001–M097     | Examines memory operations, buffers, length calculations, validation, operation ordering, and input influence.                                                  |
| 12 | Cross-analysis association                   | X001–X070     | Connects findings across assembly lines, identifies conflicting or missing evidence, and verifies related findings.                                             |
| 13 | Knowledge-base construction                  | K001–K120     | Collects and organizes findings, entities, relationships, and evidence into SQLite tables and the JSON knowledge base.                                          |
| 14 | Report generation                            | RP001–RP055   | Retrieves analysis results, prepares report sections, generates the report, and validates its contents.                                                         |
| 15 | Dynamic-analysis handoff                     | H001–H028     | Identifies unresolved runtime questions and generates a structured handoff for future dynamic analysis.                                                         |

**Operation execution:** Each operation is registered once and reused for every applicable object. For example, the same function-processing operations are applied to every function in the binary. Dedicated executors handle analytical tasks, while shared role-based executors handle repetitive operations such as extraction, normalization, validation, and serialization.

**LLM usage:** Python performs deterministic operations such as Ghidra retrieval, hashing, pattern matching, classification, graph construction, and record generation. LLM workers are used for string, API, function, branch, structure, security, and attack-surface interpretation, as well as claim verification. Model configuration is centralized in `get_llm()`, so changing providers does not require changing the assembly lines. Setting `ALLOW_LLM_INTERP=0` disables model interpretation.

**Execution:** Tasks run asynchronously with configurable concurrency, retries, timeouts, and failure isolation. Execution state and cached Ghidra results are stored in SQLite. Re-running the framework with the same `OUTPUT_PATH` reuses completed tasks and cached results, allowing interrupted runs to resume.

### Output

All results are saved under `OUTPUT_PATH`:

| File                            | Description                                                                                                                                             |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `target_manifest.json`          | Target hash, identity, format, architecture, and metadata.                                                                                              |
| `knowledge_base.json`           | Structured reconstruction of functions, strings, APIs, relationships, structures, control flow, security observations, and evidence.                    |
| `reverse_engineering_report.md` | Human-readable report covering 22 sections, from target information and function analysis to security observations, coverage, and unresolved questions. |
| `dynamic_analysis_handoff.json` | Questions and investigation targets requiring runtime analysis.                                                                                         |
| `tasks.sqlite`                  | Task execution state, cached results, raw evidence, and knowledge-base tables.                                                                          |

The knowledge base preserves relationships between program components, allowing a downstream framework to trace an external interface through its input sources, functions, callers, operations, validation, and sensitive sinks. Each finding retains its supporting evidence and distinguishes extracted facts from interpretations and inferences.

Security observations are investigation leads, not confirmed vulnerabilities. Identifying an API or potentially sensitive operation does not establish that it can be exploited.

