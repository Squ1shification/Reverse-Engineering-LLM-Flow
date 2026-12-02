# Reverse Engineering Assembly Line

A provider-agnostic, static reverse-engineering framework for reconstructing how a binary works. It processes a target through 15 predefined assembly lines containing approximately 1,380 individual operations, covering everything from initial binary characterization and Ghidra artifact extraction to function reconstruction, control-flow analysis, security investigation, and knowledge-base generation.

The framework uses a fixed methodology rather than allowing an LLM to determine what should be analyzed or how tasks should be decomposed. Each operation has a predefined responsibility, input, output, and execution order. Deterministic Python handles extraction, normalization, classification, relationship construction, and other mechanical work, while reusable LLM workers perform designated interpretation and verification tasks. The resulting knowledge base provides a structured understanding of the target that can be passed to a separate vulnerability-research framework.

The framework is implemented in a single Python file using CrewAI and Ghidra MCP. Model providers, target paths, Ghidra connections, execution limits, and output directories are configurable through environment variables.

**Static analysis only:** The framework does not execute the target, use a debugger, or perform runtime analysis. Questions requiring runtime investigation are collected in a separate handoff file.

## `reverse_engineering_flow.py`

Processes a binary that has already been opened and analyzed in Ghidra 12.2. It connects to Ghidra through `bethington/ghidra-mcp` and retrieves the program's metadata, functions, strings, imports, exports, references, data, and other available artifacts.

The extracted information is processed through 15 assembly lines. These cover target characterization, artifact extraction, string and API analysis, function reconstruction, call-graph construction, data and structure analysis, control-flow reconstruction, security-oriented analysis, attack-surface identification, memory-safety investigation, and cross-analysis association.

The framework ultimately constructs a structured knowledge base containing functions, relationships, data structures, control flow, security observations, evidence, and unresolved questions. It also generates a human-readable report and a dynamic-analysis handoff containing questions that cannot be answered through static analysis alone.

### Setup

Install the Python dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install crewai "crewai-tools[mcp]" mcp pydantic
```

Install [Ghidra 12.2](https://github.com/NationalSecurityAgency/ghidra) and configure [bethington/ghidra-mcp](https://github.com/bethington/ghidra-mcp) according to its installation instructions. Open the target binary in Ghidra and allow automatic analysis to finish before running the framework.

The Ghidra MCP plugin runs an HTTP server inside Ghidra, by default at `127.0.0.1:8089`. The Python bridge connects to this server and exposes its functionality through MCP.

Verify that the Ghidra plugin is running:

```bash
curl http://127.0.0.1:8089/check_connection
```

Configure the model:

```bash
# The model to use, as a CrewAI/LiteLLM model string.
export LLM_MODEL="openai/gpt-4o-mini"
export LLM_API_KEY="sk-..."

# Only for an OpenAI-compatible endpoint (LiteLLM proxy, OpenRouter, vLLM, Ollama).
# With this set, write the model name exactly as the endpoint lists it.
export LLM_BASE_URL="https://your-proxy.example.com"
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

Configure the Ghidra MCP connection.

By default, the framework launches the stdio bridge itself:

```bash
export GHIDRA_MCP_URL="http://127.0.0.1:8089"
export GHIDRA_MCP_COMMAND="bridge-mcp-ghidra --transport stdio"
```

Alternatively, connect to an already-running streamable-HTTP bridge:

```bash
export GHIDRA_MCP_HTTP_URL="http://127.0.0.1:8081/mcp"
```

Optional configuration:

```bash
export OUTPUT_PATH="./reverse_engineering_output"  # Default output directory.
export CONCURRENCY=5                               # Maximum concurrent tasks.
export MAX_RETRIES=2                               # Maximum retries.
export TASK_TIMEOUT=120                            # Operation timeout in seconds.
export MAX_FUNCTIONS=200                            # Maximum functions to process.
export MAX_STRINGS=4000                             # Maximum strings to process.
export ALLOW_LLM_INTERP=1                           # Set to 0 for deterministic-only processing.
```

Run the framework:

```bash
python reverse_engineering_flow.py
```

### How it works

The framework is organized into 15 stations. Each station initializes one or more assembly lines, which contain ordered operations with stable identifiers. Some operations execute once for the entire target, while others create reusable task instances for individual objects, such as functions, strings, and imports.

| # | Assembly line | ID range | What happens |
|---|---|---|---|
| 1 | Target acquisition and characterization | T001–T052 | Validates the target, calculates its hash, identifies its format, architecture, platform, compiler, entry point, protections, and builds the target manifest. |
| 2 | Ghidra program and artifact extraction | G001–G090 | Retrieves program metadata, sections, memory regions, functions, symbols, imports, exports, references, data, globals, and dependencies. |
| 3 | String processing | S001–S116 | Extracts, normalizes, filters, deduplicates, categorizes, and maps strings to their references and surrounding context. Designated workers interpret and verify relevant strings. |
| 4 | Import and API processing | I001–I092 | Identifies imported APIs, classifies their functionality and security relevance, and maps their callers and call contexts. |
| 5 | Function processing | F001–F215 | Reconstructs functions through signature, parameter, variable, operation, constant, call, branch, and error-path analysis. Workers interpret function behavior and verify the resulting claims. |
| 6 | Call graph and relationship processing | R001–R071 | Resolves program entities, identifies caller/callee relationships, constructs the call graph, and performs graph analysis. |
| 7 | Data and structure reconstruction | D001–D089 | Analyzes data types, structures, fields, references, and interactions with program state. |
| 8 | Static control-flow reconstruction | C001–C085 | Extracts basic blocks, branches, loops, switches, and exceptions, constructs control-flow graphs, and maps execution paths. |
| 9 | Security-oriented static reverse engineering | SEC001–SEC108 | Collects security-relevant operations, identifies input sources and validation mechanisms, maps sensitive sinks, and constructs security observations. |
| 10 | External interfaces and attack surface | A001–A092 | Identifies external interfaces, input sources, parsers, trust boundaries, callers, and statically reachable functionality. |
| 11 | Memory-safety investigation | M001–M097 | Examines memory operations, buffer context, length calculations, validation, operation ordering, and input influence. |
| 12 | Cross-analysis association | X001–X070 | Connects findings across assembly lines, identifies conflicting or missing evidence, dispatches verification tasks, and reconciles results. |
| 13 | Knowledge-base construction | K001–K120 | Normalizes and stores findings, entities, relationships, and evidence in SQLite, checks referential integrity, calculates coverage, and generates the JSON knowledge base. |
| 14 | Report generation | RP001–RP055 | Retrieves the knowledge base, prepares report sections, generates deterministic and narrative content, and validates the final report. |
| 15 | Dynamic-analysis handoff | H001–H028 | Extracts unresolved runtime questions, constructs investigation items, and serializes them for a future dynamic-analysis framework. |

### Operation architecture

Each assembly line is composed of small operations rather than large, independent analytical tasks. Every operation has a stable ID, defined role, input, output, transformation, dependency position, validation, failure behavior, and evidence provenance.

Operations are registered once and instantiated for each applicable object. For example, the function-processing assembly line is reused for every function in the binary. It does not create a separate agent definition for every function.

Execution is handled by an asynchronous, dependency-aware engine with bounded concurrency, retries, timeouts, SQLite persistence, caching, and failure isolation. Every operation records its status, allowing the framework to track actual execution coverage.

There are two types of executors:

- **Dedicated analytical executors:** Handle operations requiring substantive logic, such as Ghidra retrieval, hashing, pattern matching, API classification, function and branch extraction, call-graph construction, interpretation, verification, knowledge-base construction, and report generation.
- **Role-family executors:** Handle repeatable mechanical operations such as extraction, normalization, filtering, validation, insertion, and serialization. A shared executor performs the concrete transformation specified by each operation's role.

This allows the framework to maintain approximately 1,380 independently identifiable operations without duplicating hundreds of nearly identical implementations.

### Deterministic processing and LLM workers

The framework separates operations that can be performed deterministically from those requiring interpretation.

**Python handles:**
- File operations, hashing, and metadata extraction.
- Ghidra artifact retrieval.
- Parsing, normalization, filtering, and deduplication.
- Pattern matching and fixed-taxonomy classification.
- Function operation and branch extraction.
- Relationship and call-graph construction.
- Record creation, schema validation, and serialization.
- SQLite persistence, caching, and coverage tracking.

**LLM workers handle:**
- String interpretation.
- API interpretation.
- Function behavior interpretation.
- Call and branch interpretation.
- Structure interpretation.
- Security and attack-surface interpretation.
- Claim verification.

The LLM is never responsible for determining the assembly-line methodology or reproducing information that Ghidra already provides. Its tasks are narrowly defined, and outputs are validated before being accepted.

Model configuration is centralized in `get_llm()`, allowing different providers to be used without changing the assembly lines or operation definitions. Setting `ALLOW_LLM_INTERP=0` disables model interpretation and runs the deterministic portions of the framework.

### Output

All results are saved under `OUTPUT_PATH`:

| File | Description |
|---|---|
| `target_manifest.json` | Target identity, hash, format, architecture, and metadata. |
| `knowledge_base.json` | Complete machine-readable reconstruction of the target. |
| `reverse_engineering_report.md` | Human-readable report containing 22 analysis sections. |
| `dynamic_analysis_handoff.json` | Unresolved questions and investigation targets for runtime analysis. |
| `tasks.sqlite` | Operation state, execution history, cached results, raw evidence, and knowledge-base tables. |

The JSON knowledge base preserves stable IDs and relationships between entities. A downstream framework can navigate from an external interface to its input sources, functions, callers, operations, validation mechanisms, sensitive sinks, and supporting evidence.

Evidence records distinguish raw evidence, extracted facts, normalized facts, classifications, relationships, interpretations, verified claims, unverified claims, inferences, and unknowns. Each record retains its originating tool, operation, and relevant function or address.

The Markdown report summarizes the knowledge base rather than embedding large amounts of raw decompilation. Security observations are presented as investigation leads, not confirmed vulnerabilities.

### Resume and caching

Task state is persisted in `tasks.sqlite` as the framework runs. Re-running with the same `OUTPUT_PATH` reuses completed task instances and cached extraction results, allowing interrupted runs to resume without repeating all previous work.

Deterministic Ghidra requests are cached by tool name and parameters. Repeated requests for the same information can therefore use existing results instead of issuing additional MCP calls.

Failures are isolated wherever possible. A failure in one object does not automatically stop the processing of other objects, and operation-level and object-level retries are handled by the execution engine.
