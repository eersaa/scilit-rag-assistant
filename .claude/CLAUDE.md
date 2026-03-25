# Scientific literature RAG assistant

## Project Overview

RAG-enabled scientific literature assistant. Two main scripts:
- `indexer.py` — processes PDFs → text chunks → embeddings → FAISS vector store
- `query.py` — interactive Q&A using router pattern with 4 specialist agents

## Architecture

```
PDFs → indexer.py → [pypdf extract → LangChain split → sentence-transformers embed → FAISS store]

User question → query.py → Router Agent → {Methods Analyst | Results Extractor | Skeptical Reviewer | General Synthesizer}
                                ↕                              ↕
                          gpt-4.1-mini (via proxy)       FAISS retrieval
```

- Router + 4 specialist agents implemented via OpenAI Swarm (preferred) or LangChain
- Each agent cites document name and page number
- LLM calls go through proxy API (URL in `env` file, never commit)
- Embeddings model: `sentence-transformers/all-mpnet-base-v2`

## Proxy API

All LLM requests go through a proxy to OpenRouter. See `proxy-test.py` for usage example.

## **Important** Development Workflow

Update `Tasklist.md` for Todo items, done task history and future improvements. 

When you are creating a plan, implementing or fixing issue always use following approach:
1. Make sure that ALL fast tests pass. Ask user what to do if they fail.
2. Write or edit acceptance tests for the described behavior in the current session plan.
3. Review acceptance tests with **system-architect**
4. Refactor, improve and simplify the acceptance tests based on the feedback.
5. Ask user to review the acceptance tests
6. Commit changes to acceptance tests.
7. Implementation with red-green-refactor loop
   1. **test-writer** - red - writes or edits integration and unit level tests covering behavior of the acceptance tests.
   2. **implementer** - green - creates the implementation making the tests pass.
   3. **reviewer** - refactor - lints, refactors for quality.
8. Review the project with **system-architect**, make changes based on feedback and run all tests suites.

## System design principles

- Modular design - break down a complex system into smaller, self-contained modules. Each module serves a specific purpose, can be maintained separately, and can be replaced with a more efficient alternative when needed.
- Abstraction and Simplifying complexity - Hide unnecessary details and expose essential functionalities. Create clear interfaces and reduce complexity of interactions between software modules.
- Cohesion - Keep related functionalities together to enhance maintainability and comprehensibility.
- Separation of concerns - Isolate different aspects of a system to focus on one job at a time. Break down code into small, independent units that handle specific tasks.
- Coupling and Managing dependencies - Prefer loose coupling, as it reduces the interdependencies between modules, making the system more flexible and easier to modify.

## Testing

Read `.claude/rules/testing.md`

## Key Dependencies

pypdf, langchain, sentence-transformers, faiss-cpu, openai-swarm, requests

## Python

- Control Python version with `mise`
- Use `uv` for package management.
