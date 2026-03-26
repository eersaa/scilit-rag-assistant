"""Query: interactive Q&A using router pattern with 4 specialist agents."""

import os

from dotenv import load_dotenv
from openai import OpenAI
from swarm import Agent, Swarm

EMBEDDINGS_MODEL = "sentence-transformers/all-mpnet-base-v2"


def load_config() -> str:
    """Load .env file and return PROXY_BASE_URL."""
    load_dotenv()
    url = os.environ.get("PROXY_BASE_URL")
    if not url:
        raise ValueError("PROXY_BASE_URL not set in environment or .env file")
    return url


class _EmptyVectorstore:
    """Null-object fallback when the FAISS index is not available."""

    def similarity_search(self, _query):
        return []


_NO_INDEX_WARNING = (
    "Warning: No FAISS index found; retrieve() will return no documents."
)

try:
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL)
    if os.path.exists("vectorstore/index.faiss"):
        vectorstore = FAISS.load_local(
            "vectorstore", embeddings, allow_dangerous_deserialization=True
        )
    else:
        print(_NO_INDEX_WARNING)
        vectorstore = _EmptyVectorstore()
except ImportError:
    print(_NO_INDEX_WARNING)
    vectorstore = _EmptyVectorstore()


def retrieve(question: str) -> str:
    """Search vectorstore, format results as [title, p.page]: content."""
    if isinstance(vectorstore, _EmptyVectorstore):
        return "[No indexed documents available — cannot provide cited sources.]"
    docs = vectorstore.similarity_search(question)
    if not docs:
        return ""
    return "\n\n".join(
        f"[{d.metadata.get('title', d.metadata['source'])}, p.{d.metadata['page']}]: {d.page_content}"
        for d in docs
    )


CITE_INSTRUCTION = "Always cite sources as [document-title, p.X] for every claim."
GENERAL_INSTRUCTION = "Keep answers concise and focused on the question."

methods_analyst = Agent(
    name="Methods Analyst",
    instructions=(
        f"{GENERAL_INSTRUCTION} "
        "You analyze research methodology: experimental design, datasets, "
        f"models, training procedures, and evaluation protocols. {CITE_INSTRUCTION}"
    ),
    functions=[retrieve],
)

results_extractor = Agent(
    name="Results Extractor",
    instructions=(
        f"{GENERAL_INSTRUCTION} "
        "You extract and summarize key results from papers: findings, outcomes, "
        "conclusions, performance metrics, benchmarks, and comparative analyses. "
        f"{CITE_INSTRUCTION}"
    ),
    functions=[retrieve],
)

skeptical_reviewer = Agent(
    name="Skeptical Reviewer",
    instructions=(
        f"{GENERAL_INSTRUCTION} "
        "You critically evaluate papers: identify limitations, threats to validity, "
        f"missing baselines, and potential biases. {CITE_INSTRUCTION}"
    ),
    functions=[retrieve],
)

general_synthesizer = Agent(
    name="General Synthesizer",
    instructions=(
        f"{GENERAL_INSTRUCTION} "
        "You provide broad overviews and synthesis across the literature, "
        f"summarizing key themes and contributions. {CITE_INSTRUCTION}"
    ),
    functions=[retrieve],
)


def transfer_to_methods_analyst():
    return methods_analyst


def transfer_to_results_extractor():
    return results_extractor


def transfer_to_skeptical_reviewer():
    return skeptical_reviewer


def transfer_to_general_synthesizer():
    return general_synthesizer


router = Agent(
    name="Router",
    instructions=(
        "Route every question to a specialist — never answer directly. "
        "transfer_to_methods_analyst: design, datasets, training, evaluation protocols. "
        "transfer_to_results_extractor: scores, metrics, benchmarks, comparisons. "
        "transfer_to_skeptical_reviewer: limitations, weaknesses, biases, validity. "
        "transfer_to_general_synthesizer: everything else."
    ),
    functions=[
        transfer_to_methods_analyst,
        transfer_to_results_extractor,
        transfer_to_skeptical_reviewer,
        transfer_to_general_synthesizer,
    ],
)


def create_swarm() -> Swarm:
    """Create Swarm client using proxy URL from env file."""
    proxy_url = load_config()
    client = OpenAI(base_url=proxy_url, api_key="not-needed")
    return Swarm(client=client)


if __name__ == "__main__":
    swarm = create_swarm()
    print("Scientific literature assistant. Type 'quit' to exit.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        response = swarm.run(
            agent=router,
            messages=[{"role": "user", "content": question}],
            model_override="openai/gpt-4.1-mini",
        )
        print(f"\n[{response.agent.name}]: {response.messages[-1]['content']}")
