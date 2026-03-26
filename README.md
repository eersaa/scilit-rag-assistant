# How to execute the scripts

Install dependencies and create a `.env` file with the proxy URL:

```bash
uv sync
echo 'PROXY_BASE_URL=<your-proxy-url>' > .env
```

Index the papers (PDFs in `papers/` directory):

```bash
uv run python indexer.py
```

Run the interactive Q&A:

```bash
uv run python query.py
```

Type questions at the prompt. Type `quit` to exit.

# File names

1. Attention Is All You Need - `NIPS-2017-attention-is-all-you-need-Paper.pdf`
2. Agent Design Patterns for Assistance Systems in various Domains – a Survey - `Agent_Design_Patterns_for_Assistance_Systems_in_Various_Domains_-_a_Survey.pdf`
3. On the Theoretical Limitations of Embeddingbased Retrieval - `2508.21038v2.pdf`

# Questions

1. What are the recommended ways of using vector embeddings for best performance?
2. What kind of datasets was used for embeddings?
3. What aspects of the topic need more research?
4. What are the best practices building an agent assistant system and what are things that should be avoided?
5. What kind of agent systems were identified in the research?
6. Is there uncertainty in the results about agent systems?
7. What was the most significant finding that enabled new transformer models?
8. What methods were used for finding attention mechanism?
9. What are the known limitations for model attention?

# Answers

## 1. What are the recommended ways of using vector embeddings for best performance?

[Methods Analyst]: For best performance in using vector embeddings, key recommendations include:

1. Embedding Dimension: Embedding dimension is crucial. Empirical and theoretical results show dimension requirements can be very high for complex retrieval tasks, often exceeding typical dimensions (~4096). Higher dimension may be needed to handle noise and preserve performance in practice.

2. Optimization: Direct optimization of embeddings via gradient descent (termed "free embedding" optimization) can find best-case performance but does not generalize to new datasets. This shows upper bounds on achievable performance but practical models must balance generalization [On the Theoretical Limitations of Embedding-Based Retrieval, pp.1,5].

3. Use normalized vectors and InfoNCE loss with full-batch training and negatives in batch for better optimization. Early stopping with no improvement over many iterations is recommended [p.5].

4. Understand inherent theoretical limitations in embedding models, such that some tasks cannot be solved perfectly by any embedding approach regardless of training data or model size.

In summary, best practices revolve around carefully selecting sufficiently high embedding dimensions, using robust loss and optimization strategies, but also recognizing fundamental limits of embedding representations for retrieval [pp.1,5].

## 2. What kind of datasets was used for embeddings?

[Methods Analyst]: The document does not specify particular named datasets used for training embeddings. Instead, it discusses theoretical and empirical experiments using synthetic or random datasets including:

- Random document and query matrices with unit vectors, optimized directly over target relevance (qrel) matrices to explore embedding capacity and limitations [On the Theoretical Limitations of Embedding-Based Retrieval, p.5].
- The experiments scale dataset difficulty by increasing the number of documents and query combinations to evaluate dimensionality requirements and model performance [p.5, p.9].
- It mentions "real-world datasets" in a general context but does not list specific datasets used [p.6].

Thus, the embeddings were analyzed primarily with controlled synthetic data and abstract experiments rather than real-world benchmark datasets, focusing on theoretical limitations and model capacity.

## 3. What aspects of the topic need more research?

[Skeptical Reviewer]: More research is needed on the dependencies between agent types and the domains or use cases for which assistance systems are applied, as well as how these relate to the level of automation in the system. Identifying these dependencies could improve understanding of how to coordinate assistance systems either centrally or decentrally across various domains [Agent Design Patterns for Assistance Systems in Various Domains - a Survey, p.2].

Additionally, research on the theoretical limitations of embedding-based retrieval models is ongoing, as current models may overfit and have unique properties compared to standard information retrieval datasets, suggesting new metrics and evaluation methods are needed [On the Theoretical Limitations of Embedding-Based Retrieval, p.11,18].

## 4. What are the best practices building an agent assistant system and what are things that should be avoided?

[Skeptical Reviewer]: Best practices in building an agent assistant system include:

1. Using multi-agent system (MAS) architectures tailored to the application's domain and level of automation. Different domains and automation levels influence MAS architecture choices [Agent Design Patterns for Assistance Systems in Various Domains - a Survey, p.1].

2. Identifying and implementing appropriate agent types. The surveyed literature identifies seven abstract agent types that can be mapped to roles within the assistance system architecture [Agent Design Patterns for Assistance Systems in Various Domains - a Survey, p.3].

3. Employing general design patterns based on application domain and automation level to facilitate systematic development and reuse [Agent Design Patterns for Assistance Systems in Various Domains - a Survey, p.1].

4. Choosing between centralized or decentralized coordination depending on the system requirements and agent types used [Agent Design Patterns for Assistance Systems in Various Domains - a Survey, p.2].

Things to avoid:

- Rigid architectures that do not adapt to domain-specific or automation-level requirements.
- Ignoring the coordination style (centralized vs decentralized), which affects system scalability and robustness.
- Overlooking the identification of proper agent roles and types, leading to inefficient or overly complex agent interactions.

The literature emphasizes that special cases not fitting identified patterns should be carefully analyzed to understand why different architectures were used, avoiding ad-hoc or unstructured system design [Agent Design Patterns for Assistance Systems in Various Domains - a Survey, p.3].

## 5. What kind of agent systems were identified in the research?

[Results Extractor]: The research identified seven abstract types of agent systems in assistance systems:

1. Algorithm-Agent: Focused on achieving objectives like optimization and evaluation by using necessary algorithms and data from other agents.
2. UI-Agent: Handles communication between the user and the assistance system through the user interface.
3. System-Component-Agent (active): Represents an active system component, including its interests, knowledge, and data within the assistance system.
4. System-Component-Agent (passive): Acts as a passive interface between the assistance system and external tools or components, translating and forwarding messages.
5. Database-Agent: Manages data or knowledge of a specific data source.
6. Aggregation-Agent: Aggregates knowledge from various sources.
7. (The seventh type is not fully listed in the excerpt provided.)

These agent types help differentiate functionalities and coordination within assistance systems in various domains [Agent Design Patterns for Assistance Systems in Various Domains - a Survey, pp.2-4].

## 6. Is there uncertainty in the results about agent systems?

[Skeptical Reviewer]: Yes, there is some uncertainty in the results regarding agent systems. The survey paper on agent design patterns for assistance systems mentions that only a limited number of papers in the field were reviewed and summarized, suggesting that future research is needed to investigate a larger number of approaches to verify the current observations. They consider the findings plausible but recognize the need for further validation and comparison with the work of other research groups. Additionally, the research methodology could be extended to include other aspects like different knowledge management techniques or knowledge representation forms [Agent Design Patterns for Assistance Systems in Various Domains - a Survey, p.5].

This indicates that while current results provide useful insights, they are not definitive and subject to validation and extension, reflecting uncertainty inherent in the current state of research.

## 7. What was the most significant finding that enabled new transformer models?

[General Synthesizer]: The most significant finding that enabled new transformer models was the introduction of the "attention" mechanism itself, specifically the multi-head self-attention. This was a departure from previous sequence models reliant on recurrence or convolutions. The new transformer architecture used self-attention to capture dependencies regardless of distance in the input sequence, vastly improving training efficiency and quality in tasks like machine translation.

Key innovations include:
- Replacing recurrent layers with self-attention layers that compute weighted combinations of input representations.
- Multi-head attention mechanisms that allow the model to jointly attend to information from different representation subspaces.
- Positional encoding to inject order information into the model since self-attention is permutation-invariant.
- Residual connections and layer normalization for stable training.

The resulting architecture substantially outperformed previous state-of-the-art models in translation accuracy (measured by BLEU scores) at a fraction of training cost and enabled scaling to larger models with billions of parameters, establishing the foundation for new transformer-based models [Attention is All you Need, pp.3, 8, 9].

## 8. What methods were used for finding attention mechanism?

[Methods Analyst]: The attention mechanism was found and formulated as "Scaled Dot-Product Attention." This method computes the dot product of query and key vectors, scales it by the square root of the key dimension, applies a softmax, and uses the result as weights for a weighted sum of values. This approach enables mapping a query and set of key-value pairs to an output vector.

Specifically, self-attention relates different positions of a single sequence to compute a representation of the sequence, allowing for parallel computation and better handling of long-range dependencies compared to recurrent or convolutional layers.

The Transformer model relies entirely on such self-attention mechanisms without using recurrent or convolutional networks. The attention function thus maps query, key, and value vectors to outputs by computing weights from the compatibility between queries and keys, then combining the values accordingly [Attention is All You Need, pp. 1-3, 6].

## 9. What are the known limitations for model attention?

[Skeptical Reviewer]: Known limitations of model attention, particularly in the context of the Transformer architecture, include:

1. Sensitivity to key dimension size: Reducing the size of the attention keys (d_k) can hurt model quality, affecting performance negatively [Attention is All you Need, p.9].

2. Complexity in averaging via single attention head: Using a single attention head leads to averaging, which inhibits the model's ability to jointly attend to multiple representation subspaces — multi-head attention overcomes this but adds complexity [p.4].

3. Large dot products in scaled dot-product attention can cause instability, requiring scaling factors for numerical stability [p.4].

Overall, the paper primarily discusses design choices and their trade-offs but does not extensively detail broader limitations of attention models such as computational cost, interpretability issues, or scalability challenges.

# Any additional comments (optional)
