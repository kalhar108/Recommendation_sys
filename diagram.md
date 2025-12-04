graph TD
    subgraph Frontend Layer
        A[User Interface: Streamlit Frontend]
    end

    subgraph API Layer (Google Cloud Run - FastAPI Backend)
        B[API Gateway / Query Processor]
        B --> C{Hybrid Retrieval}
        C --> D[LLM Generation]
    end

    A -- HTTPS --> B

    C --> E[Neo4j Aura (Graph DB) - 10K entities]
    C --> F[FAISS Vector Index (Local) - 15K embeddings]
    D --> G[Groq API (Llama-3.1-70B)]
    
    style A fill:#D2EBF8,stroke:#333,stroke-width:2px
    style B fill:#C2F0C2,stroke:#333,stroke-width:2px
    style D fill:#C2F0C2,stroke:#333,stroke-width:2px
    style E fill:#F8D2D2,stroke:#333,stroke-width:2px
    style F fill:#F8D2D2,stroke:#333,stroke-width:2px
    style G fill:#F8D2D2,stroke:#333,stroke-width:2px
