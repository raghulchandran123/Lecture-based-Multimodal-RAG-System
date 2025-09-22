
Moodle Lecture Q&A: A Local RAG Application
This project is a Retrieval-Augmented Generation (RAG) application that allows you to ask questions about a course's lecture recordings and receive answers based on the transcribed content. The entire application runs locally, ensuring your data remains private and secure.

How It Works
The project follows a simple, yet powerful, RAG workflow:

Data Extraction: The data_extraction.py script uses the Whisper library to transcribe audio recordings (.m4a files) into a single text document (all_text.txt). This process leverages GPU acceleration for efficiency.

Indexing: The rag_application.py script reads the transcribed text, splits it into smaller, manageable chunks using RecursiveCharacterTextSplitter, and creates vector embeddings for these chunks. These embeddings are then stored in a FAISS vector store for efficient semantic search.

RAG Pipeline: A RAG pipeline is constructed using LangChain. When you ask a question, the pipeline performs the following steps:

It uses the same embedding model to create a vector for your question.

It searches the FAISS vector store to retrieve the most relevant chunks of text from the lecture transcripts.

The retrieved text chunks are passed as context to a powerful, locally-run Large Language Model (LLM).

The LLM generates a concise, accurate answer based only on the provided context, preventing hallucinations.

Key Features
Completely Local: The entire application, from transcription to answer generation, runs on your local machine. No data is sent to external servers, guaranteeing privacy.

Offline Access: Once the initial data extraction and indexing are complete, the application can be used entirely offline.

Customizable: You can easily adapt the code to handle different audio formats, change the LLM or embedding model, and fine-tune the RAG pipeline for better performance.

Efficient: By using a GPU (via CUDA) for transcription and a FAISS vector store for retrieval, the application provides a fast and responsive user experience.

Tech Stack
Transcription: Whisper - A powerful, open-source speech-to-text model from OpenAI.

Programming Language: Python 3

Framework: LangChain - A framework for developing applications powered by LLMs.

Vector Store: FAISS - A library for efficient similarity search and clustering of dense vectors.

Embedding Model: Ollama with nomic-embed-text - A lightweight, local-first embedding model.

Large Language Model: Ollama with llama3.2 - A powerful open-source LLM running locally.

GPU Acceleration: CUDA (NVIDIA) is used to speed up the transcription process.

