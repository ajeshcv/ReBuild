# ReBuild

An AI-driven construction material recovery and intelligent reuse recommendation platform.

## About

ReBuild is a platform designed to help identify, assess and recover reusable materials from construction and demolition waste.

Construction activities generate a significant amount of waste, including concrete, bricks, wood, steel and glass. Many of these materials can be reused or recycled, but the process of identifying and assessing them is often carried out manually.

ReBuild aims to simplify this process using computer vision, deep learning and retrieval-augmented generation (RAG). The platform also includes a marketplace that connects suppliers of recovered construction materials with potential buyers.

## Features

- Construction material identification using object detection and instance segmentation.
- Image-based assessment of visible damage such as cracks, fragmentation and deformation.
- Human verification and physical measurements where required.
- Reuse and recycling recommendations based on technical documents and construction guidelines.
- Reference-supported recommendations using RAG.
- Marketplace for listing and discovering recovered construction materials.
- Buyer and supplier enquiries.
- Web and mobile application support.

## Technology Stack

| Component | Technology |
|---|---|
| Web Frontend | React.js |
| Mobile Application | Flutter |
| Backend | Java, Spring Boot |
| AI Service | Python, FastAPI |
| Computer Vision | YOLO, OpenCV |
| Deep Learning | PyTorch |
| RAG | LangChain |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS |
| Database | PostgreSQL |
| Recommendation Generation | LLM API |
| Version Control | Git, GitHub |

## System Overview

The system consists of a Spring Boot backend, a separate Python-based AI service, a React web application and a Flutter mobile application.

The AI service processes uploaded images to identify construction materials and assess their visible condition. The inspection results, along with human-verified information, are used by the recommendation engine to suggest possible reuse and recycling options.

PostgreSQL is used to manage application data, while FAISS supports document retrieval for the recommendation engine.

AI-generated recommendations are preliminary and are not a substitute for professional structural or material safety assessments.

## Project Structure

    ReBuild/
    ├── backend/           # Spring Boot backend
    ├── frontend/          # React web application
    ├── mobile/            # Flutter mobile application
    ├── ai-service/        # AI and RAG services
    ├── datasets/          # Model training datasets
    ├── knowledge-base/    # Reference documents for RAG
    ├── database/          # Database scripts
    ├── docs/              # Project documentation
    ├── .gitignore
    └── README.md

## Getting Started

### Prerequisites

- Java 21
- Python
- Node.js and npm
- Flutter SDK
- PostgreSQL
- Git

### Clone the Repository

    git clone <repository-url>
    cd ReBuild

### Run the Backend

Navigate to the backend directory.

    cd backend

On Windows:

    .\mvnw.cmd spring-boot:run

On Linux or macOS:

    ./mvnw spring-boot:run

The backend runs on `http://localhost:8080`.

To verify that the backend is running, visit:

    http://localhost:8080/api/health

Setup instructions for the remaining services will be added as development progresses.

## Project Objective

The main objective of ReBuild is to improve construction material recovery, reduce unnecessary waste and encourage sustainable construction practices through AI-assisted inspection and knowledge-supported reuse recommendations.

## Author

**Ajesh C V**

Master of Computer Applications (MCA)

Developed as part of the final-year MCA main project.
