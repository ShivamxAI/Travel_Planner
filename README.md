# 🌍 AI Travel Planner (Multi-Agent System)

An intelligent, terminal-based travel planning assistant built using a **Multi-Agent Architecture**. Powered by LangChain, LangGraph, and Google's Gemini 2.5 Flash, this system orchestrates multiple specialized AI agents to collaborate and generate comprehensive, day-by-day travel itineraries with budget estimates.

## ✨ Features

* **Multi-Agent Orchestration:** Uses LangGraph to seamlessly pass state and context between distinct AI roles.
* **Specialized AI Agents:** Instead of relying on a single generic prompt, the workload is divided among experts (Destination, Itinerary, Budget, and Coordination).
* **High-Speed Inference:** Powered by Google's state-of-the-art `gemini-2.5-flash` model for rapid responses.
* **Markdown Output:** Automatically compiles the final travel plan into a clean, readable Markdown format.

## 🧠 System Architecture

The project utilizes a Directed Acyclic Graph (DAG) state machine to manage the workflow. The shared `TravelState` is passed sequentially through four agents:

1. **🗺️ Destination Expert:** Analyzes the user's vibe/request and suggests 1-3 ideal locations.
2. **📅 Itinerary Planner:** Takes the chosen destinations and constructs a logical day-by-day schedule.
3. **💰 Budget Estimator:** Reviews the itinerary and calculates estimated costs for flights, hotels, food, and activities.
4. **📝 Travel Coordinator:** Compiles all previous outputs into a final, beautifully formatted travel document.

## 🛠️ Prerequisites

Before running the project, ensure you have the following installed:
* Python 3.9 or higher
* A free [Google Gemini API Key](https://aistudio.google.com/app/apikey)

## 🚀 Installation

1. **Clone the repository (or create your project folder):**
   ```bash
   mkdir multi-agent-planner
   cd multi-agent-planner
