---
title: SnapDock
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
---

# SnapDock

**Inspect. Generate. Deploy.**

SnapDock safely inspects public (or token-authorized) Hugging Face model repositories using HTTP Range 206 header reads and REA (`rea-agents`), estimates hardware requirements (RAM, GPU VRAM, disk), generates a validated Gradio app (`app.ipynb` + `requirements.txt` + `report.md`), and supports deployment to **Google Colab** or **Local** environments.

## Hosted vs. Local Features
* **Hosted (Hugging Face Spaces):** Inspect Hugging Face models, generate reports/notebooks, download `.zip` bundles, use External API Key LLM providers (OpenAI, Groq, OpenRouter, Gemini), and deploy to Google Colab. Local host execution is disabled (`DISABLE_LOCAL_DEPLOY=1`).
* **Local (`start_project.bat`):** Full support for local `.venv` Gradio deployments, local Ollama, and OpenCode CLI.
