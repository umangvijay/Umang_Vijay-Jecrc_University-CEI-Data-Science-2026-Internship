# Data science internship · JECRC University

This repository contains eight weekly notebooks and **Fluid Analyst**, a Streamlit data science assistant. The notebooks are independent exercises. The major project combines schema inspection, document retrieval and code execution in one application.

## Explore the work

- Open the numbered notebooks in the repository root to review the weekly exercises in sequence.
- Start with the [major project guide](Umang_vijay-Jecrc_University_Major_project/README.md) for model configuration and the application workflow.
- Inspect [core modules](Umang_vijay-Jecrc_University_Major_project/core/) for the agent, model interface, retrieval pipeline, schema analyzer and execution sandbox.
- Review the [reference corpus](Umang_vijay-Jecrc_University_Major_project/docs_corpus/) and [retrieval notebook](Umang_vijay-Jecrc_University_Major_project/notebooks/rag_self_correction_test.ipynb) together.

## Launch the application

```bash
cd Umang_vijay-Jecrc_University_Major_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The activation command above is for macOS and Linux. Keep provider credentials in local configuration. Use a disposable environment and sample data when evaluating generated code. Check generated calculations against known results before relying on them.
