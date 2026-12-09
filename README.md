# CMPT 419 — Computational Humour Project

A Python-based dataset viewer for exploring pun jokes and their human annotations.


## Installation

**1. Clone the repository**

```bash
git clone https://github.com/dnechv/cmpt419_humour.git
cd cmpt419_humour
```

**2. Create a virtual environment**

```bash
python3 -m venv .venv
```

**3. Activate the virtual environment**

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

**4. Install dependencies**

```bash
python -m pip install -r requirements.txt
```

## Running the Dataset Viewer

Start the Streamlit application:

```bash
python -m streamlit run viewer.py
```

Open the local URL displayed in the terminal, usually:

http://localhost:8501

To stop the application, press `Ctrl+C`.

## Running It Again

After the initial installation, simply activate your virtual environment and start the viewer:

```bash
source .venv/bin/activate
python -m streamlit run viewer.py
```

## Running the RQ2 analysis

The RQ2 analysis tests whether correct identification of the pun word is associated with stronger semantic interpretation/context and explanation completeness for Gemini and ChatGPT. It reads the completed `Dataset` sheet in `data/cmpt_491_pun_collection_final.xlsx`.

```bash
python rq2.py
```

It creates a summary table, Mann-Whitney U test results, and one primary figure in `data/rq2_figures/`.
