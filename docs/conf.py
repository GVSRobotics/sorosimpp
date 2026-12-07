# Sphinx configuration of the documentation.
#   pip install -r docs/requirements.txt      (and doxygen on PATH)
#   sphinx-build -W --keep-going -b html docs docs/_build/html

import os
import subprocess
from pathlib import Path

DOCS = Path(__file__).resolve().parent

# -- Project information ---------------------------------------------------

project = "SoRoSim++"
copyright = "2026, The SoRoSim++ authors"
author = "The SoRoSim++ authors"

# -- General configuration -------------------------------------------------

extensions = [
    "myst_parser",
    "breathe",
    "sphinx.ext.githubpages",
    "sphinx_design",      # cards, grids, buttons
    "sphinx_copybutton",  # copy button on code blocks
]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]  # $...$ math, as GitHub renders it
myst_heading_anchors = 3

root_doc = "index"
source_suffix = {".md": "markdown"}
exclude_patterns = [
    "_build",
    "README.md",  # the landing page as GitHub shows it; index.md includes it
    "Thumbs.db",
    ".DS_Store",
    ".venv",
    "papers",
    "slides",
]

# -- API reference: doxygen's XML, read by breathe --------------------------

(DOCS / "_build" / "doxygen").mkdir(parents=True, exist_ok=True)
subprocess.run([os.environ.get("DOXYGEN", "doxygen"), "Doxyfile"], cwd=DOCS, check=True)

breathe_projects = {"sorosimpp": str(DOCS / "_build" / "doxygen" / "xml")}
breathe_default_project = "sorosimpp"
breathe_default_members = ("members", "undoc-members")
cpp_maximum_signature_line_length = 90
# Every header reopens namespace sorosimpp.
suppress_warnings = ["duplicate_declaration.cpp"]

# -- HTML output -----------------------------------------------------------

html_theme = "furo"
html_title = "SoRoSim++"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["default-light.js"]  # light theme unless the reader picked another
html_extra_path = ["hurdf.xsd", "world.xsd"]
pygments_style = "friendly"
pygments_dark_style = "github-dark"
html_theme_options = {
    "top_of_page_buttons": [],  # no "view/edit this page" buttons
    "source_repository": "https://github.com/GVSRobotics/sorosimpp/",
    "source_branch": "main",
    "source_directory": "docs/",
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/GVSRobotics/sorosimpp",
            "html": '<svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16"><path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path></svg>',
            "class": "",
        },
    ],
    "light_css_variables": {
        "color-brand-primary": "#0f766e",
        "color-brand-content": "#0f766e",
        "color-brand-visited": "#0f766e",
    },
    "dark_css_variables": {
        "color-brand-primary": "#5eead4",
        "color-brand-content": "#5eead4",
        "color-brand-visited": "#5eead4",
    },
}
