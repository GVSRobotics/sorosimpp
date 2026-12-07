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
html_extra_path = ["hurdf.xsd", "world.xsd"]
pygments_style = "friendly"
pygments_dark_style = "github-dark"
html_theme_options = {
    "top_of_page_buttons": [],  # no "view/edit this page" buttons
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
