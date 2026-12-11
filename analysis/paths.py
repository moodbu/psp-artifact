"""All file locations. Defaults follow the artifact layout (analysis/ next to meta/, data/,
results/ and paper_source/). Each can be overridden by an environment variable:
PSP_RUNS  flight folders (meta.json [+ flight.ulg])
PSP_DATA  folder of processed <run>.npz files, used when a flight has no flight.ulg
PSP_OUT   results folder
PSP_PAPER paper folder (numbers.tex, figs/)"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.dirname(HERE)
ARTIFACT = os.path.isdir(os.path.join(UP, "meta"))          # running from the unpacked artifact
DEV = os.path.join(UP, "pxrun", "runs")                      # original development tree
RUNS = os.environ.get("PSP_RUNS", os.path.join(UP, "meta") if ARTIFACT else DEV)
DATA = os.environ.get("PSP_DATA", os.path.join(UP, "data") if ARTIFACT else "")
OUT = os.environ.get("PSP_OUT", os.path.join(UP, "results") if ARTIFACT else os.path.join(HERE, "results"))
PAPER = os.environ.get("PSP_PAPER", os.path.join(UP, "paper_source") if ARTIFACT else os.path.join(UP, "paper"))
