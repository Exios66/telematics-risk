PY ?= python

.PHONY: help install install-run install-browser data facts report report-fast realdata figures site screenshots test lint check all clean
.DEFAULT_GOAL := help
# each step reads the previous one's outputs, so `make -j all` must still run them in order
.NOTPARALLEL:

help:               ## list the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:[^#]*## /\t/' | expand -t 20

install:            ## install the package with dev tools
	$(PY) -m pip install -e ".[dev]"

install-run:        ## the same, at the exact versions behind the committed reports
	$(PY) -m pip install -r requirements-run.txt -e ".[dev]"

install-browser:    ## add Playwright for the browser tests and screenshots
	$(PY) -m pip install -e ".[dev,browser]"
	$(PY) -m playwright install chromium

data:               ## download the dataset and verify its checksum
	$(PY) -m telematics_risk.data

facts:              ## day-one data facts quoted by the data card and case study
	$(PY) -m telematics_risk.datacard

report:             ## full run: CV tuning, 1,000 bootstraps (~20-30 min on a laptop)
	$(PY) -m telematics_risk.pipeline

report-fast:        ## quick run: fixed GBM settings, 100 bootstraps (~3 min)
	$(PY) -m telematics_risk.pipeline --fast

realdata:           ## real-data check on the Irish fleet set (downloads it, checksum verified)
	$(PY) -m telematics_risk.realdata

figures:            ## render PNG charts (light and dark) from reports/figures/data
	$(PY) -m telematics_risk.plots

site:               ## build the case-study page, memo and model card from the run's outputs
	$(PY) -m telematics_risk.site

screenshots:        ## README hero, panel and social-preview images (needs Playwright)
	$(PY) scripts/screenshots.py

test:               ## unit tests (browser tests run when Playwright is installed)
	$(PY) -m pytest

lint:               ## ruff
	$(PY) -m ruff check src tests scripts

check: lint test    ## lint, then the tests: what CI runs

all: data facts report realdata figures site  ## everything, from download to page (~20 min)

clean:              ## remove caches and build metadata
	rm -rf .pytest_cache .ruff_cache src/*.egg-info
