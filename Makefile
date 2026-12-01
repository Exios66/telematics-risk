PY ?= python

.PHONY: install data facts report report-fast realdata figures site screenshots test lint all clean
# each step reads the previous one's outputs, so `make -j all` must still run them in order
.NOTPARALLEL:

install:            ## install the package with dev tools
	$(PY) -m pip install -e ".[dev]"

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

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

all: data facts report realdata figures site

clean:
	rm -rf .pytest_cache .ruff_cache src/*.egg-info
