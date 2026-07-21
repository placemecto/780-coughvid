SHELL := /bin/bash

NVM_DIR ?= $(HOME)/.nvm
NVM_INSTALL_VERSION := v0.40.4
NODE_VERSION := $(shell tr -d '[:space:]' < .nvmrc)

.PHONY: help web-node web-install web web-test web-build results train-wav2vec python-test test

help:
	@echo "Available targets:"
	@echo "  make web             Install requirements and open the Angular app"
	@echo "  make web-node        Install nvm and Node $(NODE_VERSION)"
	@echo "  make web-install     Install Angular npm dependencies"
	@echo "  make web-test        Run Angular tests once"
	@echo "  make web-build       Build the production Angular application"
	@echo "  make results         Regenerate webapp/public/data/results.json"
	@echo "  make train-wav2vec   Retrain the three Wav2Vec2 finalists"
	@echo "  make python-test     Run Python exporter tests"
	@echo "  make test            Run Python and Angular tests"

web-node:
	@if [ ! -s "$(NVM_DIR)/nvm.sh" ]; then \
		curl -o- "https://raw.githubusercontent.com/nvm-sh/nvm/$(NVM_INSTALL_VERSION)/install.sh" | bash; \
	fi
	@source "$(NVM_DIR)/nvm.sh" && nvm install "$(NODE_VERSION)" && nvm alias default "$(NODE_VERSION)"

web-install: web-node
	@source "$(NVM_DIR)/nvm.sh" && nvm use "$(NODE_VERSION)" >/dev/null && npm --prefix webapp install

web:
	@bash scripts/start_webapp.sh

web-test: web-node
	@source "$(NVM_DIR)/nvm.sh" && nvm use "$(NODE_VERSION)" >/dev/null && \
		if [ ! -d webapp/node_modules ]; then npm --prefix webapp install; fi && \
		npm --prefix webapp test -- --watch=false

web-build: web-node
	@source "$(NVM_DIR)/nvm.sh" && nvm use "$(NODE_VERSION)" >/dev/null && \
		if [ ! -d webapp/node_modules ]; then npm --prefix webapp install; fi && \
		npm --prefix webapp run build

results:
	@uv run python scripts/export_web_results.py

train-wav2vec:
	@uv run python scripts/train_wav2vec_finalists.py

python-test:
	@uv run python -m unittest discover -s tests -v

test: python-test web-test
