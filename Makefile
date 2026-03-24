.PHONY: install dev test watch dashboard lint

# First-time setup
install:
	pip install -e ".[all-enrichments,interpret,tools]" --break-system-packages

# Dev install with test deps
dev:
	pip install -e ".[all-enrichments,interpret,tools,dev]" --break-system-packages

# Run all tests
test:
	python -m pytest mirror/tests/ -v

# Verify all Python files compile
check:
	find mirror/ -name "*.py" -exec python -m py_compile {} +
	@echo "All files compile."

# Start the inbox watcher (iCloud Drive path — adjust for your system)
watch:
	mirror watch --inbox "$(HOME)/Library/Mobile Documents/com~apple~CloudDocs/Mirror/inbox/"

# Start the dashboard
dashboard:
	mirror dashboard

# Run enrichment on all sessions missing data
enrich:
	mirror enrich run --all --features all

# Annotate all unannotated sessions
annotate:
	mirror interpret annotate --all

# Full pipeline: enrich everything, then annotate everything
pipeline:
	mirror enrich run --all --features all
	mirror interpret annotate --all
	mirror analyze profile

# Show project status
status:
	@echo "=== Enrichment Status ==="
	@mirror enrich status
	@echo ""
	@echo "=== Audit ==="
	@mirror audit
