# Development Setup

## Shell Aliases (optional)

Add these to `~/.zshrc` or `~/.bashrc` for faster daily workflow:

```bash
# Daily workflow
alias mw='mirror watch --inbox ~/Library/Mobile\ Documents/com~apple~CloudDocs/Mirror/inbox/'
alias md='mirror dashboard'
alias ms='mirror enrich status'
alias ma='mirror audit'
alias mp='mirror analyze profile'

# Annotation workflow
alias mann='mirror interpret annotate --all'
alias mrev='mirror interpret review --session'

# Quick ingest (drag and drop a file path)
mi() { mirror ingest video "$1" --enrich-all; }

# Full pipeline on a file
mfull() { mirror ingest video "$1" --enrich-all && mirror interpret annotate --session $(mirror audit --last-session-id); }
```
