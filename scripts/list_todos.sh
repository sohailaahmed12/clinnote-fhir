#!/usr/bin/env bash
# Usage: bash scripts/list_todos.sh [Sohaila|Yomna|Alyaa|ALL]
NAME="${1:-}"
if [ -z "$NAME" ]; then grep -rn "TODO\[" --include="*" . | grep -v ".git/" ; else grep -rn "TODO\[$NAME\]" . | grep -v ".git/"; fi
