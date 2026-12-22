#!/usr/bin/env bash
# Double-click this in Finder to run the web control page.
cd "$(dirname "$0")"
exec ./livestack.sh --control "$@"
