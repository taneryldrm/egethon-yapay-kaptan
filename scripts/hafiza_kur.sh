#!/usr/bin/env bash
# .claude/hafiza/ altındaki proje hafızasını bu makinedeki Claude Code hafıza klasörüne kopyalar.
# Claude Code hafızayı ~/.claude/projects/<proje-yolu, / yerine -> /memory/ altında tutar.
set -euo pipefail
cd "$(dirname "$0")/.."
SLUG="$(pwd | sed 's#[/.]#-#g')"
HEDEF="$HOME/.claude/projects/$SLUG/memory"
mkdir -p "$HEDEF"
cp .claude/hafiza/*.md "$HEDEF/"
echo "Claude hafızası kopyalandı: $HEDEF"
