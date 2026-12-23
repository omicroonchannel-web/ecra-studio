#!/usr/bin/env python
"""Yttrium — отдельный движок запуска ECRA с выбором сохранённой модели.

Примеры:
    python yttrium.py list
    python yttrium.py generate --model "RetirBas 0.8" --prompt "Lotatuna"
    python yttrium.py serve --port 8767
"""

from ecra.yttrium import main

if __name__ == "__main__":
    raise SystemExit(main())
