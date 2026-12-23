#!/usr/bin/env python
"""Запуск локальной ECRA Studio: загрузка .txt → BPE → обучение с графиком.

Пример:
    python serve_studio.py
    python serve_studio.py --port 8765 --no-open
"""

from ecra.studio import main

if __name__ == "__main__":
    raise SystemExit(main())
