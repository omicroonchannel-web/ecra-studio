#!/usr/bin/env python
"""Отдельная программа: любой .txt → собственный BPE → токенизация → обучение ECRA.

Пример:
    python train_bpe.py --input corpus.txt --out runs/bpe
    python -m ecra generate --checkpoint runs/bpe/best.pt --prompt "Начало"
"""

from ecra.bpe_pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
