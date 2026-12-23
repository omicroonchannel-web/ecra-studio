# RetirBas 1.0 — d=72, один слой

**RetirBas 1.0** — ECRA `d=72`, **1 слой**, 73 299 параметров, dropout 0.15.
Job Studio: `921657ccfc5b`, файл `вфефыуеь.txt`.

| Метрика | Значение |
|---|---:|
| Параметров | 73,299 |
| Архитектура | `d=72`, 1 слой, `dropout=0.15`, `seq_len=128` |
| Словарь | 265 BPE-токенов |
| Best val loss | **3.288840** |
| Test loss | **3.132692** |
| Test PPL | **22.9356** |
| Test bits/token | 4.5195 |
| Best step | 1743 |
| Прошло эпох | 263 / 281 (early stopping) |
| Обучение | 368.0 с на CPU |

## Сравнение

| Модель | Val loss | Test loss | Test PPL |
|---|---:|---:|---:|
| RetirBas 0.9 (дистиллят ансамбля 0.8) | 3.1434 | 2.9506 | 19.12 |
| **RetirBas 1.0 (d=72, 1 слой)** | **3.2888** | **3.1327** | **22.94** |
| RetirBas 0.9.5 (d=104, 1 слой) | 3.2940 | 3.1439 | 23.19 |
| RetirBas 0.6 (d=64, 1 слой) | 3.3478 | 3.1513 | 23.37 |
| RetirBas 0.8 (ансамбль 5 моделей) | 3.0289 | 2.8505 | 17.30 |

1.0 немного лучше 0.9.5 и 0.6: test loss — на `0.0112` ниже, чем у 0.9.5,
и на `0.0186` ниже, чем у 0.6. Но до RetirBas 0.9 и ансамбля 0.8 она
не дотягивает. Номер версии задан пользователем; по метрикам 0.9 остаётся
лучшей одиночной моделью.

## Конфигурация обучения

`epochs=281`, `batch_size=34`,
`lr=0.0003`, `weight_decay=0.01`,
`warmup_steps=100`, `eval_every=100`,
`patience=15`, `seed=42`,
`label_smoothing=0.0`.

Файлы: `best.pt`, `tokenizer.json`, `tokenized_ids.json`, `metrics.json`
(история обучения), `snapshot.json` (снимок задачи), `version.json` (SHA-256),
README.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-1.0/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```
