# RetirBas 1.1.5 — d=256, один слой

**RetirBas 1.1.5** — ECRA `d=256`, **1 слой**, 731 651 параметр,
`dropout=0.10`, словарь 265 (тот же, что у RetirBas 1.0).
Job Studio: `ae4951895199`, файл `вфефыуеь.txt`.

| Метрика | Значение |
|---|---:|
| Параметров | 731,651 |
| Архитектура | `d=256`, 1 слой, `dropout=0.10`, `seq_len=128` |
| Best val loss | **3.182964** (шаг 400) |
| Test loss | **3.031892** |
| Test PPL | **20.7364** |
| Test bits/token | 4.3741 |
| Эпох пройдено | 58 / 240 (early stopping) |
| Время | 351.5 с CPU |

## Сравнение

| Модель | Val loss | Test loss | Test PPL |
|---|---:|---:|---:|
| RetirBas 0.9 | 3.1434 | **2.9506** | **19.12** |
| RetirBas 1.1 | 3.1693 | 2.9915 | 19.92 |
| **RetirBas 1.1.5 (d=256)** | **3.1830** | **3.0319** | **20.74** |
| RetirBas 1.0 | 3.2888 | 3.1327 | 22.94 |
| RetirBas 0.9.5 | 3.2940 | 3.1439 | 23.19 |
| RetirBas 0.6 | 3.3478 | 3.1513 | 23.37 |
| RetirBas 0.8 (ансамбль 5 моделей) | 3.0289 | 2.8505 | 17.30 |

1.1.5 стала третьей по качеству одиночной моделью, но не обошла ни 0.9, ни 1.1.
После шага 400 val начал расти при падающем train (к концу ~1.60) — переобучение;
early stopping сработал на 58-й эпохе. Номер версии задан пользователем.

## Конфигурация обучения

`epochs=240`, `batch_size=28`,
`lr=0.0003`, `weight_decay=0.01`,
`dropout=0.1`, `warmup_steps=100`,
`eval_every=100`, `patience=15`,
`seed=42`.

Файлы: `best.pt`, `tokenizer.json`, `tokenized_ids.json`, `metrics.json`
(история обучения), `snapshot.json`, `version.json` (SHA-256), README.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-1.1.5/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```
