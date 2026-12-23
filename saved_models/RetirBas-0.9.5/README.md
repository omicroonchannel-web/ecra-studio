# RetirBas 0.9.5 — широкая однослойная модель

**RetirBas 0.9.5** — обученная с нуля ECRA `d=104`, **1 слой**, 139 155 параметров,
dropout 0.15. Job Studio: `78a4a26a10e7`, файл `вфефыуеь.txt`.

| Метрика | Значение |
|---|---:|
| Параметров | 139 155 |
| Архитектура | `d=104`, 1 слой, `dropout=0.15`, `seq_len=128` |
| Словарь | 265 BPE-токенов |
| Best val loss | **3.293993** |
| Test loss | **3.143930** |
| Test PPL | **23.1948** |
| Test bits/token | 4.5357 |
| Best step | 1001 |
| Прошло эпох | 158 / 281 (early stopping) |
| Обучение | 288.6 с на CPU |

## Сравнение

| Модель | Val loss | Test loss | Test PPL |
|---|---:|---:|---:|
| RetirBas 0.9 (дистиллят ансамбля 0.8) | 3.1434 | 2.9506 | 19.12 |
| **RetirBas 0.9.5 (d=104, 1 слой)** | **3.2940** | **3.1439** | **23.19** |
| RetirBas 0.6 (d=64, 1 слой) | 3.3478 | 3.1513 | 23.37 |
| RetirBas 0.8 (ансамбль 5 моделей) | 3.0289 | 2.8505 | 17.30 |

0.9.5 лучше 0.6 по val на `0.0538`, но по test — лишь на `0.0073` loss
(PPL лучше примерно на 0.7%, в пределах шума). До RetirBas 0.9 и ансамбля 0.8
она не дотягивает; 0.9 остаётся лучшей одиночной моделью.

## Конфигурация обучения

`epochs=281`, `batch_size=34`, `lr=3e-4`, `weight_decay=0.01`,
`warmup_steps=100`, `eval_every=100`, `patience=15`, `seed=42`,
`label_smoothing=0.0`.

Файлы: `best.pt`, `tokenizer.json`, `tokenized_ids.json`, `metrics.json`
(история обучения), `snapshot.json` (снимок задачи), `version.json` (SHA-256),
README.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-0.9.5/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```
