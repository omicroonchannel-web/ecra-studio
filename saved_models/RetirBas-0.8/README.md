# RetirBas 0.8 — seed-ensemble 4 + 1

**RetirBas 0.8 — это ансамбль из пяти моделей, а не одна модель.**
На инференсе вероятности (softmax) пяти участников усредняются арифметически
перед выбором токена.

Ансамбль состоит из **неизменённой RetirBas 0.6** (seed 42, «+1») и четырёх
новых моделей **RetirBas 0.8 A–D** (seeds 43–46). RetirBas 0.6 сохраняет своё
старое имя и лежит в `../RetirBas-0.6/`; её чекпоинт не копировался и не
переименовывался.

| Участник | Seed | Best val loss | Test loss | Test PPL | Чекпоинт |
|---|---:|---:|---:|---:|---|
| **RetirBas 0.6** («+1», старое имя) | 42 | 3.347796 | 3.151258 | 23.3655 | `../RetirBas-0.6/best.pt` |
| **RetirBas 0.8 A** | 43 | 3.361472 | 3.152126 | 23.3857 | `A/best.pt` |
| **RetirBas 0.8 B** | 44 | 3.281377 | 3.076605 | 21.6847 | `B/best.pt` |
| **RetirBas 0.8 C** | 45 | 3.278625 | 3.077148 | 21.6964 | `C/best.pt` |
| **RetirBas 0.8 D** | 46 | 3.299918 | 3.105832 | 22.3278 | `D/best.pt` |

Новые участники A–D обучены с тем же токенизатором, архитектурой
(`d=64`, 1 слой, 60 099 параметров) и рецептом (`batch_size=38`, `lr=3e-4`,
`warmup=100`, `eval_every=100`, `patience=15`). Каждый их чекпоинт содержит
`model_name = "RetirBas 0.8 <буква>"`, `ensemble_name = "RetirBas 0.8"`,
`ensemble_member`, `ensemble_seed`. В `RetirBas 0.6/best.pt` по-прежнему
`model_name = "RetirBas 0.6"`.

## Метрики ансамбля

| Моделей | Состав | Val loss | Test loss | Test PPL |
|---:|---|---:|---:|---:|
| 1 | RetirBas 0.6 | 3.3478 | 3.1513 | 23.37 |
| 2 | + A | 3.1663 | 2.9734 | 19.56 |
| 3 | + B | 3.0871 | 2.8961 | 18.10 |
| 4 | + C | 3.0495 | 2.8645 | 17.54 |
| **5** | **+ D, весь ансамбль** | **3.028886** | **2.850466** | **17.2958** |

Итоговый ансамбль: `test_loss=2.850466`, `test_perplexity=17.2958`,
`test_bits_per_token=4.11235`, `val_loss=3.028886`. Параметров в сумме:
**300 495** (5 × 60 099). Инференс требует 5 forward-проходов и усреднения softmax.

## Состав папки

* `A/`, `B/`, `C/`, `D/` — четыре новых независимых чекпоинта; в каждом:
  `best.pt`, `tokenizer.json`, `tokenized_ids.json`, `metrics.json`, `version.json`
  (с SHA-256) и `README.md`;
* `ensemble.json` — манифест ансамбля: `baseline_plus_one` (RetirBas 0.6),
  участники A–D, метрики одиночных моделей, метрики ансамбля и все промежуточные
  префиксные ансамбли;
* этот `README.md`.

## Использование

Одна из новых моделей-участниц:

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-0.8/C/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

Старая RetirBas 0.6 по-прежнему запускается как раньше:

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-0.6/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

Для качества ансамбля нужно загрузить все пять чекпоинтов — RetirBas 0.6 и
A–D — и усреднить вероятности. Функция `ensemble_eval` в
`experiments/seed_ensemble.py` показывает, как это делается при оценке:

```python
from ecra import load_model_from_checkpoint

paths = ["saved_models/RetirBas-0.6/best.pt"] + [
    f"saved_models/RetirBas-0.8/{letter}/best.pt" for letter in "ABCD"
]
members = [load_model_from_checkpoint(path)[0] for path in paths]
# logits = [model(tokens)[0][:, -1, :] for model in members]
# probs = torch.stack([torch.softmax(x.float(), dim=-1) for x in logits]).mean(0)
```

Усреднять нужно именно вероятности, а не параметры: это пять независимых
моделей, а не одна с усреднёнными весами. Чекпоинты-источники для A–D лежат в
`runs/seed_ensemble/`, полные результаты эксперимента —
`experiments/seed_ensemble_retirbas06_result.json`.
