# RetirBas 1.5 A

**RetirBas 1.5 A** — новый участник seed-ансамбля **RetirBas 1.5**. Ансамбль состоит из
пяти d=256 однослойных моделей: неизменённой **RetirBas 1.1.5** (seed 42, «+1»)
и четырёх новых **RetirBas 1.5 A–D** (seeds 43–46).

| Метрика | Значение |
|---|---:|
| Параметров | 731,651 |
| Архитектура | `d=256`, 1 слой, `dropout=0.10`, `seq_len=128`, vocab265 |
| Seed | 43 |
| Best val loss | 3.201905 |
| Test loss | 3.072567 |
| Test PPL | 21.5973 |
| Best step | 369 |
| Эпох пройдено | 55 (early stopping) |

`best.pt` содержит веса, `model_config`, BPE-токенизатор и метаданные
`model_name = "RetirBas 1.5 A"`, `ensemble_name = "RetirBas 1.5"`, `ensemble_member = "A"`.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-1.5/A/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

Для качества ансамбля усредняются вероятности всех пяти моделей:
RetirBas 1.1.5 + эта модель + остальные участники A–D (см. `../README.md` и `../ensemble.json`).
