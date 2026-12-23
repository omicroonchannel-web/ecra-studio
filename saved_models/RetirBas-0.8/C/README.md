# RetirBas 0.8 C

**RetirBas 0.8 C** — новый участник seed-ансамбля **RetirBas 0.8**. Ансамбль состоит из
пяти моделей: неизменённой **RetirBas 0.6** (seed 42, «+1») и четырёх новых
**RetirBas 0.8 A–D** (seeds 43–46).

| Метрика | Значение |
|---|---:|
| Параметров | 60 099 |
| Архитектура | `d=64`, `n_layers=1`, `dropout=0.15`, `seq_len=128` |
| Seed | 45 |
| Best val loss | 3.278625 |
| Test loss | 3.077148 |
| Test perplexity | 21.6964 |
| Best step | 1536 |
| Эпох пройдено | 270 (early stopping) |

`best.pt` содержит веса, `model_config`, BPE-токенизатор и метаданные
`model_name = "RetirBas 0.8 C"`, `ensemble_name = "RetirBas 0.8"`, `ensemble_member = "C"`.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-0.8/C/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

Для качества ансамбля усредняются вероятности всех пяти моделей:
RetirBas 0.6 + эта модель + остальные участники A–D (см. `../README.md` и `../ensemble.json`).
