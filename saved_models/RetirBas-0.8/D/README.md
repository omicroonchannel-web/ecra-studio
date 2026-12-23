# RetirBas 0.8 D

**RetirBas 0.8 D** — новый участник seed-ансамбля **RetirBas 0.8**. Ансамбль состоит из
пяти моделей: неизменённой **RetirBas 0.6** (seed 42, «+1») и четырёх новых
**RetirBas 0.8 A–D** (seeds 43–46).

| Метрика | Значение |
|---|---:|
| Параметров | 60 099 |
| Архитектура | `d=64`, `n_layers=1`, `dropout=0.15`, `seq_len=128` |
| Seed | 46 |
| Best val loss | 3.299918 |
| Test loss | 3.105832 |
| Test perplexity | 22.3278 |
| Best step | 1452 |
| Эпох пройдено | 257 (early stopping) |

`best.pt` содержит веса, `model_config`, BPE-токенизатор и метаданные
`model_name = "RetirBas 0.8 D"`, `ensemble_name = "RetirBas 0.8"`, `ensemble_member = "D"`.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-0.8/D/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

Для качества ансамбля усредняются вероятности всех пяти моделей:
RetirBas 0.6 + эта модель + остальные участники A–D (см. `../README.md` и `../ensemble.json`).
