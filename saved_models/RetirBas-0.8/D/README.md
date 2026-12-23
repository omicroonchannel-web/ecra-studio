# RetirBas 0.8 D

**RetirBas 0.8 D** — участник seed-ансамбля **RetirBas 0.8** (5 моделей, seeds 42–46).
Это самостоятельная ECRA-модель; её веса соответствуют seed `45`.

| Метрика | Значение |
|---|---:|
| Параметров | 60 099 |
| Архитектура | `d=64`, `n_layers=1`, `dropout=0.15`, `seq_len=128` |
| Best val loss | 3.278625 |
| Test loss | 3.077148 |
| Test perplexity | 21.6964 |
| Best step | 1536 |
| Эпох пройдено | 270 (early stopping) |

`best.pt` содержит веса, `model_config`, BPE-токенизатор и метаданные
`model_name = "RetirBas 0.8 D"`, `ensemble_name = "RetirBas 0.8"`, `ensemble_member = "D"`.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-0.8/D/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

Для качества ансамбля нужно усреднять вероятности всех пяти моделей A–E — см.
`../README.md` и `../ensemble.json`.
