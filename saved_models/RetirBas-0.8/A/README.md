# RetirBas 0.8 A

**RetirBas 0.8 A** — участник seed-ансамбля **RetirBas 0.8** (5 моделей, seeds 42–46).
Это самостоятельная ECRA-модель; её веса соответствуют seed `42`.

| Метрика | Значение |
|---|---:|
| Параметров | 60 099 |
| Архитектура | `d=64`, `n_layers=1`, `dropout=0.15`, `seq_len=128` |
| Best val loss | 3.347796 |
| Test loss | 3.151258 |
| Test perplexity | 23.3655 |
| Best step | 1560 |
| Эпох пройдено | 274 (early stopping) |

`best.pt` содержит веса, `model_config`, BPE-токенизатор и метаданные
`model_name = "RetirBas 0.8 A"`, `ensemble_name = "RetirBas 0.8"`, `ensemble_member = "A"`.

```powershell
python -m ecra generate --checkpoint saved_models/RetirBas-0.8/A/best.pt `
  --prompt "Lotatuna" --max-new-tokens 64 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

Для качества ансамбля нужно усреднять вероятности всех пяти моделей A–E — см.
`../README.md` и `../ensemble.json`.
