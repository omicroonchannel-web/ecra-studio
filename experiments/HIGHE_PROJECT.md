# HighE — предельный Extreme Conv

**HighE** — новый эксперимент: максимально «конволюционная» ECRA. Без GRU,
с двумя большими мультимасштабными свёрточными стадиями в каждом блоке и с
полноконтекстным causal-ядром 193 на окне 192 токена.

## архитектура

`ECRA_HighE` (`ecra/highe.py`) = MTP-интерфейс ECRA + 6 блоков HighE, в каждом
**две** residual-стадии:

- **Stage A — local/dilated bank**: depthwise causal conv
  kernels `(3, 5, 9, 17, 33)`, dilations `(1, 2, 4, 8, 16)`;
- **Stage B — global/full-context bank**: kernels `(65, 129, 193)`, dilation 1.
  Ядро **193** при окне 192 видит весь доступный прошлый контекст;
- в каждой стадии: RMSNorm → мягкое смешивание всех свёрток через обучаемый
  `gate` → SwiGLU pointwise MLP (`pw_hidden_mult=2`) → LayerScale → residual;
- **GRU отсутствует полностью**, осталась чистая свёрточная сеть;
- 4 MTP-головы, d=384, `seq_len=192`, dropout 0.15;
- **12 939 696 параметров** (для сравнения: RetirBas 3.9 — 8 380 816; здесь
  ровно 12 свёрточных стадий = 2 × 6).

HighE реализует интерфейс `forward_all_heads`, поэтому обучается тем же
скриптом, что и QA Strong. Модель работает в полном окне, без потокового
кэша (огромные ядра не хранят conv-tail states).

## обучение

Запущено **с нуля** в `runs/highe/highe_v1`:

- все QA v1–v4: **7568 train-пар**;
- raw replay **2469 окон**: original 934 + simple non-QA 1535
  (включая train-сплиты `ungvar_text_ull_128kb` и `ungvar_dialogues_v1_54kb`);
- 12 эпох, 2844 шага, `lr=3e-4`, warmup 400, cosine до 5%, dropout 0.15,
  QA-batch 32, raw-batch 8, **length-bucketed** QA batches (bucket 16), seed 42;
- старт случайный; initial eval ≈6.9 по всем QA и raw (sel 13.83).

```powershell
python experiments\ungvar_qa_strong.py --arch highe --out runs\highe\highe_v1 `
  --epochs 12 --qa-batch-size 32 --raw-batch-size 8 --length-bucketed --bucket-width 16 `
  --d 384 --layers 6 --heads 4 --kernels 3 5 9 17 33 65 129 193 `
  --dilations 1 2 4 8 16 1 1 1 --swiglu --dropout 0.15 `
  --lr 3e-4 --warmup-steps 400 --min-lr-ratio 0.05 --eval-every 200 `
  --patience 10 --min-delta 1e-4 --seed 42 --threads 4
```

Проверено: загрузка через `load_model_from_checkpoint`
(`arch_variant="highe"`), наличие 12 свёрточных стадий и 0 GRU-параметров,
работа `forward_all_heads`, совпадение числа параметров.

## Результат (12 эпох, 2844 шага, best — последний шаг)

Обучение завершилось, но post-training логгер `conv_scale/gru_scale` упал с
`AttributeError` (у HighE шкалы лежат на двух стадиях, а не на блоке). Это
случилось уже **после сохранения `best.pt`**. Логгер исправлен для будущих
запусков, а финальные метрики восстановлены из чекпоинта скриптом
`experiments/finalize_highe.py` без переобучения.

Итоговые NLL (best.pt, шаг 2844):

| Метрика | RetirBas 3.9 | HighE |
|---|---:|---:|
| QA v1 val | **0.2787** | 0.2853 |
| QA v2 val | 0.1672 | **0.1513** |
| QA v3 detailed val | 0.4597 | **0.4316** |
| QA v4 simple val | 0.1079 | **0.0894** |
| raw val | 1.7804 | **1.5379** |
| QA v1 test | 0.48987 | **0.45552** |
| QA v2 test | 0.17112 | **0.15755** |
| QA v3 detailed test | 0.49552 | **0.43960** |
| QA v4 simple test | 0.10788 | **0.07776** |
| raw test | 1.80519 | **1.55271** |
| selection val | 2.0599 | **1.7973** |

HighE лучше 3.9 по **всем QA и raw NLL на test**, а на validation — по v2–v4,
raw и selection; только QA v1 val чуть хуже (`0.2853` против `0.2787`).
### Генерационная точность

| Test F1 / EM | RetirBas 3.9 | HighE |
|---|---:|---:|
| QA v1 | **0.7425 / 0.3030** | 0.7862 / 0.2576 |
| QA v2 | 0.8867 / 0.4502 | **0.8910 / 0.5206** |
| QA v3 detailed | 0.5719 / 0 | **0.7222 / 0** |
| QA v4 simple | **0.8716 / 0.5449** | 0.8663 / 0.5128 |
| weighted all-test | 0.8478 / 0.4221 | **0.8564 / 0.4296** |

HighE лучше по среднему F1/EM на всём test (F1 +0.0086, EM +0.0075;
400/931 vs 393/931 точных ответов), но не по каждому датасету: v1/v4 EM ниже,
основной выигрыш дают v2 и v3. HighE сохранён как **RetirBas 4.1**:
`saved_models/RetirBas-4.1/` и `.zip`, QA-режим `task="qa"`, алиас `4.1-qa`.
