# RetirBas 4.1 — HighE (предельный Extreme Conv)

**RetirBas 4.1** — это обученная с нуля HighE: **без GRU**, 6 HighE-блоков ×
2 чисто свёрточные residual-стадии = 12 conv-стадий, **12 939 696 параметров**.
Токенизатор RetirBas 2.0 (vocab798), `seq_len=192`, 4 MTP-головы.

## Архитектура

- local/dilated bank: kernels `3,5,9,17,33`, dilations `1,2,4,8,16`;
- global/full-context bank: kernels `65,129,193`, dilation 1 — ядро 193
  покрывает весь контекст окна 192;
- каждая стадия: RMSNorm → обучаемый softmax-гейт по свёрткам → SwiGLU →
  LayerScale → residual;
- **GRU отсутствует полностью**.

## Обучение

12 эпох, 2844 шага с нуля на всех QA v1–v4 (7568 train-пар) + raw replay
2469 окон (original, simple non-QA, train-сплиты текста и диалогов);
`lr=3e-4`, warmup 400, cosine до 5%, length-bucketed QA batches, seed 42.
Лучший чекпоинт — последний шаг.

## Метрики

| NLL | RetirBas 3.9 | **RetirBas 4.1 (HighE)** |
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

### Генерационная точность (greedy F1 / EM)

| Test | RetirBas 3.9 | **RetirBas 4.1 (HighE)** |
|---|---:|---:|
| QA v1 | **0.7425 / 0.3030** | 0.7862 / 0.2576 |
| QA v2 | 0.8867 / 0.4502 | **0.8910 / 0.5206** |
| QA v3 detailed | 0.5719 / 0 | **0.7222 / 0** |
| QA v4 simple | **0.8716 / 0.5449** | 0.8663 / 0.5128 |
| token-weighted all-test | 0.8478 / 0.4221 | **0.8564 / 0.4296** |

По среднему F1/EM на всём test HighE лучше 3.9 (F1 +0.0086, EM +0.0075);
агрегированный EM = **0.4296** против **0.4221** (400/931 против 393/931).
QА-режим включён: `task="qa"`, алиас `4.1-qa`. HighE лучше 3.9 по всем
QA и raw NLL на test; на validation лучше по v2–v4 и raw, но по QA v1 чуть хуже.
Не покомпонентно лучше: v1 и v4 EM ниже, зато v2 и v3 дают основной выигрыш.

## Происхождение

Обучение (`runs/highe/highe_v1/best.pt`) завершилось успешно и сохранило
чекпоинт, но post-training логгер упал на отсутствии `conv_scale/gru_scale` у
HighE-блоков. Логгер исправлен, финальные NLL восстановлены
`experiments/finalize_highe.py` без переобучения. Смотри
[experiments/HIGHE_PROJECT.md](../../experiments/HIGHE_PROJECT.md).
