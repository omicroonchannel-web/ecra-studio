# QA Strong — ECRA с усиленной свёрткой, SwiGLU и LayerScale

Статус: **обучение с нуля запущено** (`runs/qa_strong/conv4_swiglu_v2`).

## Что изменено в архитектуре

| Улучшение | Было у 3.7.5 | Стало в QA Strong |
|---|---|---|
| Свёрточные ветви | kernels `3,5,9`, dilations `1,2,4` | **kernels `3,5,9,15`, dilations `1,2,4,8`** |
| Pointwise MLP | SiLU MLP: `pw2(SiLU(pw1(x)))` | **SwiGLU:** `pw2(SiLU(a) * b)` из одного `pw1(d → 2h)` |
| Residual-ветви | обычные `x + branch` | **LayerScale:** обучаемые per-channel `conv_scale`, `gru_scale` (init=1) |
| Параметров | 7 170 444 | **8 380 816** |

Новый 15-wide depthwise kernel с dilation 8 добавляет дальнобойную свёртку
(рецептивное поле до ~113 токенов на одну ветвь), SwiGLU даёт gated MLP
адаптацию, LayerScale позволяет каждому слою подстроить вклад conv/GRU.

Поддержка SwiGLU — опциональный флаг `swiglu` в `ECRAConfig`/`ECRABlock`
(по умолчанию `False`, поэтому старые checkpoint совместимы). LayerScale —
вариант `ECRA_MTP_RMSNormLayerScale`, `arch_variant="mtp_rmsnorm_layerscale"`.
Новый checkpoint может содержать `swiglu=true` в `model_config`; loader
передаёт флаг в модель.

## Данные

Все доступные датасеты, QA и non-QA:

- QA v1 train 556;
- QA v2 train 4664;
- QA v3 detailed train 1002;
- QA v4 simple train 1346;
- raw replay: original 934 окна + simple non-QA 1079 окон + новые
  **ungvar_text_ull_128kb** (train-сплит: 39 058 токенов / 305 окон) и
  **ungvar_dialogues_v1_54kb** (train-сплит: 19 371 токен / 151 окно) =
  **2469 окон**. Из новых данных взяты только train-сплиты, validation/test
  не используются в обучении.

На каждом шаге: QA-batch 32 (answer-only 4-head loss) + raw-batch 8
(4-head MTP loss). Validation — token-weighted QA mean + raw loss.

## Обучение

- **с нуля** (не warm-start), seed 42;
- d=384, 4 слоя, 4 MTP-головы, `seq_len=192`, `dropout=0.15`;
- **12 эпох**, 2844 шага; `lr=3e-4`, warmup 400, cosine до 5%;
- 4 потока CPU;
- артефакты: `runs/qa_strong/conv4_swiglu_v2/`;
- скрипт: `experiments/ungvar_qa_strong.py`.

## Оценка

После обучения: test F1/EM по QA v1–v4, answer NLL по всем QA, raw val/test
loss, статистика выученных `conv_scale/gru_scale`. Сравнение — с RetirBas
3.7.5 (QA v2 test F1 0.8736 / EM 0.4502) и с предыдущими меньшими моделями.
