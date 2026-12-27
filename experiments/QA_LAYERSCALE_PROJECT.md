# QA LayerScale — небольшое улучшение ECRA

> **Статус:** обучение остановлено до завершения по запросу пользователя.
> Заменено более сильным проектом `experiments/QA_STRONG_PROJECT.md`
> (conv 3/5/9/15 + SwiGLU + LayerScale).

## Идея

Каждый блок ECRA складывает два residual-ветви: свёрточную и GRU. В новом
варианте `ECRA_MTP_RMSNormLayerScale` перед сложением добавляются два
обучаемых per-channel масштаба:

- `conv_scale` — для выхода свёрточной ветви;
- `gru_scale` — для выхода GRU.

Оба инициализируются единицами (LayerScale / ReZero-style стабилизация
остаточных связей). Это добавляет всего `2 * d * n_layers` параметров:
для d=384, 4 слоя — **+3 072**, итого **7 173 516** параметров.

Старые чекпоинты `mtp_rmsnorm` загружаются без изменения остальных весов:
8 новых ключей (`blocks.0..3.conv_scale/gru_scale`) остаются единичными.
Новый checkpoint сохраняет `arch_variant = "mtp_rmsnorm_layerscale"`.
Новый класс доступен через `from ecra import ECRA_MTP_RMSNormLayerScale`.

## База и обучение

База для warm-start — **RetirBas 3.7.5** (лучшая QA-модель):

- d=384, 4 слоя, 4 MTP-головы, RMSNorm, 7 170 444 параметра;
- обучен на всех QA v1–v4 (7568 train-пар) + original raw (934 окна) + all
  simple non-QA corpora (+1079 окон, итого raw train 2013);
- QA v2 test F1 0.8736 / EM 0.4502.

Новый прогон `runs/qa_layerscale/l_v1`:

- инициализация: `saved_models/RetirBas-3.7.5/best.pt` + новые LayerScale=1;
- те же **все QA v1–v4 + raw + simple non-QA** (2013 raw-окон);
- `seq_len=192`, QA-batch 32, raw-batch 8;
- 8 эпох, 1896 шагов, `lr=1e-4`, warmup 200, cosine min-lr 5%;
- QA loss: answer-only 4-head MTP; raw loss: 4-head MTP; selection —
  token-weighted QA val mean + raw val loss;
- seed 42, 4 потока CPU.

## Критерий успеха

Улучшение считается полезным только если после дообучения **все** основные
test-метрики не хуже 3.7.5, а хотя бы одна заметно лучше:

- QA v1: F1 / EM ≥ 0.7425 / 0.1515;
- QA v2: F1 / EM ≥ 0.8736 / 0.4502;
- QA v3 detailed: F1 ≥ 0.5719;
- QA v4 simple: F1 / EM ≥ 0.8299 / 0.4359;
- raw test loss ≤ 1.6789.

Скрипт: `experiments/ungvar_qa_layerscale.py`. После завершения: test F1/EM
по всем QA v1–v4 и raw, плюс статистика выученных `conv_scale/gru_scale`.
