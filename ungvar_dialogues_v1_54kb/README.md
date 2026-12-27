# Ungvar Dialogues v1 — простые разговоры на 54 КиБ

Небольшой корпус **простых многоходовых разговоров на унгваре**.
В отличие от QA-датасетов, здесь записаны целые диалоги: приветствие,
вопросы о собеседнике, еда и напитки, происхождение/место/направление,
школа и чтение. Каждый диалог состоит из реплик пользователя `[U]` и
ассистента `[A]`.

Основной файл [ungvar_dialogues_v1_54kb.txt](<ungvar_dialogues_v1_54kb.txt>) —
**ровно 55 296 байт = 54 КиБ**.

| Файл | Размер | Что это |
|---|---:|---|
| `ungvar_dialogues_v1_54kb.txt` | **55 296 байт** | плоский корпус для ECRA: 124 диалога, 1574 реплики |
| `ungvar_dialogues_v1_54kb.jsonl` | 103 614 байт | 124 диалога с `id`, `topic`, `turns`, `split` |
| `preview.md` | — | примеры по всем темам |
| `stats.json` | — | состав, число реплик, сплиты, проверки |

Генератор: `ungvar_tools/build_dialogues_v1_54kb.py`.
Валидатор: `ungvar_tools/validate_dialogues_v1_54kb.py`.

## Темы

| topic | диалогов | содержание |
|---|---:|---|
| `first_meeting` | 45 | знакомство: имя, откуда, где живёт, возраст, что хочет |
| `food_chat` | 25 | что ест/пьёт/хочет собеседник и ассистент |
| `wellbeing` | 21 | приветствие, «как дела?», благодарность, прощание |
| `travel_chat` | 19 | откуда / где находится / куда идёт |
| `school_chat` | 14 | в школе: что читает и что пишет |

Итого: **124 диалога**, **1574 реплики** (787 `[U]` и 787 `[A]`).
Средняя длина — 12,69 реплики на диалог (от 6 до 16).

## Формат

`ungvar_dialogues_v1_54kb.txt`: реплики одного диалога идут подряд, после
диалога — пустая строка.

```
[U] Lotatuna!
[A] Lotatuna! Buffs lumiol?
[U] Xelosnj lumiol, tanam.
[A] Aen xeloris’ lumiol. Tanam! Naenu - utts?
[U] Aen - Xaći.
[A] Tanam, Xaći. Aen - Lètavita. Naenu or rjers ifcutiolloal?
[U] Aen or Zena ifcutiolloal.
...
[A] Ćunol!

```

`ungvar_dialogues_v1_54kb.jsonl` — одна JSON-запись на диалог:

```json
{"topic": "wellbeing", "turns": [{"speaker": "U", "text": "Lotatuna!"}, {"speaker": "A", "text": "Lotatuna! Buffs lumiol?"}], "id": "dlg1-0015", "split": "train"}
```

Поля: `id` (dlg1-0001 … dlg1-0124), `topic`, `turns` (список `speaker`/`text`),
`split`. Каждый диалог начинается с `[U]` и заканчивается `[A]`, роли строго
чередуются.

Пример короткого диалога:

```
[U] Lotatuna, zylaen narat!
[A] Lotatuna, zylaen bafata! Buffs lumiol?
[U] Xelosnj lumiol, tanam. Aen xeloris’ lumiol.
[A] Xie, xelosnj lumiol.
[U] Naenu unx emas rotinozj lumejeiol?
[A] Aen unx ljexy luns bunt rotinozj lumejeiol.
[U] Tanam! Ćunol!
[A] Ćunol!
```

## Сплиты

* train — 100, validation — 11, test — 13 **диалогов**;
* split считается по целому диалогу (MD5 от `turns`, первые 8 hex, `% 100`:
  <80 train, 80–89 validation, 90–99 test);
* диалог никогда не делится между сплитами.

## Проверки

`python ungvar_tools/validate_dialogues_v1_54kb.py`:

* `ungvar_dialogues_v1_54kb.txt` — ровно **55 296** байт;
* 124 уникальных диалога, 0 дублей;
* 1574 реплики, 787 `[U]` и 787 `[A]`;
* роли чередуются, каждый диалог начинается с `[U]` и заканчивается `[A]`;
* 0 неизвестных словоформ по словарю/таблице/ÙLL/Datasetum v3;
* текст файла совпадает с рендером JSONL по порядку;
* темы и сплиты совпадают со `stats.json`.

## Использование

```powershell
# пересобрать и проверить
python ungvar_tools/build_dialogues_v1_54kb.py
python ungvar_tools/validate_dialogues_v1_54kb.py

# обучение ECRA на диалогах
python train_bpe.py --input ungvar_dialogues_v1_54kb/ungvar_dialogues_v1_54kb.txt --out runs/ungvar_dialogues_v1_54kb
```

Для SFT/чата используйте JSONL: `turns` — реплики с ролями `U`/`A`; можно
склеивать в формате `U: ...\nA: ...` или маскировать loss только по ответам
ассистента.

## Ограничения

* Диалоги синтетические, собраны из проверенных шаблонов и подстановок
  (имена, места, возраста, еда, напитки, желания). Это не запись реальной речи.
* Часть сочетаний семантически странная (например, ребёнок пьёт пиво или
  «я хочу соль»), хотя грамматика и лексика корректны.
* Некоторые реплики используют родственные обращения (`zylaen narat` — мой
  ребёнок, `zylaen bafata` — моя мать) как взаимные приветствия; в реальной
  речи они зависели бы от говорящего.
* Темы узкие и бытовые: знакомство, еда, поездки, школа, вежливость.
* Русских переводов нет; назначение — тренировка простых диалоговых навыков.
