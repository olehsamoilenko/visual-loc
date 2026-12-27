# visual-loc

Чи показують два знімки те саме місце і наскільки цій відповіді можна вірити? Тут ми порівнюємо популярні методи зіставлення зображень (матчери), класичні й нейромережеві, на парах «фото з дрона або літака ↔ супутник чи ортофото». Приціл: метод має запуститися на Raspberry Pi або Jetson.

| Файл | Що в ньому |
|---|---|
| [notebooks/dataset_samples.ipynb](notebooks/dataset_samples.ipynb) | як виглядають пари в шести датасетах і що записано до кожного фото |
| [notebooks/favorable_pairs.ipynb](notebooks/favorable_pairs.ipynb) | скільки в датасетах найлегших пар і які саме |
| [notebooks/matcher_trials.ipynb](notebooks/matcher_trials.ipynb) | перша проба SIFT і LoFTR на супутнику |
| [docs/datasets.md](docs/datasets.md) | датасети: плюси, мінуси, помилки, джерела й ліцензії |
| [docs/matchers.md](docs/matchers.md) | матчери: що вони показали у статтях і чи влізуть на плату |
| [docs/ideas.md](docs/ideas.md) | що досліджувати далі й хто вже робив схоже |
| [scripts/download_datasets.py](scripts/download_datasets.py) | завантажує датасети |
| [CLAUDE.md](CLAUDE.md), `.claude/` | правила для Claude Code, з яким ведеться проєкт |

## Як запустити

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_datasets.py --all --sample
```

Скрипт завантаження без ключів показує, що він уміє:

```text
usage: download_datasets.py (--all | --dataset НАЗВА [НАЗВА ...]) (--metadata | --sample | --full)
                            [--folder ТЕКА]

Завантажує датасети. Готові файли пропускає, а перерваний файл продовжує з того самого місця.
Посилання, щоб завантажити датасет самому: docs/datasets.md.

Які датасети:
  --all                        усі
  --dataset НАЗВА [НАЗВА ...]  лише названі: DenseUAV, VPAIR, UAV-VisLoc, UAV-VisLoc-1, OrthoLoC,
                               SUES-200, AerialExtreMatch, AnyVisLoc

Що завантажити:
  --metadata                   лише таблиці: координати, висоти, кути, без фото
  --sample                     таблиці й по 150–200 фото, досить для ноутбуків
  --full                       таблиці й усі фото

Куди:
  --folder ТЕКА                тека для датасетів; якщо не вказати, то datasets: там їх шукають
                               ноутбуки
```

## Датасети

Скільки місця кожен датасет займе на диску:

| Датасет | `--metadata` | `--sample` | `--full` |
|---|--:|--:|--:|
| DenseUAV | 1 МБ | 265 МБ | 16,8 ГБ |
| VPAIR | < 1 МБ | 379 МБ | 20,5 ГБ |
| UAV-VisLoc | 9 МБ | 421 МБ | 160,5 ГБ |
| UAV-VisLoc-1, перша версія | 1 МБ | 1,7 ГБ | 24,0 ГБ |
| AnyVisLoc, місця 01–10 | 4 МБ | 1,0 ГБ | 46,7 ГБ |
| OrthoLoC, частина xDOP | 19 МБ | 1,1 ГБ | 80,5 ГБ |
| SUES-200 | таблиць немає | 34 МБ | 5,8 ГБ |
| AerialExtreMatch | < 1 МБ | 950 МБ | 13,2 ГБ |
| **Разом** | **35 МБ** | **6,0 ГБ** | **368,2 ГБ** |

Посилання на кожен датасет, його ліцензія, що саме в зразку й чого скрипт не завантажує: [datasets.md](docs/datasets.md#де-взяти-й-скільки-важить).
