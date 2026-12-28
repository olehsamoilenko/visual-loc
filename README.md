# visual-loc

Чи показують два знімки те саме місце і наскільки цій відповіді можна вірити? Тут ми порівнюємо популярні методи зіставлення зображень (матчери), класичні й нейромережеві, на парах «фото з дрона або літака ↔ супутник чи ортофото». Приціл: метод має запуститися на Raspberry Pi або Jetson.

| Файл | Що в ньому |
|---|---|
| [notebooks/dataset_samples.ipynb](notebooks/dataset_samples.ipynb) | як виглядають пари в дев'яти датасетах і що записано до кожного фото |
| [notebooks/favorable_pairs.ipynb](notebooks/favorable_pairs.ipynb) | скільки в датасетах найлегших пар і які саме |
| [notebooks/matcher_trials.ipynb](notebooks/matcher_trials.ipynb) | перша проба SIFT і LoFTR на супутнику |
| [docs/datasets.md](docs/datasets.md) | усе про датасети: порівняння, плюси й мінуси, посилання, помилки |
| [docs/matchers.md](docs/matchers.md) | матчери: як влаштовані й чи влізуть на плату |
| [docs/results.md](docs/results.md) | що ці матчери вже показали на кожному датасеті, одна таблиця з оцінкою кольором |
| [docs/ideas.md](docs/ideas.md) | чого ще не перевіряли, що досліджувати далі й хто вже робив схоже |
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
  --dataset НАЗВА [НАЗВА ...]  лише названі: VPAIR, VISTALOC, DenseUAV, AerialVL, UAV-VisLoc,
                               UAV-VisLoc-1, LeavingTheCity, OrthoLoC, SUES-200, AerialExtreMatch,
                               AnyVisLoc

Що завантажити:
  --metadata                   лише таблиці: координати, висоти, кути, без фото
  --sample                     таблиці й до 200 фото з кожного, досить для ноутбуків
  --full                       таблиці й усі фото

Куди:
  --folder ТЕКА                тека для датасетів; якщо не вказати, то datasets: там їх шукають
                               ноутбуки
```

## Датасети

Усе про них зібрано в [docs/datasets.md](docs/datasets.md): скільки в кожному фото й гігабайтів, плюси, мінуси, що записано до фото, посилання, ліцензії, помилки.

Ті, що завантажує скрипт, разом займуть на диску 3,4 ГБ із ключем `--metadata`, 12,2 ГБ із `--sample` і 2,6 ТБ із `--full`. Найбільше займає Leaving the City: без нього вийде 41 МБ, 8,7 ГБ і 531 ГБ.
