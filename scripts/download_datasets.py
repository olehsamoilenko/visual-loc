"""Завантажує датасети. Готові файли пропускає, а перерваний файл продовжує з того самого місця. Посилання, щоб завантажити датасет самому: docs/datasets.md."""
import argparse
import csv
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import shorten, wrap
from urllib.parse import quote

import numpy as np
import requests
from remotezip import PartialBuffer, RemoteFetcher, RemoteZip
from tqdm import tqdm
from tqdm.utils import CallbackIOWrapper
from urllib3.exceptions import HTTPError
from urllib3.util import Retry

HF = 'https://huggingface.co/datasets/'
DRIVE = 'https://drive.usercontent.google.com/download?export=download&confirm=t&id='
ZENODO = 'https://zenodo.org/api/records/{}/files/{}/content'
KAGGLE = 'https://www.kaggle.com/api/v1/datasets/download/'
ORTHOLOC = 'https://webshare.cvg.cit.tum.de/g/papers/Dhaouadi/OrthoLoC'
LTC = 'https://ltc.cvg.cit.tum.de/'
PART = 2 ** 31                                               # AerialVL викладено частинами по 2 ГіБ: VPR.zip.001, VPR.zip.002 …

WAIT = 10, 60                                                # секунд на з'єднання й на відповідь
# Скільки запитів одночасно робити до кожного джерела, щоб воно не заблокувало
THREADS = {'Hugging Face': 16, 'TUM': 8, 'Zenodo': 4, 'Kaggle': 6, 'Google Drive': 1}
RETRY = Retry(total=8, connect=5, read=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))      # повторює запит після збою й чекає, якщо сервер просить
local = threading.local()                                    # local.bar — смуга датасету, який завантажує цей потік


class Paced(requests.adapters.HTTPAdapter):
    """Не частіше одного запиту за pause секунд, скільки б не було потоків."""
    def __init__(self, pause):
        self.pause, self.turn, self.free = pause, threading.Lock(), 0
        super().__init__(max_retries=RETRY)

    def send(self, *args, **kwargs):
        with self.turn:
            time.sleep(max(0, self.free - time.time()))
            self.free = time.time() + self.pause
        return super().send(*args, **kwargs)


web = requests.Session()
web.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=max(THREADS.values()), max_retries=RETRY))
web.mount('https://www.kaggle.com', Paced(1))                # на частіші запити Kaggle відмовляє
web.mount('https://zenodo.org', Paced(.5))                   # дозволено 133 запити за хвилину


def refused(answer, **kwargs):
    if 'Range' in answer.request.headers and answer.status_code == 200:       # замість частини файлу прийшла сторінка
        raise requests.RequestException('сервер не віддав файл. На Google Drive так буває, коли за добу його завантажили забагато разів')


def count(answer, **kwargs):
    answer.raw.read = CallbackIOWrapper(advance, answer.raw).read             # кожен отриманий шматок рухає смугу


web.hooks['response'] += [refused, count]


def advance(size):
    """Рухає смугу датасету, який завантажує цей потік."""
    bar = local.bar
    with bar.get_lock():
        bar.total = max(bar.total, bar.n + size)             # розмір датасету округлено, тож байтів буває трохи більше
        bar.update(size)


def get(url, **kwargs):
    """Коротка відповідь, одразу в пам'ять."""
    for rest in (2, 1, 0):
        try:
            answer = web.get(url, timeout=WAIT, **kwargs)
            answer.raise_for_status()
            return answer
        except requests.RequestException:
            if not rest:
                raise


def direct(url):
    """Hugging Face щоразу переадресовує на інший сервер. Питаємо адресу один раз, а не для кожного шматка файлу."""
    return get(url, headers={'Range': 'bytes=0-0'}).url


def each(source, job, items, most=99):
    """Виконує job для кожного елемента, у стільки потоків, скільки дозволяє джерело."""
    with ThreadPoolExecutor(min(THREADS[source], most), initializer=setattr, initargs=(local, 'bar', local.bar)) as pool:
        return list(pool.map(job, items))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')               # обірваний файл не сплутати з готовим
    part.write_bytes(data)
    part.replace(path)


def save(url, path):
    """Один файл будь-якого розміру. Якщо зв'язок обірвався, продовжує з того самого місця."""
    if path.exists():
        return advance(path.stat().st_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    part.touch()
    advance(part.stat().st_size)                             # те, що встигло завантажитися минулого разу
    while True:
        size = part.stat().st_size
        try:
            with web.get(url, headers={'Range': f'bytes={size}-', 'Accept-Encoding': 'identity'}, stream=True, timeout=WAIT) as answer:
                if answer.status_code == 416:                # усе вже на диску
                    break
                answer.raise_for_status()
                total = int(answer.headers['Content-Range'].split('/')[1])
                with part.open('ab') as file:
                    shutil.copyfileobj(answer.raw, file, 2 ** 20)
            if part.stat().st_size >= total:
                break
        except (requests.RequestException, HTTPError):
            if part.stat().st_size == size:                  # від минулої спроби не додалося жодного байта
                raise
    part.replace(path)


def save_all(source, files):
    """Багато окремих файлів: {адреса: куди покласти}."""
    each(source, lambda url: save(url, files[url]), files)


def hub(repo):
    """Шляхи всіх файлів датасету на Hugging Face."""
    return [file['rfilename'] for file in get(f'https://huggingface.co/api/datasets/{repo}').json()['siblings'] if file['rfilename'] != '.gitattributes']


def piece(url, start, end):
    """Шматок файлу на сервері. Якщо архів розрізано на частини, url — перелік їхніх адрес, а шматок може зачепити дві."""
    if isinstance(url, str):
        return get(url, headers={'Range': f'bytes={start}-{end - 1}'}).content
    return b''.join(piece(url[n], max(start - n * PART, 0), min(end - n * PART, PART)) for n in range(start // PART, (end - 1) // PART + 1))


class Parts(RemoteFetcher):
    """Через нього RemoteZip читає розрізаний архів як один файл."""
    def fetch(self, place, stream=False):
        start, end = place
        if end is None:                                      # перше читання — кінець архіву, а його довжини ще не знаємо
            size = PART * (len(self._url) - 1) + int(get(self._url[-1], headers={'Range': 'bytes=0-0'}).headers['Content-Range'].split('/')[1])
            start, end = size + start, size - 1
        return PartialBuffer(io.BytesIO(piece(self._url, start, end + 1)), start, end + 1 - start, stream)


def contents(url):
    """Що лежить в архіві на сервері: {назва: (опис файлу, де він закінчується)}."""
    with RemoteZip(url, session=web, timeout=WAIT, fetcher=RemoteFetcher if isinstance(url, str) else Parts) as archive:
        members = sorted(archive.infolist(), key=lambda member: member.header_offset)
        ends = [member.header_offset for member in members[1:]] + [archive.start_dir]
    return {member.filename: (member, end) for member, end in zip(members, ends)}


def extract(url, member, end):
    """Один файл з архіву на сервері."""
    data = piece(url, member.header_offset, end)
    start = 30 + int.from_bytes(data[26:28], 'little') + int.from_bytes(data[28:30], 'little')       # перед файлом стоїть його заголовок
    data = data[start:start + member.compress_size]
    data = zlib.decompress(data, -15) if member.compress_type else data
    if zlib.crc32(data) != member.CRC:
        raise zipfile.BadZipFile(f'{member.filename} прийшов пошкодженим')
    return data


def unzip(source, url, files):
    """Лише потрібні файли з архіву на сервері: {шлях в архіві: куди покласти}. Увесь архів не завантажується."""
    advance(sum(path.stat().st_size for path in files.values() if path.exists()))
    files = {name: path for name, path in files.items() if not path.exists()}
    if files:
        url = direct(url) if isinstance(url, str) and url.startswith(HF) else url
        inside = contents(url)
        each(source, lambda name: write(files[name], extract(url, *inside[name])), files)


def unzip_all(url, path):
    """Увесь архів: завантажує в path, розпаковує поруч і видаляє сам архів."""
    with RemoteZip(url, session=web, timeout=WAIT) as archive:
        names, size = [name for name in archive.namelist() if not name.startswith('__MACOSX')], archive.size()
    if not path.exists() and all((path.parent / name).exists() for name in names):
        return advance(size)                                 # уже завантажено й розпаковано
    save(url, path)
    local.bar.set_postfix_str('розпаковую')
    with zipfile.ZipFile(path) as archive:
        archive.extractall(path.parent, names)
    path.unlink()
    local.bar.set_postfix_str('')


# Фото для проби матчерів. Вони входять у зразок, а matcher_trials.ipynb бере їхній перелік звідси, тож проба та сама і після --full
VISLOC_TRIAL = [f'{flight}/drone/{flight}_{int(number):04d}.JPG' for flight, numbers in {
    '01': np.linspace(1, 817, 30).round(),                   # рівномірно вздовж маршруту
    '09': (1, 5, 245, 249, 253, 258, 262, 266, 270, 497, 501, 505, 510, 514, 518, 523, 527, 531, 744, 749, 753, 757, 762, 766),      # лежать на satellite09_02-02.tif
}.items() for number in numbers]
EXTREMATCH_TRIAL = [f'rgb/DJI_20230512{shot}_W.JPG' for shot in (             # до чотирьох фото на кожне поєднання висоти й нахилу
    '161247_0008 161251_0010 161255_0012 161259_0014 161301_0015 161325_0027 161354_0039 161418_0051 165932_0046 165934_0047 '
    '165936_0048 165938_0049 170024_0072 170108_0094 170112_0096 170455_0185 170545_0210 170635_0235 170649_0242 170717_0256 '
    '170814_0262 170902_0286 170906_0288 170942_0306 170958_0314 171008_0319 174712_0047 174716_0049 174726_0054 174738_0060 '
    '174740_0061 174744_0063 174746_0064 174754_0068 174802_0072 174804_0073 174806_0074 182702_0050 182704_0051 182716_0057 '
    '182726_0062 182738_0068 182744_0071 182830_0094').split()]


# Leaving the City: 60 місць, до яких літак прилітав і влітку, і восени, і взимку. Відібрано за image_bounding_boxes.csv: центри літнього й осіннього
# кадрів не далі 25 м від зимового, курс різниться щонайбільше на 20°. Числа — номери кадрів у трьох польотах: перше з першого, друге з другого, третє з третього
LTC_FLIGHTS = '2022-06-14-10-16-48', '2022-10-19-14-14-59', '2024-01-29-12-31-01'
LTC_PLACES = np.array('''
    125230 74751 61564 127036 76487 63727 128875 78567 66045 130340 80277 67933 131915 81969 69807 153267 105804 93908 154668 107266 95366 157336
    109933 98093 157520 110117 98304 158840 111648 99833 177207 132052 120938 178801 133836 122671 180324 135671 124472 181538 137134 126068
    182950 138637 127711 203562 161980 150408 205674 164289 152492 207307 166147 154451 209450 168827 157089 210802 170434 158667 223209 185429
    172145 224636 187183 173899 225942 188688 175289 227189 190399 176780 228525 191961 178255 268112 236913 220685 269055 237960 221549 269910
    238900 222423 270897 239950 223252 271600 240817 224041 297980 272128 253692 299123 273370 254990 300263 274753 256405 301322 276052 257692
    302388 277203 258677 324067 301972 282424 325372 303547 283966 327199 305530 285774 328007 306498 286654 329353 307903 287920 346489 327045
    310096 347622 328285 311540 348680 329356 312802 350232 331336 315060 350692 331802 315717 387303 372368 361992 388483 373724 363473 389835
    375235 365008 391144 376788 366611 392243 378054 367968 418784 407423 400056 419941 408760 401469 420803 409700 402437 421880 410861 403658
    422740 411970 404908 453000 446976 444204 453916 448170 445452 455287 449800 447196 456103 450791 448274 457095 451969 449617'''.split(), int).reshape(-1, 3)


def anyvisloc_trial(meta):
    """60 фото місця 08, рівномірно з усієї його таблиці."""
    every = sorted(row['sample_id'] for row in csv.DictReader((meta / 'L08_photos.csv').open()))
    return [every[round(i * (len(every) - 1) / 59)] for i in range(60)]


# Датасети: root — тека, what — metadata, sample чи full. Фото й карти лягають у <датасет>/ за тими самими шляхами, що й у датасеті,
# таблиці окремо, у metadata/<датасет>/. Самих файлів скрипт не змінює

def vpair(root, what):
    url, meta = 'https://ltc.cvg.cit.tum.de/vpair/vpair.zip', root / 'metadata/VPAIR'
    files = {name: meta / name for name in ('poses.csv', 'camera_calibration.yaml', 'License.txt')}
    if what == 'sample':                                     # перші 200 пар, ті самі, що в офіційному зразку авторів
        files |= {name: root / 'VPAIR' / name for number in range(1, 201) for name in (f'queries/{number:05d}.png', f'reference_views/{number:05d}.png')}
    unzip('TUM', url, files)
    if what == 'full':
        unzip_all(url, root / 'VPAIR/vpair.zip')
    # висота над землею: таблиця автора з https://github.com/AerVisLoc/vpair/issues/4
    save('https://github.com/AerVisLoc/vpair/files/12337294/distance_to_ground.csv', meta / 'distance_to_ground.csv')
    # тип місцевості й координати в метрах є лише для перших 199 пар
    unzip('Zenodo', ZENODO.format(6473989, 'vpair_sample.zip'), {f'vpair_sample/{name}': meta / name for name in ('poses_query.txt', 'poses_reference_view.txt')})


def vistaloc(root, what):
    """Фото трьох рейсів першої UAV-VisLoc з координатами, які автори виправили вручну. Секцію D пропускаємо: її змодельовано."""
    url, files = DRIVE + '14BWnt9IYcyClT_ksui-c7jq4Ab2Du7vT', {}
    for name in contents(url):
        short = name.split('/', 1)[1]                        # без зайвої верхньої теки
        if short.startswith(('Sec-A/', 'Sec-B/', 'Sec-C/')) and not short.endswith('/'):
            if short.endswith(('.csv', '.txt')):
                files[name] = root / 'metadata/VISTALOC' / short
            elif what == 'full' or what == 'sample' and short.startswith('Sec-C/'):      # на секцію одна велика карта, у секції C 1,5 ГБ
                files[name] = root / 'VISTALOC' / short
    unzip('Google Drive', url, files)


def dense_uav(root, what):
    url = HF + 'Dmmm997/DenseUAV/resolve/main/DenseUAV.zip'
    files = {f'DenseUAV/{name}': root / 'metadata/DenseUAV' / name for name in ('Dense_GPS_ALL.txt', 'Dense_GPS_train.txt', 'Dense_GPS_test.txt')}
    if what == 'sample':                                     # кожне 50-те місце й перше тестове
        for number in (*range(0, 3033, 50), 2256):
            photos, maps = ('train/drone', 'train/satellite') if number < 2256 else ('test/query_drone', 'test/gallery_satellite')
            for height in ('H80', 'H90', 'H100'):
                for name in (f'{photos}/{number:06d}/{height}.JPG', f'{maps}/{number:06d}/{height}.tif', f'{maps}/{number:06d}/{height}_old.tif'):
                    files[f'DenseUAV/{name}'] = root / 'DenseUAV' / name
    unzip('Hugging Face', url, files)
    if what == 'full':
        unzip_all(url, root / 'DenseUAV.zip')


def aerial_vl(root, what):
    """Таблиць у датасеті немає: координати записано в назвах файлів, тому замість таблиць зберігаємо переліки назв."""
    link, meta, out = HF + 'hmf21/AerialVL/resolve/main/images', root / 'metadata/AerialVL', root / 'AerialVL/images'
    archives = {part: [f'{link}/{part}/{part}.zip.{number:03d}' for number in range(1, count + 1)] for part, count in (('VPR', 36), ('VAL', 27))}
    for part, url in archives.items():
        if not (meta / f'{part}.txt').exists():
            write(meta / f'{part}.txt', '\n'.join(name for name in contents(url) if not name.endswith('/')).encode())
        names = (meta / f'{part}.txt').read_text().split('\n') if what == 'full' else []
        if what == 'sample' and part == 'VPR':               # по 47 фото з кожної з чотирьох тек і найближчий до кожного фрагмент карти
            names = (meta / 'VPR.txt').read_text().split('\n')
            tiles = [name for name in names if name.startswith('map_database/level_3/')]        # з трьох масштабів цей підходить до більшості фото
            centres = np.array([centre(name) for name in tiles])
            folders = [sorted(name for name in names if name.startswith(f'query_images/query_images_{number}/')) for number in range(1, 5)]
            photos = [folder[int(len(folder) * i / 47)] for folder in folders for i in range(47)]
            names = photos + [tiles[np.argmin(np.hypot(*(centres - centre(photo)).T))] for photo in photos]
        unzip('Hugging Face', url, {name: out / part / name for name in names})


def centre(name):
    """Довгота й широта з назви файлу AerialVL. У фото там одна точка, у фрагмента карти два протилежні кути."""
    return np.array(re.findall(r'@(\d+\.\d+)', name), float).reshape(-1, 2).mean(0)


def uav_visloc(root, what):
    """Нова версія. Рейси 22–30 пропускаємо: це вирізки з готових ортофото, а не фото з дрона."""
    meta, out = root / 'metadata/UAV-VisLoc', root / 'UAV-VisLoc'
    for name in ('gt.json', 'README.md'):
        save(ZENODO.format(24442075, name), meta / name)
    nearest = {q['query']: min(q['gt'][0], key=lambda tile: tile[1])[0] for q in json.loads((meta / 'gt.json').read_text())['info']}
    flights = {f'{number:02d}': ZENODO.format(24442075, f'{number:02d}.zip') for number in range(1, 22)}
    if what == 'full':
        each('Zenodo', lambda flight: unzip_all(flights[flight], out / f'{flight}.zip'), flights)
    for flight, url in flights.items():
        files = {f'{flight}/{name}': meta / name for name in (f'{flight}-UAV-coordinates.csv', f'{flight}-satellite-tile-coordinates.csv')}
        if what == 'sample':                                 # дев'ять пар, рівномірно вздовж маршруту
            photos = sorted(name for name in nearest if name.startswith(flight + '_'))
            for photo in (photos[int(len(photos) * share)] for share in (.1, .2, .3, .4, .5, .6, .7, .8, .9)):
                for name in (f'{flight}/UAV-image/{photo}', f'{flight}/satellite-tile/{nearest[photo]}'):
                    files[name] = out / name
        unzip('Zenodo', url, files)


def uav_visloc_first(root, what):
    """Перша версія: сирі фото й великі карти, для кожної карти відомо місяць зйомки.
    Беремо копію з Hugging Face: файли ті самі, що в архіві авторів на Google Drive, але без його добового ліміту."""
    repo, names = 'mvidem/UAV-VisLoc', []
    link = f'{HF}{repo}/resolve/main/'
    tables = [f'{number:02d}/{number:02d}.csv' for number in range(1, 12)] + ['satellite_ coordinates_range.csv', 'README_dataset.txt']
    if what == 'sample':                                     # проба, рейси 01 і 06 рівномірно та їхні карти. Фото 06_0093–06_0184 пропускаємо: у них хибні координати
        more = {'01': range(1, 818, 10), '06': (*range(1, 93, 6), *range(185, 345, 6))}
        names = [*VISLOC_TRIAL, *(f'{flight}/drone/{flight}_{number:04d}.JPG' for flight in more for number in more[flight]),
                 '01/satellite01.tif', '06/satellite06.tif', '09/satellite09_02-02.tif']
    if what == 'full':
        names = hub(repo)
    save_all('Hugging Face', {link + name: root / 'metadata/UAV-VisLoc-1' / Path(name).name for name in tables})
    save_all('Hugging Face', {link + name: root / 'UAV-VisLoc-1' / name for name in names})


def leaving_the_city(root, what):
    """Літак, шість польотів у різні пори року. Карт у датасеті немає, є лише дати їх зйомки."""
    meta, out = root / 'metadata/LeavingTheCity', root / 'LeavingTheCity'
    first = dict(zip(('2022-02-23-11-45-35', '2022-02-23-15-53-20', '2022-06-10-10-42-22', *LTC_FLIGHTS), (42981, 41987, 111000, 92959, 41971, 29998)))
    tables = 'camera.csv', 'ins.csv', 'calibration/camera.json', 'calibration/extrinsics.json', 'meta/image_bounding_boxes.csv', 'meta/semantic_coverage.csv'
    files = {f'{flight}/{name}': meta / flight / name for flight in first for name in tables}
    for name in ('LICENSE.txt', 'meta/tile_acquisition_dates_nrw.csv', 'meta/tile_acquisition_dates_rlp.csv', 'meta/corine_landcover_superclasses.json'):
        files[name] = meta / Path(name).name
    save_all('TUM', {LTC + name: path for name, path in files.items()})
    if what == 'sample':
        archives = {}                                        # фото лежать в архівах по 10 000 кадрів, першим іде перший кадр польоту
        for flight, frames in zip(LTC_FLIGHTS, LTC_PLACES.T):
            for frame in frames:
                archive = f'{flight}/images/{flight}_images_{(frame - first[flight]) // 10_000:05d}.zip'
                name = f'{flight}_images/{frame}.png'
                archives.setdefault(archive, {})[name] = out / flight / 'images' / name
        for archive, photos in archives.items():
            unzip('TUM', LTC + archive, photos)
    if what == 'full':
        archives = [f'{flight}/{folder}/{name}' for flight in first for folder in ('images', 'landcover')
                    for name in re.findall(r'href="([^"]+\.zip)"', get(f'{LTC}{flight}/{folder}/').text)]
        each('TUM', lambda name: unzip_all(LTC + name, out / name), archives, most=4)      # більше архівів разом зайняли б забагато місця


def ortholoc(root, what):
    """Лише частина xDOP: у ній карта з іншої зйомки."""
    shown = """L08_xDOP0015 L08_xDOP0158 L50_xDOP0009 L50_xDOP0014 L51_xDOP0024 L51_xDOP0031 L07_xDOP0247 L12_xDOP0103 L12_xDOP0126 L12_xDOP0247
        L13_xDOP0017 L13_xDOP0068 L14_xDOP0024 L14_xDOP0071 L15_xDOP0022 L17_xDOP0064 L19_xDOP0199 L20_xDOP0048 L20_xDOP0149 L22_xDOP0045
        L23_xDOP0108 L25_xDOP0003 L26_xDOP0128 L27_xDOP0054 L28_xDOP0038 L28_xDOP0047 L33_xDOP0138 L34_xDOP0127 L36_xDOP0110 L38_xDOP0039
        L42_xDOP0022 L44_xDOP0008 L45_xDOP0066 L46_xDOP0008 L47_xDOP0058 L48_xDOP0046 L49_xDOP0049""".split()
    for split in ('train', 'val', 'test_inPlace', 'test_outPlace'):
        names = sorted(re.findall(r'href="(L\d+_xDOP\d+)\.json"', get(f'{ORTHOLOC}/unpacked/{split}/cameras/').text))
        save_all('TUM', {f'{ORTHOLOC}/unpacked/{split}/cameras/{name}.json': root / f'metadata/OrthoLoC_xDOP/{split}/{name}.json' for name in names})
        files = [f'full/{split}/{name}.npz' for name in names] if what == 'full' else []
        if what != 'metadata':                               # кожна 40-ва пара й 37 вибраних, звичайними зображеннями: такі читають ноутбуки
            files += [f'unpacked/{split}/{kind}' for name in names if name in names[::40] + shown
                      for kind in (f'queries/{name}.jpg', f'DOPs/{name}.tif', f'DSMs/{name}.tif')]
        save_all('TUM', {f'{ORTHOLOC}/{file}': root / 'OrthoLoC' / file for file in files})


def sues_200(root, what):
    """Таблиць у датасеті немає: висоту записано в назвах тек."""
    url, files = DRIVE + '1UyVyFJ_pRaJHIr_eBY2HL7gkS5y9UxqI', {}
    if what == 'metadata':
        tqdm.write('SUES-200: таблиць у ньому немає, лише фото')
    if what == 'sample':                                     # 12 місць, по чотири фото з кожної висоти
        for number in range(1, 201, 18):
            place = f'{number:04d}'
            names = [f'drone_view_512/{place}/{height}/{frame}.jpg' for height in (150, 200, 250, 300) for frame in (0, 12, 25, 37)]
            for name in names + [f'satellite-view/{place}/0.png']:
                files[f'SUES-200-512x512/{name}'] = root / 'SUES-200/SUES-200-512x512' / name
        unzip('Google Drive', url, files)
    if what == 'full':
        unzip_all(url, root / 'SUES-200/SUES-200.zip')


def aerial_extre_match(root, what):
    repo, names = 'Xecades/AerialExtreMatch-Localization', []
    link = f'{HF}{repo}/resolve/main/'
    tables = ('gt_pose.txt', 'intrinsic.txt', 'pose.txt', 'README.md', 'LQref/DOM.tfw', 'LQref/DSM.tfw')
    if what == 'sample':                                     # проба, кожне друге фото й супутникова карта з висотами
        photos = sorted(name for name in hub(repo) if name.startswith('rgb/'))
        names = [*EXTREMATCH_TRIAL, *photos[::2], 'LQref/DOM.tif', 'LQref/DSM.tif']
    if what == 'full':
        names = hub(repo)
    save_all('Hugging Face', {link + name: root / 'metadata/AerialExtreMatch' / name for name in tables})
    save_all('Hugging Face', {link + name: root / 'AerialExtreMatch' / name for name in names})


def any_visloc(root, what):
    """Сторонні копії: місця 01–10 з Hugging Face, 11–24 з Kaggle, одночасно. Офіційні OneDrive і Baidu програмам файлів не віддають."""
    with ThreadPoolExecutor(2, initializer=setattr, initargs=(local, 'bar', local.bar)) as pool:
        list(pool.map(lambda part: part(root / 'AnyVisLoc', root / 'metadata/AnyVisLoc', what), (any_visloc_hub, any_visloc_kaggle)))


# скільки фото в місцях 01–24, таблиця авторів DATASET_STATISTICS.md
SCENES = 1846, 1833, 1737, 2990, 1118, 1358, 1219, 1072, 699, 651, 626, 563, 533, 487, 300, 295, 289, 214, 256, 252, 1161, 220, 196, 162


def tables_here(folder, meta, scene):
    """Якщо всі фото місця вже на диску, його таблиця й опис карт беруться звідти, без мережі."""
    photos, table, maps = sorted(folder.glob('*.npz')), meta / f'L{scene}_photos.csv', f'L{scene}_reference.json'
    if len(photos) == SCENES[int(scene) - 1]:
        if not table.exists():
            write(table, camera_table(map(camera, map(np.load, photos))))
        if not (meta / maps).exists():
            write(meta / maps, (folder / maps).read_bytes())


def any_visloc_hub(out, meta, what):
    """Місця 01–10: один архів на місце."""
    scenes = {f'{number:02d}': f'{HF}haiduonghuynhle/AnyVisLoc/resolve/main/Scene_{number:02d}.zip' for number in range(1, 11)}
    if what == 'full':
        each('Hugging Face', lambda scene: unzip_all(scenes[scene], out / f'Scene_{scene}.zip'), scenes, most=4)      # більше архівів разом зайняли б забагато місця
    for scene, url in scenes.items():
        folder, table = out / f'Scene_{scene}', meta / f'L{scene}_photos.csv'
        tables_here(folder, meta, scene)
        if not table.exists():
            write(table, camera_table(cameras(url)))
        files = {f'Scene_{scene}/L{scene}_reference.json': meta / f'L{scene}_reference.json'}
        if what == 'sample' and scene != '03':               # кожне 120-те фото й ті, що в dataset_samples.ipynb. Місце 03 пропускаємо: сама його карта важить 266 МБ
            names = [row['sample_id'] for row in csv.DictReader(table.open())][::120]
            names = {'02': names + ['L02_0451'], '06': names + ['L06_0271'], '08': anyvisloc_trial(meta) + ['L08_0997']}.get(scene, names)
            names = [f'{name}.npz' for name in names] + ['satellite_map.png', 'satellite_dsm.npy']
            if scene == '08':                                # за картою висот matcher_trials.ipynb знаходить рівень землі
                names.append('aerial_dsm.npy')
            files |= {f'Scene_{scene}/{name}': folder / name for name in names}
        unzip('Hugging Face', url, files)


def any_visloc_kaggle(out, meta, what):
    """Місця 11–24: окремі файли. Номери фото в них ідуть поспіль."""
    for scene in range(11, 25):
        link, folder, table = f'{KAGGLE}d1ff1cult11/anyvisloc-zip/Scene_{scene}%2FScene_{scene}%2F', out / f'Scene_{scene}', meta / f'L{scene}_photos.csv'
        photos, names = [f'L{scene}_{number:04d}.npz' for number in range(1, SCENES[scene - 1] + 1)], []
        if what == 'sample' and scene in (11, 15, 18):       # лише тут є фото від 300 м
            names = photos[::120] + ['satellite_map.png', 'satellite_dsm.npy']
        if what == 'full':
            names = photos + ['satellite_map.png', 'satellite_dsm.npy', 'aerial_map.png', 'aerial_dsm.npy', f'L{scene}_reference.json']
        save_all('Kaggle', {link + name: folder / name for name in names})
        tables_here(folder, meta, scene)
        save(link + f'L{scene}_reference.json', meta / f'L{scene}_reference.json')
        if not table.exists():
            local.bar.set_postfix_str(f'таблиця місця {scene} з 24, по файлу за секунду')
            write(table, camera_table(each('Kaggle', lambda name: camera_end(link + name), photos)))
            local.bar.set_postfix_str('')


CAMERA = 'sample_id scene_id x y z roll tilt yaw height_px width_px uav_downsample fx fy cx cy k1 k2 p1 p2 k3'


def camera_table(rows):
    """Таблиця положень: окремої автори не дають, положення й кути лежать усередині файлу з кожним фото."""
    text = io.StringIO()
    csv.writer(text, lineterminator='\n').writerows([CAMERA.split(), *rows])
    return text.getvalue().encode()


def camera(npz):
    """Рядок таблиці: положення й кути камери для одного фото."""
    K = npz['K']
    return [str(npz['sample_id']), int(npz['scene_id']), *npz['xyz'].tolist(), *npz['euler_deg'].tolist(), *npz['image_size'].tolist(),
            float(npz['uav_downsample']), K[0, 0], K[1, 1], K[0, 2], K[1, 2], *npz['dist'].tolist()]


def camera_blind(tail, size):
    """Рядок лише з кінця файлу: замість самого фото підставляємо нулі, числа лежать після нього."""
    return camera(np.load(io.BytesIO(b'PK\3\4'.ljust(size - len(tail), b'\0') + tail)))


def camera_end(url):
    """Рядок з окремого файлу на сервері: читає останні 16 КБ, фото не завантажується."""
    answer = get(url, headers={'Range': 'bytes=-16384'})
    return camera_blind(answer.content, int(answer.headers['Content-Range'].split('/')[1]))


def cameras(url):
    """Рядки для всіх фото архіву на сервері: читає кінець кожного файлу, самі фото не завантажуються."""
    url = direct(url)
    return sorted(each('Hugging Face', lambda place: camera_tail(url, *place), [place for name, place in contents(url).items() if name.endswith('.npz')]))


def camera_tail(url, member, end):
    for size in (80_000, 160_000, 320_000, end - member.header_offset):
        tail = unpack_tail(get(url, headers={'Range': f'bytes={end - size}-{end - 1}'}).content)
        try:
            return camera_blind(tail, member.file_size)
        except (zipfile.BadZipFile, ValueError, KeyError, EOFError):
            continue
    raise RuntimeError(f'не вдалося прочитати {member.filename}')


def unpack_tail(data):
    """Розпаковує кінець deflate-потоку. Фото вже стиснуте, тому потік складається з нестиснених блоків:
    знаходимо початок такого блоку (довжина, а за нею вона ж із переверненими бітами) й читаємо звідти."""
    a = np.frombuffer(data, np.uint8).astype(int)
    length, inverse = a[1:-3] + 256 * a[2:-2], a[3:-1] + 256 * a[4:]
    for start in np.flatnonzero((length + inverse == 0xFFFF) & (length > 1000) & (a[:-4] & 6 == 0)):
        end = start + 5 + length[start]
        block = data[start + 5:end]
        if a[start] & 1:                                     # останній блок потоку
            return block
        stream = zlib.decompressobj(-15, zdict=block[-32768:])
        try:
            rest = stream.decompress(data[end:])
        except zlib.error:
            continue
        if stream.eof:
            return block + rest
    return b''


# датасет: (джерело, функція, далі для metadata, sample і full: скільки ГБ завантажиться, це довжина смуги, і скільки буде на диску).
# metadata й sample виміряно на диску, full пораховано за переліками файлів в архівах і на серверах.
# Порядок той самий, що й у docs/datasets.md: від простих датасетів до складних. Датасети одного джерела завантажуються по черзі,
# щоб потоків до нього не було більше, ніж у THREADS. AnyVisLoc останній, бо його таблиці збираються найдовше
DATASETS = {
    'VPAIR': ('TUM', vpair, (.002, .00032), (.380, .379), (20.49, 20.52)),
    'VISTALOC': ('Google Drive', vistaloc, (.001, .00008), (1.232, 1.810), (3.56, 5.79)),
    'DenseUAV': ('Hugging Face', dense_uav, (.006, .00095), (.268, .265), (16.75, 16.846)),
    'AerialVL': ('Hugging Face', aerial_vl, (.012, .00395), (.835, .824), (134.29, 139.31)),
    'UAV-VisLoc': ('Zenodo', uav_visloc, (.015, .00945), (.428, .421), (92.46, 160.54)),
    'UAV-VisLoc-1': ('Hugging Face', uav_visloc_first, (.001, .00077), (1.739, 1.739), (23.96, 23.98)),
    'LeavingTheCity': ('TUM', leaving_the_city, (3.325, 3.325), (3.600, 3.543), (2083.6, 2099.6)),
    'OrthoLoC': ('TUM', ortholoc, (.006, .01924), (1.123, 1.138), (81.37, 81.39)),
    'SUES-200': ('Google Drive', sues_200, (0, 0), (.039, .034), (5.70, 5.78)),
    'AerialExtreMatch': ('Hugging Face', aerial_extre_match, (.0001, .00014), (.950, .950), (13.22, 13.22)),
    'AnyVisLoc': ('Hugging Face', any_visloc, (1.422, .00571), (2.502, 1.094), (62.44, 63.349)),
}
KEYS = {'metadata': 'лише таблиці: координати, висоти, кути, без фото', 'sample': 'таблиці й до 200 фото з кожного, досить для ноутбуків', 'full': 'таблиці й усі фото'}


LINKS = 'docs/datasets.md, розділ «Завантаження»'


def human(gigabytes):
    if 0 < gigabytes < .0005:
        return '< 1 МБ'
    return f'{gigabytes * 1000:.0f} МБ' if gigabytes < 1 else f'{gigabytes:.1f} ГБ'.replace('.', ',')


def download(name, root, what, bar):
    local.bar, started = bar, time.time()
    bar.set_postfix_str('')
    for pause in (5, 5, 0):                                  # готові файли пропускаються, тож повтор лише докачує
        bar.reset()
        try:
            DATASETS[name][1](root, what)
            problem = None
            break
        except Exception as error:
            problem = shorten(f'{type(error).__name__}: {error}', 160)
            bar.set_postfix_str('збій, пробую ще раз')
            time.sleep(pause)
    if problem:
        tqdm.write(f'✗ {name} не завантажився. Візьміть його самі, посилання тут: {LINKS}.\n  Причина: {problem}')
    result = f'{name:<16}: ' + ('не вийшло' if problem else 'готово за ' + tqdm.format_interval(time.time() - started))
    bar.bar_format = result                                  # замість смуги підсумок
    bar.refresh()
    if bar.disable:                                          # вивід іде у файл, а не в термінал, тому смуг немає
        print(result, flush=True)
    return not problem


class Help(argparse.HelpFormatter):
    def _split_lines(self, text, width):
        return wrap(text, width, break_on_hyphens=False)     # щоб назва UAV-VisLoc-1 не рвалася на два рядки


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, formatter_class=lambda prog: Help(prog, max_help_position=32))
    parser.add_argument('-h', '--help', action='help', help=argparse.SUPPRESS)
    group = parser.add_argument_group('Які датасети').add_mutually_exclusive_group(required=True)
    group.add_argument('--all', dest='dataset', action='store_const', const=list(DATASETS), help='усі')
    group.add_argument('--dataset', nargs='+', choices=DATASETS, metavar='НАЗВА', help='лише названі: ' + ', '.join(DATASETS),
                       type=lambda name: {known.lower(): known for known in DATASETS}.get(name.lower(), name))
    group = parser.add_argument_group('Що завантажити').add_mutually_exclusive_group(required=True)
    for key, text in KEYS.items():
        group.add_argument(f'--{key}', dest='what', action='store_const', const=key, help=text)
    parser.add_argument_group('Куди').add_argument('--folder', type=Path, default=Path('datasets'), metavar='ТЕКА', help='тека для датасетів; якщо не вказати, то datasets: там їх шукають ноутбуки')
    args = parser.parse_args(sys.argv[1:] or ['--help'])     # без ключів показує довідку

    names = [name for name in DATASETS if name in args.dataset]
    sizes = [dict(zip(KEYS, DATASETS[name][2:]))[args.what] for name in names]
    print(f'Завантажую --{args.what} у теку {args.folder.resolve()}, на диску це {human(sum(disk for _, disk in sizes))}.', flush=True)
    tqdm.set_lock(threading.RLock())                         # стандартний замок після Ctrl+C лишає попередження
    queues = {}                                              # джерело: його датасети. Різні джерела завантажуються одночасно
    for i, (name, (network, _)) in enumerate(zip(names, sizes)):
        bar = tqdm(desc=f'{name:<16}', total=network * 1e9, unit='B', unit_scale=True, position=i, mininterval=.5, miniters=1, dynamic_ncols=True, disable=None, postfix='у черзі')
        queues.setdefault(DATASETS[name][0], []).append((name, bar))
    with ThreadPoolExecutor(len(queues)) as pool:
        try:
            missing = sum(pool.map(lambda queue: [name for name, bar in queue if not download(name, args.folder, args.what, bar)], queues.values()), [])
        except KeyboardInterrupt:                            # інакше Ctrl+C чекав би, доки потоки все завантажать
            print('\n' * len(names) + 'Зупинено. Та сама команда продовжить з цього місця.', flush=True)
            os._exit(130)
    for queue in queues.values():
        for _, bar in queue:
            bar.close()
    if missing:
        sys.exit(f'Не завантажилися: {", ".join(missing)}. Візьміть їх самі, посилання тут: {LINKS}.')


if __name__ == '__main__':
    main()
