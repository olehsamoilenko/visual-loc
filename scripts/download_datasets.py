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
from textwrap import shorten

import numpy as np
import requests
from remotezip import RemoteZip
from tqdm import tqdm
from tqdm.utils import CallbackIOWrapper
from urllib3.exceptions import HTTPError
from urllib3.util import Retry

HF = 'https://huggingface.co/datasets/'
DRIVE = 'https://drive.usercontent.google.com/download?export=download&confirm=t&id='
ZENODO = 'https://zenodo.org/api/records/{}/files/{}/content'
ORTHOLOC = 'https://webshare.cvg.cit.tum.de/g/papers/Dhaouadi/OrthoLoC'

WAIT = 10, 60                                                # секунд на з'єднання й на відповідь
web = requests.Session()                                     # повторює запит після збою й чекає, якщо сервер просить
web.mount('https://', requests.adapters.HTTPAdapter(max_retries=Retry(
    total=8, connect=5, read=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))))
local = threading.local()                                    # local.bar — смуга датасету, який завантажує цей потік


def refused(answer, **kwargs):
    if 'Range' in answer.request.headers and answer.status_code == 200:       # замість частини файлу прийшла сторінка
        raise requests.RequestException('сервер не віддав файл. На Google Drive так буває, коли за добу його завантажили забагато разів')


def count(answer, **kwargs):
    answer.raw.read = CallbackIOWrapper(advance, answer.raw).read             # кожен отриманий шматок рухає смугу


web.hooks['response'] += [refused, count]


def advance(size):
    """Рухає смугу датасету, який завантажує цей потік."""
    bar = local.bar
    bar.total = max(bar.total, bar.n + size)                 # розмір датасету округлено, тож байтів буває трохи більше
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


def hub(repo):
    """Шляхи всіх файлів датасету на Hugging Face."""
    return [file['rfilename'] for file in get(f'https://huggingface.co/api/datasets/{repo}').json()['siblings'] if file['rfilename'] != '.gitattributes']


def read(archive, member):
    """Файл з архіву на сервері, шматками, щоб смуга рухалася рівно."""
    with archive.open(member) as file:
        return b''.join(iter(lambda: file.read(2 ** 20), b''))


def unzip(url, files):
    """Лише потрібні файли з архіву на сервері: {шлях в архіві: куди покласти}. Увесь архів не завантажується."""
    advance(sum(path.stat().st_size for path in files.values() if path.exists()))
    files = {member: path for member, path in files.items() if not path.exists()}
    if files:
        with RemoteZip(direct(url) if url.startswith(HF) else url, session=web, timeout=WAIT) as archive:
            for member, path in files.items():
                write(path, read(archive, member))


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


def anyvisloc_trial(meta):
    """60 фото місця 08, рівномірно з усієї його таблиці."""
    every = sorted(row['sample_id'] for row in csv.DictReader((meta / 'L08_photos.csv').open()))
    return [every[round(i * (len(every) - 1) / 59)] for i in range(60)]


# Датасети: root — тека, what — metadata, sample чи full. Фото й карти лягають у <датасет>/ за тими самими шляхами, що й у датасеті,
# таблиці окремо, у metadata/<датасет>/. Самих файлів скрипт не змінює

def dense_uav(root, what):
    url = HF + 'Dmmm997/DenseUAV/resolve/main/DenseUAV.zip'
    files = {f'DenseUAV/{name}': root / 'metadata/DenseUAV' / name for name in ('Dense_GPS_ALL.txt', 'Dense_GPS_train.txt', 'Dense_GPS_test.txt')}
    if what == 'sample':                                     # кожне 50-те місце й перше тестове
        for number in (*range(0, 3033, 50), 2256):
            photos, maps = ('train/drone', 'train/satellite') if number < 2256 else ('test/query_drone', 'test/gallery_satellite')
            for height in ('H80', 'H90', 'H100'):
                for name in (f'{photos}/{number:06d}/{height}.JPG', f'{maps}/{number:06d}/{height}.tif', f'{maps}/{number:06d}/{height}_old.tif'):
                    files[f'DenseUAV/{name}'] = root / 'DenseUAV' / name
    unzip(url, files)
    if what == 'full':
        unzip_all(url, root / 'DenseUAV.zip')


def vpair(root, what):
    url, meta = 'https://ltc.cvg.cit.tum.de/vpair/vpair.zip', root / 'metadata/VPAIR'
    files = {name: meta / name for name in ('poses.csv', 'camera_calibration.yaml', 'License.txt')}
    if what == 'sample':                                     # перші 200 пар, ті самі, що в офіційному зразку авторів
        files |= {name: root / 'VPAIR' / name for number in range(1, 201) for name in (f'queries/{number:05d}.png', f'reference_views/{number:05d}.png')}
    unzip(url, files)
    if what == 'full':
        unzip_all(url, root / 'VPAIR/vpair.zip')
    # висота над землею: таблиця автора з https://github.com/AerVisLoc/vpair/issues/4
    save('https://github.com/AerVisLoc/vpair/files/12337294/distance_to_ground.csv', meta / 'distance_to_ground.csv')
    # тип місцевості й координати в метрах є лише для перших 199 пар
    unzip(ZENODO.format(6473989, 'vpair_sample.zip'), {f'vpair_sample/{name}': meta / name for name in ('poses_query.txt', 'poses_reference_view.txt')})


def uav_visloc(root, what):
    """Нова версія. Рейси 22–30 пропускаємо: це вирізки з готових ортофото, а не фото з дрона."""
    meta, out = root / 'metadata/UAV-VisLoc', root / 'UAV-VisLoc'
    for name in ('gt.json', 'README.md'):
        save(ZENODO.format(24442075, name), meta / name)
    nearest = {q['query']: min(q['gt'][0], key=lambda tile: tile[1])[0] for q in json.loads((meta / 'gt.json').read_text())['info']}
    for flight in (f'{number:02d}' for number in range(1, 22)):
        url = ZENODO.format(24442075, f'{flight}.zip')
        files = {f'{flight}/{name}': meta / name for name in (f'{flight}-UAV-coordinates.csv', f'{flight}-satellite-tile-coordinates.csv')}
        if what == 'sample':                                 # дев'ять пар, рівномірно вздовж маршруту
            photos = sorted(name for name in nearest if name.startswith(flight + '_'))
            for photo in (photos[int(len(photos) * share)] for share in (.1, .2, .3, .4, .5, .6, .7, .8, .9)):
                for name in (f'{flight}/UAV-image/{photo}', f'{flight}/satellite-tile/{nearest[photo]}'):
                    files[name] = out / name
        unzip(url, files)
        if what == 'full':
            unzip_all(url, out / f'{flight}.zip')


def uav_visloc_first(root, what):
    """Перша версія: сирі фото й великі карти, для кожної карти відомо місяць зйомки.
    Беремо копію з Hugging Face: файли ті самі, що в архіві авторів на Google Drive, але без його добового ліміту."""
    repo, names = 'mvidem/UAV-VisLoc', []
    tables = [f'{number:02d}/{number:02d}.csv' for number in range(1, 12)] + ['satellite_ coordinates_range.csv', 'README_dataset.txt']
    if what == 'sample':                                     # проба, рейси 01 і 06 рівномірно та їхні карти. Фото 06_0093–06_0184 пропускаємо: у них хибні координати
        more = {'01': range(1, 818, 10), '06': (*range(1, 93, 6), *range(185, 345, 6))}
        names = [*VISLOC_TRIAL, *(f'{flight}/drone/{flight}_{number:04d}.JPG' for flight in more for number in more[flight]),
                 '01/satellite01.tif', '06/satellite06.tif', '09/satellite09_02-02.tif']
    if what == 'full':
        names = hub(repo)
    for name in tables:
        save(f'{HF}{repo}/resolve/main/{name}', root / 'metadata/UAV-VisLoc-1' / Path(name).name)
    for name in dict.fromkeys(names):
        save(f'{HF}{repo}/resolve/main/{name}', root / 'UAV-VisLoc-1' / name)


def any_visloc(root, what):
    """Стороння копія на Hugging Face, місця 01–10. Офіційні OneDrive і Baidu відкриваються лише в браузері."""
    meta = root / 'metadata/AnyVisLoc'
    for scene in (f'{number:02d}' for number in range(1, 11)):
        url, folder, table = f'{HF}haiduonghuynhle/AnyVisLoc/resolve/main/Scene_{scene}.zip', root / f'AnyVisLoc/Scene_{scene}', meta / f'L{scene}_photos.csv'
        if what == 'full':
            unzip_all(url, root / f'AnyVisLoc/Scene_{scene}.zip')
        files = {f'Scene_{scene}/L{scene}_reference.json': meta / f'L{scene}_reference.json'}
        if not table.exists():
            rows = map(camera, map(np.load, sorted(folder.glob('*.npz')))) if what == 'full' else cameras(url)
            text = io.StringIO()
            csv.writer(text, lineterminator='\n').writerows([CAMERA.split(), *rows])
            write(table, text.getvalue().encode())
        if what == 'sample' and scene != '03':               # кожне 90-те фото, у місці 08 проба. Місце 03 пропускаємо: сама його карта важить 266 МБ
            names = [row['sample_id'] for row in csv.DictReader(table.open())][::90]
            names = {'06': names + ['L06_0316', 'L06_0856', 'L06_1036', 'L06_1306'], '08': anyvisloc_trial(meta)}.get(scene, names)
            names = [f'{name}.npz' for name in names] + ['satellite_map.png', 'satellite_dsm.npy']
            if scene == '08':                                # за картою висот matcher_trials.ipynb знаходить рівень землі
                names.append('aerial_dsm.npy')
            files |= {f'Scene_{scene}/{name}': folder / name for name in names}
        unzip(url, files)
    if what == 'full':
        tqdm.write('AnyVisLoc: скрипт завантажує місця 01–10. Звідки взяти 11–24: docs/datasets.md')


CAMERA = 'sample_id scene_id x y z roll tilt yaw height_px width_px uav_downsample fx fy cx cy k1 k2 p1 p2 k3'


def camera(npz):
    """Рядок таблиці: положення й кути камери для одного фото."""
    K = npz['K']
    return [str(npz['sample_id']), int(npz['scene_id']), *npz['xyz'].tolist(), *npz['euler_deg'].tolist(), *npz['image_size'].tolist(),
            float(npz['uav_downsample']), K[0, 0], K[1, 1], K[0, 2], K[1, 2], *npz['dist'].tolist()]


def cameras(url):
    """Ті самі рядки для всіх фото місця просто з сервера. Самі фото не завантажуються, лише кінець кожного файлу."""
    with RemoteZip(direct(url), session=web, timeout=WAIT) as archive:
        members = sorted(archive.infolist(), key=lambda member: member.header_offset)
        ends = [member.header_offset for member in members[1:]] + [archive.start_dir]
    rows = []
    for i, (member, end) in enumerate(zip(members, ends)):
        if i % 500 == 0:
            address = direct(url)                            # пряма адреса діє годину, а повільне з'єднання може читати й довше
        if member.filename.endswith('.npz'):
            rows.append(camera_tail(address, member, end))
    return sorted(rows)


def camera_tail(url, member, end):
    for size in (80_000, 160_000, 320_000, end - member.header_offset):
        tail = unpack_tail(get(url, headers={'Range': f'bytes={end - size}-{end - 1}'}).content)
        try:                                                 # замість фото підставляємо нулі, числа лежать після нього
            return camera(np.load(io.BytesIO(b'PK\3\4'.ljust(member.file_size - len(tail), b'\0') + tail)))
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


def ortholoc(root, what):
    """Лише частина xDOP: у ній карта з іншої зйомки."""
    shown = """L08_xDOP0015 L08_xDOP0158 L50_xDOP0009 L50_xDOP0014 L51_xDOP0024 L51_xDOP0031 L07_xDOP0247 L12_xDOP0103 L12_xDOP0126 L12_xDOP0247
        L13_xDOP0017 L13_xDOP0068 L14_xDOP0024 L14_xDOP0071 L15_xDOP0022 L17_xDOP0064 L19_xDOP0199 L20_xDOP0048 L20_xDOP0149 L22_xDOP0045
        L23_xDOP0108 L25_xDOP0003 L26_xDOP0128 L27_xDOP0054 L28_xDOP0038 L28_xDOP0047 L33_xDOP0138 L34_xDOP0127 L36_xDOP0110 L38_xDOP0039
        L42_xDOP0022 L44_xDOP0008 L45_xDOP0066 L46_xDOP0008 L47_xDOP0058 L48_xDOP0046 L49_xDOP0049""".split()
    for split in ('train', 'val', 'test_inPlace', 'test_outPlace'):
        names = sorted(re.findall(r'href="(L\d+_xDOP\d+)\.json"', get(f'{ORTHOLOC}/unpacked/{split}/cameras/').text))
        for name in names:
            save(f'{ORTHOLOC}/unpacked/{split}/cameras/{name}.json', root / f'metadata/OrthoLoC_xDOP/{split}/{name}.json')
        files = [f'full/{split}/{name}.npz' for name in names] if what == 'full' else []
        if what != 'metadata':                               # кожна 40-ва пара й 37 вибраних, звичайними зображеннями: такі читають ноутбуки
            files += [f'unpacked/{split}/{kind}' for name in names if name in names[::40] + shown
                      for kind in (f'queries/{name}.jpg', f'DOPs/{name}.tif', f'DSMs/{name}.tif')]
        for file in files:
            save(f'{ORTHOLOC}/{file}', root / 'OrthoLoC' / file)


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
        unzip(url, files)
    if what == 'full':
        unzip_all(url, root / 'SUES-200/SUES-200.zip')


def aerial_extre_match(root, what):
    repo, names = 'Xecades/AerialExtreMatch-Localization', []
    tables = ('gt_pose.txt', 'intrinsic.txt', 'pose.txt', 'README.md', 'LQref/DOM.tfw', 'LQref/DSM.tfw')
    if what == 'sample':                                     # проба, кожне друге фото й супутникова карта з висотами
        photos = sorted(name for name in hub(repo) if name.startswith('rgb/'))
        names = [*EXTREMATCH_TRIAL, *photos[::2], 'LQref/DOM.tif', 'LQref/DSM.tif']
    if what == 'full':
        names = hub(repo)
    for name in tables:
        save(f'{HF}{repo}/resolve/main/{name}', root / 'metadata/AerialExtreMatch' / name)
    for name in dict.fromkeys(names):
        save(f'{HF}{repo}/resolve/main/{name}', root / 'AerialExtreMatch' / name)


# датасет: (джерело, функція, далі для metadata, sample і full: скільки ГБ завантажиться, це довжина смуги, і скільки буде на диску).
# metadata й sample виміряно 2026-12-27, full пораховано за переліками файлів в архівах і на серверах.
# Датасети одного джерела завантажуються по черзі, в один потік, щоб сервер не заблокував. AnyVisLoc останній, бо він найдовший,
# а VPAIR стоїть у черзі до Zenodo, бо там лежать дві його таблиці (решта на окремому сервері)
DATASETS = {
    'DenseUAV': ('Hugging Face', dense_uav, (.006, .00095), (.268, .265), (16.75, 16.846)),
    'VPAIR': ('Zenodo', vpair, (.002, .00032), (.380, .379), (20.49, 20.52)),
    'UAV-VisLoc': ('Zenodo', uav_visloc, (.015, .00945), (.428, .421), (92.46, 160.54)),
    'UAV-VisLoc-1': ('Hugging Face', uav_visloc_first, (.001, .00077), (1.739, 1.739), (23.96, 23.98)),
    'OrthoLoC': ('TUM', ortholoc, (.006, .01924), (1.123, 1.138), (80.52, 80.54)),
    'SUES-200': ('Google Drive', sues_200, (0, 0), (.039, .034), (5.70, 5.78)),
    'AerialExtreMatch': ('Hugging Face', aerial_extre_match, (.0001, .00014), (.950, .950), (13.22, 13.22)),
    'AnyVisLoc': ('Hugging Face', any_visloc, (1.331, .00406), (2.322, 1.049), (45.83, 46.73)),
}
KEYS = {'metadata': 'лише таблиці: координати, висоти, кути, без фото', 'sample': 'таблиці й по 150–200 фото, досить для ноутбуків', 'full': 'таблиці й усі фото'}


LINKS = 'docs/datasets.md, розділ «Де взяти й скільки важить»'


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, formatter_class=lambda prog: argparse.HelpFormatter(prog, max_help_position=32))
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
