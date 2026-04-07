# 🎮 GD AI Bot — Полный список задач для Claude Code

> **Назначение документа**: пошаговый список конкретных задач, каждую из которых можно передать Claude Code как отдельный промпт. Задачи упорядочены по зависимостям — нельзя приступать к блоку N, не завершив блок N-1.

---

## Блок 0 — Инициализация проекта

### 0.1 Структура репозитория
**Задача**: Создай структуру папок проекта `gd-ai-bot` со следующей иерархией:
```
gd-ai-bot/
├── src/
│   ├── capture/        # захват экрана
│   ├── env/            # gym-среда
│   ├── agent/          # модели и алгоритмы
│   ├── memory/         # буферы воспроизведения
│   ├── utils/          # вспомогательные функции
│   └── config/         # конфигурационные файлы
├── scripts/            # запуск обучения, тестов
├── logs/               # tensorboard / wandb логи
├── checkpoints/        # сохранённые веса моделей
├── tests/              # unit-тесты
└── notebooks/          # jupyter для анализа
```
Создай в каждой папке `__init__.py`. Создай корневой `README.md` с описанием проекта.

---

### 0.2 Зависимости и окружение
**Задача**: Создай `requirements.txt` со следующими зависимостями (укажи актуальные совместимые версии):
- `torch`, `torchvision` (CUDA-совместимые)
- `stable-baselines3[extra]`
- `gymnasium` (форк OpenAI gym)
- `opencv-python`
- `numpy`
- `dxcam` (быстрый захват экрана на Windows)
- `mss` (кроссплатформенный захват, fallback)
- `pynput`
- `pywin32` (для Windows API)
- `pymem` (чтение памяти процесса)
- `tensorboard`
- `wandb`
- `pytest`
- `python-dotenv`
- `pyyaml`
- `tqdm`
- `matplotlib`
- `pandas`

Создай `setup.py` с метаданными проекта. Создай `.env.example` с шаблоном переменных окружения.

---

### 0.3 Конфигурационная система
**Задача**: Создай `src/config/config.yaml` — главный конфиг проекта. Он должен содержать следующие секции:

**capture:**
- `fps_target: 60` — целевой FPS захвата
- `frame_width: 800`, `frame_height: 600` — размер окна игры
- `obs_width: 84`, `obs_height: 84` — размер observation после ресайза
- `frame_stack: 4` — количество стекуемых фреймов
- `grayscale: true`
- `crop_region` — координаты ROI: x1, y1, x2, y2 (область перед персонажем)

**game:**
- `window_title: "Geometry Dash"` — заголовок окна для поиска
- `player_color_rgb: [0, 255, 255]` — цвет персонажа по умолчанию
- `death_color_rgb: [255, 0, 0]` — цвет вспышки при смерти
- `modes: [cube, ship, wave, ball, spider, robot]`

**env:**
- `max_steps_per_episode: 10000`
- `reward_alive: 0.1`
- `reward_progress: 1.0`
- `reward_checkpoint: 10.0`
- `penalty_death: -10.0`
- `action_repeat: 4` — повтор действия N фреймов (frame skip)

**training:**
- `algorithm: PPO`
- `total_timesteps: 10_000_000`
- `n_envs: 1`
- `learning_rate: 3e-4`
- `n_steps: 2048`
- `batch_size: 64`
- `n_epochs: 10`
- `gamma: 0.99`
- `clip_range: 0.2`
- `ent_coef: 0.01`
- `checkpoint_freq: 50_000`

**logging:**
- `use_wandb: false`
- `use_tensorboard: true`
- `log_dir: logs/`
- `checkpoint_dir: checkpoints/`

Создай `src/config/loader.py` — класс `Config` с методом `from_yaml(path)`, возвращающий объект с атрибутами, соответствующими секциям конфига. Поддержи override через переменные окружения.

---

## Блок 1 — Захват состояния игры

### 1.1 Поиск окна игры
**Задача**: Создай `src/capture/window.py`. Реализуй класс `GameWindow` со следующими методами:
- `find_window(title: str) -> HWND` — найти окно Geometry Dash по заголовку (Windows API через `pywin32`); поднять `WindowNotFoundError` если не найдено
- `get_window_rect() -> tuple[int,int,int,int]` — получить координаты окна (x1,y1,x2,y2)
- `focus_window()` — сфокусировать окно (вынести на передний план)
- `is_window_alive() -> bool` — проверить, что процесс ещё запущен
- `get_process_handle() -> int` — получить PID процесса для последующего чтения памяти

Добавь логирование через `logging`. Создай unit-тест `tests/test_window.py` с mock для win32api.

---

### 1.2 Захват экрана
**Задача**: Создай `src/capture/screen.py`. Реализуй класс `ScreenCapture` с двумя бэкендами:

**DXCamBackend:**
- Инициализация `dxcam.create()` с указанием региона захвата
- `grab() -> np.ndarray` — захват кадра, возврат в BGR uint8
- Замер реального FPS через скользящее среднее по 60 кадрам
- Метод `benchmark(n_frames=300)` — замер производительности захвата

**MSSBackend (fallback):**
- Использует `mss.mss()` с явным указанием `monitor` региона
- Та же сигнатура методов

**ScreenCapture (фасад):**
- `__init__(backend='dxcam', region=None)` — автовыбор бэкенда; если dxcam недоступен — fallback на mss с предупреждением
- `grab() -> np.ndarray`
- `start()` / `stop()` для управления захватом
- Context manager (`__enter__` / `__exit__`)

Создай `tests/test_screen_capture.py`. Напиши скрипт `scripts/benchmark_capture.py` который запускает 1000 кадров и выводит среднее время захвата.

---

### 1.3 Препроцессинг кадров
**Задача**: Создай `src/capture/preprocessor.py`. Реализуй класс `FramePreprocessor`:

**Методы:**
- `preprocess(frame: np.ndarray) -> np.ndarray` — полный пайплайн обработки одного кадра
- `to_grayscale(frame) -> np.ndarray` — BGR → grayscale через `cv2.cvtColor`
- `resize(frame, width, height) -> np.ndarray` — ресайз через `cv2.resize` с `INTER_AREA`
- `normalize(frame) -> np.ndarray` — нормализация в float32 [0, 1]
- `crop_roi(frame, x1, y1, x2, y2) -> np.ndarray` — вырезать регион интереса

**FrameStack:**
- `__init__(n_frames: int = 4)` — инициализация дека
- `reset()` — заполнить дек одним и тем же кадром (первый кадр эпизода)
- `push(frame: np.ndarray) -> np.ndarray` — добавить кадр, вернуть стек (H, W, N)
- `get() -> np.ndarray` — получить текущий стек без добавления

Используй `collections.deque` с `maxlen`. Все операции должны быть vectorized через numpy без питоновских циклов по пикселям.

Создай `tests/test_preprocessor.py` с параметризованными тестами для разных размеров входных кадров.

---

### 1.4 Детектор состояния игры
**Задача**: Создай `src/capture/state_detector.py`. Реализуй класс `StateDetector`:

**Определение смерти персонажа:**
- `is_dead(frame: np.ndarray) -> bool` — детекция через анализ цвета: искать пиксели цвета вспышки смерти в заданной зоне экрана. Порог: если >50 подряд пикселей нужного цвета — смерть.
- Альтернативный метод: сравнение структурного сходства (SSIM) двух последних кадров — резкое падение < 0.3 = смерть.

**Определение режима персонажа:**
- `get_player_mode(frame: np.ndarray) -> str` — определить текущий режим (cube/ship/wave/ball/spider/robot) по форме спрайта в зоне персонажа. Использовать template matching через `cv2.matchTemplate`.
- Метод `load_templates(path: str)` — загрузить PNG-шаблоны спрайтов из папки

**Определение прогресса:**
- `get_progress_percentage(frame: np.ndarray) -> float` — распознать числовое значение прогресс-бара (0-100%) через анализ ширины полосы прогресса в верхней части экрана.

**Позиция персонажа:**
- `get_player_position(frame: np.ndarray) -> tuple[int, int]` — найти персонажа по цвету через `cv2.inRange`, вернуть центроид контура.

Добавь метод `visualize(frame) -> np.ndarray` — вернуть кадр с нарисованными поверх детекциями (cv2.rectangle, cv2.putText). Создай `scripts/test_detector.py` — интерактивный скрипт, который показывает детекции в реальном времени через `cv2.imshow`.

---

### 1.5 Чтение памяти процесса (опционально, но рекомендуется)
**Задача**: Создай `src/capture/memory_reader.py`. Реализуй класс `GDMemoryReader`:

Задокументированные смещения памяти Geometry Dash (версия 2.11 Steam):
- `0x3222D0` — base address
- Прогресс прохождения: `base + 0x164` (float)
- Позиция X персонажа: `base + 0x67C` (float)
- Позиция Y персонажа: `base + 0x680` (float)
- Скорость Y: `base + 0x684` (float)
- Состояние смерти: `base + 0x39C` (int, 1 = мёртв)
- Текущий режим: `base + 0x638` (int, 0=куб, 1=корабль, 2=волна, 3=мяч, 4=паук, 5=робот)

**Методы:**
- `attach(pid: int)` — подключиться к процессу через `pymem.Pymem`
- `read_float(offset: int) -> float`
- `read_int(offset: int) -> int`
- `get_game_state() -> dict` — вернуть словарь: `{progress, x, y, vel_y, is_dead, mode}`
- `detach()` — корректное отключение

Добавь `try/except` для `pymem.exception.ProcessNotFound`. Создай fallback: если pymem недоступен — `MemoryReader` заменяется на `VisionBasedReader` с той же сигнатурой, но использующий `StateDetector`.

---

## Блок 2 — Gym-среда

### 2.1 Базовый класс среды
**Задача**: Создай `src/env/gd_env.py`. Реализуй класс `GeometryDashEnv(gymnasium.Env)`:

**Пространства:**
- `observation_space = gymnasium.spaces.Box(low=0, high=1, shape=(84, 84, 4), dtype=np.float32)` — стек из 4 grayscale кадров
- `action_space = gymnasium.spaces.Discrete(2)` — 0 = ничего, 1 = нажать

**Методы:**
- `__init__(config: Config, render_mode: str = None)`
- `reset(seed=None, options=None) -> tuple[obs, info]` — перезапуск уровня (нажать R или пробел после смерти), ждать появления персонажа, вернуть первый стек наблюдений
- `step(action: int) -> tuple[obs, reward, terminated, truncated, info]`
  - Применить action через `pynput`
  - Сделать `action_repeat` шагов
  - Рассчитать reward (см. блок 2.2)
  - Вернуть terminated=True при смерти или завершении уровня
- `render() -> np.ndarray | None` — вернуть текущий кадр для отображения
- `close()` — освободить ресурсы

**В `info` словаре возвращать:**
- `progress` — текущий % прохождения
- `player_mode` — текущий режим персонажа
- `player_pos` — (x, y) позиция
- `steps` — счётчик шагов эпизода
- `fps` — реальный FPS среды

Подробная документация каждого метода через docstring. `metadata = {'render_modes': ['human', 'rgb_array']}`.

---

### 2.2 Система наград
**Задача**: Создай `src/env/reward.py`. Реализуй класс `RewardCalculator`:

**Компоненты награды:**
1. `reward_alive` — малая награда за каждый живой шаг (default: +0.01)
2. `reward_progress` — награда пропорциональная дельте прогресса: `delta_progress * scale`; delta = current_progress - best_progress_so_far (только если двигается вперёд)
3. `reward_checkpoint` — бонус при прохождении каждых 10% уровня (10.0)
4. `reward_completion` — огромная награда за завершение уровня (100.0)
5. `penalty_death` — штраф за смерть (-5.0)
6. `penalty_idle` — штраф если прогресс не менялся >200 шагов (-0.1 за шаг)

**Методы:**
- `calculate(prev_state: dict, curr_state: dict, is_dead: bool) -> tuple[float, dict]` — вернуть (total_reward, reward_components)
- `reset()` — сбросить накопленные счётчики (best_progress, idle_steps, last_checkpoint)

**Логирование компонентов:** каждый компонент должен отдельно трекаться в `reward_components` словаре для последующего отображения в TensorBoard.

Создай `tests/test_reward.py` с граничными случаями: смерть на 0%, прохождение на 100%, idle-пенализация.

---

### 2.3 Контроллер ввода
**Задача**: Создай `src/env/input_controller.py`. Реализуй класс `InputController`:

**Методы:**
- `press()` — нажать и сразу отпустить клавишу пробела (jump)
- `hold_press()` — удержать нажатой (для корабля)
- `release()` — отпустить
- `apply_action(action: int)` — 0 = ничего, 1 = press
- `restart_level()` — нажать пробел / R для рестарта
- `navigate_to_level(level_name: str)` — последовательность кликов для выбора уровня из меню (используй координаты или изображения кнопок)

Использовать `pynput.keyboard.Controller`. Добавь `action_delay` (минимальная пауза между действиями, default 1/60 сек). Логировать каждое действие в debug-режиме.

**Важно:** добавь `DummyInputController` с той же сигнатурой, но без реальных нажатий — для тестов и headless-режима.

---

### 2.4 Валидация среды
**Задача**: Создай `scripts/validate_env.py`. Скрипт должен:

1. Инициализировать `GeometryDashEnv`
2. Запустить `gymnasium.utils.env_checker.check_env(env)` — автоматическая проверка соответствия API
3. Выполнить 3 эпизода с случайными действиями (`env.action_space.sample()`)
4. Для каждого шага вывести: `step | action | reward | progress% | mode | terminated`
5. Построить гистограмму распределения наград за все эпизоды через matplotlib, сохранить в `logs/reward_distribution.png`
6. Замерить и вывести FPS среды (шагов/сек)

---

## Блок 3 — Архитектура нейронной сети

### 3.1 CNN Feature Extractor
**Задача**: Создай `src/agent/network.py`. Реализуй класс `GDFeatureExtractor(BaseFeaturesExtractor)` для stable-baselines3:

**Архитектура CNN:**
```
Input: (4, 84, 84) — 4 stacked grayscale frames
Conv2d(4 → 32, kernel=8, stride=4) + ReLU    → (32, 20, 20)
Conv2d(32 → 64, kernel=4, stride=2) + ReLU   → (64, 9, 9)
Conv2d(64 → 64, kernel=3, stride=1) + ReLU   → (64, 7, 7)
Flatten → 3136
Linear(3136 → 512) + ReLU
```

Это архитектура Nature DQN. Вычисли размерность выхода автоматически через forward pass с dummy input.

**Дополнительно:** создай `GDLSTMExtractor` — та же CNN, но вместо финального Linear добавить GRU(512, 256) для учёта временных зависимостей. Для этого потребуется `RecurrentPPO` из `sb3-contrib`.

Добавь метод `count_parameters() -> int`. Добавь forward hook для визуализации activation maps.

---

### 3.2 Конфигурация PPO агента
**Задача**: Создай `src/agent/ppo_agent.py`. Реализуй класс `GDAgent`:

**Методы:**
- `__init__(env, config: Config)`
- `build_model()` — создать `PPO` из stable-baselines3 с параметрами:
  - `policy = "CnnPolicy"` с кастомным `policy_kwargs = {"features_extractor_class": GDFeatureExtractor}`
  - Все гиперпараметры брать из `config.training`
  - `tensorboard_log = config.logging.log_dir`
- `train(total_timesteps: int, callbacks: list)` — запуск обучения
- `save(path: str)` — сохранить модель
- `load(path: str)` — загрузить модель
- `predict(obs: np.ndarray) -> int` — предсказать действие (deterministic=True)
- `evaluate(env, n_episodes: int = 10) -> dict` — оценить модель, вернуть `{mean_reward, std_reward, mean_progress, completion_rate}`

Добавь поддержку `device='auto'` (cuda если доступен).

---

### 3.3 Callbacks для обучения
**Задача**: Создай `src/agent/callbacks.py`. Реализуй следующие классы:

**CheckpointCallback:**
- Сохранять модель каждые N шагов в `checkpoints/model_{timestep}.zip`
- Хранить только последние K чекпоинтов (удалять старые)
- Логировать путь сохранения

**ProgressCallback:**
- Каждые N шагов логировать в TensorBoard:
  - `train/mean_episode_reward`
  - `train/mean_progress_percent`
  - `train/episode_length`
  - `train/completion_rate`
  - Каждый компонент награды отдельно
- Выводить в консоль прогресс-бар через `tqdm`

**EarlyStoppingCallback:**
- Остановить обучение если `mean_progress` не растёт >500k шагов
- Порог: рост менее 1% за окно

**BestModelCallback:**
- Отслеживать лучшую модель по `mean_progress`
- Сохранять в `checkpoints/best_model.zip`

---

## Блок 4 — Обучение

### 4.1 Скрипт обучения
**Задача**: Создай `scripts/train.py`. Реализуй полный pipeline обучения с аргументами командной строки через `argparse`:

**Аргументы:**
- `--config` — путь к config.yaml
- `--resume` — путь к чекпоинту для продолжения обучения
- `--level` — название уровня GD (default: "Stereo Madness")
- `--timesteps` — переопределить total_timesteps
- `--wandb` — включить логирование в wandb
- `--seed` — random seed

**Последовательность:**
1. Загрузить конфиг
2. Установить seed для reproducibility (numpy, torch, random)
3. Инициализировать среду + проверить через `check_env`
4. Создать агента (или загрузить из `--resume`)
5. Настроить callbacks
6. Запустить обучение
7. Сохранить финальную модель
8. Запустить evaluate на 10 эпизодах, вывести результаты

Добавь обработку `KeyboardInterrupt` — при Ctrl+C сохранить модель перед выходом.

---

### 4.2 Скрипт оценки
**Задача**: Создай `scripts/evaluate.py`. Реализуй скрипт для оценки обученной модели:

**Аргументы:**
- `--model` — путь к сохранённой модели
- `--episodes` — количество эпизодов (default: 20)
- `--render` — показывать окно с overlay
- `--record` — записать видео в `logs/eval_video.mp4`

**Вывод:**
- Таблица эпизодов: `episode | total_reward | max_progress | steps | died_at`
- Итоговая статистика: mean/std/max по всем метрикам
- Сохранить результаты в `logs/eval_results.json`

**Overlay (если --render):**
- Использовать `cv2.imshow` + наложить текст с текущим reward, progress%, action
- FPS ограничить до 60

---

### 4.3 Гиперпараметрный поиск
**Задача**: Создай `scripts/hyperparameter_search.py`. Реализуй простой grid search по ключевым гиперпараметрам:

**Параметры для поиска:**
- `learning_rate: [1e-4, 3e-4, 1e-3]`
- `n_steps: [1024, 2048, 4096]`
- `ent_coef: [0.0, 0.01, 0.05]`

**Для каждой комбинации:**
- Обучать 500k шагов
- Оценить на 5 эпизодах
- Записать `max_progress` как метрику

**Результат:**
- Сохранить все результаты в `logs/hparam_search.csv`
- Построить heatmap через matplotlib: `learning_rate vs n_steps → max_progress`
- Вывести топ-3 конфигурации

---

## Блок 5 — Утилиты и вспомогательные инструменты

### 5.1 Логирование и мониторинг
**Задача**: Создай `src/utils/logger.py`. Реализуй класс `TrainingLogger`:

- Обёртка над Python `logging` + TensorBoard `SummaryWriter`
- Метод `log_scalar(tag, value, step)` — пишет в TensorBoard и в консоль (если verbose)
- Метод `log_image(tag, image_array, step)` — пишет изображение в TensorBoard
- Метод `log_histogram(tag, values, step)` — гистограмма активаций/весов
- Метод `log_video(tag, frames, step, fps=30)` — видео в TensorBoard
- Поддержка WandB: если `use_wandb=True` — дублировать все вызовы в `wandb.log()`
- Метод `save_config(config: dict)` — сохранить конфиг как артефакт
- `__enter__` / `__exit__` для context manager

Создай `src/utils/timer.py` — класс `Timer` с методами `start()`, `stop()`, `elapsed()`, декоратор `@timer` для измерения времени функций.

---

### 5.2 Визуализация обучения
**Задача**: Создай `src/utils/visualizer.py`. Реализуй класс `TrainingVisualizer`:

**Методы:**
- `plot_learning_curve(log_dir: str, save_path: str)` — прочитать TensorBoard логи через `tensorboard.backend.event_processing`, построить график reward и progress по шагам
- `plot_reward_components(log_dir: str)` — stacked area chart всех компонентов награды
- `plot_action_distribution(actions: list)` — pie chart распределения действий
- `create_training_report(log_dir: str, output_path: str)` — сгенерировать HTML-отчёт с графиками через `matplotlib` + `jinja2`

Все графики в едином стиле (использовать `plt.style.use('seaborn-v0_8-darkgrid')`). Сохранение в PNG и SVG форматах.

---

### 5.3 Запись и воспроизведение игровых сессий
**Задача**: Создай `src/utils/recorder.py`. Реализуй класс `SessionRecorder`:

**Запись:**
- `start_recording(output_path: str, fps: int = 30)` — инициализировать `cv2.VideoWriter`
- `add_frame(frame: np.ndarray, info: dict)` — добавить кадр с overlay (progress, reward, action, mode)
- `stop_recording()` — завершить и сохранить видео

**Overlay на каждый кадр:**
```
Progress: 47.3%  |  Reward: +0.1  |  Action: JUMP  |  Mode: CUBE
```
Использовать контрастный текст с тенью для читаемости.

**Сохранение траектории:**
- `save_trajectory(path: str)` — сохранить `{observations, actions, rewards, infos}` в `.npz` для последующего offline-анализа
- `load_trajectory(path: str) -> dict`

---

### 5.4 Инструмент разметки данных
**Задача**: Создай `scripts/annotate_templates.py`. Интерактивный скрипт для создания шаблонов детектора:

1. Запускает захват экрана
2. Показывает кадры в реальном времени через `cv2.imshow`
3. По нажатию `S` — сохраняет текущий кадр с диалогом ввода имени шаблона (cube, ship, wave...)
4. Автоматически вырезает зону персонажа (по заданным координатам из конфига) и сохраняет в `src/capture/templates/`
5. По нажатию `Q` — выход

Дополнительно: сохранить `.json` с метаданными каждого шаблона (режим, координаты, timestamp).

---

## Блок 6 — Тестирование

### 6.1 Unit-тесты препроцессора
**Задача**: Создай `tests/test_preprocessor.py`. Покрыть тестами:
- `to_grayscale`: входной BGR → выход 2D array
- `resize`: корректность размера выхода при разных входных размерах
- `normalize`: значения строго в [0, 1], dtype = float32
- `crop_roi`: корректность вырезания при граничных координатах
- `FrameStack.reset`: все 4 фрейма одинаковы после сброса
- `FrameStack.push`: FIFO порядок корректен

Использовать `pytest` + `numpy.testing.assert_array_equal`.

---

### 6.2 Unit-тесты среды
**Задача**: Создай `tests/test_env.py`. Использовать `unittest.mock.patch` для мока реального захвата экрана:

Тесты:
- `test_reset_returns_correct_shape` — obs shape = (84, 84, 4)
- `test_step_action_0_no_input` — при action=0 InputController не вызывается
- `test_step_death_terminates` — если `is_dead=True`, `terminated=True`
- `test_step_reward_on_progress` — при движении вперёд reward > 0
- `test_observation_space_valid` — obs всегда в пределах observation_space
- `test_action_space_valid` — action_space содержит ровно 2 действия
- `test_info_contains_required_keys` — info содержит progress, mode, pos, steps, fps

---

### 6.3 Интеграционный тест
**Задача**: Создай `tests/test_integration.py`. Тест запускает среду с `DummyInputController` (без реального GD) и фиктивным захватом (случайные кадры):

- Проверить полный цикл: reset → 100 шагов → проверить что среда не крашится
- Проверить что reward накапливается как ожидается
- Проверить что info корректно обновляется
- Замерить производительность: ≥10 шагов/сек даже с headless capture

---

## Блок 7 — Документация

### 7.1 README проекта
**Задача**: Создай полный `README.md` с разделами:
- Описание проекта и демо-гифка (placeholder)
- Архитектурная схема (ASCII-диаграмма: Game → Screen Capture → Preprocessor → Env → PPO Agent → Action)
- Требования: Python 3.10+, Geometry Dash Steam, Windows 10/11, CUDA (опционально)
- Установка: шаги с командами
- Быстрый старт: запуск обучения за 3 команды
- Описание конфига (таблица всех параметров)
- Структура проекта (дерево папок)
- Результаты обучения (таблица: timesteps → max_progress%, placeholder)
- Known Issues и Roadmap
- Лицензия: MIT

---

### 7.2 Технический дневник экспериментов
**Задача**: Создай `docs/experiments.md` — шаблон дневника для записи результатов:

Таблица экспериментов:
```
| ID | Date | Algorithm | LR | n_steps | ent_coef | Max Progress | Notes |
```

Секции для каждого эксперимента:
- Гипотеза
- Изменения относительно baseline
- Результаты (с графиком)
- Выводы
- Следующие шаги

Заполни первый эксперимент (Experiment 001) как baseline: PPO с параметрами по умолчанию.

---

## Порядок выполнения

```
Блок 0 (0.1 → 0.2 → 0.3)
    ↓
Блок 1 (1.1 → 1.2 → 1.3 → 1.4 → 1.5*)
    ↓
Блок 2 (2.1 → 2.2 → 2.3 → 2.4)
    ↓
Блок 3 (3.1 → 3.2 → 3.3)
    ↓
Блок 4 (4.1 → 4.2 → 4.3*)
    ↓
Блок 5 (параллельно с 3-4)
    ↓
Блок 6 (после каждого блока)
    ↓
Блок 7 (в конце)
```

`*` — опциональные задачи, можно пропустить в первой итерации

---

## Примерный промпт для Claude Code

Для каждой задачи используй шаблон:

```
Контекст: Разрабатываю ИИ-бота для Geometry Dash на Python.
Структура проекта: [вставь дерево папок]
Зависимости: [вставь requirements.txt]
Конфиг: [вставь config.yaml]

Задача [номер]: [скопируй текст задачи из этого документа]

Требования:
- Весь код с type hints
- Docstrings для всех публичных методов
- Логирование через модуль logging (не print)
- Обработка исключений с информативными сообщениями
- Следуй PEP 8
```
