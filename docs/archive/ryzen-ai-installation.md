# AMD XDNA2 NPU + Ryzen AI 1.9 + BGE-reranker-v2-m3 на Linux: полный гайд с нуля

> Исторический материал. Текущий запуск и диагностика описаны в [Model Hub](../model-hub.md) и [диагностике](../troubleshooting.md).

> **Версия руководства:** 20 ноября 2026 года.<br>
> **Цель:** нативный инференс `BAAI/bge-reranker-v2-m3` на AMD XDNA2 NPU через XRT → AMD XDNA userspace plugin → Ryzen AI Software 1.9 → ONNX Runtime / `VitisAIExecutionProvider`, затем HTTP `/v1/rerank` для Haiku-RAG. **Ни Docker, ни GPU/ROCm, ни vLLM для этого не нужны.**<br>
> **Основной испытанный маршрут:** CachyOS/Arch, штатный `amdxdna` из ядра, самостоятельно собранные XRT 2.27 и XDNA plugin 2.27, Python 3.12, Ryzen AI 1.9.<br>
> **Другие Linux:** отдельная ветка для Ubuntu 24.04; пояснения для Fedora, Debian и прочих glibc-дистрибутивов.

## Оглавление

1. [Ограничения и конечный результат](#1-ограничения-и-конечный-результат)
2. [Испытанная конфигурация и версии](#2-испытанная-конфигурация-и-версии)
3. [Карта установки и обязательность шагов](#3-карта-установки-и-обязательность-шагов)
4. [Проверка аппаратуры, ядра и прошивки](#4-проверка-аппаратуры-ядра-и-прошивки)
5. [Права доступа и memlock](#5-права-доступа-и-memlock)
6. [Ветка A: Arch / CachyOS — XRT и userspace plugin](#6-ветка-a-arch--cachyos--xrt-и-userspace-plugin)
7. [Ветка B: Ubuntu 24.04 — пакеты AMD](#7-ветка-b-ubuntu-2404--пакеты-amd)
8. [Ветка C: другие дистрибутивы](#8-ветка-c-другие-дистрибутивы)
9. [Проверка XRT до установки SDK](#9-проверка-xrt-до-установки-sdk)
10. [Python 3.12 без изменения системного Python](#10-python-312-без-изменения-системного-python)
11. [Установка Ryzen AI Software 1.9](#11-установка-ryzen-ai-software-19)
12. [Загрузка AMD ONNX Runtime: совместимость библиотек](#12-загрузка-amd-onnx-runtime-совместимость-библиотек)
13. [Первый NPU quicktest — без ложного CPU-успеха](#13-первый-npu-quicktest--без-ложного-cpu-успеха)
14. [Универсальный запуск окружения](#14-универсальный-запуск-окружения)
15. [Загрузка BGE-reranker-v2-m3 ONNX](#15-загрузка-bge-reranker-v2-m3-onnx)
16. [Статический граф 1 × 128 токенов](#16-статический-граф-1--128-токенов)
17. [CPU/NPU-проба, контроль точности и замер скорости](#17-cpunpu-проба-контроль-точности-и-замер-скорости)
18. [HTTP reranker API](#18-http-reranker-api)
19. [Подключение к Haiku-RAG](#19-подключение-к-haiku-rag)
20. [Автозапуск через systemd --user (необязательно)](#20-автозапуск-через-systemd---user-необязательно)
21. [Оптимизация контекста, batch и скорости (необязательно)](#21-оптимизация-контекста-batch-и-скорости-необязательно)
22. [Диагностика и типичные ошибки](#22-диагностика-и-типичные-ошибки)
23. [Обновления, воспроизводимость и откат](#23-обновления-воспроизводимость-и-откат)
24. [Итоговый чек-лист](#24-итоговый-чек-лист)
25. [Первоисточники](#25-первоисточники)

---

## 1. Ограничения и конечный результат

**Важно: «любой Linux» не означает «любое железо».** Для именно этого маршрута необходим **поддерживаемый AMD Ryzen AI NPU**, в данном случае XDNA2 (`aie2p`, Strix/Gorgon и родственные семейства, если поддерживаются выбранным релизом SDK). На обычном Ryzen без NPU, Intel, ARM, Apple Silicon или дискретной видеокарте подобная схема не заработает. Для XDNA1 могут требоваться другие настройки, бинарники, совместимые версии и модельные ограничения.

По состоянию на указанную дату AMD документирует Linux-ветку Ryzen AI 1.9 прежде всего для **Ubuntu 24.04 LTS**. Arch/CachyOS и остальные варианты — **экспериментальная адаптация**, даже если они успешно прошли тесты. Требуется **x86_64 Linux на glibc** с совместимыми драйвером, прошивкой и библиотеками; для musl/Alpine и прочих нестандартных ABI готовые AMD Python wheels могут не подойти.

### Что именно считается успехом

| Уровень | Проверка | Что доказывает |
|---|---|---|
| 1 | `/dev/accel/accel0`, `amdxdna` | Ядро обнаружило NPU |
| 2 | `xrt-smi examine`, `xrt-smi validate` | XRT взаимодействует с NPU и его GEMM/тестами |
| 3 | `onnxruntime.get_available_providers()` | AMD Vitis AI EP установлен, **но ещё не доказано**, что модель работает на NPU |
| 4 | Quicktest: `Actually running on NPU 1` и NPU-подграфы | Модель реально скомпилирована/выполнена на NPU |
| 5 | BGE: NPU-подграфы, близкие CPU logits, быстрее CPU, HTTP ответ | Рабочий reranker с практической ценностью |
| 6 | Запрос Haiku-RAG вызывает `POST /v1/rerank` | Реальная интеграция без смены embedding-модели |

**Опасная ловушка:** `Test Finished` и даже `exit code 0` сами по себе **не являются** доказательством работы NPU: ONNX Runtime может автоматически исполнить модель на CPU, если Vitis AI EP не загрузился.

### Архитектура

```text
Документы → Haiku-RAG → embeddings (оставить прежний Ollama/BGE-M3)
                                  ↓
                            запрос к reranker
                                  ↓
                      POST http://127.0.0.1:8765/v1/rerank
                                  ↓
                  Flask/Waitress + BGE tokenizer + ONNX
                                  ↓
                       ONNX Runtime 1.30.0
                                  ↓
                     VitisAIExecutionProvider
                                  ↓
                       Ryzen AI Software 1.9
                                  ↓
                       XRT + XDNA userspace plugin
                                  ↓
                      Linux amdxdna + прошивка
                                  ↓
                         AMD XDNA2 NPU
```

Скрипты далее в основном даны для **Bash**, так как так проще переносить команды между Linux. Для **fish** в нужных местах приведены эквиваленты. Не вставляйте Bash-команды с `export`, `source .../activate` и `<<'EOF'` непосредственно в fish без адаптации; удобно запустить `bash` для всей установки или исполнять отдельные `.sh` файлы.

## 2. Испытанная конфигурация и версии

Эта таблица — **фактически проверенный пример**, а не минимальные требования AMD и не гарантия совместимости будущих обновлений.

| Часть | Испытанный вариант |
|---|---|
| Ноутбук | ASUS Vivobook S 16 M5606WA |
| CPU / NPU | AMD Ryzen AI 9 365, XDNA2 Strix |
| NPU | `aie2p`, физическая топология `6x8` |
| GPU | Radeon 880M (в этой установке **не используется**) |
| ОС | CachyOS (Arch Linux) |
| Ядро | `7.3.5-1-cachyos` |
| Драйвер | `amdxdna` **из ядра**, без DKMS-подмены |
| Прошивка NPU | `1.1.2.64` |
| XRT + XDNA plugin | `2.27.0`, **из одной ревизии** исходников |
| Исходный репозиторий XDNA | `amd/xdna-driver`, испытанная ревизия `8a5d53da` (19.11.2026) |
| XRT submodule | `4f7d26105` (указатель из XDNA-репозитория) |
| SDK | Ryzen AI Software `1.9` |
| Python | `3.12.13` через `uv` |
| ONNX Runtime | `onnxruntime-vitisai 1.30.0` |
| Установленные компоненты | `voe 1.9.0`, `flexml 1.9.0`, `onnxruntime-providers-ryzenai 1.9.0` |
| Модель | `onnx-community/bge-reranker-v2-m3-ONNX`, FP32 + внешний файл весов |
| Вход первого теста | `batch=1`, `sequence_length=128` |
| Доступная RAM | ~19 ГиБ + ~39 ГиБ swap (завелось, но это мало для тяжёлых компиляций) |

**О памяти:** на этой машине установщик предупреждал о **36 ГБ RAM**, а официальная документация Ryzen AI 1.9 указывает **64 ГБ рекомендуемых**. На ~19 ГиБ удалось скомпилировать BGE при 128 токенах, но это не гарантия успеха при 256/512 токенах и больших batch. Закройте ресурсоёмкие процессы и следите за OOM/swap.

**Измерения этого конкретного теста:** CPU `366.15 мс`, запуск BGE через `VitisAIExecutionProvider` `46.22 мс` (медианы после первого прогона), ускорение ~`7.92×`; CPU logit `6.4103584`, результат Vitis AI EP `6.46875`, абсолютная разница `0.05839`. **В предоставленном фрагменте BGE-лога нет отдельной статистики NPU-подграфов, поэтому точная доля исполнения BGE на NPU ещё не подтверждена отчётом EP; quicktest же доказанно выполнялся на NPU.** Эти измерения нельзя переносить на другие длины или устройства.

## 3. Карта установки и обязательность шагов

| Шаг | Обязателен? | Когда можно пропустить |
|---|---|---|
| Проверка NPU/ядра/прошивки | **Да** | Никогда |
| Установка отдельного `amdxdna` DKMS | **Нет** | **Пропустить**, если встроенный драйвер уже работает |
| Настройка группы `render` | По необходимости | Если пользователь уже может читать/писать `/dev/accel/accel0` |
| Установка/сборка XRT+plugin | **Да** | Если уже есть **проверенный совместимый** комплект |
| `xrt-smi validate` | **Да** | Никогда перед SDK |
| Python 3.12 через `uv` | По необходимости | Если уже есть рабочий `python3.12` с `venv` и pip |
| Ryzen AI Software 1.9 | **Да** | Если он уже установлен и проверен |
| Исправления `patchelf`/ncurses/LD path | **Только при ошибках** | Если всё загружается без них |
| `quicktest.py` с подтверждением NPU | **Да** | Не пропускать |
| Скачивание BGE ONNX | **Да**, для цели этого гайда | Если модель уже есть и совпадает |
| Сборка статического ONNX | **Да**, для показанного кода | Если подготовлен другой проверенный ONNX-граф |
| Flask/Waitress API | Для Haiku-RAG | Если нужен только локальный Python API |
| systemd --user | **Нет** | При ручном запуске |
| Batch/контекст 256/512 | **Нет** | Сначала добиться корректности 128 × 1 |
| ROCm, Ollama, FastFlowLM, Docker, vLLM | **Нет** | Не нужны для reranking на NPU |

## 4. Проверка аппаратуры, ядра и прошивки

```bash
uname -a
cat /etc/os-release
lscpu | grep -E 'Model name|Architecture|CPU\(s\)'
free -h
swapon --show
lspci -nnk | grep -A5 -i -E '17f0|amd.*npu|neural|signal processing'
lsmod | grep amdxdna || true
ls -l /dev/accel/ 2>/dev/null || true
journalctl -b -k | grep -iE 'amdxdna|amdnpu|npu.*firmware' | tail -60
```

Желательны признаки:

```text
Kernel driver in use: amdxdna
/dev/accel/accel0
... firmware ... amdnpu/.../npu_*.sbin
```

Если `/dev/accel/accel0` **отсутствует**:

1. Убедиться, что процессор действительно содержит поддерживаемый NPU и он включён в BIOS/UEFI (название опции зависит от производителя).
2. Проверить поддержку `CONFIG_DRM_ACCEL`/`CONFIG_AMD_IOMMU` ядром и сообщения `journalctl -b -k`.
3. Установить современное ядро из своего дистрибутива и подходящий **пакет прошивок**. Для mainline `amdxdna` обычно требуется Linux **6.14+**; отдельный драйвер AMD может поддерживать и другие версии ядра.
4. Не скачивать случайный `npu.sbin` с форумов: прошивка должна быть согласована с драйвером.
5. После смены ядра/firmware — **перезагрузка** и повторная диагностика.

Ядро `6.14+` — полезный ориентир для **in-tree `amdxdna`**, а не универсальное достаточное условие: конкретная конфигурация ядра, NPU и firmware всё равно важна.

Если драйвер уже работает, **не заменяйте его DKMS-драйвером «на всякий случай»**. В испробованной системе это создавало ненужные риски несовместимости ABI и прошивки.

## 5. Права доступа и memlock

Проверить права:

```bash
id -nG
ls -l /dev/accel/accel0
test -r /dev/accel/accel0 && echo 'NPU readable'
test -w /dev/accel/accel0 && echo 'NPU writable'
```

### 5.1. `render` (только если доступ запрещён)

```bash
getent group render || sudo groupadd render
sudo usermod -aG render "$(id -un)"

sudo tee /etc/udev/rules.d/99-amdxdna.rules >/dev/null <<'EOF'
SUBSYSTEM=="accel", KERNEL=="accel*", GROUP="render", MODE="0660"
EOF

sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=accel --action=add
```

**Перезайдите в сессию или перезагрузитесь**, чтобы вступление в группу начало действовать. После перезагрузки повторите `id -nG` и `test -r/-w`. На некоторых дистрибутивах уже установлены подходящие udev-правила: **не создавайте второе правило без необходимости**. Не используйте глобальное `MODE="0666"`: это лишний доступ всем локальным пользователям.

### 5.2. Memlock (если XRT требует заблокированной памяти)

```bash
ulimit -l
```

Если `xrt-smi validate` выдаёт `failed to allocate BO`, `Lock limit exceeded` или сходную ошибку, можно задать системный предел:

```bash
sudo tee /etc/security/limits.d/99-amdxdna.conf >/dev/null <<'EOF'
* soft memlock unlimited
* hard memlock unlimited
EOF
```

Перезапустите **сессию**; проверьте `ulimit -Sl` и `ulimit -Hl`. Если NPU-приложение запускается как systemd-сервис, отдельно проверяйте его `LimitMEMLOCK`; настройки PAM не всегда распространяются на `systemd --user`. `unlimited` может оказаться шире необходимого — в более жёсткой модели безопасности укажите нужный числовой лимит.

---

## 6. Ветка A: Arch / CachyOS — XRT и userspace plugin

**Рекомендуется для современных Arch/CachyOS, если `/dev/accel/accel0` работает на штатном `amdxdna`.** Здесь **не ставим DKMS-драйвер**. Собираем XRT и plugin из *одного* `amd/xdna-driver` checkout. Альтернатива — совместимые готовые пакеты из репозитория дистрибутива, но их версии нужно проверить: наличие `xrt-plugin-amdxdna` в pacman само по себе не гарантирует совместимость с Ryzen AI 1.9.

### 6.1. Инструменты и зависимости

```bash
sudo pacman -Syu
sudo pacman -S --needed \
  base-devel git git-lfs cmake ninja pkgconf \
  boost openssl protobuf rapidjson curl json-c ncurses \
  libdrm elfutils opencl-headers ocl-icd \
  python-pybind11 pciutils binutils patchelf \
  uv zip linux-api-headers

git lfs install
```

Этот перечень — **типовой стартовый набор**, не гарантированная полная ведомость всех зависимостей XRT для каждой ревизии. В зависимости от конфигурации сборка может запросить `libdwarf`, дополнительные OpenCL/C++ заголовки и др. Проверьте `tools/amdxdna_deps.sh` в исходниках; в Arch не запускайте скрипт с `sudo`, не прочитав, какие пакеты и драйверы он меняет.

Не выполняйте `makepkg` от root. При очень новой версии Boost/CMake может понадобиться пересобрать весь стек под текущие библиотеки: не маскируйте несовместимость симлинками между разными ABI.

### 6.2. Клонирование исходников

```bash
mkdir -p "$HOME/opt"
git clone https://github.com/amd/xdna-driver.git "$HOME/opt/xdna-driver"
cd "$HOME/opt/xdna-driver"
git submodule update --init --recursive

git rev-parse HEAD
git -C xrt rev-parse HEAD
```

Чтобы повторить **именно испытанную** ревизию, можно вместо latest сделать:

```bash
cd "$HOME/opt/xdna-driver"
git checkout 8a5d53da
git submodule update --init --recursive
```

Однако исходники могут изменяться, а старую ревизию иногда приходится адаптировать к обновлённому дистрибутиву. **Не утверждаем, что один и тот же коммит запустится на всех ядрах и NPU**. Сохраните оба `git rev-parse` после успешного теста.

### 6.3. Сборка XRT

```bash
cd "$HOME/opt/xdna-driver/xrt/build"
./build.sh -npu -opt
```

Результат — сборочные артефакты XRT, включая архивы base/npu. Посмотрите:

```bash
find "$HOME/opt/xdna-driver/xrt/build" -type f \
  \( -name 'xrt_*base.tar.gz' -o -name 'xrt_*npu.tar.gz' \) -print
```

**Архитектурная тонкость:** PKGBUILD в upstream иногда отстаёт от версии, записанной в именах созданных архивов. Например, у нас рабочие пакеты были `xrt-base 202710.2.27.0-1` и `xrt-npu 202710.2.27.0-1`. Это **не текст для слепой подстановки** при новой сборке.

```bash
cd "$HOME/opt/xdna-driver/xrt/build/arch"
grep '^pkgver=' PKGBUILD-xrt-base PKGBUILD-xrt-npu
ls -lh ../*base.tar.gz ../*npu.tar.gz 2>/dev/null || true
```

**Если** `pkgver=` не совпадает с версией внутри имени архива, отредактируйте **только** `pkgver` в обоих PKGBUILD. Затем:

```bash
makepkg -C -p PKGBUILD-xrt-base
makepkg -C -p PKGBUILD-xrt-npu
ls -lh xrt-base-*.pkg.tar.zst xrt-npu-*.pkg.tar.zst
```

Установите **те версии, которые только что собрали**, используя их реальные имена:

```bash
sudo pacman -U ./xrt-base-<ВАША_ВЕРСИЯ>.pkg.tar.zst \
               ./xrt-npu-<ВАША_ВЕРСИЯ>.pkg.tar.zst
```

Угловые скобки здесь — **плейсхолдеры**, не готовая shell-команда. Если другой пакет (`xrt`-метапакет, FastFlowLM и т. д.) блокирует установку — сначала разберите зависимости через `pacman -Qi/-Qm`, а не удаляйте пакеты принудительно с `-Rdd`.

### 6.4. Сборка XDNA userspace без DKMS

```bash
cd "$HOME/opt/xdna-driver/build"
./build.sh -clean
unset CC CXX LLVM LLVM_IAS
./build.sh -release -nokmod

find Release -maxdepth 1 -name 'xrt_plugin.*amdxdna.tar.gz' -print
```

Флаг **`-nokmod` принципиален**: оставляем штатный драйвер ядра. На CachyOS встречалась ситуация, когда ядро собрано Clang, а отдельный DKMS-модуль собирался GCC и ломался на флагах компилятора; такой модуль в нашем варианте не нужен.

**Не устанавливайте обычный plugin-PKGBUILD, если он тянет `amdxdna-driver` DKMS.** Для in-tree используется отдельный рецепт:

```bash
git clone https://github.com/craigchandler/ryzen-ai-arch.git \
  "$HOME/opt/ryzen-ai-arch"

cd "$HOME/opt/xdna-driver/build/arch"
cp "$HOME/opt/ryzen-ai-arch/pkgbuild/PKGBUILD-xrt-plugin-amdxdna-intree" .

grep '^pkgver=' PKGBUILD-xrt-plugin-amdxdna-intree
ls -lh ../Release/xrt_plugin.*amdxdna.tar.gz
```

**Важно:** в опубликованном рецепте `pkgver=2.26.0`. Для нашей проверенной сборки 2.27 нужно было поменять его на **версию фактического файла** (например `pkgver=2.27.0`). Архив в рецепте ожидается по шаблону `xrt_plugin.${pkgver}_-x86_64-amdxdna.tar.gz`:

```bash
# Изменяйте только после проверки имени файла в ../Release!
# Редактируйте PKGBUILD-xrt-plugin-amdxdna-intree любым редактором.

makepkg -C -p PKGBUILD-xrt-plugin-amdxdna-intree
ls -lh xrt-plugin-amdxdna-intree-*.pkg.tar.zst
sudo pacman -U ./xrt-plugin-amdxdna-intree-<ВАША_ВЕРСИЯ>.pkg.tar.zst
```

После установки должен появиться `/opt/xilinx/xrt/setup.sh` (и, на нашей системе, `setup.fish`). Пакет устанавливает userspace SHIM в `/opt/xilinx/xrt/lib`, **не подменяя модуль ядра**.

### 6.5. Специфика rolling-release Arch

- **Boost ABI:** если видите `libboost_*.so.1.91.0 => not found`, а система на Boost 1.92, лучше **пересобрать XRT/plugin** после обновления, чем делать симлинк 1.91→1.92.
- **XRT/plugin mismatch:** ошибка `bad any_cast`, `undefined symbol`, сбои `xrt-smi examine` могут означать, что базовый XRT и plugin имеют разные версии. Сборка из одного дерева и переустановка обоих пакетов предпочтительнее «точечных» костылей.
- **Ядро и headers:** перед сборкой и диагностикой проверьте `uname -r` и версии установленного ядра/headers; если они не совпадают после апдейта — перезагрузитесь.
- **Устаревший PKGBUILD:** сравнивайте `pkgver` с архивом, а не с числом из чужого примера.
- **Не мешайте системные и SDK-библиотеки в глобальный `LD_LIBRARY_PATH`** — это может нарушить работу Ollama и других программ.

---

## 7. Ветка B: Ubuntu 24.04 — пакеты AMD

**Это ближайший к официально документированному AMD путь для Ryzen AI Software 1.9.** Здесь не нужно самостоятельно собирать XRT, если доступны подходящие пакеты AMD для вашей конфигурации. Используйте **актуальный комплект из одного релиза**.

```bash
sudo apt update
sudo apt install -y \
  python3.12 python3.12-venv python3-pip \
  git git-lfs pciutils zip patchelf binutils \
  libncurses6 libboost-filesystem1.74.0
```

`dkms` и kernel headers требуются **только если устанавливается внешний модуль**, а не для каждого современного ядра с уже работающим in-tree `amdxdna`. Проверьте точные зависимости AMD-пакета, прежде чем менять драйвер.

1. Скачайте пакет **Ryzen AI Linux Drivers** с официальной страницы AMD: [Linux Installation](https://ryzenai.docs.amd.com/en/latest/linux.html). AMD может требовать принятия лицензии.
2. Распакуйте архив и посмотрите реальные имена `.deb` в каталоге.
3. В документации Ryzen AI 1.9 приведён **пример комплекта**:
   - `xrt_202620.2.26.89_24.04-amd64-base.deb`
   - `xrt_202620.2.26.89_24.04-amd64-base-dev.deb`
   - `xrt_202620.2.26.89_24.04-amd64-npu.deb`
   - `xrt_plugin.2.26.260102.59.release_24.04-amd64-amdxdna.deb`
4. Устанавливайте **фактически скачанные** соответствующие друг другу пакеты в порядке base → base-dev → npu → plugin, например:

```bash
# ПРИМЕР из документации AMD; при новых версиях измените имена файлов.
sudo apt install --fix-broken -y ./xrt_202620.2.26.89_24.04-amd64-base.deb
sudo apt install --fix-broken -y ./xrt_202620.2.26.89_24.04-amd64-base-dev.deb
sudo apt install --fix-broken -y ./xrt_202620.2.26.89_24.04-amd64-npu.deb
sudo apt install --fix-broken -y ./xrt_plugin.2.26.260102.59.release_24.04-amd64-amdxdna.deb
```

**Предупреждение:** plugin-пакет может содержать внешний DKMS-драйвер/прошивку. Если in-tree `amdxdna` уже работал, заранее проверьте содержимое и maintainer scripts `.deb` (`dpkg-deb -c`, `dpkg-deb -e`) и решите, необходима ли замена. Не устанавливайте одновременно несколько конфликтующих XDNA kernel modules.

После установки:

```bash
source /opt/xilinx/xrt/setup.sh
xrt-smi examine
xrt-smi validate
```

А затем переходите к [разделу 10](#10-python-312-без-изменения-системного-python).

## 8. Ветка C: другие дистрибутивы

| Дистрибутив | Рекомендуемая стратегия | Статус |
|---|---|---|
| Fedora (новая версия) | При работающем встроенном `amdxdna` собрать matching XRT и userspace SHIM, не ставить DKMS. Проверить RPM-артефакты и memlock systemd. | Экспериментальный Ryzen AI 1.9, драйвер/XRT имеют Fedora-ветку |
| Debian / Linux Mint / Pop!_OS | Современное ядро + firmware + согласованные XRT/plugin; Ubuntu `.deb` **не гарантированно** совместимы с другой базой/glibc/Boost. | Экспериментальный |
| openSUSE / Gentoo / Void (glibc) | Сборка userspace SHIM по инструкции для non-Ubuntu, соответствующие пакеты зависимостей; запуск AMD wheel проверить отдельно. | Экспериментальный |
| NixOS | Изоляция ABI и `LD_LIBRARY_PATH`, совместимый glibc/FHS wrapper; потребуется отдельная адаптация. | Не проверено |
| Alpine (musl) | Готовые manylinux/AMD бинарники не предназначены для musl. | Прямой перенос не предполагается |
| Windows | Отдельная официальная схема Ryzen AI (драйверы/SDK Windows), **не** Linux XRT/udev/systemd. | За рамками документа |

Главное при переносе: **сохранить ABI-совместимость** (`glibc`, `libstdc++`, Boost, Python 3.12, XRT/plugin, firmware), а не просто перевести `apt` в `dnf`/`zypper`.

У AMD XDNA репозитория есть ветка для Fedora, включая установку RPM и особенности `systemd --user` memlock: [amd/xdna-driver README](https://github.com/amd/xdna-driver). Для non-Ubuntu и встроенного драйвера полезен [MLIR-AIE non-Ubuntu guide](https://xilinx.github.io/mlir-aie/1.4.5/buildHostLinNonUbuntu/). Эти источники объясняют XRT/driver, но **не гарантируют готовность Ryzen AI 1.9 на любом дистрибутиве**.

## 9. Проверка XRT до установки SDK

**Bash:**

```bash
source /opt/xilinx/xrt/setup.sh
command -v xrt-smi
xrt-smi examine
xrt-smi validate
```

**fish:**

```fish
source /opt/xilinx/xrt/setup.fish
command -s xrt-smi
xrt-smi examine
xrt-smi validate
```

Ожидаем: строка устройства `NPU ...`, архитектура `aie2p`, адекватная топология (`6x8` для Ryzen AI 9 365), статус тестов `PASSED`. На испытанной системе XRT валидировал GEMM, latency, throughput. Показанные при сборке `4x8 CMC Overlay` позже — это целевой **вычислительный overlay компилятора**, его не нужно путать с физической топологией NPU `6x8`.

Если в fish после перезагрузки `Unknown command: xrt-smi`, XRT может быть установлен, но не активирован: заново `source /opt/xilinx/xrt/setup.fish`. Глобальное добавление в каждую shell-сессию **необязательно** и может мешать другим SDK.

**Не переходите к Ryzen AI, пока `xrt-smi validate` не проходит** (за исключением уже осознанно диагностированных ограничений telemetry).

---

## 10. Python 3.12 без изменения системного Python

Ryzen AI 1.9 здесь использует Python **3.12.x**. На rolling-release системах системный Python может быть 3.13/3.14/новее; не понижайте его ради SDK.

Если `python3.12 -m venv` уже работает, переходите к следующему разделу. Иначе используйте `uv`:

**Bash:**

```bash
uv python install 3.12
PY312="$(realpath "$(uv python find 3.12)")"
printf 'Python: %s\n' "$PY312"
export PATH="$(dirname "$PY312"):$PATH"
command -v python3.12
python3.12 --version
```

**fish:**

```fish
uv python install 3.12
set py312 (realpath (uv python find 3.12))
set -gx PATH (dirname $py312) $PATH
command -s python3.12
python3.12 --version
```

**Почему `realpath` важен:** в нашем запуске `python3.12` сначала указывал на ссылку, из-за чего AMD installer падал на `ensurepip` при создании venv. Настоящий исполняемый файл находился в `~/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12`.

Быстрый тест *до* большого установщика:

```bash
TESTDIR="$(mktemp -d "$HOME/opt/py312-test.XXXXXX")"
"$PY312" -m venv "$TESTDIR/venv"
"$TESTDIR/venv/bin/python" -m pip --version
rm -rf -- "$TESTDIR"
```

Если pip распечатал версию, `ensurepip` работает. Если нет — выполните неисправный `.../bin/python3.12 -m ensurepip --upgrade --default-pip` отдельно, чтобы увидеть подробную ошибку.

## 11. Установка Ryzen AI Software 1.9

1. С официальной страницы [AMD Ryzen AI Linux Installation](https://ryzenai.docs.amd.com/en/latest/linux.html) скачайте **Ryzen AI Software 1.9 Linux** (`ryzen_ai-1.9.0.tgz` или предлагаемый AMD пакет). Без принятия EULA дистрибутив может быть недоступен.
2. Для максимально переносимой ручной установки используем **архив `.tgz`** и `install_ryzen_ai.sh`. В AMD 1.9 также есть **альтернативный** preview-метод `setup_ryzen_ai.sh -d ...deb`, который предназначен главным образом для совместимых DEB-систем: смешивать его с `.tgz`-методом не нужно.

**Bash:**

```bash
mkdir -p "$HOME/opt/ryzenai-sdk-1.9"
tar -xzf /ПУТЬ/К/ryzen_ai-1.9.0.tgz -C "$HOME/opt/ryzenai-sdk-1.9"
cd "$HOME/opt/ryzenai-sdk-1.9"
ls -l install_ryzen_ai.sh

# Если Python поставлен через uv, как в предыдущем разделе:
PY312="$(realpath "$(uv python find 3.12)")"
export PATH="$(dirname "$PY312"):$PATH"

bash ./install_ryzen_ai.sh -a yes -p "$HOME/opt/ryzenai-venv"
```

В зависимости от устройства архива `install_ryzen_ai.sh` может оказаться в дополнительном подкаталоге: перейдите в него.

**fish (в уже подготовленной сессии):**

```fish
cd ~/opt/ryzenai-sdk-1.9
set py312 (realpath (uv python find 3.12))
set -gx PATH (dirname $py312) $PATH
bash ./install_ryzen_ai.sh -a yes -p "$HOME/opt/ryzenai-venv"
```

Если вы видите `The install was still successful. There is no need to re-run this script` и `Ryzen AI installation complete`, установка SDK **формально завершилась**.

### Тонкости non-Ubuntu

- В испробованном `.tgz`-скрипте после установки были проверки через `dpkg -s linux-libc-dev` и `dpkg -s zip`. На Arch они печатали `Error: ... not installed`, **хотя `linux-api-headers` и `zip` уже присутствовали и установка завершилась успешно**. Проверяйте `pacman -Q linux-api-headers zip`, а не пытайтесь ставить `apt` на Arch.
- SDK 1.9 установил `onnxruntime-vitisai==1.30.0`, `onnxruntime-providers-ryzenai==1.9.0`, `voe==1.9.0`, `flexml==1.9.0`, `numpy==2.5.3`, `onnx==1.22.0` в тестовом окружении. **Не делайте `pip install -U onnxruntime` или массовое обновление `torch/onnx/numpy` внутри этого venv**: можно затереть AMD-сборку.
- Если установщик остановился на `ensurepip`, решайте проблему пути Python и пересоздавайте **только недоделанное venv**, а не XRT. При повторной попытке лучше `mv ~/opt/ryzenai-venv ~/opt/ryzenai-venv.failed-$(date +%F-%H%M%S)` (проверив путь).
- При недостатке RAM тяжёлая компиляция ONNX может завершиться `Killed`/OOM даже после успешной установки SDK.

### Активация

**Bash:**

```bash
source "$HOME/opt/ryzenai-venv/bin/activate"
source /opt/xilinx/xrt/setup.sh
export RYZEN_AI_INSTALLATION_PATH="$HOME/opt/ryzenai-venv"
```

**fish:**

```fish
source ~/opt/ryzenai-venv/bin/activate.fish
source /opt/xilinx/xrt/setup.fish
set -gx RYZEN_AI_INSTALLATION_PATH "$HOME/opt/ryzenai-venv"
```

В оригинальном Bash `activate` AMD добавляет некоторые переменные, но **`activate.fish` не обязательно получает те же правки**. Поэтому `RYZEN_AI_INSTALLATION_PATH` лучше выставить явно. Отсутствие этой переменной в `quicktest.py` проявляется как `KeyError: 'RYZEN_AI_INSTALLATION_PATH'`.

## 12. Загрузка AMD ONNX Runtime: совместимость библиотек

Проверка **без предположения о работающем NPU**:

```bash
python - <<'PY'
import onnxruntime as ort
print('ORT:', ort.__version__)
print('Providers:', ort.get_available_providers())
PY
```

Пример:

```text
ORT: 1.30.0
Providers: ['VitisAIExecutionProvider', 'CPUExecutionProvider']
```

### 12.1. Ошибка executable stack

Если получите:

```text
ImportError: ...onnxruntime_pybind11_state.so:
cannot enable executable stack as shared object requires: Invalid argument
```

Это был **реальный блокер на CachyOS**. Исправляйте только проблемный ELF и только при такой диагностике:

```bash
SO="$HOME/opt/ryzenai-venv/lib/python3.12/site-packages/onnxruntime/capi/onnxruntime_pybind11_state.so"
patchelf --print-execstack "$SO"
readelf -lW "$SO" | grep GNU_STACK

cp -a -- "$SO" "$SO.backup"
patchelf --clear-execstack "$SO"

patchelf --print-execstack "$SO"
readelf -lW "$SO" | grep GNU_STACK
```

До: `execstack: X`, `GNU_STACK ... RWE`; после: `execstack: -`, `GNU_STACK ... RW`. Не запускайте `patchelf --clear-execstack` массово по всем `.so`; исполняемый стек теоретически может быть действительно необходим другой библиотеке. Резервная копия позволяет вернуть оригинал.

### 12.2. `libncurses.so.6: not found` (Arch)

На Arch есть `/usr/lib/libncursesw.so.6`, но AMD-библиотека может искать `libncurses.so.6`:

```bash
ls -l /usr/lib/libncursesw.so.6
mkdir -p "$HOME/opt/ryzenai-compat/lib"
ln -sfn /usr/lib/libncursesw.so.6 \
  "$HOME/opt/ryzenai-compat/lib/libncurses.so.6"
```

Это **локальная ABI-совместимая подстановка, испытанная на указанном Arch/CachyOS**, а не универсальное правило для любого дистрибутива или версии ncurses. На Ubuntu с настоящей `libncurses.so.6` ссылка не нужна. Никогда не создавайте её глобально в `/usr/lib` без необходимости.

### 12.3. `libdyn_dispatch_core.so: not found`

Ryzen AI 1.9 может установить **несколько экземпляров** одной библиотеки:

```bash
find "$HOME/opt/ryzenai-venv" -name 'libdyn_dispatch_core.so*' -print
```

В испытанной системе файлы были в `voe/lib`, `onnxruntime/capi`, `deployment/lib` и `onnxruntime/lib`. Работал путь `.../site-packages/voe/lib`; он должен быть в `LD_LIBRARY_PATH` **проверенного процесса**, а не для всей системы.

### 12.4. Локальные пути библиотек

В Bash после активации:

```bash
VENV="$HOME/opt/ryzenai-venv"
COMPAT="$HOME/opt/ryzenai-compat/lib"
PYBASE="$(python -c 'import sys; print(sys.base_prefix)')"
export LD_LIBRARY_PATH="/opt/xilinx/xrt/lib:$VENV/lib/python3.12/site-packages/voe/lib:$COMPAT:$PYBASE/lib:$VENV/onnxruntime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

EP="$VENV/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime_vitisai_ep.so"
ldd "$EP" | grep -E 'ncurses|dyn_dispatch|libpython|not found'
```

**Примечания:**

- `ldd: warning: you do not have execution permission for ...so` само по себе не является ошибкой: `.so` не обязана быть исполняемым файлом.
- `ldd` просматривает зависимости по указанному пути, но не гарантирует отсутствие проблем с `dlopen`, символами или взаимодействием с драйвером.
- Если другое приложение начинает падать из-за конфликтующих `libstdc++`/XRT/Boost, запускайте Ryzen AI через отдельный wrapper (ниже), а не через глобальное изменение `LD_LIBRARY_PATH`.
- Если после настройки появился `undefined symbol`, проверьте, какая из четырёх копий `libdyn_dispatch_core.so` загружается (`LD_DEBUG=libs` для диагностики) и не смешаны ли версии.

## 13. Первый NPU quicktest — без ложного CPU-успеха

После активации и библиотек:

```bash
cd "$HOME/opt/ryzenai-venv/quicktest"
python quicktest.py > "$HOME/ryzenai-quicktest.log" 2>&1
RC=$?
echo "Exit code: $RC"

grep -Ei 'NPU|VITIS_EP_CPU|Actually running|Subgraphs|Compile done|Failed|Error|Test Finished' \
  "$HOME/ryzenai-quicktest.log" | tail -70
```

**Эталон из реально испытанной сессии:**

```text
Compile mode: aie
Target architecture: AMD_AIE2P_4x8_CMC_Overlay
Compile done.
NPU 398
VITIS_EP_CPU 2
No. of Subgraphs:
NPU 1
Actually running on NPU 1
Test Finished
```

Числа могут меняться с моделью, SDK и устройством. Достаточные признаки для **этого quicktest** — нет `Failed to create VitisAIExecutionProvider`, есть успешная компиляция, NPU-подграфы и `Actually running on NPU 1`.

Если лог содержит:

```text
Failed to load library ...libonnxruntime_vitisai_ep.so: libncurses.so.6 ...
Failed to create VitisAIExecutionProvider
Adding default CPU execution provider
Test Finished
```

это **CPU fallback**, тест NPU **не пройден** независимо от кода завершения.

## 14. Универсальный запуск окружения

Самый переносимый вариант — отдельный **Bash wrapper**, который работает при вызове из Bash, fish, systemd и большинства терминалов, не изменяя глобальное окружение.

Создайте `~/opt/bge-npu/env.sh` после того, как каталог будет подготовлен:

```bash
mkdir -p "$HOME/opt/bge-npu"
cat > "$HOME/opt/bge-npu/env.sh" <<'EOF'
#!/usr/bin/env bash
# Сценарий нужно source-ить из bash, либо вызывать другие .sh через bash.
VENV="$HOME/opt/ryzenai-venv"
source /opt/xilinx/xrt/setup.sh
source "$VENV/bin/activate"
export RYZEN_AI_INSTALLATION_PATH="$VENV"
PYBASE="$(python -c 'import sys; print(sys.base_prefix)')"
COMPAT="$HOME/opt/ryzenai-compat/lib"
export LD_LIBRARY_PATH="/opt/xilinx/xrt/lib:$VENV/lib/python3.12/site-packages/voe/lib:$COMPAT:$PYBASE/lib:$VENV/onnxruntime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
EOF
```

Проверка из fish **без использования fish-активации**:

```fish
bash -c 'source "$HOME/opt/bge-npu/env.sh"; python -c "import onnxruntime as ort; print(ort.get_available_providers())"'
```

Не добавляйте wrapper в системный `/etc/profile` и не копируйте его `LD_LIBRARY_PATH` в настройки Ollama.

---

## 15. Загрузка BGE-reranker-v2-m3 ONNX

Рабочий публичный экспорт: [onnx-community/bge-reranker-v2-m3-ONNX](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX). Для первого теста — оригинальная **FP32 ONNX** с внешними весами `onnx/model.onnx_data` (~2.27 ГБ). Не требуется качать все FP16/INT8/Q4 варианты.

**Запустите Bash после `source ~/opt/bge-npu/env.sh`:**

```bash
cd "$HOME/opt/bge-npu"
python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path.home() / 'opt/bge-npu'
snapshot_download(
    repo_id='onnx-community/bge-reranker-v2-m3-ONNX',
    local_dir=str(root),
    allow_patterns=[
        'onnx/model.onnx',
        'onnx/model.onnx_data',
        'config.json',
        'tokenizer.json',
        'tokenizer_config.json',
        'special_tokens_map.json',
        'sentencepiece.bpe.model',
    ],
)
for p in root.joinpath('onnx').glob('*'):
    print(p.name, p.stat().st_size)
PY
```

Репозиторий модели может изменить структуру или названия файлов: если конкретного файла нет, смотрите [список файлов](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/tree/main/onnx) и обновите `allow_patterns`. Перед запуском токенизатора проверьте, что конфиги и tokenizer действительно скачались.

**Для строгой повторяемости** зафиксируйте конкретный HF revision (SHA commit) и используйте аргумент `revision='...'` в `snapshot_download`. `main` со временем меняется.

## 16. Статический граф 1 × 128 токенов

Компилятор NPU проще отлаживать с фиксированными размерами. Необязательно сразу увеличивать контекст до 512: сначала проверить маленькую конфигурацию.

Создайте `~/opt/bge-npu/make_static.py`:

```python
from pathlib import Path
import argparse
import onnx

parser = argparse.ArgumentParser()
parser.add_argument('--batch', type=int, default=1)
parser.add_argument('--seq', type=int, default=128)
a = parser.parse_args()
assert a.batch >= 1 and a.seq >= 1

root = Path.home() / 'opt/bge-npu/onnx'
src = root / 'model.onnx'
dst = root / f'model_b{a.batch}_s{a.seq}.onnx'

model = onnx.load(str(src), load_external_data=False)
print('Opsets:', [(x.domain, x.version) for x in model.opset_import])
for x in model.graph.input:
    dims = x.type.tensor_type.shape.dim
    print('Input:', x.name, [d.dim_param or d.dim_value for d in dims])
    if x.name not in ('input_ids', 'attention_mask', 'token_type_ids') or len(dims) != 2:
        raise ValueError(f'Unexpected input: {x.name}')
    dims[0].dim_value = a.batch
    dims[1].dim_value = a.seq

for y in model.graph.output:
    if y.type.tensor_type.shape.dim:
        y.type.tensor_type.shape.dim[0].dim_value = a.batch

# Веса не загружены: ссылки на external data должны остаться рядом.
onnx.save_model(model, str(dst))
print('Saved:', dst)
```

```bash
cd "$HOME/opt/bge-npu"
python make_static.py --batch 1 --seq 128
ls -lh onnx/model_b1_s128.onnx onnx/model.onnx_data
```

**Критично:** `model_b1_s128.onnx` и `model.onnx_data` должны остаться **в одном каталоге**, иначе ORT не найдёт внешние веса. Если ONNX изменил имена входов — не удаляйте `assert` вслепую, а изучите модель. Изменение только входных размеров не всегда гарантирует корректность произвольного экспортированного графа: каждый вариант проверяется CPU-пробой.

## 17. CPU/NPU-проба, контроль точности и замер скорости

Создайте `~/opt/bge-npu/probe.py`:

```python
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

root = Path.home() / 'opt/bge-npu'
model_path = root / 'onnx/model_b1_s128.onnx'
provider = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
if provider not in ('cpu', 'npu'):
    raise SystemExit('Usage: python probe.py cpu|npu')

tokenizer = AutoTokenizer.from_pretrained(str(root))
encoded = tokenizer(
    'Что такое XDNA 2?',
    'XDNA 2 — архитектура нейропроцессоров AMD Ryzen AI.',
    return_tensors='np',
    padding='max_length',
    truncation=True,
    max_length=128,
)

opts = ort.SessionOptions()
opts.log_severity_level = 1
opts.intra_op_num_threads = 8
if provider == 'cpu':
    providers = ['CPUExecutionProvider']
    provider_options = [{}]
else:
    cache = root / 'cache'
    cache.mkdir(exist_ok=True)
    providers = ['VitisAIExecutionProvider']
    provider_options = [{
        'cache_dir': str(cache),
        'cache_key': 'bge_v2_m3_b1_s128_xdna2',
        'enable_cache_file_io_in_mem': '0',
    }]

start = time.perf_counter()
sess = ort.InferenceSession(
    str(model_path),
    sess_options=opts,
    providers=providers,
    provider_options=provider_options,
)
print('Session creation:', round(time.perf_counter() - start, 3), 's', flush=True)
print('Providers:', sess.get_providers(), flush=True)

if provider == 'npu' and 'VitisAIExecutionProvider' not in sess.get_providers():
    raise RuntimeError('VitisAI EP missing: do not accept CPU fallback')

feeds = {}
for x in sess.get_inputs():
    print('Input:', x.name, x.shape, x.type)
    if x.name in encoded:
        feeds[x.name] = encoded[x.name].astype(np.int64)
    elif x.name == 'token_type_ids':
        feeds[x.name] = np.zeros((1, 128), dtype=np.int64)
    else:
        raise ValueError('Unknown input: ' + x.name)

samples = []
for i in range(5):
    t0 = time.perf_counter()
    result = sess.run(None, feeds)[0]
    ms = (time.perf_counter() - t0) * 1000
    samples.append(ms)
    print(f'Run {i+1}: {ms:.3f} ms', flush=True)

print('Logits:', result.reshape(-1).tolist())
print('Median latency after warmup:', float(np.median(samples[1:])), 'ms')
```

Запуск:

```bash
cd "$HOME/opt/bge-npu"
source ./env.sh

python probe.py cpu > cpu.log 2>&1
cat cpu.log | tail -15

export XLNX_ONNX_EP_REPORT_FILE="$HOME/opt/bge-npu/vitisai_ep_report.json"
python probe.py npu > npu.log 2>&1
RC=$?
echo "NPU exit code: $RC"

grep -Ei 'NPU|VITIS_EP_CPU|Actually running|Subgraphs|Compile done|Failed|Error|Logits|latency' \
  npu.log | tail -80
```

**Требования к подтверждению:**

1. `VitisAIExecutionProvider` в списке сессии, **и отсутствие ошибок его инициализации**.
2. При первой компиляции/новом кэше — NPU-подграфы и подтверждение фактического исполнения (как в quicktest; лог со старым cache hit может быть менее информативным). Обязательно посмотрите `vitisai_ep_report.json`, **особенно соотношение NPU/VAIML и CPU**. При `cache hit` лог может не повторять сведений первичной компиляции; тогда для строгой проверки перенесите старый кэш в backup, используйте новый `cache_key` и проанализируйте новый лог. Опционально включите профилирование ORT (`opts.enable_profiling = True`) для распределения узлов по Execution Provider: само по себе оно не описывает внутренний CPU/NPU split Vitis AI EP.
3. `Logits` конечные и близки к CPU. Контрольная разница зависит от модели и входов, **не требуйте побитного FP32 равенства** для BF16.
4. Измерять **после прогрева**, а время создания `InferenceSession`/компиляции учитывать отдельно. В production-тесте предпочтительно 20+ итераций и запросы из реальной базы.

В эксперименте на описанной машине `CPU≈366 мс`, `Vitis AI EP≈46 мс`, `logits≈6.4104/6.46875` для конкретной пары и входа `1×128`. Quicktest доказал работоспособность NPU; **для BGE требуется отдельно подтвердить распределение его операторов**, а не приписывать всё ускорение NPU только по названию EP и времени. Проверка распределения особенно важна, потому что в серверном логе встречалось сообщение `Some nodes were not assigned to the preferred execution providers`.

> **Особенность кэша:** для разных моделей, `batch`, `sequence_length`, SDK, XRT/plugin/драйвера используйте **отдельный cache_key/cache_dir**. На других вариантах Ryzen AI наблюдались повреждённые/непереносимые Vitis cache между процессами; если `cache hit` сопровождается `partition-info.json`/`HW context creation unsuccessful`, сохраните логи, перенесите старый кэш в backup и **перекомпилируйте в новом ключе**, не изменяя исходные ONNX/веса.

## 18. HTTP reranker API

Минимальный сервер реализует `POST /v1/rerank` и `POST /rerank` без внешнего vLLM. Он последовательно обрабатывает пары: **это ещё не batch-inference**. Работает только на `127.0.0.1`, не требует root и **не должен быть опубликован в интернет**.

Создайте `~/opt/bge-npu/server.py`:

```python
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from flask import Flask, request, jsonify
from transformers import AutoTokenizer

ROOT = Path.home() / 'opt/bge-npu'
MODEL = ROOT / 'onnx/model_b1_s128.onnx'
CACHE = ROOT / 'cache'
CACHE.mkdir(exist_ok=True)
MAX_TOKENS = 128
MODEL_NAME = 'BAAI/bge-reranker-v2-m3'

tokenizer = AutoTokenizer.from_pretrained(str(ROOT))
opts = ort.SessionOptions()
opts.log_severity_level = 1
opts.intra_op_num_threads = 8

sess = ort.InferenceSession(
    str(MODEL),
    sess_options=opts,
    providers=['VitisAIExecutionProvider'],
    provider_options=[{
        'cache_dir': str(CACHE),
        'cache_key': 'bge_v2_m3_b1_s128_xdna2',
        'enable_cache_file_io_in_mem': '0',
    }],
)
if 'VitisAIExecutionProvider' not in sess.get_providers():
    raise RuntimeError('Vitis AI EP unavailable; refusing fallback')

app = Flask(__name__)
print('Providers:', sess.get_providers(), flush=True)

def score_pair(query: str, doc: str) -> float:
    enc = tokenizer(
        query, doc,
        return_tensors='np',
        padding='max_length',
        truncation=True,
        max_length=MAX_TOKENS,
    )
    feed = {}
    for x in sess.get_inputs():
        if x.name in enc:
            feed[x.name] = enc[x.name].astype(np.int64)
        elif x.name == 'token_type_ids':
            feed[x.name] = np.zeros((1, MAX_TOKENS), dtype=np.int64)
        else:
            raise ValueError('Unexpected model input: ' + x.name)
    return float(sess.run(None, feed)[0].reshape(-1)[0])

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))

@app.get('/health')
def health():
    return jsonify({'ok': True, 'model': MODEL_NAME, 'providers': sess.get_providers()})

@app.post('/v1/rerank')
@app.post('/rerank')
def rerank():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error='Expected JSON object'), 400
    query = body.get('query')
    docs = body.get('documents')
    if not isinstance(query, str) or not isinstance(docs, list):
        return jsonify(error='Expected query: string, documents: array'), 400
    if not all(isinstance(d, str) for d in docs):
        return jsonify(error='Documents must contain only strings'), 400
    if len(docs) > 100:
        return jsonify(error='Too many documents in one request'), 413
    if body.get('model', MODEL_NAME) != MODEL_NAME:
        return jsonify(error='Unknown model'), 400
    top_n = body.get('top_n')
    if top_n is not None and (type(top_n) is not int or top_n < 0):
        return jsonify(error='top_n must be a non-negative integer'), 400

    results = []
    for i, doc in enumerate(docs):
        logit = score_pair(query, doc)
        if not math.isfinite(logit):
            return jsonify(error='Model returned non-finite logit'), 500
        results.append({
            'index': i,
            'relevance_score': sigmoid(logit),
            'document': {'text': doc},
        })
    results.sort(key=lambda row: row['relevance_score'], reverse=True)
    if top_n is not None:
        results = results[:top_n]
    return jsonify({'model': MODEL_NAME, 'results': results})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8765, threaded=False, use_reloader=False)
```

Проверка в терминале **Bash**:

```bash
cd "$HOME/opt/bge-npu"
source ./env.sh
python server.py 2>&1 | tee server.log
```

В **другом** терминале (Bash или fish):

```bash
curl -fsS http://127.0.0.1:8765/health | python -m json.tool

curl -fsS http://127.0.0.1:8765/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"BAAI/bge-reranker-v2-m3",
    "query":"Что такое NPU?",
    "documents":[
      "NPU ускоряет нейросетевые вычисления.",
      "Вчера был сильный дождь.",
      "XDNA 2 используется в AMD Ryzen AI."
    ],
    "top_n":3
  }' | python -m json.tool
```

В реально испытанном ответе первое предложение получило `relevance_score=0.746139`; вторым было предложение про XDNA 2, третьим — о погоде. Такой результат **показывает работоспособность HTTP/модели**, но маленький тест не гарантирует качество на всём корпусе.

**Оценки:** модель возвращает **raw logit**; sigmoid переводит его в `(0,1)` и не меняет сортировку внутри одного запроса. Это **не калиброванная вероятность истины**. Из-за BF16 небольшие отрицательные logits могут различаться и приводить к близким оценкам около нуля. Для надёжной проверки лучше сравнивать **порядок документов, Recall@K/NDCG/MRR**, а не только абсолютные значения sigmoid.

**Необходимые улучшения для production:** ограничение размера JSON/числа токенов, auth при сетевом доступе, timeout на стороне клиента, управление числом одновременных запросов, журналирование latency, готовность при перезапуске, healthcheck с реальным пробным инференсом. В примере сознательно оставлен минимальный local-only сервер.

## 19. Подключение к Haiku-RAG

Измените только модель `reranking` в существующем **`haiku.rag.yaml`**:

```yaml
reranking:
  model:
    provider: vllm
    name: BAAI/bge-reranker-v2-m3
    base_url: http://127.0.0.1:8765/v1
```

В Haiku-RAG провайдер `vllm` для reranking — это его **HTTP-клиент**, а не требование запускать vLLM. Нужен маршрут `/v1/rerank`, уже реализованный в нашем Flask-сервере. Сверьтесь с [документацией Haiku-RAG по провайдерам](https://ggozad.github.io/haiku.rag/configuration/providers/), так как структура полей может различаться между версиями приложения.

**Не трогать:** `embeddings`, существующий Ollama/BGE-M3, адреса баз данных/коллекций, параметры поиска и индекс. Замена одного reranker не требует переиндексации эмбеддингов. Если Haiku-RAG запущен как отдельный процесс, перезапустите его после изменения YAML.

Проверка (с учётом расположения вашего config):

```bash
haiku-rag settings
haiku-rag search 'Что такое NPU?' -l 5
```

Посмотрите `server.log`: должен появиться `POST /v1/rerank` c HTTP 200. Если нет — проверьте активную конфигурацию/команду CLI/количество найденных документов (без кандидатов reranker может не вызываться). Если конфигурация явно привязана к файлу, используйте `haiku-rag --config /путь/haiku.rag.yaml ...`.

**Ограничение качества:** `max_length=128` означает, что пара `(query, document)` ограничена **суммарно 128 токенами** после токенизации/спецтокенов. Длинные фрагменты будут обрезаны. Это стартовый низколатентный вариант, **не эквивалент** стандартному reranking с длиной 512.

## 20. Автозапуск через systemd --user (необязательно)

Этот раздел **необязателен**, но полезен, если Haiku-RAG должен пользоваться NPU после входа пользователя. Сервис не требует Docker, root и глобальных путей AMD.

Создайте `~/opt/bge-npu/run-server.sh`:

```bash
cat > "$HOME/opt/bge-npu/run-server.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/opt/bge-npu"
source "$HOME/opt/bge-npu/env.sh"
# Waitress уже входил в фактически установленный SDK 1.9.
exec python -m waitress --listen=127.0.0.1:8765 --threads=1 server:app
EOF
chmod +x "$HOME/opt/bge-npu/run-server.sh"
```

Для начала остановите вручную запущенный `python server.py`, иначе порт 8765 будет занят. Проверьте wrapper вручную:

```bash
"$HOME/opt/bge-npu/run-server.sh"
```

Служба пользователя:

```bash
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/bge-reranker-npu.service" <<'EOF'
[Unit]
Description=Local AMD Ryzen AI NPU BGE reranker
After=default.target

[Service]
Type=simple
ExecStart=%h/opt/bge-npu/run-server.sh
WorkingDirectory=%h/opt/bge-npu
Restart=on-failure
RestartSec=3
Environment=PYTHONUNBUFFERED=1
# Только если этого действительно требует XRT и разрешает политика системы:
# LimitMEMLOCK=infinity

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now bge-reranker-npu.service
systemctl --user status bge-reranker-npu.service
journalctl --user -u bge-reranker-npu.service -n 60 --no-pager
```

Проверка: `curl -fsS http://127.0.0.1:8765/health`. При проблемах **сначала** смотрите логи сервиса и `systemctl --user show ... -p LimitMEMLOCK`. `loginctl enable-linger` **не требуется**, если работа нужна только во время пользовательской сессии; включайте linger только сознательно, для работы после logout.

## 21. Оптимизация контекста, batch и скорости (необязательно)

### 21.1. План экспериментов

| Конфигурация | Что проверяем | Статус |
|---|---|---|
| `1×128` | Базовая производительность и корректность | **Проверено** |
| `1×256` | Более полное представление документа | Не проверено |
| `4×128` | Пакетный reranking | Не проверено |
| `4×256` | Компромисс скорости/качества | Не проверено |
| `1×512` | Длинный контекст | Не проверено |
| `4×512` | Высокая нагрузка на память и компилятор | Не проверено |

Скрипт `make_static.py --batch 4 --seq 256` создаст форму ONNX, но **не превращает текущий сервер в batch-сервер**. Для реального batch нужно токенизировать сразу список пар, создать модельную сессию соответствующего `batch`, передать тензоры `[B,S]`, получить `B` logits и сопоставить их документам. Отдельный ключ кэша обязателен. **Не подменяйте пакетный инференс четырьмя Python-потоками, работающими с одной NPU-сессией, без измерений и проверки потокобезопасности.**

### 21.2. BF16/оптимизации компилятора

На Ryzen AI для определённых Transformer моделей компилятор может автоматически преобразовать FP32 в BF16. Можно **отдельно** сравнить настройки Vitis AI EP, например `preferred_data_storage: unvectorized` через `config_file` (официальная документация: [Model Compilation and Deployment](https://ryzenai.docs.amd.com/en/latest/modelrun.html)). **Не меняйте рабочий config/cache без резервной копии** и не считайте такой параметр универсальным ускорителем.

### 21.3. Корректное сравнение

Проводите тесты со *строго одинаковыми* входами, токенизатором, длиной/паддингом, длиной контекста, `batch`, прогревом. CPU и NPU должны обрабатывать одни и те же пары. Измеряйте отдельно:

- холодный старт и время компиляции;
- горячую задержку одной пары (median/P95, не только первый запрос);
- latency всего HTTP reranking из 10/20/50 кандидатов;
- документы/с при batch;
- загрузку CPU и влияние на Ollama embeddings/LLM;
- изменение качества ранжирования на реальном датасете.

В нашем первом тесте `46.22 мс` на пару **не означает** 46 мс на запрос с 20 документами: последовательный сервер при грубой оценке потратит ~0.92 с только на модельные вызовы, плюс токенизация/HTTP. Ускорение против CPU нельзя переносить на другие входы, машины или модели.

## 22. Диагностика и типичные ошибки

| Симптом | Вероятная причина | Проверка / решение |
|---|---|---|
| Нет `/dev/accel/accel0` | BIOS, kernel driver, firmware, не тот CPU | `lspci -nnk`, `journalctl -b -k`, BIOS, kernel/firmware; не начинайте сборку SDK |
| `/dev/accel/accel0`: permission denied | Нет `render` или udev-правила | `ls -l`, `id -nG`, правила udev, новый login/reboot |
| `xrt-smi: command not found` | Не применён XRT setup | `. /opt/xilinx/xrt/setup.sh` или fish `source .../setup.fish` |
| `xrt-smi validate` не может создать BO | memlock | `ulimit -l`, `/etc/security/limits.d`, права systemd |
| `bad any_cast` или `undefined symbol` у XRT | Версии base/npu/plugin не согласованы | Собрать/переустановить **комплектом**, проверить `ldd` |
| `libboost_*.so.<old> not found` | Arch обновил Boost ABI | Пересобрать XRT/plugin; **не подменять ABI** симлинком |
| Ошибка сборки kernel module GCC/Clang | Пытаетесь собрать ненужный DKMS | При рабочем `amdxdna` используйте `-nokmod` |
| `ensurepip returned non-zero exit status 1` | Python из `uv` вызван через неподходящую ссылку / неполная venv | `realpath "$(uv python find 3.12)"`, PATH, отдельная проба `-m venv` |
| `cannot enable executable stack ...` | ELF `GNU_STACK RWE` у AMD ORT | Backup `.so`, `patchelf --clear-execstack` **только на этом ELF** |
| `KeyError: RYZEN_AI_INSTALLATION_PATH` | fish activate не добавил переменную | Выставить вручную `$HOME/opt/ryzenai-venv` |
| `libncurses.so.6: not found` | Несовпадение именования ncurses в Arch | Приватный compat symlink, проверка `ldd` |
| `libdyn_dispatch_core.so: not found` | Директория `voe/lib` не в linker search path | Приватный `LD_LIBRARY_PATH`, поиск `find` и проверка `ldd` |
| `Test Finished`, а в логе `Failed to create VitisAI...` | **Тихий CPU fallback** | Не считать успешным NPU-тестом; исправить зависимости EP |
| `Actually running on NPU 0`, все операции CPU | Модель/операторы/провайдер не поддерживаются | Отчёт EP, конфигурация компилятора, CPU референс |
| `cache hit`, но исполняется неверно | Несовместимый/повреждённый Vitis кэш | Новый ключ/каталог кэша; не переиспользовать между версиями |
| `Killed`, OOM, зависание на swap | Мало RAM для компиляции большого графа | Меньше batch/seq, закрыть другие приложения, увеличить память/swap осознанно |
| NPU-вызовы отвечают `NaN`/неточны | Компиляция/операторы/численная точность | Сравнить CPU logits, отчет EP, попробовать single-output граф и иной config |
| Порт 8765 занят | Ручной сервер уже работает | `ss -ltnp | grep :8765`; остановить старый процесс |
| HTTP есть, Haiku-RAG не обращается | Неверный config, URL, процесс не перечитал YAML | `haiku-rag settings`, перезапустить, `server.log` |
| HTTP 200, но очень странное ранжирование | Обрезание до 128 токенов; плохая калибровка; модель | Сравнить порядок CPU/NPU, реальные документы, контекст 256/512 |

### Полезный короткий диагностический отчёт

```bash
printf '\n== Host ==\n'; uname -r; cat /etc/os-release | head -6
printf '\n== Device ==\n'; ls -l /dev/accel 2>&1; id -nG
printf '\n== Driver ==\n'; lsmod | grep amdxdna || true
printf '\n== XRT ==\n'; /opt/xilinx/xrt/bin/xrt-smi examine 2>&1 | tail -50
printf '\n== ORT ==\n'; "$HOME/opt/ryzenai-venv/bin/python" -c 'import onnxruntime as o;print(o.__version__,o.get_available_providers())' 2>&1
printf '\n== Missing libs ==\n'
ldd "$HOME/opt/ryzenai-venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime_vitisai_ep.so" 2>&1 | grep -E 'not found|dyn_dispatch|ncurses' || true
```

Последние команды `ldd`/`python` следует запускать **из подготовленного окружения** (`source ~/opt/bge-npu/env.sh`) — иначе могут появиться ложные `not found`.

## 23. Обновления, воспроизводимость и откат

### Снимок версий

После успешного запуска сохраните сведения:

```bash
mkdir -p "$HOME/opt/bge-npu/diagnostics"
cd "$HOME/opt/xdna-driver"
git rev-parse HEAD > "$HOME/opt/bge-npu/diagnostics/xdna-commit.txt"
git -C xrt rev-parse HEAD > "$HOME/opt/bge-npu/diagnostics/xrt-commit.txt"

pacman -Q xrt-base xrt-npu xrt-plugin-amdxdna-intree 2>/dev/null \
  > "$HOME/opt/bge-npu/diagnostics/xrt-pacman.txt" || true

"$HOME/opt/ryzenai-venv/bin/python" -m pip freeze \
  > "$HOME/opt/bge-npu/diagnostics/ryzenai-pip-freeze.txt"
sha256sum "$HOME/opt/bge-npu/onnx/model.onnx" \
  > "$HOME/opt/bge-npu/diagnostics/model.sha256"
```

Для Ubuntu вместо pacman записывайте `dpkg-query -W 'xrt*'`. Сохраните также `uname -r`, `xrt-smi examine`, firmware и **HF model revision**. По возможности зафиксируйте файлы установщика/исходники в собственной резервной копии с соблюдением лицензий AMD; не перераспространяйте приватные/лицензионные бинарники.

### Перед апдейтом rolling-release

1. Сохранить рабочие `.pkg.tar.zst` XRT/plugin и файлы `/etc/udev/rules.d`, `/etc/security/limits.d`.
2. Сохранить **отдельно** исходный `onnxruntime_pybind11_state.so` до исправления executable stack и директорию `~/opt/bge-npu` с config/скриптами.
3. Не обновлять AMD wheels внутри работающего venv без причины.
4. После обновления kernel/firmware/XRT/Boost перепроверить `xrt-smi validate`, `quicktest`, `probe.py npu` и сравнение CPU/NPU. Не копировать кэш слепо в новую среду.
5. Если обновление ломает NPU, диагностируйте совместимость версий, а не удаляйте встроенный драйвер вслепую.

### Откат

- Изменение udev можно отменить удалением **только собственного файла** `/etc/udev/rules.d/99-amdxdna.rules`, затем `udevadm control --reload-rules`, `udevadm trigger`, перезаход.
- Изменение `patchelf` можно откатить копией `.so.backup` в venv (если пакеты с тех пор не переустанавливались).
- Приватный `~/opt/ryzenai-compat/lib` удаляется независимо от системы.
- Остановка API: `systemctl --user disable --now bge-reranker-npu.service` или остановка ручного процесса.
- Откат Haiku-RAG: восстановить прежний блок `reranking` в YAML. Эмбеддинги/индекс при этом сохраняются.
- Пакеты XRT/plugin удалять/понижать только через штатный пакетный менеджер, учитывая зависимости и модуль ядра.

## 24. Итоговый чек-лист

- [ ] NPU аппаратно существует, BIOS не отключает его.
- [ ] `amdxdna` загружен, firmware без критичных ошибок.
- [ ] Пользователь может читать и писать `/dev/accel/accel0`.
- [ ] XRT base, NPU и XDNA plugin согласованы по версии.
- [ ] `xrt-smi examine` видит `aie2p` / нужную топологию.
- [ ] `xrt-smi validate` проходит.
- [ ] Python **3.12**, его `venv` и pip работают.
- [ ] Установлен AMD Ryzen AI **1.9** без замены его ORT обычным `onnxruntime`.
- [ ] `import onnxruntime` успешен, `VitisAIExecutionProvider` доступен.
- [ ] `ldd` не показывает `not found` для нужных библиотек.
- [ ] `quicktest` логирует **`Actually running on NPU 1`**, а не CPU fallback.
- [ ] ONNX BGE загружен вместе с внешними весами и токенизатором.
- [ ] `probe.py cpu` выдаёт конечный logit.
- [ ] `probe.py npu` компилируется/исполняется с NPU-подграфами и близким logit.
- [ ] Сравнена горячая задержка CPU/NPU при одинаковых входах.
- [ ] HTTP `/v1/rerank` возвращает `results[].index` и `relevance_score`.
- [ ] Haiku-RAG действительно обращается к API, а не к старому CPU reranker.
- [ ] Оценено влияние 128-токенного ограничения на собственный корпус.
- [ ] Опционально: systemd, контроль памяти, мониторинг, 256/512, batch.

## 25. Первоисточники

**Официальные AMD / Xilinx:**

- [AMD Ryzen AI Software 1.9 — Linux Installation](https://ryzenai.docs.amd.com/en/latest/linux.html) — Ubuntu 24.04, XRT/драйверы, SDK, quicktest, RAM и Python.
- [AMD Ryzen AI — Model Compilation and Deployment](https://ryzenai.docs.amd.com/en/latest/modelrun.html) — Vitis AI EP, компилятор, отчёты, кэш и конфигурация.
- [AMD XDNA Linux Driver / XRT SHIM](https://github.com/amd/xdna-driver) — архитектура драйвера, сборка XRT/plugin, Arch/Fedora/Ubuntu, memlock.
- [Xilinx MLIR-AIE: non-Ubuntu / in-tree driver](https://xilinx.github.io/mlir-aie/1.4.5/buildHostLinNonUbuntu/) — отличия Arch/Fedora/Void и `-nokmod`.
- [ONNX Runtime — Vitis AI Execution Provider](https://onnxruntime.ai/docs/execution-providers/community-maintained/Vitis-AI-ExecutionProvider.html).

**Испытанные сообществом адаптации:**

- [ryzen-ai-arch](https://github.com/craigchandler/ryzen-ai-arch) — сохранять `amdxdna` из ядра, упаковать только userspace plugin; диагностировать `patchelf`, ncurses, Python, memlock и кэш. В этом репозитории отдельная сборка была проверена с SDK 1.8; **наше руководство применяет аналогичный приём к собственному испытанному SDK 1.9**.

**Модель и интеграция:**

- [onnx-community/bge-reranker-v2-m3-ONNX](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX) — ONNX-граф и внешний файл весов.
- [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) — исходная модель и модельные ограничения.
- [Haiku-RAG — Providers](https://ggozad.github.io/haiku.rag/configuration/providers/) и [CLI](https://ggozad.github.io/haiku.rag/cli/) — `provider: vllm` как HTTP reranking client и команды проверки.

---

**Вывод:** на проверенном Ryzen AI 9 365 удалось **нативно, без контейнеров** получить доказанный NPU-инференс в quicktest, установить Ryzen AI 1.9, запустить `BGE-reranker-v2-m3` через Vitis AI EP и получить работающий HTTP `/v1/rerank` с заметным ускорением относительно CPU. **Для строгого утверждения о доле именно NPU-исполнения BGE необходимо сохранить и изучить отчёт о разбиении операторов модели; этого подтверждения из предоставленных отрывков пока нет.** При переносе на другую Linux-систему в первую очередь адаптируются **драйвер/firmware/XRT, способ установки библиотек и Python ABI**; ONNX-модель, протокол API и логика сравнения CPU/NPU по большей части остаются одинаковыми.
