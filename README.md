# ADI3D

- `adi3d.c` — CPU и OpenMP, замеры времени и CPU-проверка.
- `adi3d.cu` — CUDA.
- `Makefile` — сборка программы.
- `upload.sh` — загрузка исходников и `Makefile` на сервер.

## Сборка и запуск

```bash
make
./adi3d_cpu

make omp
./adi3d_omp

make cuda
./adi3d_cuda
```

По умолчанию: `L_SIZE=900`, `ITMAX=10`, `maxeps=0.01`.

Размер и число итераций можно задать при сборке:

```bash
make -B omp L_SIZE=128 ITMAX=20
make -B cuda L_SIZE=256 ITMAX=50 CPU_CHECKED=1
```

`-B` пересобирает программу с новыми параметрами без отдельного `make clean`.

## Сравнение с CPU

```bash
make omp CPU_CHECKED=1
./adi3d_omp_checked

make cuda CPU_CHECKED=1
./adi3d_cuda_checked
```

Сравниваются итоговый массив и `eps` с результатом `loop_cpu`.

## Результаты: L_SIZE=900, ITMAX=10

polus, Tesla P100, OpenMP — 40 потоков.

| Реализация | Прогон 1, с | Прогон 2, с | Прогон 3, с | Медиана, с |
|---|---:|---:|---:|---:|
| OpenMP | 9,67 | 9,43 | 10,02 | **9,67** |
| CUDA | 4,10 | 4,10 | 4,11 | **4,10** |

Ускорение CUDA относительно OpenMP по медианам: **2,36×** (`9,67 / 4,10`).

## Пересылка на сервер

```bash
./upload.sh
```

Или:

```bash
HOST=polus REMOTE_DIR=cuda_hw_2 ./upload.sh
```

Удалить исполняемые и объектные файлы можно командой `make clean`.
