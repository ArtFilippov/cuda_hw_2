# ADI3D

- `adi3d.c` — инициализация, `loop_cpu`, заглушка `loop_omp`, замеры времени и CPU-проверка.
- `adi3d.cu` — заглушка `loop_cuda`.
- `Makefile` — сборка программы.
- `upload.sh` — загрузка исходников и `Makefile` на сервер.

Заполни `loop_omp` и `loop_cuda`. Обе функции должны возвращать итоговый `eps`.
В `loop_cuda` при `check_a != 0` скопируй итоговый массив обратно в `hA`.

## Сборка и запуск

```bash
make
./adi3d_cpu

make omp
./adi3d_omp

make cuda
./adi3d_cuda
```

По умолчанию: `L_SIZE=384`, `ITMAX=100`, `maxeps=0.01`.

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

## Пересылка на сервер

```bash
./upload.sh
```

Или:

```bash
HOST=polus REMOTE_DIR=cuda_hw_2 ./upload.sh
```

Удалить исполняемые и объектные файлы можно командой `make clean`.
