"""Меню запуска из папки проекта."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
ACTIONS = [
    ("Короткий тест Spike, семь режимов", "smoke"),
    ("ResNet-20 на одном изображении в BF16", None),
    ("Проверить сохранённые результаты", "check"),
    ("Подготовить окружение и собрать Spike (нужен интернет)", "setup"),
    ("Сравнить форматы FP32, BF16 и FP8", "formats"),
    ("Проверить точность накопления", "accumulation"),
    ("Исследовать сжатие весов MXFP4", "mxfp4"),
    ("Измерить затраты симулятора", "cost"),
    ("Проверить оптимизацию FMA", "fma"),
    ("Проверить векторизацию BF16", "vector"),
    ("Сравнить E4M3FN и E5M2", "e5m2"),
    ("Повторить все основные серии (длительный запуск)", "reproduce"),
    ("Запустить ResNet-20 на 1 000 изображений (длительный запуск)", "k1000"),
    ("Проверить результаты для сетей разной глубины", "depth-verify"),
    ("Собрать архивы в dist/", "package"),
]


def run_one_image():
    build = ROOT / "work/build"
    env = dict(os.environ, SPIKE_APPROX_FMA="bf16",
               PATH=f"{ROOT}/work/tools/usr/bin:{os.environ['PATH']}")
    if not all(path.is_file() for path in
               (build / "spike-approx", build / "network.elf", ROOT / "work/tools/usr/bin/dtc")):
        raise FileNotFoundError("Сначала выберите подготовку окружения (пункт 4).")
    print("Spike обрабатывает первое изображение CIFAR-10…", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        data = subprocess.check_output(
            [build / "spike-approx", "--isa=rv64gc", "-m32", build / "network.elf", "1"],
            cwd=tmp, env=env)
    logits = struct.unpack("<10f", data)
    print("Оценки классов:", "  ".join(f"{value:.4f}" for value in logits))
    print("Предсказанный класс:", logits.index(max(logits)))


def main():
    while True:
        print("\nSpike и ResNet\n")
        for number, (label, target) in enumerate(ACTIONS, start=1):
            command = f"  [make {target}]" if target else ""
            print(f"{number:2}. {label}{command}")
        print(" 0. Выход\n\nПодготовка и повторные измерения обновляют файлы в results/.")
        try:
            choice = input("Номер действия: ").strip()
            if choice == "0":
                return
            if choice not in {str(n) for n in range(1, len(ACTIONS) + 1)}:
                print("Введите номер из меню.")
                continue
            _, target = ACTIONS[int(choice) - 1]
            if target:
                subprocess.run(["make", target], cwd=ROOT, check=True)
            else:
                run_one_image()
            print("Готово.")
        except (OSError, subprocess.CalledProcessError, struct.error) as error:
            print(f"Ошибка запуска: {error}")
        except KeyboardInterrupt:
            print("\nЗапуск прерван.")
        except EOFError:
            return


if __name__ == "__main__":
    main()
