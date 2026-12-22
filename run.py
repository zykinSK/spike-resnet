"""Меню запуска из папки проекта."""
import argparse
import csv
import os
from pathlib import Path
import shlex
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
    ("Сравнить сочетания множителей и накопителей", "e5m2-cross"),
    ("Проследить округление E5M2", "e5m2-bits"),
    ("Запустить ResNet-20 на FP8", "fp8-network"),
    ("Проверить арифметику xfp12 на CPU", "fp12-check"),
    ("Сравнить E4M3FN и E5M2", "e5m2"),
    ("Повторить formats, accumulation и e5m2 (длительный запуск)", "reproduce"),
    ("Запустить ResNet-20 на 1 000 изображений (длительный запуск)", "k1000"),
    ("Проверить результаты для сетей разной глубины", "depth-verify"),
    ("Собрать архивы в dist/", "package"),
    ("Демонстрация для защиты", "demo"),
    ("Расширенная проверка сохранённых результатов", "verify"),
    ("Проверить подбор ширины накопителя", "acc-width-verify"),
    ("Проверить семь режимов Spike", "spike-isa-verify"),
    ("Проверить точность и время xfp12", "fp12-verify"),
    ("Показать инструкции xfp8 после k1000-prepare", "spike-isa-demo"),
    ("Показать xfp12 и ResNet-20 после setup", "fp12-demo"),
]

MENU_SECTIONS = {
    "smoke": "Запуск и подготовка",
    "formats": "Основные эксперименты",
    "k1000": "Серии ResNet",
    "package": "Материалы для защиты",
    "verify": "Проверка данных и демонстрации инструкций",
}


def run_one_image(mode="bf16"):
    build = ROOT / "work/build"
    exe = build / ("spike-stock" if mode == "stock" else "spike-approx")
    env = dict(os.environ, SPIKE_APPROX_FMA=mode,
               PATH=f"{ROOT}/work/tools/usr/bin:{os.environ['PATH']}")
    if not all(path.is_file() for path in
               (exe, build / "network.elf", ROOT / "work/tools/usr/bin/dtc")):
        raise FileNotFoundError("Для сборки выполните make setup (пункт 4 в меню).")
    command = [str(exe), "--isa=rv64gc", "-m32", str(build / "network.elf"), "1"]
    print(f"\nПервое изображение CIFAR-10, режим {mode}", flush=True)
    print(f"$ SPIKE_APPROX_FMA={mode} {shlex.join(command)}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        data = subprocess.check_output(command, cwd=tmp, env=env)
    logits = struct.unpack("<10f", data)
    print("Оценки классов:", "  ".join(f"{value:.4f}" for value in logits))
    print("Предсказанный класс:", logits.index(max(logits)))


def main():
    while True:
        print("\nSpike и ResNet\n")
        for number, (label, target) in enumerate(ACTIONS, start=1):
            if target in MENU_SECTIONS:
                print(MENU_SECTIONS[target])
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="сравнить stock и BF16 на одном изображении")
    if parser.parse_args().demo:
        try:
            for mode in ("stock", "bf16"):
                run_one_image(mode)
            print("\nСохранённая серия из results/formats/summary.csv")
            with (ROOT / "results/formats/summary.csv").open() as summary:
                for row in csv.DictReader(summary):
                    print(f"{row['mode']:8}  верных ответов {row['correct']}/{row['n']}")
        except (OSError, subprocess.CalledProcessError, struct.error) as error:
            raise SystemExit(f"Ошибка демонстрации: {error}")
    else:
        main()
