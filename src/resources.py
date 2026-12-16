import os
from pathlib import Path

WORKER_RAM_MB = 450      # Запас ОЗУ на 1 процесс (u2netp + OpenCV + рендер видео)
SYSTEM_RESERVE_MB = 2500 # Резерв ОЗУ для Linux, VS Code и окна Qt


def get_available_ram_mb() -> int:
    """Читает реально доступную оперативную память в Linux из /proc/meminfo."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb // 1024
    return 4096


def calculate_optimal_workers(user_max: int = 8, adaptive: bool = True) -> tuple[int, str]:
    """
    Вычисляет безопасное число процессов, оставляя резерв ОЗУ и CPU для системы.
    Возвращает (число_процессов, строка_диагностики).
    """
    avail_ram = get_available_ram_mb()
    cpu_total = os.cpu_count() or 4

    # Оставляем минимум 1 ядро системе (или 2, если ядер >= 8)
    cpu_reserve = 2 if cpu_total >= 8 else 1
    safe_cpu_limit = max(1, cpu_total - cpu_reserve)

    # Считаем, сколько процессов поместится в свободную память сверх резерва
    usable_ram = max(0, avail_ram - SYSTEM_RESERVE_MB)
    safe_ram_limit = max(1, usable_ram // WORKER_RAM_MB)

    hard_safe_cap = min(8, safe_cpu_limit, safe_ram_limit)

    if adaptive:
        workers = hard_safe_cap
        info = (
            f"Адаптивный режим: доступно {avail_ram / 1024:.1f} ГБ ОЗУ, "
            f"{cpu_total} ядер → запущено {workers} проц. (резерв {SYSTEM_RESERVE_MB / 1024:.1f} ГБ ОЗУ и {cpu_reserve} ядра)"
        )
    else:
        # Даже в ручном режиме страхуем от вылета по памяти, если ОЗУ критически мало
        workers = min(user_max, safe_ram_limit)
        if workers < user_max:
            info = (
                f"Внимание: запрошено {user_max} проц., но доступно только {avail_ram / 1024:.1f} ГБ ОЗУ. "
                f"Снижено до {workers} проц., чтобы избежать вылета."
            )
        else:
            info = f"Ручной режим: запущено {workers} проц. (доступно {avail_ram / 1024:.1f} ГБ ОЗУ)"

    return workers, info
