import os
from pathlib import Path

WORKER_RAM_MB = 180
MIN_SAFE_FREE_MB = 500


def get_free_ram_mb() -> tuple[int, int]:
    meminfo = Path("/proc/meminfo")
    avail_mb, free_mb = 2048, 1024
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail_mb = int(line.split()[1]) // 1024
            elif line.startswith("MemFree:"):
                free_mb = int(line.split()[1]) // 1024
    return avail_mb, free_mb


def calculate_optimal_workers(user_max: int = 8, adaptive: bool = True) -> tuple[int, str, str | None]:
    avail_mb, free_mb = get_free_ram_mb()
    cpu_total = os.cpu_count() or 4
    safe_cpu = max(1, cpu_total - 2)

    half_avail_mb = avail_mb // 2
    max_by_half_ram = max(1, half_avail_mb // WORKER_RAM_MB)

    warning_msg = None
    if avail_mb < MIN_SAFE_FREE_MB:
        deficit = MIN_SAFE_FREE_MB - avail_mb
        warning_msg = (
            f"Мало свободной оперативной памяти: доступно {avail_mb} МБ (чисто свободной {free_mb} МБ).\n"
            f"Чтобы избежать тормозов, программа запустится в 1 поток.\n"
            f"Рекомендуется освободить ещё ~{deficit + 300} МБ (закройте 1–2 тяжёлых приложения или вкладки браузера)."
        )

    if adaptive:
        workers = min(8, safe_cpu, max_by_half_ram)
        log_info = (
            f"Память: доступно {avail_mb} МБ (берем половину: {half_avail_mb} МБ) → "
            f"запущено {workers} проц. (~{workers * WORKER_RAM_MB} МБ ОЗУ)"
        )
    else:
        workers = min(user_max, max_by_half_ram)
        if workers < user_max:
            warning_msg = (
                f"Вы запросили {user_max} процессов, но половина доступной памяти ({half_avail_mb} МБ) "
                f"позволяет безопасно запустить только {workers} проц.\n"
                f"Число процессов автоматически снижено до {workers}, чтобы не закрыть ваши открытые программы."
            )
        log_info = f"Ручной режим: {workers} проц. (бюджет ОЗУ: {half_avail_mb} МБ из {avail_mb} МБ)"

    return workers, log_info, warning_msg
