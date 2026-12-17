import os
from pathlib import Path

WORKER_RAM_MB = 850
MIN_SAFE_FREE_MB = 1200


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


def calculate_optimal_workers(user_max: int = 8, adaptive: bool = True, has_video: bool = True) -> tuple[int, str, str | None]:
    avail_mb, free_mb = get_free_ram_mb()
    cpu_total = os.cpu_count() or 4
    safe_cpu = max(1, cpu_total - 2)

    half_avail_mb = avail_mb // 2
    ram_per_worker = WORKER_RAM_MB if has_video else 350
    max_by_half_ram = max(1, half_avail_mb // ram_per_worker)

    # Жесткий безопасный потолок для защиты от systemd-oomd в Ubuntu
    safe_ceiling = 2 if has_video else 4

    warning_msg = None
    if avail_mb < MIN_SAFE_FREE_MB:
        deficit = MIN_SAFE_FREE_MB - avail_mb
        warning_msg = (
            f"Мало свободной ОЗУ: доступно {avail_mb} МБ (свободно {free_mb} МБ).\n"
            f"Запуск пойдет строго в 1 поток. Чтобы избежать вылета, закройте 1–2 приложения (освободите ~{deficit + 500} МБ)."
        )

    if adaptive:
        workers = min(safe_ceiling, safe_cpu, max_by_half_ram)
        log_info = (
            f"Память: доступно {avail_mb} МБ (бюджет 50%: {half_avail_mb} МБ) → "
            f"запущено {workers} проц."
        )
    else:
        workers = min(user_max, max_by_half_ram, safe_ceiling)
        if workers < user_max:
            warning_msg = (
                f"Запрошено {user_max} проц., но для защиты от вылета ОЗУ ({avail_mb} МБ доступно) "
                f"число процессов ограничено до {workers}."
            )
        log_info = f"Режим: {workers} проц. (доступно {avail_mb} МБ ОЗУ)"

    return workers, log_info, warning_msg
