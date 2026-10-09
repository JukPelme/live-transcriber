# Замер нагрузки на видеокарту: сколько памяти занято всего и кем именно.
#
# Зачем: понять, влезает ли переводчик Discord рядом с игрой (и со вторым переводчиком
# для стрима). Пишет строку раз в N секунд в CSV; по колонке «кто занял» видно, что было
# запущено в этот момент, отдельно отмечать фазы не нужно.
#
# Запуск из папки проекта:
#   powershell -ExecutionPolicy Bypass -File gpu_watch.ps1
#   powershell -ExecutionPolicy Bypass -File gpu_watch.ps1 -Seconds 5 -Out my.csv
# Остановить: Ctrl+C. Потом прислать получившийся gpu_log.csv.

param(
    [int]$Seconds = 3,
    [string]$Out = "gpu_log.csv"
)

$smi = "nvidia-smi"
try { & $smi --query-gpu=name --format=csv,noheader | Out-Null }
catch { Write-Host "nvidia-smi не найден. Он ставится вместе с драйвером NVIDIA."; exit 1 }

$name = (& $smi --query-gpu=name --format=csv,noheader)
$total = (& $smi --query-gpu=memory.total --format=csv,noheader,nounits)
Write-Host "Видеокарта: $name, всего памяти $total МБ"
Write-Host "Пишу в $Out раз в $Seconds с. Запускай игру и переводчики, потом Ctrl+C."

"time,used_mb,total_mb,gpu_pct,mem_pct,apps" | Out-File -FilePath $Out -Encoding utf8

while ($true) {
    $g = (& $smi --query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory --format=csv,noheader,nounits) -split ',\s*'
    # Кто именно держит память: имя процесса и его мегабайты
    $apps = (& $smi --query-compute-apps=process_name,used_memory --format=csv,noheader,nounits) |
            ForEach-Object {
                $p = $_ -split ',\s*'
                if ($p.Count -ge 2) { "$([System.IO.Path]::GetFileName($p[0]))=$($p[1])MB" }
            }
    $appsStr = ($apps -join ' ')
    $t = Get-Date -Format "HH:mm:ss"
    "$t,$($g[0]),$($g[1]),$($g[2]),$($g[3]),""$appsStr""" | Out-File -FilePath $Out -Append -Encoding utf8
    Write-Host ("{0}  память {1,6} / {2} МБ   загрузка {3,3}%   {4}" -f $t, $g[0], $g[1], $g[2], $appsStr)
    Start-Sleep -Seconds $Seconds
}
